// Exactness oracles for full preemption (docs/sabatech/DESIGN-preemption-full.md, section 9.1).
//
// A suspension forced at each early chunk boundary must reproduce the uninterrupted greedy
// output token for token, with and without MTP and at both interleave settings. The parked
// request must yield the prefill-owner slot to a short waiter and still resume exactly, and a
// Vision request suspended after its media span must resume exactly as well.
//
// Skips (77) unless NINFER_V100X2_ARTIFACT names a registered artifact and enough devices are
// visible. NINFER_V100X2_SPEC=mtp additionally enables the speculative rows.
#include "ninfer/engine.h"
#include "v100x2_test_profile.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kContext = 32768;
constexpr std::uint32_t kChunk   = 1024;
constexpr std::uint32_t kOutputs      = 48;
// The yield waiter must finish decoding before the parked owner completes its resumed
// prefill, so the owner's whole decode runs single-lane and stays comparable to its
// single-request baseline (multi-row decode changes floating-point association by design).
constexpr std::uint32_t kWaiterOutputs = 4;
// Suspension boundaries probed: every early chunk frontier of a prompt that spans more chunks.
constexpr std::uint32_t kForcedBoundaries = 5;

using Tokens = std::vector<ninfer::TokenId>;

struct SuspensionEvent {
    std::uint64_t id;
    bool resumed;
    std::uint32_t frontier;
    std::size_t parked;
    std::uint32_t index;
};

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

ninfer::RequestOptions greedy(std::uint32_t count) {
    ninfer::RequestOptions options;
    options.execution.sampling.temperature       = 0.0F;
    options.execution.sampling.presence_penalty  = 0.0F;
    options.execution.sampling.frequency_penalty = 0.0F;
    options.execution.requested_output_tokens    = count;
    options.execution.allow_prefix_reuse         = false;
    options.stop.include_model_defaults          = false;
    return options;
}

Tokens chat_tokens(ninfer::Engine& engine, const std::string& text) {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back({ninfer::MessagePartKind::Text, text, {}});
    input.messages.push_back(std::move(message));
    return engine.prepare(std::move(input)).debug_token_ids();
}

std::string long_text(std::size_t lines) {
    std::string text = "Read the following observations and summarize their pattern.\n";
    for (std::size_t i = 0; i < lines; ++i) {
        text += "Observation " + std::to_string(i) +
                ": the morning temperature rises, the ice melts, and the river flows faster.\n";
    }
    text += "Explain the causal relationship in several sentences.";
    return text;
}

// Media first, then a long text: the image span closes inside the first chunk, so every
// probed boundary lies after it and the resume is a pure text continuation.
ninfer::PromptInput vision_input(std::size_t lines) {
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    ninfer::MessagePart media;
    media.kind                       = ninfer::MessagePartKind::Media;
    media.media.kind                 = ninfer::MediaKind::Image;
    media.media.media_type           = "image/x-portable-pixmap";
    media.media.source_name          = "red-square.ppm";
    const std::string header         = "P6\n128 128\n255\n";
    media.media.bytes.assign(header.begin(), header.end());
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < 128; ++x) {
            const bool red = x >= 32 && x < 96 && y >= 32 && y < 96;
            media.media.bytes.insert(media.media.bytes.end(),
                                      {255, std::uint8_t(red ? 0 : 255),
                                       std::uint8_t(red ? 0 : 255)});
        }
    }
    message.parts.push_back(std::move(media));
    message.parts.push_back({.kind = ninfer::MessagePartKind::Text, .text = long_text(lines)});
    input.messages.push_back(std::move(message));
    return input;
}

struct Run {
    bool preemption       = false;
    std::uint32_t force_chunks = 0;
    std::uint32_t concurrency = 1;
    std::uint32_t decode_rounds = 1;
    bool vision            = false;
    std::optional<ninfer::SpeculativeOptions> speculative;
    std::vector<SuspensionEvent>* events = nullptr;
};

ninfer::EngineOptions options_for(const char* artifact, const Run& run) {
    ninfer::EngineOptions options;
    options.artifact_path   = artifact;
    options.tp              = v100x2_test::tp();
    options.devices         = v100x2_test::devices();
    options.max_context     = kContext;
    options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(kContext * run.concurrency);
    options.kv_cache        = ninfer::KvCacheStorage::Int8Group64;
    options.prefix_cache_tokens = 0;
    options.prefill_chunk   = kChunk;
    options.max_concurrency = run.concurrency;
    options.prefill_decode_rounds = run.decode_rounds;
    options.use_cuda_graph  = true;
    options.enable_vision   = run.vision;
    options.vision_max_tokens = 4096;
    if (run.speculative) { options.speculative = *run.speculative; }
    options.prefill_preemption                    = run.preemption;
    options.prefill_preemption_min_chunks         = 1;
    options.prefill_preemption_cooldown_ms        = 1;
    options.prefill_preemption_max_per_request    = 1;
    options.prefill_preemption_force_chunks       = run.force_chunks;
    if (run.events != nullptr) {
        options.prefill_suspension_observer =
            [sink = run.events](std::uint64_t id, bool resumed, std::uint32_t frontier,
                               std::size_t parked, std::uint32_t index) {
            sink->push_back(SuspensionEvent{id, resumed, frontier, parked, index});
        };
    }
    return options;
}

void require_exact(const ninfer::GenerationResult& actual, const Tokens& expected,
                   const std::string& label) {
    require(actual.generated_token_ids.size() == expected.size(),
            label + ": generated token count differs from the uninterrupted run");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        require(actual.generated_token_ids[i] == expected[i],
                label + ": output diverges from the uninterrupted run at token " +
                    std::to_string(i));
    }
}

void require_resumed_once(const ninfer::GenerationResult& result, const std::string& label) {
    require(result.prefill_suspensions == 1 &&
                result.prefix_reuse_path == ninfer::PrefixReusePath::ResumePrefill,
            label + ": the request was not suspended and resumed exactly once");
    require(result.timings.suspended_seconds >= 0.0, label + ": negative suspended time");
}

void exercise(const char* artifact, const std::optional<ninfer::SpeculativeOptions>& speculative,
              const std::string& spec_label) {
    Tokens long_baseline;
    Tokens short_baseline;
    Tokens vision_baseline;
    Tokens long_prompt;
    Tokens short_prompt;
    ninfer::PromptInput vision_prompt;
    std::size_t long_chunks = 0;

    for (const std::uint32_t decode_rounds : {1U, 8U}) {
        const std::string tag = spec_label + "/rounds" + std::to_string(decode_rounds);
        Run baseline_run;
        baseline_run.decode_rounds = decode_rounds;
        baseline_run.speculative   = speculative;
        {
            ninfer::Engine engine(options_for(artifact, baseline_run));
            v100x2_test::check_identity(engine);
            long_prompt  = chat_tokens(engine, long_text(300));
            short_prompt = chat_tokens(engine, "Write a Python function that returns the first n "
                                               "Fibonacci numbers. Then explain its complexity.");
            require(short_prompt.size() <= kChunk,
                    "the short waiter must fit in one prefill chunk");
            long_chunks = (long_prompt.size() + kChunk - 1) / kChunk;
            require(long_chunks > kForcedBoundaries,
                    "the long probe must span more chunks than the probed boundaries");
            const auto long_result =
                engine.generate(engine.prepare_tokens(long_prompt, false), greedy(kOutputs));
            const auto short_result =
                engine.generate(engine.prepare_tokens(short_prompt, false), greedy(kWaiterOutputs));
            require(long_result.generated_token_ids.size() == kOutputs &&
                        short_result.generated_token_ids.size() == kWaiterOutputs,
                    tag + ": baseline generation ended before its token budget");
            if (decode_rounds == 1) {
                long_baseline  = long_result.generated_token_ids;
                short_baseline = short_result.generated_token_ids;
            } else {
                require(long_result.generated_token_ids == long_baseline &&
                            short_result.generated_token_ids == short_baseline,
                        tag + ": the interleave setting alone changed a greedy output");
            }
        }

        // Every early boundary: the parked request resumes exactly.
        for (std::uint32_t k = 1; k <= kForcedBoundaries; ++k) {
            Run run;
            run.preemption        = true;
            run.force_chunks      = k;
            run.decode_rounds     = decode_rounds;
            run.speculative       = speculative;
            ninfer::Engine engine(options_for(artifact, run));
            const auto result =
                engine.generate(engine.prepare_tokens(long_prompt, false), greedy(kOutputs));
            require_exact(result, long_baseline, tag + "/forced" + std::to_string(k));
            require_resumed_once(result, tag + "/forced" + std::to_string(k));
        }

        // Cross-lane yield: the long owner parks after its second chunk, the short waiter
        // takes the owner slot and decodes alone, and the parked request resumes afterwards.
        {
            std::vector<SuspensionEvent> events;
            Run run;
            run.preemption        = true;
            run.force_chunks      = 2;
            run.concurrency       = 2;
            run.decode_rounds     = decode_rounds;
            run.speculative       = speculative;
            run.events            = &events;
            ninfer::Engine engine(options_for(artifact, run));
            const auto stats_before = engine.runtime_stats();
            auto owner = engine.submit(engine.prepare_tokens(long_prompt, false), greedy(kOutputs));
            auto waiter =
                engine.submit(engine.prepare_tokens(short_prompt, false), greedy(kWaiterOutputs));
            const auto waiter_result = waiter.wait(nullptr, ninfer::CancellationView{});
            const auto owner_result  = owner.wait(nullptr, ninfer::CancellationView{});
            const auto stats_after = engine.runtime_stats();
            require_exact(owner_result, long_baseline, tag + "/yield-owner");
            require_exact(waiter_result, short_baseline, tag + "/yield-waiter");
            require_resumed_once(owner_result, tag + "/yield-owner");
            require(waiter_result.prefill_suspensions == 0, tag + ": the waiter was suspended");
            require(waiter_result.timings.first_token_seconds <
                        owner_result.timings.first_token_seconds,
                    tag + ": the waiter did not produce its first token before the parked owner");
            // Every decode round had exactly one row: the waiter finished alone and the owner
            // decoded alone, so the comparison against single-request baselines is meaningful.
            require(stats_after.decode_row_rounds - stats_before.decode_row_rounds ==
                        stats_after.decode_rounds - stats_before.decode_rounds,
                    tag + ": a decode round mixed the parked owner with the waiter");
            require(events.size() == 2 && !events[0].resumed && events[1].resumed &&
                        events[0].id == events[1].id && events[0].index == 1 &&
                        events[0].frontier == 2 * kChunk && events[0].parked > 0,
                    tag + ": suspension events were not emitted once with the chunk frontier");
        }
    }

    // Vision: a media request suspended after its image span resumes exactly.
    if (speculative) { return; }
    for (const std::uint32_t k : {2U, 3U}) {
        Run run;
        run.preemption   = true;
        run.force_chunks = k;
        run.vision       = true;
        ninfer::Engine engine(options_for(artifact, run));
        if (vision_baseline.empty()) {
            vision_prompt = vision_input(300);
            ninfer::Engine baseline(options_for(artifact, Run{.vision = true}));
            auto prompt = baseline.prepare(vision_prompt);
            require(prompt.summary().prompt_tokens > 3 * kChunk,
                    "the vision probe must span more than three prefill chunks");
            const auto result = baseline.generate(std::move(prompt), greedy(kOutputs));
            require(result.timings.vision_seconds > 0.0 &&
                        result.generated_token_ids.size() == kOutputs,
                    "vision baseline did not run the Vision route");
            vision_baseline = result.generated_token_ids;
        }
        const auto result = engine.generate(engine.prepare(vision_prompt), greedy(kOutputs));
        require_exact(result, vision_baseline, "vision/forced" + std::to_string(k));
        require_resumed_once(result, "vision/forced" + std::to_string(k));
        require(result.timings.vision_seconds > 0.0,
                "vision/forced" + std::to_string(k) + ": the resumed request lost its Vision pass");
    }
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_V100X2_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: NINFER_V100X2_ARTIFACT is not set\n";
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess ||
        devices < v100x2_test::tp() * v100x2_test::pp()) {
        std::cout << "skip: insufficient devices for the selected tensor-parallel width\n";
        return 77;
    }
    try {
        exercise(artifact, std::nullopt, "none");
        if (std::getenv("NINFER_V100X2_SPEC") != nullptr) {
            exercise(artifact, v100x2_test::profile(ninfer::ProposalHead::Full), "mtp");
        }
        std::cout << "OK full preemption: exact resume at every probed boundary, cross-lane yield, "
                     "Vision resume; outputs bit-identical to uninterrupted runs\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
