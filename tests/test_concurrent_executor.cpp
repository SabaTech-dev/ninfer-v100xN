// The Engine worker loop's exception boundary.
//
// The executor runs every request on one worker thread. Historically ANY exception raised while a
// round was being turned into published text reached worker_loop's catch-all, which calls
// fail_all() and RETURNS: the worker exits, `failed_` latches, and the Engine answers "inference
// engine is unavailable" for the rest of the process. A byte-level vocabulary makes ill-formed
// UTF-8 in generated text an ordinary outcome, so that boundary had to be split by SCOPE:
//
//   * request scope -- detokenization, stop/channel policy and publication of ONE OutputSession:
//     that request fails (or, after the decoder fix, simply publishes U+FFFD), the lane is torn
//     down, and the Engine keeps serving;
//   * engine scope -- the shared execution unit (Program/CUDA): every request fails and the
//     worker stops, exactly as before.
//
// This test drives the real ConcurrentExecutor with a scripted in-process Program, so both halves
// are asserted end to end: submit -> worker thread -> published text / error -> next request.
// It needs a CUDA device (the worker binds itself to one) but no artifact and no model.

#include "runtime/engine/concurrent_executor.h"

#include "targets/qwen3_6/impl/frontend/test_access.h"
#include <ninfer/targets/qwen3_6/runtime.h>

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace q36 = ninfer::targets::qwen3_6;
namespace rt  = ninfer::runtime;

using ninfer::TokenId;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

// ---------------------------------------------------------------------------------------------
// Frontend fixture: a synthetic byte-level vocabulary. Every entry is one byte of the GPT-2
// byte-level alphabet, so a test can hand the decoder any byte sequence it likes, one token at a
// time -- which is exactly how a real checkpoint emits text. 6 = <eos>.
//
//   id 0  'x' 0x78      id 10 'ä' 0xE4     id 11 '¸' 0xB8     id 12 'Ń' 0xAD   ("中" = E4 B8 AD)
//   id 13 'À' 0xC0      id 14 'õ' 0xF5     (bytes that can never lead)
//   id 15 'à' 0xE0      id 16 'í' 0xED     id 17 'ð' 0xF0     id 18 'ô' 0xF4
//        (the four leads with a NARROWED second-byte range -- Unicode 15 table 3-7)
//   id 19 'Ģ' 0x80      id 20 'ı' 0x8F     id 21 'Ĳ' 0x90     id 22 'Ł' 0x9F
//   id 23 'ł' 0xA0      id 24 '¿' 0xBF     id 35 'ĺ' 0x98     (continuation bytes at the bounds)
//   id 25 'ñ' 0xF1      id 26 'á' 0xE1     id 27 'Â' 0xC2     (Unicode 15 table 3-8 vector)
//   id 28 'a' 0x61      id 29 'b' 0x62     id 33 'c' 0x63     id 34 'd' 0x64
// ---------------------------------------------------------------------------------------------

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("failed to open test resource: ") + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

const std::string& chat_template_source() {
    static const std::string source = [] {
        std::string text = read_file(NINFER_SOURCE_DIR
                                     "/tests/fixtures/frontend/thinking_toggle_chat_template.jinja");
        if (!text.empty() && text.back() == '\n') { text.pop_back(); }
        return text;
    }();
    return source;
}

nlohmann::json added(int id, std::string content, bool special = false) {
    return nlohmann::json{{"id", id},
                          {"content", std::move(content)},
                          {"single_word", false},
                          {"lstrip", false},
                          {"rstrip", false},
                          {"normalized", false},
                          {"special", special}};
}

nlohmann::json decoder_added(std::string content, bool special = false) {
    nlohmann::json value = added(0, std::move(content), special);
    value.erase("id");
    return value;
}

q36::FrontendResources resources() {
    q36::FrontendResources result;
    result.chat_template_jinja  = chat_template_source();
    const nlohmann::json tokens = nlohmann::json::array(
        {added(1, "helloST"), added(2, "OPtail"), added(3, "thought</thi"),
         added(4, "nk>\n\nanswer"), added(6, "<eos>", true), added(7, "<0.0 seconds>"),
         added(30, "user\n"), added(31, "assistant\n"), added(32, "\n"),
         added(248045, "<|im_start|>", true), added(248046, "<|im_end|>", true),
         added(248053, "<|vision_start|>", true), added(248054, "<|vision_end|>", true),
         added(248056, "<|image_pad|>", true), added(248057, "<|video_pad|>", true),
         added(248068, "<think>"), added(248069, "</think>")});
    result.tokenizer_json =
        nlohmann::json{{"model",
                        {{"type", "BPE"},
                         {"vocab",
                          {{"x", 0},   {"ä", 10},  {"¸", 11},  {"Ń", 12},  {"À", 13}, {"õ", 14},
                           {"à", 15},  {"í", 16},  {"ð", 17},  {"ô", 18},  {"Ģ", 19}, {"ı", 20},
                           {"Ĳ", 21},  {"Ł", 22},  {"ł", 23},  {"¿", 24},  {"ñ", 25}, {"á", 26},
                           {"Â", 27},  {"a", 28},  {"b", 29},  {"c", 33},  {"d", 34}, {"ĺ", 35}}},
                         {"merges", nlohmann::json::array()}}},
                       {"added_tokens", tokens}}
            .dump();

    nlohmann::json decoder = nlohmann::json::object();
    for (const nlohmann::json& token : tokens) {
        nlohmann::json value = token;
        const std::string id = std::to_string(value.at("id").get<int>());
        value.erase("id");
        decoder[id] = std::move(value);
    }
    decoder["248070"]            = decoder_added("<|audio_start|>", true);
    decoder["248071"]            = decoder_added("<|audio_end|>", true);
    decoder["248072"]            = decoder_added("<tts_pad>", true);
    decoder["248073"]            = decoder_added("<tts_text_bos>", true);
    decoder["248074"]            = decoder_added("<tts_text_eod>", true);
    decoder["248075"]            = decoder_added("<tts_text_bos_single>", true);
    decoder["248076"]            = decoder_added("<|audio_pad|>", true);
    result.tokenizer_config_json = nlohmann::json{{"add_bos_token", false},
                                                  {"add_prefix_space", false},
                                                  {"pad_token", "<|endoftext|>"},
                                                  {"chat_template", result.chat_template_jinja},
                                                  {"added_tokens_decoder", std::move(decoder)}}
                                       .dump();
    result.generation_config_json = R"({"eos_token_id":[6]})";
    result.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":16777216}})";
    result.video_preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":25165824}})";
    return result;
}

// ---------------------------------------------------------------------------------------------
// Scripted Program. It performs no device work: every request pops one token script, prefill
// licenses its first token and each decode round licenses the next one.
// ---------------------------------------------------------------------------------------------

struct ScriptedPlan {
    rt::RequestPlanSummary value;

    [[nodiscard]] const rt::RequestPlanSummary& summary() const noexcept { return value; }
};

struct GenerationScript {
    std::vector<TokenId> tokens;
    // When set, decode_batch throws instead of licensing the token at this index. This is the
    // engine-scope leg: a Program/CUDA failure, not an output-session failure.
    int throw_at_decode_index = -1;
    std::shared_future<void> start_gate;
};

class ScriptedProgram {
public:
    explicit ScriptedProgram(std::uint32_t max_concurrency) : max_concurrency_(max_concurrency) {}

    void push_script(GenerationScript script) { queued_.push_back(std::move(script)); }

    [[nodiscard]] rt::AdmissionResources admission_capacity() const noexcept {
        return rt::AdmissionResources{
            .active_lanes = max_concurrency_, .main_kv_pages = max_concurrency_, .backend_kv_pages = 0};
    }

    std::function<double(const ninfer::PreparationControl&)> media_preparation;
    double prepare_media(q36::PreparedPrompt&, const ninfer::PreparationControl& control) const {
        return media_preparation ? media_preparation(control) : 0.0;
    }

    // The budget comes from the request's own options, never from the script queue: with several
    // requests in flight the executor plans one while another is still holding the queue head.
    [[nodiscard]] ScriptedPlan plan_request_base(const q36::PreparedPrompt& prompt,
                                                 const rt::ResolvedExecutionOptions& execution) const {
        const std::uint32_t output_tokens = execution.requested_output_tokens;
        if (output_tokens == 0) { throw std::logic_error("scripted request has no output budget"); }
        return ScriptedPlan{rt::RequestPlanSummary{
            .prompt_tokens           = prompt.summary().prompt_tokens,
            .reusable_prompt_tokens  = 0,
            .requested_output_tokens = output_tokens,
            .effective_output_tokens = output_tokens,
            .effective_limit_reason  = ninfer::FinishReason::OutputLimit,
            .transient_bytes         = 0,
            .transient_alignment     = 1,
            .admission = rt::AdmissionResources{.active_lanes = 1, .main_kv_pages = 1},
            .service_work_quanta = output_tokens + prompt.summary().prompt_tokens - 1,
        }};
    }

    [[nodiscard]] ScriptedPlan plan_request_for_lane(std::uint32_t, const q36::PreparedPrompt&,
                                                     const ScriptedPlan& base) const {
        return base;
    }

    [[nodiscard]] ScriptedPlan plan_request_for_lane(
        std::uint32_t lane, const q36::PreparedPrompt& prompt, const ScriptedPlan& base,
        const q36::SuspendedPrefill& suspended) {
        if (suspended.valid()) { resume_pending_ = true; }
        return plan_request_for_lane(lane, prompt, base);
    }

    // Full preemption, scripted: the owner parks its remaining chunk count and owned prompt;
    // the next start on a resume flag continues from the parked count instead of restarting.
    bool preemptable = false;
    std::uint32_t suspend_calls = 0;
    std::uint32_t resume_calls  = 0;

    [[nodiscard]] bool can_suspend_lane(std::uint32_t lane) const noexcept {
        return preemptable && lane < max_concurrency_ &&
               lanes_[lane].lifecycle == Lifecycle::Prefilling;
    }

    [[nodiscard]] q36::SuspendedPrefill suspend_prefill_lane(std::uint32_t lane,
                                                             q36::PreparedPrompt& prompt_out) {
        if (!can_suspend_lane(lane)) {
            throw std::logic_error("scripted prefill lane is not suspendable");
        }
        Lane& state       = lanes_[lane];
        parked_remaining_ = state.prefill_remaining;
        parked_script_    = std::move(state.script);
        state.prefill_remaining = 0;
        state.lifecycle    = Lifecycle::Empty;
        if (!parked_prompt_) { throw std::logic_error("scripted suspension has no owned prompt"); }
        q36::PreparedPromptAccess::restore(prompt_out, std::move(*parked_prompt_));
        parked_prompt_.reset();
        ++suspend_calls;
        trace_.push_back('S');
        return q36::SuspendedPrefillTestAccess::make(parked_remaining_, 4096);
    }

    [[nodiscard]] bool can_admit_lane(std::uint32_t lane, const ScriptedPlan&) const noexcept {
        return lane < max_concurrency_ && lanes_[lane].lifecycle == Lifecycle::Empty;
    }

    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                              const ScriptedPlan& plan) const noexcept {
        return can_admit_lane(lane, plan);
    }

    rt::PrefillStepResult start_prefill_lane(std::uint32_t lane, q36::PreparedPrompt&& prompt,
                                             ScriptedPlan&& plan, rt::TransientRegion) {
        Lane& state     = lanes_[lane];
        const bool resume = resume_pending_;
        resume_pending_   = false;
        if (resume) {
            // The parked continuation re-owns its original script; nothing new is consumed.
            state.script = std::move(parked_script_);
        } else {
            if (queued_.empty()) { throw std::logic_error("scripted program has no remaining script"); }
            state.script = std::move(queued_.front());
            queued_.pop_front();
        }
        if (state.script.start_gate.valid()) { state.script.start_gate.wait(); }
        state.lifecycle = Lifecycle::Prefilling;
        state.emitted   = 0;
        const std::uint32_t prompt_tokens = prompt.summary().prompt_tokens;
        std::unique_ptr<q36::PreparedPromptData> owned;
        if (preemptable) {
            owned = std::make_unique<q36::PreparedPromptData>(
                q36::PreparedPromptAccess::take(std::move(prompt)));
        }
        state.prefill_remaining = resume ? parked_remaining_ : prompt_tokens;
        state.begin = rt::BeginSummary{.prompt_tokens = plan.summary().prompt_tokens,
                                      .reused_prompt_tokens = 0,
                                      .prefix_reuse_path = ninfer::PrefixReusePath::FullReset};
        if (resume) {
            state.begin.prefix_reuse_path = ninfer::PrefixReusePath::ResumePrefill;
            ++resume_calls;
            trace_.push_back('R');
        }
        if (owned) { parked_prompt_ = std::move(owned); }
        return advance_prefill_lane(lane);
    }

    rt::PrefillStepResult advance_prefill_lane(std::uint32_t lane) {
        Lane& state = lanes_[lane];
        if (state.lifecycle != Lifecycle::Prefilling || state.prefill_remaining == 0) {
            throw std::logic_error("scripted prefill has no remaining work");
        }
        trace_.push_back('P');
        const bool complete = --state.prefill_remaining == 0;
        if (complete) {
            state.lifecycle = Lifecycle::Active;
            state.token = license(lane);
        }
        return rt::PrefillStepResult{
            .summary = state.begin,
            .round = rt::GeneratedRound{.tokens = complete
                ? std::span<const TokenId>(&state.token, 1) : std::span<const TokenId>{}},
            .processed_prompt_tokens = 1,
            .complete = complete,
        };
    }

    void resolve_prefill_lane(std::uint32_t lane, bool finished) {
        if (lanes_[lane].lifecycle != Lifecycle::Active) {
            throw std::logic_error("prefill resolution no longer matches Program state");
        }
        if (finished) { clear(lane); }
    }

    rt::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> lanes,
                                           std::span<const rt::RoundBudget>) {
        trace_.push_back('D');
        batch_.clear();
        for (const std::uint32_t lane : lanes) {
            Lane& state = lanes_[lane];
            if (state.lifecycle != Lifecycle::Active) {
                throw std::logic_error("decode batch membership no longer matches Program state");
            }
            if (state.script.throw_at_decode_index >= 0 &&
                state.emitted == static_cast<std::size_t>(state.script.throw_at_decode_index)) {
                throw std::runtime_error("scripted device failure in decode_batch");
            }
            batch_.push_back(license(lane));
            // The round is now OWED a resolution for every one of its rows.
            state.lifecycle = Lifecycle::Pending;
        }
        maximum_batch_rows_ = std::max(maximum_batch_rows_, lanes.size());
        return rt::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(batch_.data(), batch_.size()),
            .row_counts = {},
            .row_stride = 1,
        };
    }

    void resolve_pending_batch(std::span<const std::uint32_t> lanes,
                               std::span<const std::uint32_t> accepted,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled) {
        if (accepted.size() != lanes.size() || terminal.size() != lanes.size() ||
            cancelled.size() != lanes.size()) {
            throw std::logic_error("pending batch resolution has inconsistent membership");
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            // THE precondition the real Program enforces (ProgramImplCore::resolve_pending_batch:
            // "ordinary pending batch no longer matches Program state"). It is what forces the
            // executor to resolve the WHOLE round before tearing any lane down: aborting a failed
            // row first would leave that lane empty here and fail the round for every request in
            // it. Without this check the fake would happily accept the wrong ordering.
            if (lanes_[lanes[row]].lifecycle != Lifecycle::Pending) {
                throw std::logic_error("ordinary pending batch no longer matches Program state");
            }
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            // Mirrors the real Program: a cancelled row clears the lane outright; an ordinary row
            // returns to Active unless it finished.
            lanes_[lanes[row]].lifecycle = Lifecycle::Active;
            if (cancelled[row] != 0 || terminal[row] != 0) { clear(lanes[row]); }
        }
    }

    void abort_lane(std::uint32_t lane) noexcept {
        if (lane < max_concurrency_) { clear(lane); }
    }

    [[nodiscard]] bool has_retained_lane(std::uint32_t) const noexcept { return false; }
    void evict_retained_lane(std::uint32_t) noexcept {}
    [[nodiscard]] ninfer::GenerationTimings generation_timings_lane(std::uint32_t) const noexcept {
        return {};
    }
    [[nodiscard]] ninfer::SpeculativeStats speculative_stats_lane(std::uint32_t) const noexcept {
        return {};
    }
    [[nodiscard]] ninfer::MemorySummary memory_summary() const noexcept { return {}; }
    void reset_memory_peaks() noexcept {}
    [[nodiscard]] std::span<const std::uint16_t> last_round_logits_bf16() const noexcept {
        return {};
    }
    void enable_logits_capture(bool) noexcept {}

    // True once every lane is idle again -- the invariant a request-scope failure must preserve.
    [[nodiscard]] bool all_lanes_idle() const noexcept {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (lanes_[lane].lifecycle != Lifecycle::Empty) { return false; }
        }
        return true;
    }

    // Widest decode round this Program actually saw. A multi-row isolation test that never
    // produced a multi-row round would be asserting nothing.
    [[nodiscard]] std::size_t maximum_batch_rows() const noexcept { return maximum_batch_rows_; }
    [[nodiscard]] const std::string& trace() const noexcept { return trace_; }

private:
    enum class Lifecycle : std::uint8_t {
        Empty,   // no request
        Prefilling,
        Active,  // owns a sequence, no round outstanding
        Pending, // a decode round licensed tokens and owes this lane a resolution
    };

    struct Lane {
        GenerationScript script;
        rt::BeginSummary begin;
        std::uint32_t prefill_remaining = 0;
        std::size_t emitted = 0;
        TokenId token       = 0;
        Lifecycle lifecycle = Lifecycle::Empty;
    };

    TokenId license(std::uint32_t lane) {
        Lane& state = lanes_[lane];
        if (state.emitted >= state.script.tokens.size()) {
            throw std::logic_error("scripted lane licensed more tokens than its script holds");
        }
        state.token = state.script.tokens[state.emitted++];
        return state.token;
    }

    void clear(std::uint32_t lane) noexcept {
        lanes_[lane].lifecycle = Lifecycle::Empty;
        lanes_[lane].emitted   = 0;
    }

    const std::uint32_t max_concurrency_;
    std::array<Lane, ninfer::kMaximumConcurrency> lanes_{};
    std::deque<GenerationScript> queued_;
    std::vector<TokenId> batch_;
    std::size_t maximum_batch_rows_ = 0;
    std::string trace_;
    bool resume_pending_                     = false;
    std::uint32_t parked_remaining_          = 0;
    GenerationScript parked_script_;
    std::unique_ptr<q36::PreparedPromptData> parked_prompt_;
};

struct ScriptedPackage {
    using Program           = ScriptedProgram;
    using RequestBasePlan   = ScriptedPlan;
    using RequestPlan       = ScriptedPlan;
    using SuspendedPrefill  = q36::SuspendedPrefill;
};

struct ScriptedRequestMemory {
    void activate(std::size_t, std::size_t) {}
    void deactivate() noexcept {}
    [[nodiscard]] rt::TransientRegion region() const noexcept { return {}; }
    [[nodiscard]] ninfer::ArenaMemorySummary summary() const noexcept { return {}; }
    void reset_peak() noexcept {}
};

struct ScriptedLoaded {
    q36::Frontend frontend;
};

struct ScriptedInstance {
    using Package = ScriptedPackage;

    std::shared_ptr<ScriptedLoaded> loaded;
    std::unique_ptr<ScriptedProgram> program;
    ScriptedRequestMemory request_memory;
    rt::KvCapacityResolution kv_capacity_resolution;
};

using Executor = rt::ConcurrentExecutor<ScriptedInstance>;

// ---------------------------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------------------------

struct Outcome {
    bool ok = false;
    std::string content;
    std::string error;
    ninfer::FinishReason finish_reason = ninfer::FinishReason::None;
};

rt::ResolvedRequestOptions request_options(std::uint32_t output_tokens) {
    rt::ResolvedRequestOptions options;
    options.execution.requested_output_tokens = output_tokens;
    return options;
}

Executor::Submission submit_request(Executor& executor, const q36::Frontend& frontend,
                                    std::uint32_t output_tokens, std::uint32_t prompt_tokens = 1) {
    q36::PreparedPrompt prompt = frontend.prepare_tokens(std::vector<TokenId>(prompt_tokens, 0));
    const ninfer::PromptSummary summary = prompt.summary();
    return executor.submit(std::move(prompt), summary, 0.0, request_options(output_tokens));
}

Outcome await(Executor::Submission submission) {
    Outcome outcome;
    try {
        const ninfer::GenerationResult result =
            submission.wait(nullptr, ninfer::CancellationView{});
        outcome.ok            = true;
        outcome.content       = result.content;
        outcome.finish_reason = result.finish_reason;
    } catch (const std::exception& error) { outcome.error = error.what(); }
    return outcome;
}

Outcome run_request(Executor& executor, const q36::Frontend& frontend,
                    std::uint32_t output_tokens) {
    try {
        return await(submit_request(executor, frontend, output_tokens));
    } catch (const std::exception& error) {
        Outcome outcome;
        outcome.error = error.what();
        return outcome;
    }
}

ninfer::EngineOptions executor_options(std::uint32_t max_concurrency = 1) {
    ninfer::EngineOptions options;
    options.max_concurrency      = max_concurrency;
    options.max_pending_requests = 4;
    options.pending_timeout_ms   = 30'000;
    return options;
}

constexpr std::string_view kReplacement = "\xef\xbf\xbd";

std::string replaced(int count) {
    std::string text;
    for (int index = 0; index < count; ++index) { text.append(kReplacement); }
    return text;
}

// ---------------------------------------------------------------------------------------------
// Decoder conformance, fed through the family OutputSession exactly as the Engine feeds it: one
// generated token at a time. The sibling cases in tests/targets/qwen3_6/test_frontend.cpp cannot
// execute in every environment (that binary also reads an upstream author's local HF checkpoint
// path), and these are the cases that guard the deleted code-point range check, so they live here
// too -- in a binary that runs.
// ---------------------------------------------------------------------------------------------

void test_decoder_conformance(const q36::Frontend& frontend) {
    struct Case {
        std::string_view name;
        std::vector<TokenId> tokens;
        std::string text;
    };
    // Byte tokens: 'x'=0 0x78, 10=0xE4, 11=0xB8, 12=0xAD, 13=0xC0, 14=0xF5, 15=0xE0, 16=0xED,
    // 17=0xF0, 18=0xF4, 19=0x80, 20=0x8F, 21=0x90, 22=0x9F, 23=0xA0, 24=0xBF, 25=0xF1, 26=0xE1,
    // 27=0xC2, 28='a', 29='b', 33='c', 34='d', 35=0x98.
    const std::vector<Case> cases{
        // --- well-formed, including every narrowed bound at its extreme -------------------------
        {"split code point across tokens", {10, 11, 12}, "\xe4\xb8\xad"},               // U+4E2D
        {"lowest three-byte (E0 A0 80)", {15, 23, 19}, "\xe0\xa0\x80"},                 // U+0800
        {"last before surrogates (ED 9F BF)", {16, 22, 24}, "\xed\x9f\xbf"},            // U+D7FF
        {"lowest four-byte (F0 90 80 80)", {17, 21, 19, 19}, "\xf0\x90\x80\x80"},      // U+10000
        {"highest code point (F4 8F BF BF)", {18, 20, 24, 24}, "\xf4\x8f\xbf\xbf"},    // U+10FFFF
        {"astral code point (F0 9F 98 80)", {17, 22, 35, 19}, "\xf0\x9f\x98\x80"},     // U+1F600

        // --- bytes that can never lead ---------------------------------------------------------
        {"lone continuation byte", {11}, replaced(1)},
        {"invalid lead 0xC0", {13}, replaced(1)},
        {"invalid lead 0xF5", {14}, replaced(1)},

        // --- the narrowed second-byte bounds: what the deleted range check used to catch --------
        // E0 80 80 is an overlong U+0000; the E0 lower bound (A0) rejects it at the second byte,
        // so the maximal subpart is <E0> alone and each 80 then fails on its own.
        {"overlong three-byte (E0 80 80)", {15, 19, 19}, replaced(3)},
        // ED A0 80 is the surrogate U+D800; the ED upper bound (9F) rejects it.
        {"surrogate (ED A0 80)", {16, 23, 19}, replaced(3)},
        // F0 80 is an overlong four-byte; the F0 lower bound (90) rejects it.
        {"overlong four-byte (F0 80)", {17, 19}, replaced(2)},
        // F4 90 would be U+110000; the F4 upper bound (8F) rejects it.
        {"above U+10FFFF (F4 90)", {18, 21}, replaced(2)},

        // --- truncation and resynchronization --------------------------------------------------
        {"truncated sequence then ASCII", {10, 0}, replaced(1) + "x"},
        {"truncated sequence then invalid lead", {10, 11, 13}, replaced(2)},
        {"replacement then split code point", {11, 10, 11, 12}, replaced(1) + "\xe4\xb8\xad"},

        // --- Unicode 15 table 3-8, the canonical U+FFFD substitution vector ---------------------
        // 61 F1 80 80 E1 80 C2 62 80 63 80 BF 64
        //   -> "a" FFFD FFFD FFFD "b" FFFD "c" FFFD FFFD "d"
        {"Unicode table 3-8 vector",
         {28, 25, 19, 19, 26, 19, 27, 29, 19, 33, 19, 24, 34},
         "a" + replaced(3) + "b" + replaced(1) + "c" + replaced(2) + "d"},
    };

    for (const Case& item : cases) {
        auto prompt             = frontend.prepare_tokens({0});
        auto session            = frontend.make_output_session(prompt, {});
        std::uint32_t remaining = static_cast<std::uint32_t>(item.tokens.size()) + 1;
        std::string published;
        bool threw = false;
        try {
            for (const TokenId token : item.tokens) {
                const auto decision = session.preview(std::array<TokenId, 1>{token}, remaining,
                                                      ninfer::FinishReason::OutputLimit);
                remaining -= decision.accepted_tokens;
                for (const ninfer::OutputDelta& delta : session.commit_preview()) {
                    if (delta.channel == ninfer::OutputChannel::Content) { published += delta.text; }
                }
            }
        } catch (...) { threw = true; }
        expect(!threw, "generated-token detokenization threw instead of replacing");
        if (published != item.text) {
            ++failures;
            std::cerr << "FAIL: decoder case '" << item.name << "' published " << published.size()
                      << " bytes, expected " << item.text.size() << '\n';
        }
    }

    // A budget that ends on a still-completable prefix terminalizes to exactly one U+FFFD.
    auto prompt  = frontend.prepare_tokens({0});
    auto session = frontend.make_output_session(prompt, {});
    const auto held =
        session.preview(std::array<TokenId, 1>{10}, 1, ninfer::FinishReason::OutputLimit);
    expect(held.finish_reason == ninfer::FinishReason::OutputLimit,
           "held UTF-8 prefix did not end at the token budget");
    std::string tail;
    for (const ninfer::OutputDelta& delta : session.commit_preview()) {
        if (delta.channel == ninfer::OutputChannel::Content) { tail += delta.text; }
    }
    expect(tail == replaced(1), "truncated tail did not terminalize to one replacement character");
}

// A request whose generated tokens are ill-formed UTF-8 completes with replacement characters,
// and the Engine is still serviceable afterwards. Before the boundary was split by scope, the
// first such request killed the worker thread and every later request answered "inference engine
// is unavailable".
void test_invalid_utf8_request_completes(const q36::Frontend& frontend,
                                         const ninfer::DeviceContext& device) {
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(1),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    // 11 = a lone 0xB8 continuation byte (prefill's own token), then a code point split across
    // three decode tokens, then a second lone continuation byte.
    instance.program->push_script(GenerationScript{.tokens = {11, 10, 11, 12, 11}});
    instance.program->push_script(GenerationScript{.tokens = {0}});
    ScriptedProgram& program = *instance.program;
    Executor executor(instance, executor_options(), device);

    const Outcome first = run_request(executor, frontend, 5);
    expect(first.ok, "ill-formed UTF-8 request did not complete");
    expect(first.content == std::string(kReplacement) + "\xe4\xb8\xad" + std::string(kReplacement),
           "ill-formed UTF-8 request published the wrong text");
    expect(first.finish_reason == ninfer::FinishReason::OutputLimit,
           "ill-formed UTF-8 request did not finish at its token budget");

    const Outcome second = run_request(executor, frontend, 1);
    expect(second.ok && second.content == "x",
           "the Engine did not serve the next request after ill-formed UTF-8");
    expect(program.all_lanes_idle(), "a lane was left active after the requests completed");
}

// A genuine request-scope failure -- here an out-of-vocabulary generated token, which the output
// session rejects -- must fail exactly that request, on both the prefill and the decode path,
// and leave the Engine serving.
void test_request_scope_failure_is_isolated(const q36::Frontend& frontend,
                                            const ninfer::DeviceContext& device,
                                            bool fail_on_prefill) {
    constexpr TokenId out_of_vocabulary = 900'000;
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(1),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    if (fail_on_prefill) {
        instance.program->push_script(GenerationScript{.tokens = {out_of_vocabulary}});
    } else {
        instance.program->push_script(GenerationScript{.tokens = {0, out_of_vocabulary}});
    }
    instance.program->push_script(GenerationScript{.tokens = {0}});
    ScriptedProgram& program = *instance.program;
    Executor executor(instance, executor_options(), device);

    const Outcome failed = run_request(executor, frontend, fail_on_prefill ? 1U : 2U);
    expect(!failed.ok, "an out-of-vocabulary generated token did not fail its request");
    expect(failed.error.find("outside the checkpoint vocabulary") != std::string::npos,
           "the failing request did not receive its own error");
    expect(program.all_lanes_idle(), "a request-scope failure left its lane active");

    const Outcome next = run_request(executor, frontend, 1);
    expect(next.ok && next.content == "x",
           "the Engine stopped serving after a request-scope failure");
}

// Multi-row isolation -- the reason row_errors exists. Two requests share decode rounds; one of
// them raises a request-scope failure mid-round. The OTHER row of that same batch must be
// unaffected: its text stays complete and exact, and it finishes normally.
void test_multi_row_isolation(const q36::Frontend& frontend,
                              const ninfer::DeviceContext& device) {
    constexpr TokenId out_of_vocabulary = 900'000;
    constexpr int kCodePoints           = 8;
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(2),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    // Healthy neighbour: "中" (E4 B8 AD) eight times, three byte tokens each.
    std::vector<TokenId> healthy;
    std::string expected;
    for (int index = 0; index < kCodePoints; ++index) {
        healthy.insert(healthy.end(), {10, 11, 12});
        expected += "\xe4\xb8\xad";
    }
    instance.program->push_script(GenerationScript{.tokens = healthy});
    // Neighbour that fails inside a shared decode round: two good tokens, then a token the output
    // session rejects.
    instance.program->push_script(GenerationScript{.tokens = {0, 0, out_of_vocabulary}});
    ScriptedProgram& program = *instance.program;
    Executor executor(instance, executor_options(2), device);

    Outcome healthy_outcome;
    Outcome failing_outcome;
    try {
        auto healthy_submission = submit_request(executor, frontend,
                                                 static_cast<std::uint32_t>(healthy.size()));
        auto failing_submission = submit_request(executor, frontend, 3);
        healthy_outcome         = await(std::move(healthy_submission));
        failing_outcome         = await(std::move(failing_submission));
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: multi-row submission threw: " << error.what() << '\n';
        return;
    }

    expect(program.maximum_batch_rows() >= 2,
           "no decode round ever carried two rows -- multi-row isolation was not exercised");
    expect(!failing_outcome.ok, "the failing neighbour did not fail");
    expect(failing_outcome.error.find("outside the checkpoint vocabulary") != std::string::npos,
           "the failing neighbour did not receive its own error");
    expect(healthy_outcome.ok, "a neighbour's request-scope failure also failed the healthy row");
    expect(healthy_outcome.content == expected,
           "the healthy row's text was disturbed by its neighbour's failure");
    expect(healthy_outcome.finish_reason == ninfer::FinishReason::OutputLimit,
           "the healthy row did not finish at its own token budget");
    expect(program.all_lanes_idle(), "a lane was left active after a multi-row failure");
}

// The other half of the contract: a failure of the shared execution unit still fails every
// request and takes the Engine out of service. Narrowing the boundary must not weaken this.
void test_engine_scope_failure_still_fails_all(const q36::Frontend& frontend,
                                               const ninfer::DeviceContext& device) {
    ScriptedInstance instance{.loaded  = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(1),
                              .request_memory         = {},
                              .kv_capacity_resolution = {}};
    instance.program->push_script(
        GenerationScript{.tokens = {0, 0}, .throw_at_decode_index = 1});
    instance.program->push_script(GenerationScript{.tokens = {0}});
    Executor executor(instance, executor_options(), device);

    const Outcome failed = run_request(executor, frontend, 2);
    expect(!failed.ok, "a device failure did not fail the in-flight request");
    expect(failed.error.find("scripted device failure") != std::string::npos,
           "the in-flight request did not receive the device failure");

    const Outcome next = run_request(executor, frontend, 1);
    expect(!next.ok, "the Engine kept serving after a device failure");
    expect(next.error.find("unavailable") != std::string::npos,
           "a request after a device failure was not refused as unavailable");
}

// Observe the actual prefill/decode order and complete output, including the case where the
// decoding neighbour finishes before its configured burst and prefill must continue immediately.
void test_prefill_decode_rounds(const q36::Frontend& frontend,
                               const ninfer::DeviceContext& device,
                               std::uint32_t rounds, std::uint32_t first_output) {
    ScriptedInstance instance{.loaded = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                             .program = std::make_unique<ScriptedProgram>(2),
                             .request_memory = {}, .kv_capacity_resolution = {}};
    std::promise<void> gate;
    instance.program->push_script(GenerationScript{
        .tokens = std::vector<TokenId>(first_output, 0), .start_gate = gate.get_future().share()});
    instance.program->push_script(GenerationScript{.tokens = {0, 0}});
    auto options = executor_options(2);
    options.prefill_decode_rounds = rounds;
    Executor executor(instance, options, device);
    auto first = submit_request(executor, frontend, first_output);
    auto second = submit_request(executor, frontend, 2, 6);
    gate.set_value();
    const auto first_result = await(std::move(first));
    const auto second_result = await(std::move(second));
    expect(first_result.ok && first_result.content == std::string(first_output, 'x'),
           "prefill/decode interleaving changed the existing stream's output");
    expect(second_result.ok && second_result.content == "xx",
           "prefill/decode interleaving did not complete the new stream");
    std::string expected = "PDP"; // First request, a donor round, second request admission.
    std::uint32_t remaining = first_output - 2;
    for (unsigned step = 0; step < 5; ++step) {
        const auto burst = std::min(rounds, remaining);
        expected.append(burst, 'D');
        remaining -= burst;
        expected += 'P';
    }
    // Once both streams are ready, all ready rows participate in each compact decode round.
    expected.append(std::max(remaining, 1U), 'D');
    expect(instance.program->trace() == expected,
           "the configured decode burst or prefill progress after neighbour completion was wrong");
    expect(instance.program->all_lanes_idle(), "interleaving left a lane active");
}

// ---------------------------------------------------------------------------------------------
// Full preemption on the scripted program: the owner parks at a chunk boundary, the waiter it
// yielded to takes the prefill-owner slot and completes first, and the parked request resumes
// from its remaining chunk count with the bookkeeping the public surface promises.
// ---------------------------------------------------------------------------------------------

struct SuspensionEvent {
    std::uint64_t id;
    bool resumed;
    std::uint32_t frontier;
    std::size_t parked;
    std::uint32_t index;
};

void test_prefill_preemption_forced_yield(const q36::Frontend& frontend,
                                          const ninfer::DeviceContext& device) {
    ScriptedInstance instance{.loaded = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                             .program = std::make_unique<ScriptedProgram>(1),
                             .request_memory = {}, .kv_capacity_resolution = {}};
    instance.program->preemptable = true;
    instance.program->push_script(GenerationScript{.tokens = {0, 0, 0, 0}});
    instance.program->push_script(GenerationScript{.tokens = {0, 0}});
    auto options                             = executor_options(1);
    options.prefill_preemption               = true;
    options.prefill_preemption_min_chunks    = 1;
    options.prefill_preemption_cooldown_ms   = 1;
    options.prefill_preemption_max_per_request = 1;
    options.prefill_preemption_force_chunks  = 2;
    std::vector<SuspensionEvent> events;
    options.prefill_suspension_observer      = [&](std::uint64_t id, bool resumed,
                                                   std::uint32_t frontier, std::size_t parked,
                                                   std::uint32_t index) {
        events.push_back(SuspensionEvent{id, resumed, frontier, parked, index});
    };
    Executor executor(instance, options, device);
    auto owner  = submit_request(executor, frontend, 4, 5);
    auto waiter = submit_request(executor, frontend, 2);
    const auto owner_result  = owner.wait(nullptr, ninfer::CancellationView{});
    const auto waiter_result = waiter.wait(nullptr, ninfer::CancellationView{});
    expect(owner_result.content == "xxxx" && waiter_result.content == "xx",
           "preemption changed either request's output");
    expect(owner_result.prefill_suspensions == 1 &&
               owner_result.prefix_reuse_path == ninfer::PrefixReusePath::ResumePrefill,
           "the parked request did not report exactly one suspension and the resume path");
    expect(owner_result.timings.suspended_seconds >= 0.0 && owner_result.engine_request_id != 0,
           "suspension timing or engine request id was not surfaced");
    expect(waiter_result.prefill_suspensions == 0 &&
               waiter_result.prefix_reuse_path == ninfer::PrefixReusePath::FullReset,
           "the beneficiary was itself suspended or resumed");
    expect(instance.program->suspend_calls == 1 && instance.program->resume_calls == 1,
           "the scripted program saw the wrong number of suspensions or resumes");
    // Two owner chunks, the suspension, the waiter's prefill and decode round, then the
    // resume with the three remaining chunks and the owner's three decode rounds.
    expect(instance.program->trace() == "PPSPDRPPPDDD",
           "preemption did not yield the owner slot to the waiter before resuming: trace=" +
               instance.program->trace());
    expect(events.size() == 2 && !events[0].resumed && events[1].resumed &&
               events[0].id == events[1].id && events[0].id == owner_result.engine_request_id &&
               events[0].index == 1 && events[1].index == 1,
           "the suspension observer events were not emitted per suspension and resume: count=" +
               std::to_string(events.size()));
    expect(events.size() == 2 && events[0].frontier == 3 && events[1].frontier == 3 &&
               events[0].parked == 4096,
           "the suspension events carried the wrong frontier or parked bytes: frontier=" +
               (events.empty() ? std::string("-") : std::to_string(events[0].frontier)) +
               " parked=" + (events.empty() ? std::string("-") : std::to_string(events[0].parked)));
    const auto stats = executor.runtime_stats();
    expect(stats.prefill_suspensions == 1 && stats.prefill_resumes == 1 &&
               stats.suspended_requests == 0 && instance.program->all_lanes_idle(),
           "runtime stats or lane state did not settle after the resume");
}

void test_prefill_preemption_disabled_never_fires(const q36::Frontend& frontend,
                                                  const ninfer::DeviceContext& device) {
    ScriptedInstance instance{.loaded = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                             .program = std::make_unique<ScriptedProgram>(1),
                             .request_memory = {}, .kv_capacity_resolution = {}};
    instance.program->preemptable = true;
    instance.program->push_script(GenerationScript{.tokens = {0, 0, 0, 0}});
    auto options                            = executor_options(1);
    options.prefill_preemption_force_chunks = 1; // the seam alone must never arm the policy
    Executor executor(instance, options, device);
    const auto result = submit_request(executor, frontend, 4, 5).wait(nullptr, ninfer::CancellationView{});
    expect(result.content == "xxxx" && result.prefill_suspensions == 0 &&
               instance.program->suspend_calls == 0 && instance.program->trace() == "PPPPPDDD",
           "preemption fired while the option was off: trace=" + instance.program->trace());
}

void test_prefill_preemption_policy_yield(const q36::Frontend& frontend,
                                          const ninfer::DeviceContext& device) {
    // No force seam: the real policy (decode starvation window, waiting-head age, beneficiary
    // fit) suspends a long owner once a small waiter has queued behind it. Windows are 1 ms so
    // the trigger is reached while the 20000-chunk prefill is still running.
    ScriptedInstance instance{.loaded = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                             .program = std::make_unique<ScriptedProgram>(1),
                             .request_memory = {}, .kv_capacity_resolution = {}};
    instance.program->preemptable = true;
    instance.program->push_script(GenerationScript{.tokens = {0, 0, 0, 0}});
    instance.program->push_script(GenerationScript{.tokens = {0, 0}});
    auto options                              = executor_options(1);
    options.prefill_preemption                = true;
    options.prefill_preemption_window_ms      = 1;
    options.prefill_preemption_min_wait_ms    = 1;
    options.prefill_preemption_min_chunks     = 1;
    options.prefill_preemption_cooldown_ms    = 1;
    options.prefill_preemption_max_per_request = 1;
    Executor executor(instance, options, device);
    auto owner  = submit_request(executor, frontend, 4, 20000);
    auto waiter = submit_request(executor, frontend, 2);
    const auto owner_result  = owner.wait(nullptr, ninfer::CancellationView{});
    const auto waiter_result = waiter.wait(nullptr, ninfer::CancellationView{});
    expect(owner_result.content == "xxxx" && waiter_result.content == "xx",
           "policy-driven preemption changed an output");
    expect(instance.program->suspend_calls == 1 && instance.program->resume_calls == 1 &&
               owner_result.prefill_suspensions == 1,
           "the policy did not suspend the starving owner exactly once: suspensions=" +
               std::to_string(instance.program->suspend_calls) + " resumes=" +
               std::to_string(instance.program->resume_calls));
    const auto trace = instance.program->trace();
    const auto suspend_at = trace.find('S');
    const auto resume_at  = trace.find('R');
    expect(suspend_at != std::string::npos && resume_at != std::string::npos && suspend_at < resume_at,
           "the policy trace lacks an ordered suspension and resume: tail=" +
               trace.substr(trace.size() > 60 ? trace.size() - 60 : 0));
    // The waiter's single prefill chunk and its decode round both precede the owner's resume.
    const auto waiter_prefill = trace.find('P', suspend_at + 1);
    const auto waiter_decode  = trace.find('D', waiter_prefill);
    expect(waiter_prefill < resume_at && waiter_decode < resume_at,
           "the waiter did not complete ahead of the resumed owner");
    expect(executor.runtime_stats().suspended_requests == 0 && instance.program->all_lanes_idle(),
           "the policy path left a request parked or a lane active");
}

void test_host_preparation_failure_releases_capacity(const q36::Frontend& frontend,
                                                     const ninfer::DeviceContext& device) {
    ScriptedInstance instance{.loaded = std::make_shared<ScriptedLoaded>(ScriptedLoaded{frontend}),
                              .program = std::make_unique<ScriptedProgram>(1),
                              .request_memory = {}, .kv_capacity_resolution = {}};
    auto options = executor_options();
    options.max_pending_requests = 1;
    Executor executor(instance, options, device);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (const auto kind : {ninfer::RequestErrorKind::Cancelled, ninfer::RequestErrorKind::QueueTimeout}) {
        bool observed = false;
        instance.program->media_preparation = [&](const ninfer::PreparationControl& control) -> double {
            observed = control.deadline == deadline && control.cancellation.requested();
            throw ninfer::RequestError(kind, "scripted CPU media preparation failure");
        };
        auto prompt = frontend.prepare_tokens({0});
        const auto summary = prompt.summary();
        bool failed = false;
        try {
            (void)executor.submit(std::move(prompt), summary, 0.0, request_options(1),
                ninfer::PreparationControl{.deadline = deadline,
                    .cancellation = ninfer::CancellationView([] { return true; })});
        } catch (const ninfer::RequestError& error) { failed = error.kind() == kind; }
        expect(observed && failed, "CPU preparation did not receive deadline/cancellation or propagate its failure");
        instance.program->media_preparation = {};
        instance.program->push_script(GenerationScript{.tokens = {0}});
        const auto next = run_request(executor, frontend, 1);
        expect(next.ok && next.content == "x", "failed CPU preparation leaked ingress capacity");
    }
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cerr << "no CUDA device: skipping\n";
        return 77;
    }
    const ninfer::DeviceContext device(0);
    const q36::Frontend frontend = q36::FrontendTestAccess::create_component(resources(), false);

    test_decoder_conformance(frontend);
    test_invalid_utf8_request_completes(frontend, device);
    test_multi_row_isolation(frontend, device);
    test_request_scope_failure_is_isolated(frontend, device, true);
    test_request_scope_failure_is_isolated(frontend, device, false);
    test_engine_scope_failure_still_fails_all(frontend, device);
    test_prefill_decode_rounds(frontend, device, 1, 64);
    test_prefill_decode_rounds(frontend, device, 4, 64);
    test_prefill_decode_rounds(frontend, device, 4, 3);
    test_prefill_preemption_forced_yield(frontend, device);
    test_prefill_preemption_disabled_never_fires(frontend, device);
    test_prefill_preemption_policy_yield(frontend, device);
    test_host_preparation_failure_releases_capacity(frontend, device);
    return failures == 0 ? 0 : 1;
}
