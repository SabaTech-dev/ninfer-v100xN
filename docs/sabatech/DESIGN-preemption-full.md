# Design: full preemption for the concurrent executor

Mid-prefill suspension with checkpoint, KV page release, and exact suffix resumption.

- Branch: `sabatech/v100-32g` (post v0.3.0, 2026-11-30)
- Predecessor: `docs/sabatech/RESEARCH-preemption.md` (design A — `--prefill-decode-rounds`
  interleave — is already in production; this document is design B, the only remaining line)
- Contract touched: `docs/maintainer/concurrent-inference-architecture.md` §2.4, §2.5 (rewritten),
  §2.2, §2.7, §2.9, §5.1, §5.3, §5.6, §6.4, §7.2, §7.3, §7.5 (extended), `docs/serving.md`
  (request-log schema), `docs/cli.md`, `include/ninfer/types.h` public surface.
- Scope: Text/None and Text/MTP, native complete GPU KV (no RAM-KV), no Vision suffix, no DFlash,
  TP1/TP2, PP1. Everything else is explicitly out of scope for v1 (§8).

---

## 1. Problem and objective

With one prefill owner (`concurrent_executor.h:1335`, §2.5), a 200K-token cold prefill
monopolizes GPU duty cycle even with `--prefill-decode-rounds 8`: each 2048-token chunk is
~2.4 s of GPU work against ~30–60 ms decode rounds, so queued requests keep waiting for
admission (the in-flight request holds its full `prompt + effective_output - 1` page
entitlement from admission time, `request_plan_impl.h:124-135`) and the decode batch cannot
grow. Interleave N (design A) shares the GPU inside a chunk grid; it does not release the
resources the prefilling request holds, so it cannot unblock admission or grow the batch.

Objective: allow the Engine to suspend the prefilling request at a chunk boundary, release its
device KV pages (written and unwritten) and its transient lease, keep an exact host
continuation image, let other requests be admitted and decoded, and later re-admit the
suspended request with **exact** suffix resumption — no quality change, no output change, no
recomputed prefix beyond the released pages.

Non-objectives: request priorities (design C, discarded), partial admission, preemptive
cancellation, and any change to maximal batched decode (§2.1) or the single GPU execution owner
(§2.6).

## 2. Target semantics

### 2.1 Definition

**Suspension.** While lane L owns staged prefill (`prefill_lane_ == L`,
`RequestControl::lifecycle == Lifecycle::Prefilling`), the scheduler may — at a chunk boundary,
never inside a GPU unit — transition L's request to `Suspended`:

1. Capture an exact continuation image at the current cursor F (`staged.cursor`,
   `program.h:254`):
   - one `PrefixCheckpoint` image at frontier F: all ranks' GDN slot (`export_slot`,
     `program_impl.h:1338`) + rank 0's tail hidden taken from `prefill_hidden` at the last
     chunk's tail column (`program_impl.h:2928-2929` shows the same source used by mid-prefill
     checkpoint capture). The image format and byte layout are exactly the existing
     `capture_prefix_checkpoint` format (`program_impl.h:1327-1348`), so
     `restore_prefix_checkpoint` (`program_impl.h:1350-1376`) restores it unchanged. A new
     `RequestControl::Prefill::last_tail_column` field records the column at each chunk
     boundary (one assignment next to `program_impl.h:2918-2930`).
   - host KV images of every mapped text page range `[0, pages_for_tokens(F))` and, for MTP,
     backend pages `[0, pages_for_tokens(F))`, exported per rank with
     `PagedKVAllocation::export_pages` (`paged_kv_cache.h:191-192`) in the existing 64-page
     `PrefixKVChunk` layout (`program.h:155-161`, `program_impl.h:1459-1487`). The transport is
     the same one `archive_prefix` uses; only the ownership and lifetime differ (§7).
   - host state: cursor F, reuse base, `mtp_kv_valid`, `dflash`-free guard, rope delta,
     `initial_mtp_extent`, ledger/prefix identity (already the full prompt in
     `SequenceState`, `program_impl.h:944-945`), and the staged flags needed to rebuild
     `RequestControl::Prefill`.
2. Release everything the lane holds on device:
   - `sequence.kv.reset()` returns all pages — written and unmapped entitlement — to their
     pools (`PagedKVAllocation::release`, `paged_kv_cache.h:200`; entitlement is returned by the
     same destructor path `clear_lane` already exercises at `program_impl.h:1557`).
   - `request_memory.deactivate()` releases the single per-Engine transient lease
     (`request_memory.h:29-30`; deactivate sites today: `concurrent_executor.h:577,617,710,920`).
   - `prefill_lane_.reset()`, `slots_[L].reset()`, `invalidate_lane_plans(L)`.
   - The lane is fully free: `can_admit_lane` (`program_impl.h:582-604`) sees
     `old_text == 0`, and the pool's `entitled_pages()` shrinks by the released entitlement.
3. Requeue the request into `pending_` (§6.4), keeping its original deadline, its
   `remaining_service_work` (§6.2), and its `base_plan` (`concurrent_executor.h:765-774` is
   idempotent). The request keeps counting against the bounded ingress lifetime (§2.7):
   `outstanding_` is unchanged, and `expire_pending_requests` (`concurrent_executor.h:627-664`)
   keeps applying the original queue timeout — suspension does not extend deadlines.

**Resumption.** A suspended request is a normal pending request. Admission runs the standard
`try_admit_one` → `find_admission_lane` → `can_admit_lane` → `admit_planned_request` chain
(`concurrent_executor.h:931-1072,831-929`) with the identical entitlement vector from its
`base_plan` — no new admission arithmetic. When the plan is built, a new reuse path
`ReusePath::ResumePrefill` is selected (§5.3) and `start_prefill_lane` rebuilds the lane from
the continuation image: `reserve_sequence_kv` (full entitlement, `program_impl.h:1604-1654`),
`materialize_sequence_kv` up to F, `import_page_prefix` per chunk per rank
(`program_impl.h:1521-1525` transport), `restore_prefix_checkpoint` at F, `bind_sequence_kv`,
ledger/identity reinstall, and `RequestControl::Prefill` rebuilt with `cursor = F`. Decode then
sees a request whose `text_kv_valid == mtp_kv_valid == F` and whose next prefill chunk is
`[F, min(F + quantum, prompt_tokens))`.

### 2.2 What is conserved vs released

| State | On suspend | Holder |
|---|---|---|
| GDN slot (all ranks) at F | exported to host checkpoint image | request-owned continuation |
| Tail hidden at F (`prefill_hidden` scratch) | copied into the same image | request-owned continuation |
| Text KV pages `[0, F)` (per rank) | `export_pages` to host chunk images | request-owned continuation |
| MTP backend KV pages `[0, F)` | same | request-owned continuation |
| Unmapped entitlement (`[F, prompt+out)`) | released to pool immediately | pool |
| Written device pages | released to pool after export | pool |
| `RequestMemory` transient lease | deactivated | Engine |
| Ledger / prefix identity / rope delta / cursor / flags | host copy in the request | `Request` |
| Prompt (`PreparedPromptData`), options, budget, `base_plan` | never leave the `Request` | `Request` |
| Slot, lane plan caches, `prefill_lane_` | released | Engine |
| Admission entitlement vector E | unchanged (frozen in `base_plan`) | `Request` |

The partial tail page (tokens `[64·k, F)` written, `[F, 64·(k+1))` garbage) is exported and
reimported whole; positions `≥ F` are never read before the resumed chunk rewrites them —
prefill attention reads only rows below the running cursor, which is the same invariant
`trim_sequence_kv` + `AppendAtFrontier` already rely on (`program_impl.h:813-816,887`).

### 2.3 Exactness invariant (the core claim)

**Claim.** For a fixed prompt, fixed sampling, and fixed flags, the committed output of a
request that was suspended at frontiers F₁…Fₙ and resumed each time is **bit-identical** to the
uninterrupted execution.

**Argument.** Chunked prefill processes tokens strictly in order, one bounded quantum
`prefill_chunk * pipeline_chunks` at a time (`program_impl.h:2842-2845`), and each chunk
computes attention over exactly the packed KV of `[0, cursor)` and advances the GDN recurrence
from the slot state left by the previous chunk. There is no cross-chunk hidden state outside
(a) the GDN slot, (b) the text/MTP KV pages, and (c) the tail hidden carried in
`prefill_hidden` scratch — precisely the three things the continuation image preserves
bit-exactly (`export_slot`/`import_slot` and `export_pages`/`import_page_prefix` are byte
copies). Suspension does not change:

- the token sequence (ledger and prompt are immutable and were assigned once at
  `program_impl.h:944-945`);
- the chunk grid: `F` is always a chunk boundary, and `nominal` is recomputed from the restored
  cursor with the same `min(quantum, remaining)` rule; the early-frontier split rejoins the
  absolute quantum grid via `quantum - cursor % quantum` (`program_impl.h:2856-2862`), so the
  grid after resume coincides with the uninterrupted grid;
- checkpoint-capture scheduling: `checkpoint_interval` crossings depend only on cursor
  transitions (`program_impl.h:2924-2930`);
- the final-candidate detection `cursor + nominal == prompt_tokens`
  (`program_impl.h:2865`) and the MTP draft capture on the final chunk
  (`program_impl.h:2973-2978`);
- arithmetic: no kernel choice depends on physical page ids (attention indexes KV through the
  block table; reimported pages land on new physical ids and the table is republished by
  `publish_range`/`publish_mapping`), and no kernel choice depends on wall time.

Prefill runs on the target's fixed single-request profile (§9.3,
`concurrent-inference-architecture.md:1211-1212`); graph replay for prefill profiles consumes
the same stable buffers before and after resume, and import/export/checkpoint copies are eager
boundary work on the execution lane, never captured.

Therefore the resumed suffix computation is a bit-identical continuation, not a
numerically-close recomputation. This is stronger than the long-attention/RAM-KV class of
guarantees and must be tested exactly (§9.1).

Two guarded edges keep the invariant closed:

- Suspension is refused while `staged.mtp_bridge == MtpBridgeMode::BeforeSuffix` is pending
  (it runs exactly once at `cursor == base`, `program_impl.h:2813-2840`) and while
  `cursor == base` generally: the policy may only suspend a request that has completed at least
  one suffix chunk (`cursor > base`). The `AfterExactHit` zero-suffix path has no prefill loop
  and cannot be suspended.
- `deferred_prefix_state` is always `nullopt` mid-loop (it is only produced by the exact-hit
  restore variant, `program_impl.h:833` with `base == prompt_tokens`), so no hidden deferred
  restore state exists at suspension.

## 3. Current mechanism map (verified anchors)

| Mechanism | Anchor |
|---|---|
| Worker loop; interleave decision N decode rounds per chunk | `concurrent_executor.h:1241-1316`, decision at `1271-1283` |
| Single prefill owner / pending queue / protection | `concurrent_executor.h:1335`, `1331`, `1337` |
| Admission: FIFO head, feasibility, backfill classes | `try_admit_one` `concurrent_executor.h:931-1072`; head at `940`; `BackfillClass` `admission_policy.h:13-17`; protection `admission_policy.h:27-70` |
| Admission activates the single transient lease, starts prefill | `admit_planned_request` `concurrent_executor.h:899-914` |
| Prefill step + service-quanta consumption | `run_prefill_step` `concurrent_executor.h:735-746`; `consume_service_work` `705` |
| Chunked prefill: quantum, cursor, mid-prefill checkpoints | `advance_prefill` `program_impl.h:2749-3060`; quantum `2842-2845`; cursor `2918`; captures `2846-2864`, `2924-2930` |
| Reuse paths executed at lane start | `start_prefill_lane` `program_impl.h:660-1000`: FullReset `777`, AppendAtFrontier `793`, RestorePrefixCheckpoint `818`, rewrite restores `835` |
| Plan: reuse selection, entitlements, service quanta | `plan_request_for_lane` `request_plan_impl.h:198-375`; entitlements `124-146`; `projected_service_work` `45-56` |
| Feasibility of a lane (pool entitlement math) | `can_admit_lane` `program_impl.h:582-604`; post-eviction variant `606-640` |
| KV bundle reserve / resize / materialize / trim / release | `program_impl.h:1604-1654`, `1656-1693`, `1781-1832`, `1834-1849`, `1851-1858` |
| Page-level trim / export / import / release | `paged_kv_cache.cpp:425-449`, `739-757`; `paged_kv_cache.h:180-208`; `cancel_unmapped_entitlement` `paged_kv_cache.cpp:398-404` (no-op under RAM-KV, `400`) |
| Checkpoint capture/restore (GDN + tail hidden) | `program_impl.h:1288-1376`; budget `kPrefixCheckpointBudget = 2 GiB` `program.h:140`, gate `request_plan_impl.h:120-123` |
| Post-completion archive (gated `retained`) | `archive_prefix` `program_impl.h:1428-1500` (gate `1432`); restore `1502-1552`; history FIFO trim `1384-1426` |
| Lane teardown | `clear_lane` `program_impl.h:1554-1578` |
| Completion-side release of growth entitlement | `resolve_non_speculative_pending` `program_impl.h:3605-3648` (release/unbind/retain `3642-3644`) |
| Stats snapshot and publication | `RuntimeStats` `include/ninfer/types.h:579-596`; `publish_runtime_stats` `concurrent_executor.h:255` |
| Contracts | §2.4 (`concurrent-inference-architecture.md:121-124`, prohibition), §2.5 (`126-129`), §2.2, §2.9, §5.1, §5.3, §7.1-7.5, §9.3-9.4 |

## 4. Policy: when to suspend, whom, and why it cannot livelock

### 4.1 Trigger

Evaluated once per boundary in `worker_loop` **before** the prefill branch
(`concurrent_executor.h:1271`), only when `prefill_lane_` is set. All inputs are host-side and
already available:

- `starvation`: aggregate committed decode rate over a sliding window W (from
  `RuntimeStats.committed_decode_tokens` deltas and wall clock) below a configured floor, **or**
  a waiting head older than T_wait (`pending_` front age).
- `usefulness`: the release would actually unblock someone — with the suspended request's
  entitlement subtracted, at least one pending request's `base_plan` admission vector would fit
  (`admission_resources_fit`, `admission_policy.h:44-45`) on some free lane, or the decode-ready
  count would grow. A pure time trigger with no beneficiary suspends for nothing; this check
  makes suspension an admission-driven decision, consistent with §2.9's resource-aware spirit.

Both must hold. Default window/floor values are a launch decision (§11).

### 4.2 Victim

There is exactly one candidate: the current prefill owner (§2.5 is preserved — there is never
more than one live prefill owner and never more than one suspension in flight). Resume order
among multiple suspended requests is FIFO by suspension time (oldest first), which falls out of
head requeue ordering (§6.4).

### 4.3 Hysteresis / anti-thrashing

- **Minimum residency**: a request is suspendable only after it has completed at least K suffix
  chunks (default K = 4) since its latest (re)start. This bounds the per-suspension waste and
  prevents suspend-immediately-after-resume ping-pong.
- **Progress credit**: after resume, the request is exempt from suspension until it either
  completes K chunks or advances at least P tokens (default P = 8·quantum), whichever first.
- **Global cooldown**: at most one suspension per C seconds Engine-wide (default C = 30 s).
- **Bounded depth**: a request may be suspended at most S times (default S = 8); after that it
  runs to completion (guaranteed progress, prevents starvation-by-thrashing).
- **Beneficiary check** (§4.1): no suspension without a concrete unblocked party. This is the
  main livelock guard: if suspending helps nobody, it does not happen; if it helps someone, that
  someone makes progress while the victim is parked, so the system state strictly advances.

If any guard refuses, the engine simply runs the next prefill chunk — suspension is always
best-effort and never blocks progress.

## 5. Changes per file

### 5.1 `include/ninfer/types.h` (public surface)

- `PrefixReusePath` (`types.h:487-493`): add `ResumePrefill`. This enumerator is observable via
  `GenerationResult.prefix_reuse_path` (`types.h:503`) and the request log's prefix-reuse field
  (`docs/serving.md:784`) — an external contract change; serving schema tests and docs update in
  the same commit (compatibility rule).
- `RuntimeStats` (`types.h:579-596`): add snapshot field `suspended_requests` (uint32) and
  cumulative `prefill_suspensions`, `prefill_resumes` (uint64).
- `GenerationTimings` (`types.h:467-474`): add `suspended_seconds` (double, wall time spent
  suspended; excluded from `prefill_seconds`).
- `EngineOptions` (near `types.h:162-165`): add the preemption block (all startup-frozen,
  matching the `prefill_decode_rounds` pattern):

```cpp
// Full preemption: suspend the prefill owner at a chunk boundary when serving Starves,
// releasing its KV pages and transient lease until re-admission resumes the exact suffix.
bool prefill_preemption = false;
std::uint32_t prefill_preemption_window_ms = 5000;   // sliding decode-rate window W
double prefill_preemption_min_decode_tps = 1.0;      // starvation floor
std::uint32_t prefill_preemption_min_wait_ms = 10000; // waiting-head age trigger T_wait
std::uint32_t prefill_preemption_min_chunks = 4;      // residency K
std::uint32_t prefill_preemption_cooldown_ms = 30000; // global cooldown C
std::uint32_t prefill_preemption_max_per_request = 8; // depth cap S
```

### 5.2 `src/runtime/contract/types.h`

No change. `AdmissionResources` is unchanged: a suspended request's entitlement vector is its
original `base_plan` vector; feasibility math (`admission_policy.h`) is reused verbatim because
the suspended request is simply absent from `active_admission_set`
(`concurrent_executor.h:682-700`) and its pages are already back in the pool.

### 5.3 Target package: `program.h` / `program_impl.h` / `request_plan_impl.h`

**`program.h`**

- `Lifecycle` (`program.h:120-126`): add `Suspended`. While suspended, the lane's
  `RequestControl` and `SequenceState` are `clear_lane`-clean; `Suspended` exists only to make
  the invariant nameable in diagnostics (the executor-side request is in `pending_`).
- New request-owned continuation record (host memory, no device allocation):

```cpp
// Exact mid-prefill continuation parked with a suspended request. Owns host images in the
// existing PrefixCheckpoint / PrefixKVChunk formats; never enters prefix_history.
struct SuspendedPrefill {
    std::uint32_t cursor = 0;            // F
    std::uint32_t base = 0;              // original reuse base
    std::uint32_t mtp_valid = 0;
    std::uint32_t initial_mtp_extent = 0;
    bool prepare_mtp = false;
    bool capture_prefix_checkpoints = false;
    PrefixCheckpoint checkpoint;          // GDN slots (all ranks) + tail hidden at F
    std::vector<std::shared_ptr<const PrefixKVChunk>> chunks; // text [+ backend] per rank
    std::size_t host_bytes = 0;           // charged against the lane budget (§6.3)
    std::uint32_t suspension_count = 0;
};
```

- `ProgramImplCore` API additions (`program.h:326-364` area):
  - `[[nodiscard]] bool can_suspend_lane(std::uint32_t lane) const noexcept;` — encodes the
    §8 scope guards (text-only, no media suffix, `ram_kv.gpu_tokens == 0`, backend not DFlash,
    `pp == 1`, `cursor > base`, bridge consumed, continuation budget headroom).
  - `[[nodiscard]] runtime::SuspendedPrefill suspend_prefill_lane(std::uint32_t lane);` —
    captures the checkpoint at F (using `RequestControl::Prefill::last_tail_column`), exports
    KV chunk images per rank, then performs the `clear_lane` teardown (`program_impl.h:1554-1578`)
    — the device side is exactly the existing abort path, so no new release logic is needed.
    Moves `staged.prompt` back out so the executor can return it to the `Request`.
  - `start_prefill_lane` overload (or a flag on the plan) executing the `ResumePrefill` branch
    below; `plan_request_for_lane` gains the corresponding selection rule.

**`request_plan_impl.h` — plan selection (`plan_request_for_lane`, `198-375`)**

The suspended continuation participates in frontier selection as one more candidate source,
with the existing longest-frontier preference:

- The executor passes the parked `SuspendedPrefill` (if any) into lane planning; the candidate
  frontier is `suspended->cursor`. A resident sibling/rewrite/checkpoint/history hit with a
  strictly larger matching frontier still wins (existing loops `218-277`); on a tie or when the
  suspended frontier is the longest, `ResumePrefill` wins deterministically. If a sibling wins,
  the continuation is dropped (host images freed) and the request proceeds on the normal path.
- `ResumePrefill` readiness predicate (mirroring the MTP checks at `279-294`):
  `suspended->checkpoint.image` present, every chunk image present, and, for MTP,
  `suspended->mtp_valid >= suspended->cursor - 1` when `cursor > 0`. If readiness fails (must
  not happen — the record is only produced complete), fall back to `FullReset` and drop the
  record; log it.
- `plan->reuse_base = suspended->cursor`; `plan->mtp_bridge = None` (the bridge, if any, was
  consumed before the first suffix chunk — suspension is forbidden at `cursor == base`).
  Vision spans (`345-363`) are empty by the scope guard. `rewrite_checkpoint_capture` survives
  suspension: the capture frontier check at `program_impl.h:2872-2875` fires whenever the
  suffix processing reaches it, before or after resume.
- `service_work_quanta` (`365-374`): computed from the same formula with
  `reuse_base = cursor`; consumed quanta already spent are not refunded — the executor froze
  `remaining_service_work` at suspension, and resume consumes exactly the remaining projection.
  Billing stays exact; suspension never inflates a request's admitted cost.

**`start_prefill_lane` — new `ReusePath::ResumePrefill` branch (after `program_impl.h:835-872`)**

```text
ResumePrefill (from request-owned SuspendedPrefill):
    reserve_sequence_kv(plan entitlements)                    // 1604-1654 unchanged
    materialize_sequence_kv(F, mtp pages for F)              // 1781-1832 unchanged
    for each chunk: import_page_prefix(...per rank...)       // 1502-1533 transport, reused
    sequence.text_kv_valid = F; sequence.mtp_kv_valid = mtp_valid
    restore_prefix_checkpoint(sequence, F, /*restore_linear_state=*/true)  // 1350-1376
    sequence.ledger = suspended ledger; prefix_identity likewise
    trim_sequence_kv(F, mtp_valid)                            // drop partial-tail slack pages
    // bind, sampling, rope delta, dflash-free, staged prefill rebuild with cursor = F
```

The branch reuses the tail of the existing function verbatim (`887-999`): checkpoint
invalidation (`879-885` — checkpoints from a previous retained lane at frontiers `> F` are
zeroed by the same rule), trim + bind (`887-888`), materialize (`924`), sampling/rope
(`925-931`), ledger/identity install (`944-945`), staged `Prefill` reconstruction
(`975-991`) with `base = suspended->base`, `cursor = F`, and the recorded flags; then
`advance_prefill` (`999`) continues from the exact frontier.

**`program_impl.h` — `advance_prefill` (`2749-3060`)**

- One-line addition at the chunk boundary: record
  `staged.last_tail_column = result.tail_column` next to the cursor advance (`2918`).
- No suspension logic inside `advance_prefill`: suspension happens **between** units, called by
  the executor at a boundary (`suspend_prefill_lane`), which is contract-clean under §2.2/§7.2.

### 5.4 `src/runtime/engine/concurrent_executor.h`

- `Request` (`324-368`): add `std::optional<targets::qwen3_6::SuspendedPrefill> suspended;`
  and `std::optional<Clock::time_point> suspended_at;`. On suspension the executor moves the
  Program-returned record here, moves `staged.prompt` back into `request->prompt`, keeps
  `budget`, `base_plan`, `admission_resources` (informational only while pending),
  `remaining_service_work`, `deadline`, `submitted`.
- New `suspend_prefill_owner()`:
  1. policy check (§4) using `published_stats_` deltas + `pending_snapshot()`;
  2. `instance_.program->can_suspend_lane(lane)` guard;
  3. `auto cont = instance_.program->suspend_prefill_lane(lane);`
  4. `request_memory.deactivate()`; `prefill_lane_.reset()`;
  5. `slots_[lane].reset(); invalidate_lane_plans(lane);`
  6. requeue `request` into `pending_` (§6.4), bump `cumulative_stats_.prefill_suspensions`,
     `publish_runtime_stats()`, emit the request-log event (§7).
  Fail path: any throw between (3) and (5) routes to the existing engine-scope handler
  (`1302-1313`) — after (3) the lane is already torn down Program-side, so the handler's
  `fail_all` semantics hold; to keep the window minimal, steps (3)–(5) contain no allocation
  other than the host images already owned by `cont`.
- `worker_loop` (`1241-1316`): in the `prefill_lane_` branch, before the interleave decision,
  attempt `suspend_prefill_owner()`; on success `continue` (the next boundary picks up
  admission or decode naturally). On refusal, fall through to the existing
  decode/prefill decision unchanged (`1271-1283`).
- `admit_planned_request` (`831-929`): if `request->suspended` is set, pass it through to lane
  planning (`ensure_lane_plan` route) so the plan selects `ResumePrefill`; after
  `start_prefill_lane` returns, clear `request->suspended`, add
  `cumulative_stats_.prefill_resumes`, and accumulate `timings.suspended_seconds` from
  `suspended_at`. `needs_prefill` (`884`) is true (suffix remains), so the transient lease
  activates exactly as today (`899-905`).
- Cancellation/timeout of a suspended request: already covered — it is an ordinary pending
  entry for `expire_pending_requests` (`627-664`) and `try_admit_one` (`942-958`); completion
  drops the record with the `Request`. Shutdown (`fail_all`, `1258`) likewise frees records
  with the requests.

### 5.5 `src/serve` + CLI

- Flags (serving options next to `--prefill-decode-rounds`, `docs/serving.md:700`):
  `--prefill-preemption` plus the six tunables of §5.1. Startup-frozen; WebUI/PyQt/TUI exposure
  follows the ESP-projection pattern (startup profile, restart to change).
- Request log (`docs/serving.md:761-815`): new events `request_suspended` and `request_resumed`
  carrying `{request_id, frontier_tokens, released_pages, parked_bytes, suspension_index}`;
  `request_done` gains a `suspended` object `{count, seconds}`; `throughput` gains
  interval `prefill_suspensions` deltas and the `suspended` scheduler-snapshot field. Schema
  version bumps `ninfer_serve_request_log` v10 → v11 with additive fields only.
- Console 5-second aggregate: add `suspended` to the scheduler snapshot line
  (`docs/serving.md:810-815`).

### 5.6 Tests (new files under the existing executor/program test targets)

See §9.

## 6. Accounting invariants that must hold

### 6.1 Admission feasibility is unchanged and stays sound

The suspended request appears to the admission machinery exactly as any pending request with
the same `base_plan`; `admission_resources_fit` against frozen `admission_capacity_`
(`concurrent_executor.h:968`) and `can_admit_lane` pool math (`program_impl.h:582-604`) are
reused verbatim. Because its pages and entitlement were fully returned, `active_admission_set`
no longer counts it, and protection epochs (`admission_policy.h:27-70`) see a strictly smaller
incumbent set — the released capacity is a realized release, not a promised donor. The
§2.9 invariant "later admission cannot break the protected head's feasibility" is preserved:
suspension only *adds* free capacity at an instant; it never commits future capacity.

### 6.2 Service-projection billing stays exact

`projected_service_work` (`request_plan_impl.h:45-56`) counts prefill units `1 + ceil((suffix-1)/chunk) + splits`.
Suspension does not change the suffix or the chunk size, so the projection is identical before
and after; `consume_service_work` (`concurrent_executor.h:590-597,705`) keeps drawing 1 quantum
per chunk from the frozen remainder. A suspended request neither gains nor loses billing.
(Backfill epochs that counted its remaining work when it was active lose it when it leaves
`slots_` — the same thing that happens on normal completion, earlier.)

### 6.3 Host RAM budget for parked continuations

The continuation is charged against the lane's existing 2 GiB checkpoint budget
(`kPrefixCheckpointBudget`, `program.h:140`; per-lane share `1297`): the parked
`SuspendedPrefill.host_bytes` (checkpoint image + all chunk images) must fit in
`kPrefixCheckpointBudget / max_concurrency` alongside any surviving prefix checkpoints — in
practice the suspended lane's own checkpoints are freed at teardown, so the parked record has
the lane's full share. Size driver: `pages_for_tokens(F) × snapshot_bytes(page)`
(`paged_kv_cache.h:190`) summed over ranks, plus `prefix_checkpoint_bytes()`
(`program_impl.h:1288-1292`). `can_suspend_lane` refuses suspension that would exceed the
share; the policy then simply does not fire for that request (predictable, no partial
failure). Note the 2 GiB/lane budget is a Program invariant distinct from the process RSS and
from `prefix_cache_tokens` history accounting — parked records never enter `prefix_history`
(§7), so the two budgets cannot cannibalize each other.

### 6.4 Requeue position and fairness

The suspended request re-enters `pending_` **behind the requests already waiting at suspension
time** (tail). Justification: the policy suspended the owner precisely because a verified
beneficiary was waiting; the owner therefore yields its prefill-owner turn to those waiters, and
the beneficiary is the next head. Requests that arrive later still queue behind the parked
request, so it cannot be starved by new traffic. Head requeue was evaluated and rejected: with
the owner back at the head its released pages let it re-admit at the very next boundary, which
restores the no-preemption ordering and leaves the beneficiary waiting, so the suspension would
only add export/import overhead. It receives standard head treatment once it reaches the head:
if it cannot fit immediately (its released pages were consumed by others), the normal protection
machinery (`concurrent_executor.h:993-1005`) builds an epoch for it like for any blocked head,
and backfill (`1007-1068`) may still admit smaller requests past it. Starvation of the parked
request is bounded by the per-request depth cap (§4.3) and the global cooldown.
Deadline is not extended — the request risks QueueTimeout exactly as if it had stayed queued,
which keeps §5.1's bounded-lifetime story intact. (Alternative semantics = decision 5.)

### 6.5 Interaction with prefix history and retained lanes

- `archive_prefix` can never capture a suspended lane: the gate
  `!sequence.retained` (`program_impl.h:1432`) is trivially true at teardown, and the sibling
  archive loop (`request_plan_impl.h:253-265`) skips non-retained lanes. A parked continuation
  is private request state, invisible to other requests by construction — per-request semantic
  isolation (§2.8) holds.
- `trim_prefix_history` FIFO eviction (`program_impl.h:1405-1425`) iterates `prefix_history`
  and clears `sequences[*].prefix_chunks` — a suspended lane holds neither, so eviction cannot
  invalidate a parked record. Conversely, a parked record never counts toward
  `prefix_cache_tokens` (`program.h:377`).
- At resume planning, a retained sibling whose matching frontier exceeds the parked cursor wins
  (§5.3); the parked record is dropped. This is an optimization, never a correctness hazard:
  both sources are exact.

## 7. Discarded alternative: post-completion `ArchivedPrefix` as the suspension mechanism

Using `archive_prefix`/`restore_archived_prefix` (`program_impl.h:1428-1552`) to park a
mid-flight prefill is rejected:

1. **Gate.** `archive_prefix` returns early unless `sequence.retained && sequence.history_enabled`
   (`1432-1434`) — both are false mid-prefill (`retained` is set only at terminal resolution,
   `3644`; `history_enabled` additionally requires the checkpoint-capture conditions,
   `request_plan_impl.h:120-123`). Lifting the gate would couple two unrelated lifecycles.
2. **Wrong budget and wrong eviction policy.** Archives live in `prefix_history` under the
   global `prefix_cache_tokens` FIFO (`1384-1426`): a parked continuation could be evicted by
   an unrelated request's history while its owner still needs it, silently degrading an exact
   resume into a cold restart — a correctness and livelock hazard. Parked continuations need
   owner-tracked, non-evictable, per-request storage.
3. **Wrong sharing semantics.** `PrefixKVChunk` inheritance (`1463-1470`) and the
   `shared_prefix_tokens` bookkeeping exist so *descendants* share immutable chunks. A
   suspended continuation is not shared with anyone; routing it through the sharing machinery
   adds aliasing obligations (chunk reuse across archives) with zero benefit.
4. **Frontier semantics.** `ArchivedPrefix` anchors on `execution_frontier` (a committed decode
   frontier, `1430`) with `text_kv_valid >= frontier`; mid-prefill the committed frontier is
   still 0 while `text_kv_valid == cursor > 0`. The struct's invariants do not describe a
   half-written sequence.

What *is* reused: the low-level transports (`export_pages`/`import_page_prefix`,
`PrefixCheckpoint` capture/restore, 64-page chunk layout). Only the container and lifetime
differ. This is why §5.3 introduces `SuspendedPrefill` instead of extending `ArchivedPrefix`.

## 8. Explicit scope guards (v1)

`can_suspend_lane` returns false — and the policy never fires — when any of:

- the suffix contains media (`has_media()` / vision plan present): **DECIDED 30-nov (grilling
  Joker): Vision lanes ARE suspendable in v1** — the vision tower pass is atomic (suspension
  points exist only at text-prefill chunk boundaries, never inside the tower pass), and the
  vision transient session plus payload release order (`program_impl.h:2917`, `961-973`) must
  become suspension-aware: the transient lease survives suspension and releases only on
  completion/cancel, matching the Request lifetime. Test coverage: a vision request suspended
  mid-prefill and resumed bit-identically;
- `ram_kv.gpu_tokens != 0`: resident-limit windows, retrieval-query refresh and the
  `require_pages(0,0)` epilogue (`2762-2793`, `2980-2987`) are excluded (`cancel_unmapped_entitlement`
  is also a no-op under RAM-KV, `paged_kv_cache.cpp:400`);
- `speculative_backend == DFlash`: drafter context frontier restore is not suspension-aware;
- `pp == 2`: single-request pipeline experiment, nothing to preempt;
- `cursor == staged.base` (nothing to checkpoint into the suffix yet) or the MTP bridge is
  pending (§2.3);
- the continuation would exceed the lane host budget (§6.3);
- `capture_prefix_checkpoints` is false **is NOT a guard** — suspension captures its own
  checkpoint image unconditionally and does not depend on the reuse-gated capture schedule
  (`2846-2864`); it merely cannot reuse an *existing* schedule checkpoint for the frontier F
  (those are at schedule-chosen frontiers) and always captures fresh at F.

## 9. Test and verification plan

### 9.1 Exactness oracles (the load-bearing tests)

- **Bit-identical outputs**: fixed prompts (2K, 65K, 205K), greedy and seeded-sampling, MTP
  on/off, `--prefill-decode-rounds 1 and 8`: uninterrupted run vs run with a test seam forcing
  suspension at chunk k for k covering every boundary (deterministic injection via an
  env/test-only policy override, never wall-clock triggers). Compare committed token IDs,
  MTP acceptance counters per position, finish reason, and `GenerationTimings.prefill_seconds`
  (sum of chunk work) — exact equality, per repo standard for exact transforms.
- **Cross-lane resume**: force suspension on lane 0, admit a different request on lane 0
  (full reset of the lane), then resume the suspended request on lane 1 — outputs remain
  identical to the uninterrupted baseline; block-table republication is exercised.
- **Sibling precedence**: after suspension, complete a sibling whose retained frontier exceeds
  the parked cursor; assert the resume plan picks the sibling path and drops the parked record,
  and outputs remain identical.

### 9.2 Scheduler behavior

- **Thrash test**: `max_concurrency 2`, continuous small-request ingress + one 200K prefill,
  aggressive thresholds: assert all requests complete, per-request `suspension_count <= S`,
  global suspension rate bounded by the cooldown, and aggregate committed decode progress is
  monotonic across the window.
- **Unblock test**: protected-head scenario (`§5.3` of the architecture doc): a pending head
  that cannot fit; assert suspension of the prefill owner makes the head feasible via the
  standard `make_admission_protection` path with zero new machinery, and that
  `protection_` interacts correctly with the requeued owner (it can be the head itself).
- **Refusal tests**: budget-exceeding continuation (huge prompt vs lane share), media suffix,
  RAM-KV on, DFlash on, `cursor == base`: suspension never fires; state is untouched; behavior
  identical to preemption-off.

### 9.3 Memory and lifetime

- `initcheck` on the suspend/resume route (zero errors), matching the repo's gate practice;
  targeted lifetime check: cancel/expire a suspended request → continuation freed, no leak
  (assert via `memory_summary` deltas), outstanding/queue accounting restored.
- Host budget enforcement: parked bytes tracked and reported; lane share never exceeded.

### 9.4 Graph/eager and model-state gates

Whole-model Graph and eager runs with suspension between chunks; replay-logit/counter equality
for the resumed request inside a mixed batch; both `--prefill-decode-rounds` 1 and 8; TP1 and
TP2.

### 9.5 Serving schema

Request-log v11 schema tests: `request_suspended`/`request_resumed` events, `request_done.suspended`,
throughput deltas; `--help`/`docs/cli.md`/`docs/serving.md` consistency; `prefix_reuse_path:
"resume_prefill"` serialization.

### 9.6 Production qualification

Replay the CONFIG-E agentic profile (107K–205K prompts with tool calls) with preemption off vs
on (plus N=8): decode tok/s inside prefill windows, p50/p99 TTFT for small requests, TTFT of
the large prompt, suspension/resume counts, parked bytes. Acceptance: small-request TTFT and
in-window decode throughput improve materially; large-prompt TTFT degradation within the
predicted bound (suspension latency + resume import time); zero output diffs vs preemption-off
for identical seeds.

## 10. Phased plan and effort (one engineer)

| Phase | Content | Effort | Risk |
|---|---|---|---|
| P0 | Guards, policy skeleton, flags, stats fields, docs scaffolding (no behavior change) | 2–3 d | low |
| P1 | Program core: `last_tail_column`, `suspend_prefill_lane` (checkpoint + KV export + teardown), `ResumePrefill` plan/start branch, cross-lane restore | 6–10 d | **highest**: KV export/import edge cases, MTP backend pages, partial-tail page, ledger/identity reinstatement |
| P2 | Executor: policy evaluation, requeue, `admit_planned_request` integration, cancellation/timeout paths, stats | 3–5 d | medium: protection/backfill interplay |
| P3 | Contracts + serving: §2.4/§2.5 rewrite, request-log v11, CLI/serve flags, schema tests | 2–3 d | low |
| P4 | Qualification: §9 test matrix, initcheck, Graph/eager gates, production soak | 5–8 d | medium: exactness debugging is all-or-nothing |

Total ≈ 3–5 weeks. P1 must land with its exactness oracles before P2 begins; P0/P3 can
proceed in parallel.

**Risk register**

- *Thrashing* — mitigated by §4.3 (residency, credit, cooldown, depth cap, beneficiary check);
  the test in §9.2 is the gate.
- *Page fragmentation / preferred-page behavior* — `materialize_pages` prefers
  `page_ids_.back() + 1` (`paged_kv_cache.cpp:414-416`), but reimported pages take whatever the
  pool provides; block-table indirection makes this semantically neutral. Watch for pool
  contention with retained-lane entitlements in C8-style loads.
- *Host RAM pressure* — parked bytes ≤ 2 GiB/lane (§6.3); with `max_concurrency 8` the
  theoretical ceiling is high, but at most one prefill owner ever suspends at a time in practice
  (suspension requires being the owner); the budget check is the hard stop.
- *Prefix-history interaction* — none by construction (§6.5); sibling-precedence is tested.
- *Deadline pressure on large prompts* — a suspended 200K request still owns its original
  deadline; with `pending_timeout_ms 30000` defaults it could expire while parked. Mitigation:
  document it; optional decision 5 may exempt suspension time (contract change to §5.1).
- *Graph capture* — none: suspension touches only eager boundary work; prefill profiles are
  startup-fixed (§9.3).

## 11. Decisions (DECIDED 30-nov-2026, grilling session with Joker)

1. **Rollout default — DECIDED**: `--prefill-preemption` ships **off-by-default**; one manual
   production soak (unit CONFIG E, flag enabled by hand) over real agentic traffic; permanent
   flip only with soak data. (Avoids changing two variables at once alongside interleave N=8.)
2. **Trigger policy and numbers — DECIDED**: **both conditions required** — (a) aggregate
   committed decode < 4 tok/s sustained over W=5 s AND (b) queue head waiting > T_wait=10 s —
   with K=4 hysteresis rounds, C=30 s minimum cooldown between suspensions, S=8 tok/round
   minimum progress. Numbers are starting points, tuned during the soak from request-log data.
   (Note the interaction: with interleave N=8 already in production, condition (a) fires less
   often — condition (b) carries the trigger under agent traffic.)
3. **v1 scope guards — DECIDED**: **Vision is INCLUDED** (Joker override of the original
   recommendation: "vision no se puede excluir") with the atomic-tower constraint — suspension
   only at text-prefill chunk boundaries, tower pass atomic, vision transient session made
   suspension-aware (§8), vision resume test bit-identical. RAM-KV, DFlash and PP2 remain
   excluded in v1.
4. **Host budget rule — DECIDED**: parked continuations charge against the lane's 2 GiB
   `kPrefixCheckpointBudget` share; over-budget behavior = **refuse the suspension** (the lane
   keeps prefilling undisturbed). No separate global cap, no trim-to-frontier path.
5. **Requeue and deadline semantics — DECIDED, then CORRECTED during implementation**:
   deadline is never extended (§2.9/§5.1 unchanged) and suspension stays **server-internal**,
   visible only in the request-log JSONL (suspended/resumed events) — no HTTP schema bump.
   The grilling chose *head* requeue on the author's recommendation; implementing it showed the
   flaw (the owner re-admits at the next boundary and the beneficiary still starves, §6.4), so
   the shipped semantics are **tail requeue behind the waiters present at suspension time**.
   Starvation of the parked request stays bounded by the depth cap and cooldown.

---

## Related documents

- `docs/sabatech/RESEARCH-preemption.md` — symptom analysis, design A/B/C evaluation.
- `docs/maintainer/concurrent-inference-architecture.md` — §2.4/§2.5 (rewritten by this
  design), §2.2, §2.9, §5.1–§5.6, §6.4, §7.1–§7.5, §9.3–§9.4.
- `docs/serving.md` — `--prefill-decode-rounds` (700, 841), structured request log (761–815).
- `docs/maintainer/paged-kv-cache.md` — page ownership and consumer contracts exercised by
  export/import.
