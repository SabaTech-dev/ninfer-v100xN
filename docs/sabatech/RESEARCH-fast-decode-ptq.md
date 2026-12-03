# Research: `--volta-fast-decode` over third-party PTQ NVFP4 — mechanism, gate, and viability

Date: 2026-12-03 · Branch: `sabatech/v100-32g` (merged with `origin/master` @ `619ab704`) · Read-only study.

> **Addendum (2026-12-03, after merging upstream PR #24).** With the cooperative TP2 decode port
> in place the verdict below no longer holds as stated: on the production configuration the fast
> path is 3.6–4.3% faster per decode round (19.9 → 19.2 ms), but MTP acceptance moved the other way
> and committed tok/s did not improve (+0.5% single, −7% reuse, +0.6% C5, +1.5% C8; one run per
> side). It still changes logits and acceptance and there is no GPQA for the combination, so it
> remains disabled in production. Data: `ninfer-ab-pr24-20261203.md` in the ops workspace.
Question: can a `--volta-fast-decode` variant be derived that yields gain on **PTQ** NVFP4 weights
(llm-compressor / sakamakismile package, repacked by `tools/convert/qwen3_8_27b/convert_quasar_external.py`
into the QUASAR v3 container contract), given that the code path was built and qualified against the
official **QAT** QUASAR artifact?

Measured background (campaign 2026-11-30, 2×V100-SXM2 32 GB, TP2, clock locks 1312/1215 MHz, 220 W,
same image `ninfer-v100:0.3.0-fork2`, same huihui container, identical flags except the fast switch):

| side | fast | single decode | C8 decode | ms/round (single, 29K prompts) | acceptance |
|---|---|---:|---:|---:|---|
| E | off | 161.8 tok/s | 79.6 tok/s | **20.9 (constant)** | 0.588 |
| D | on | 111.4 tok/s | 78.9 tok/s | **26.5–33.7 (jittery)** | 0.582 |

`git diff v0.3.0..HEAD -- src/ops src/targets` is empty, so the image that produced the D/E data
executes exactly the code analyzed below.

---

## 1. Mechanism: what fast-decode actually changes per kernel

`--volta-fast-decode` sets one load-time flag (`apps/cli/options.cpp:216`, `include/ninfer/types.h:174`)
that reaches the binder as `features.volta_fast_decode` and does exactly two things on QUASAR NVFP4
weights at load time (`src/targets/qwen3_6_27b/impl/load/bindings.cpp`):

1. **Sets `Weight::volta_fp32_scale`** on every NVFP4 parent (`bindings.cpp:221-222, 248, 273, 1253,
   1282`) — the "FP32 scale-after-K-reduction" epilogue switch. It also switches the same template
   parameter in the GDN input record kernel (`src/ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_sm70.cu:298,327`)
   and the packed batch projections (`src/ops/linear/nvfp4/nvfp4_volta_batch.cuh:232`).
2. **Prepacks the five MTP W8 matrices** (`bindings.cpp:1353-1356, 1377-1381`,
   `src/ops/linear/w8/w8_prepack_sm70.cu`) — the "shape-specific packed MTP W8 reductions".

Both prepacks (`nvfp4_prepack_qpn_sm70`, `src/ops/linear/nvfp4/nvfp4_prepack_sm70.cu:53-73`) only
**permute bytes** (codes into QPN fragment order, scales into lane order, `output_scales[index] =
input_scales[scale_offset]`); no numerical conversion happens. Note the NVFP4 QPN prepack runs
**unconditionally** under the Volta build (`bindings.cpp:220-225`) — it is not a fast-only transform.
The normal profile also runs prepacked kernels; fast only selects the `Fp32Scale` template.

**Arithmetic delta inside the GEMM** (`src/ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh`):

- Normal (`Fp32Scale=false`): per k-16 group the FP8-E4M3 scale decodes to value/256
  (`nvfp4_decode_e4m3_scale`, lines 94-103) and is multiplied in FP16 by
  `divisor2 = FP16(inverse_weight_divisor × 256)` (line 329); the per-tensor global weight divisor is
  therefore applied **per group, pre-reduction, in FP16** (with one FP16 rounding of
  `inv_divisor × 256`). Codes decode as E2M1 exactly (`nvfp4_decode_e2m1_quad`, lines 80-92).
- Fast (`Fp32Scale=true`): the same FP16 `code × scale` product, but the global divisor is applied
  **once, after the FP32 K reduction**, in the epilogue: `epilogue_scale = 256 × inverse_weight_divisor`
  (line 330, applied at 485-488). Fast actually executes *fewer* FP16 ops per group (the rebias
  multiply is folded into the scale constant).

So the fast profile is a **precision re-plumbing of one FP32 scalar**, not a different kernel
schedule: identical byte volume, identical SPLITK/NACC schedules (`launch_nvfp4_qpn_schedule`,
lines 512-567), identical launch geometry. The documented claims match this:
`docs/performance.md:1155-1163` and `docs/maintainer/qwen3.8-27b-artifact.md:161-163`.

**Which ops/ layers use fast paths — TP2 relevance matrix:**

| site | TP2 effect |
|---|---|
| NVFP4 QPN GEMM epilogue (`nvfp4_volta_qpn_gemm.cuh:330,485-488`) | yes — template switch only |
| SwiGLU split kernel TP2 shape kIntermediate 8704, t 4-6 (`nvfp4_linear_swiglu_qpn_split.cu:139-173`) | yes — template switch only |
| GDN input record kernel (`nvfp4_gdn_input_sm70.cu:327-331`) | yes — template switch only |
| Packed batch projections t ≤ 64 (`nvfp4_volta_batch.cuh:232`) | yes (C8) — template switch only |
| MTP W8 packed kernels (`w8_prepack_sm70.cu:479-536`: t=1 GEMV, t 3-8 QPN) | yes — different kernel family, same bytes |
| MTP W8 prepack at load (`bindings.cpp:1353-1381`) | yes |
| TP4 fused width-8 verifier (`volta_tp4.cu:103`), FP16 verifier/GDN images (`variant.cpp:923-958`), linear_add publish4 (`linear_add.cpp:475,540`), direct-peer argmax + I32 broadcast (`mtp_impl.h:338-341`), MTP candidate fold (`linear_state_slots.h:14-15`), TP1 draft-row cap (`bindings.cpp:1308`) | **none — all gated on `tp==4` / `device_count==4` / TP4 shard shapes** |

The TP4 fast campaign's wins (283.2 vs 192.1 tok/s, `docs/tp4.md`, `AGENTS.md:279-283`) live almost
entirely in that last row. On TP2, the fast flag reaches only the first five rows.

## 2. Runtime gate: can fast silently fail to engage with the PTQ container?

No. The gate is **fail-closed at load**:

- `bindings.cpp:967-969`: `if (features.volta_fast_decode && (!quasar || pp != 1)) throw` — fast
  requires the `Qwen38QuasarNvfp4` weights profile and PP1. There is no fallback that starts the
  server with the flag ignored.
- The PTQ container reaches that profile through `NINFER_ARTIFACT_PROFILE_OVERRIDE`
  (`src/targets/qwen3_6_27b/impl/package.cpp:92-124`), fail-closed: "Binding still validates the
  full storage inventory" (`package.cpp:95-96`); a container not matching the QUASAR inventory fails
  at load, not silently.

**Engagement evidence for side D** (all from the campaign artifacts):

- `/srv/llm-models/ninfer-coder390/results/request-logs/ab-D.jsonl`, `server_start` event:
  `"volta_fast_decode": true` (logged from `src/serve/request_log.cpp:496`), same artifact path and
  `weights_id: "nvfp4"` declared identity as E; E logs `"volta_fast_decode": false`.
- The server started and served 42 requests: the load gate at `bindings.cpp:967` necessarily passed,
  so the profile resolved to QUASAR, all NVFP4 parents got `volta_fp32_scale = true`, and the five
  MTP W8 matrices were prepacked.
- Per-kernel "silent" fallbacks exist only as shape guards (e.g. `linear_add.cpp:556-562`,
  `nvfp4_linear_swiglu_plan.cpp:391-395`); at our workload shapes (verify t=5, draft t=1..4, batch
  t ≤ 64) the fast templates engage. Both sides report identical `graphs=180.00 MiB/752.00 MiB
  graph-nodes=1998` in `container.log` line 9 (D `reports/bench/ninfer-ab-20261130-184831-D`, E
  `…-190725-E`) — the captured decode graph is structurally the same on both sides.
- `meta.json` of the D window records `extra_flags: "--volta-fast-decode"` and the override env.

Conclusion: fast **was active** on side D. The measured D/E delta is the true effect of the flag on
this PTQ container — not a no-op flag.

## 3. QAT vs PTQ: what the code assumes about scales and divisors

The engine reads, per NVFP4 parent: uint8 codes, FP8-E4M3FN k-16 block scales (validated non-negative
finite words, `tools/artifact/layouts.py:310-312`), and two FP32 scalars — `weight_scale_divisor`
(payload tail) and `input_scale_divisor` (companion object). Validation is **value-agnostic**:
finite and positive, plus geometry (`src/ops/linear/nvfp4/nvfp4_format.cpp:38-66`,
`tools/artifact/layouts.py:285-322`). There is no check for power-of-two divisors, no
`weight_global_scale == 1` assumption, and no FP16-vs-FP8 block-scale fork: the format *is*
FP8-E4M3 k16 in both artifacts, and `encode_nvfp4` stores "exact source NVFP4 words without
numerical conversion" (`layouts.py:297`), including the M128x4 scale swizzle the QPN addressing
requires. The converter maps the PTQ scalars verbatim:
`weight_scale_divisor = weight_global_scale` (`convert_quasar_external.py:353-356`) and
`input_scale_divisor = input_global_scale` (`convert_quasar_external.py:365-391`).

The only magnitude-sensitive constants in the kernels:

- Normal path: `divisor2 = FP16(inv_weight_divisor × 256)` (`nvfp4_volta_qpn_gemm.cuh:329`) requires
  `weight_scale_divisor ≳ 3.9e-3` to stay finite in FP16. The design comment explicitly argues this
  is safe because 256 divides into the divisor without approaching FP16 range (lines 94-98).
- Both paths: the group-scale decode yields `scale/256` and is multiplied by `rebias = 16384.0f`
  (lines 328, 353-354), i.e. FP16 products bounded by `448 × 64 = 28672 < 65504` — safe for every
  legal E4M3 scale word, QAT or PTQ.

So: **no transformation is needed for a PTQ to "take advantage" of the fast route**, and none would
help. Folding the global divisor into the k-16 block scales would overflow E4M3's ±448 range for
most tensors and would change every stored scale — a full requantization requiring a new numerical
qualification for zero byte-volume benefit (§4b). Re-quantizing scales to FP16 per group would
require rewriting the container layout that both profiles already share. The PTQ container is
already byte-and-layout identical to the QAT contract; fast engages on it identically. The residual
QAT-vs-PTQ difference is purely the *values* of scales/divisors (statistical distribution), which
the kernels process uniformly and which has no performance dimension.

The one asymmetry worth recording: the fast epilogue is *more* robust to extreme PTQ divisor
magnitudes than the normal FP16-folded path (FP32 vs FP16 application). That is a robustness
argument, not a speed one.

## 4. Why no gain (or worse) on the PTQ container — ranked hypotheses

**(a) Fast never engaged — REFUTED.** Evidence in §2: fail-closed load gate passed, request log
records the flag on, identical graph-node count, requests served with comparable acceptance
(0.582 vs 0.588 single, FINAL.md).

**(b) The round is weight-bandwidth-bound; fast cannot reduce bytes — CONFIRMED (dominant).**
Per decode round (verify t=5 + 4 draft steps), each rank streams:
NVFP4 parents ≈ 8.7 GB (64 layers × ~136 MB/rank: qkv 7168×5120 ≈ 20.6 MB, gdn qkvz 8192×5120 ≈ 23.6 MB,
attn/gdn output ≈ 8.4 MB each, gate_up 17408×5120 ≈ 50.2 MB, down 5120×8704 ≈ 25.1 MB),
W8 target head ≈ 0.63 GB/2, W8 MTP+draft-head per draft step ≈ 0.37 GB × 4, INT8-G64 KV ≈ 0.5 GB
(16 full-attention layers × 29110 tokens × ~1.05 KB/rank/layer; 48 GDN layers carry no KV —
`bindings.h:25-27`, `config.h:67`). Total ≈ 13-15 GB at ~750-850 GB/s effective ⇒ 16-20 ms of pure
streaming against E's measured **20.9 ms/round**. The fast/normal switch changes ~10 FP16 ops per
k-16 group and where one FP32 multiply lands; it cannot move the 8.7 GB. The repo's own QAT TP2
measurements agree: packed MTP W8 + stem fusion = **+0.84%** whole-model at 85K
(`performance.md:1143-1149`), and "the ~198.1 result requires the combination, not either switch
alone. No independent on/off speed ratio is claimed" (`performance.md:1159-1160`); DFlash7
fast-alone = +4.5% and long+fast vs long = +0.4% at the 85K fixture
(`performance.md:26-28`, `AGENTS.md:207-209`). Attention/KV is ~3% of the round; it is not the
bottleneck either — the weights are.

**(c) The D regression is real, per-request, and grows with arithmetic intensity — MEASURED.**
From `ab-D.jsonl`/`ab-E.jsonl` (decode_seconds/rounds per request, single phase, 29K prompts):
E = 20.9 ms/round on every request (deterministic graph replay); D = 26.5-33.7 ms/round
(mean 30.1, +44%), varying between identical prompts. C8 phase: D 41.7 vs E 38.8 ms/round mean
(+8%). Net: D single 113.1 vs E 152.7 tok/s on my subset (−26%) despite D's slightly *higher*
tok/round (3.38 vs 3.19). Structural candidates, in order of plausibility:
  1. **Power-cap interaction**: the fast templates add ALU work per byte (FP32 epilogues, QPN MMA
     draft kernels) under a 220 W cap with locked clocks; when power-limited, V100 clocks fall below
     the lock, so the more compute-dense route can run *slower* and jittery (memory-bound E stays at
     the lock). Consistent with the single-vs-C8 asymmetry (batch rounds amortize arithmetic) and the
     round-time jitter. Not verifiable from these logs — needs `nvidia-smi dmon` telemetry (§5).
     The QAT TP2 campaigns ran at 300 W; this host locks 220 W for production.
  2. **MTP W8 kernel-family delta**: fast replaces the tuned t=1 `launch_w8_volta_gemv` route
     (`w8_dispatch.cpp:284-288`, which the docs note is already "at the machine" for the head shape,
     `w8_dispatch.cpp:255-257`) with `w8_qpn_mtp_gemv_kernel<16>` (`w8_prepack_sm70.cu:512-514`).
     Same bytes, different micro-efficiency; bounded by ~±2 ms/round, cannot alone explain 9 ms.
  3. **One-time warm-up**: D request 1 TTFT 40.0 s vs E 20.2 s with equal prefill (~19.6 s) — ~20 s
     of first-request overhead attributable to the fast build path (graph capture of the extra
     template variants is the likely candidate; load_seconds are equal at ~55.5 s on both sides, so
     it is not load-time prepack). Affects only the first request per server lifetime.
**(d) Acceptance changed — REFUTED.** 0.582 vs 0.588 (single) and 0.523 vs 0.525 (C8) — inside
noise; tok/round actually higher on D. MTP acceptance differences are not the story.

Observed confound worth noting: in the D window the prefix/checkpoint machinery produced hits
(58,220-token reuse probe; FINAL.md annex) that E did not; activity correlates with fast-decode but
is orthogonal to decode-round cost.

## 5. Decisive experiment: isolate scales (QAT vs PTQ) from the engine route

Run the **official QUASAR QAT v3 artifact** (`/srv/llm-models/quasar-nvfp4/qwen3_8_27b_nvfp4.ninfer`,
registered identity `qwen3.8-27b/quasar-nvfp4` — no env override) through the same harness on this
host, ~35-minute window, four cells:

1. official, `--volta-long-attention`, fast OFF
2. official, `--volta-long-attention --volta-fast-decode`
3. huihui PTQ, fast OFF (anchor, must reproduce E ≈ 20.9 ms/round)
4. huihui PTQ, fast ON (anchor, must reproduce D ≈ 30 ms/round)

Reuse the campaign harness (`~/.openclaw/workspace/scripts/ninfer-ab/run_side.sh`): same image
`0.3.0-fork2`, same serving flags as production (TP2, MTP4, lm-head-draft, kv int8 auto, prefill
2048, max-concurrency 8, long attention), same deterministic ~29K/27K prompt set, fixed seeds,
20 single + C8 burst, request-log JSONL per cell. Add `nvidia-smi dmon -s puc` logging during the
decode phases to test hypothesis (c.1) directly (SM clock vs power under the 220 W cap).
Cells 3/4 validate the rig against the known result; the decision reads from cells 1/2:

- **official OFF ≈ official ON** (within ±2%): the flag is performance-neutral on TP2 at 27-29K
  context *regardless of scale provenance* → the limit is workload/hardware, and no PTQ fast variant
  can exist. Close the line; keep fast off in production (current state).
- **official ON > official OFF** (≥ 5% steady-state): the route can win, and the PTQ scales are the
  blocking factor → then, and only then, investigate scale-value effects (divisor magnitudes vs the
  FP16 divisor2 bound, §3) and consider a PTQ-specific numerical profile. Predicted probability: low
  — the code says the TP2 fast delta is ±1%-class (§1, §4b) and the published TP2 evidence never
  shows fast-alone winning at MTP4.

## 6. Verdict

**Not viable, and not useful.** A `--volta-fast-decode` variant for PTQ NVFP4 needs **no
implementation to engage** — the container already passes the QUASAR gate and the flag already
works fail-closed — and there is **nothing to derive that could create gain on TP2**:

1. On TP2 the flag's entire content is a precision re-plumbing of one FP32 scalar per tensor plus an
   alternative (byte-identical) W8 MTP kernel family. Every real TP4 fast win (packet argmax, FP16
   images, GDN fusions, candidate fold) is compiled out at TP2.
2. The decode round at 27-29K context is weight-streaming-bound (~8.7 GB/rank verify pass;
   §4b). No scale transformation, repacking, or epilogue change reduces those bytes; the repo's own
   QAT measurements bound the whole-model effect of the TP2 fast components at ≈ +0.8-4.5% — under
   the run-to-run and acceptance noise of the production workload.
3. Measured on the actual PTQ container, the flag is a **regression**: +44% ms/round single
   (20.9 → 30.1), −26% single committed throughput, −4% C8, +20 s first-request warm-up — most
   plausibly the extra arithmetic under the 220 W power cap (hypothesis c.1, testable in §5).

Recommended next step: run the §5 experiment once (~35 min, next maintenance window) to convert the
scale-provenance question from a code argument into a measurement; unless official-ON wins ≥ 5%,
close the PTQ fast-decode line permanently, keep `--volta-fast-decode` off for the PTQ production
line (current CONFIG E), and record the flag as TP4-only leverage in this fork's deployment notes
(`docs/sabatech/DEPLOYMENT.md` already reflects the "no steady-state delta, not enabled" state).
If a TP4 PTQ deployment is ever requested, revisit fast there — that is where its designed wins
live — with the container's TP4 qualification as a separate gate.

## Appendix: per-request evidence extract (2026-11-30 logs)

Single phase, 29,107/29,110-token prompts, requests 1-7 per side:

- E (`ab-E.jsonl`): ms/round = 20.9 for all 7 requests; decode 130-169 tok/s; acceptance 0.428-0.633.
- D (`ab-D.jsonl`): ms/round = 26.5, 29.2, 26.5, 33.0, 27.4, 33.7, 31.0; decode 96-143 tok/s;
  acceptance 0.497-0.633. Request 1 carries the +20 s warm-up (TTFT 40.0 s, prefill 19.6 s).
- C8 phase: D mean 41.7 ms/round (n=26), E mean 38.8 ms/round (n=13).

Aggregates in `~/.openclaw/workspace/reports/bench/ninfer-ab-20261130-FINAL.md`; per-request rows
recomputed directly from the JSONL for this study (subset stated above; acceptance values differ
slightly from FINAL.md because of per-request vs per-position averaging — direction unchanged).
