# Production deployment — 2× V100-32GB TP2 serving line (:8009)

Current production state (migrated 2026-11-30, Joker's order) after the
A/B/C/D/E measurement campaign (`workspace/reports/bench/ninfer-ab-20261130-FINAL.md`
on the ops workspace). Image updated 2026-12-03 (Joker's order) to the v0.3.1
build after the PR #24 A/B (`workspace/reports/bench/ninfer-ab-pr24-20261203.md`).
Decode time share enabled 2026-12-04 (Joker's order) after a three-window measurement
(`workspace/reports/bench/ninfer-ab-multistream-20261203.md`).

## Active configuration (CONFIG E)

- **Unit**: `ninfer-orcarouter-multimodal.service` (enabled, `Conflicts=ninfer-orcarouter.service`)
- **Image**: `ninfer-v100:0.3.1-share` (since 2026-12-04; `0.3.1-fork` on 2026-12-03,
  `0.3.0-fork2` until then) — local build of branch `feat/decode-time-share` @ `sabatech/v100-32g`
  (upstream v0.3.1 + PR #24, SM70 TP2 cooperative decode) + the
  `NINFER_ARTIFACT_PROFILE_OVERRIDE` operator mapping (upstream PR #20) + the decode time share
  (`--prefill-decode-share`; the throughput log gains a per-round unit/host breakdown).
  Branch commits `9fa62bde`, `92f8c950` and `2759cb3b` (pushed to the SabaTech fork); the two
  upstream commits are PR tuxKOH/ninfer-v100xN#25. Source-layout entrypoint: `/usr/local/bin/ninfer-serve`.
- **Standby unit**: `ninfer-orcarouter.service` (disabled, `Conflicts` with the active unit)
  carries the same image with the official QUASAR NVFP4 artifact (censored),
  `--volta-fast-decode` and `--prefill-decode-share 50`, without `--vision` and with the text
  warm-up. Its command line is validated against the image parser; it has not been started.
- **Artifact**: `/models/huihui-abliterated-nvfp4/huihui-quasar-recipe.ninfer`
  (19.79 GB) — huihui-ai Qwen3.8-27B-abliterated, full QUASAR recipe (256 NVFP4
  parents + FP32 divisors + W8 vocab/output_head/MTP + GGUF-legacy draft/vision),
  built by `tools/convert/qwen3_8_27b/convert_quasar_external.py` from
  `huihui-ai/...-abliterated` BF16 + `sakamakismile/...-NVFP4` (496/496 packed,
  verified) + draft/vision/W8 pieces inherited from the previous RESSL container
  (base-derived, tune-invariant).
- **Profile override**: `NINFER_ARTIFACT_PROFILE_OVERRIDE=qwen3.8-27b/nvfp4=quasar-nvfp4`
  (fail-closed: the binder validates the complete QUASAR inventory).
- **Serving flags unchanged** vs the RESSL line: TP2, max-context 262144,
  kv auto/int8, **prefill-chunk 2560** (adopted 2026-12-03: same-session A/B vs 2048 gave
  +2.5–3.1% prefill and 1.4–3.5% lower TTFT in every cell, decode within noise — also the
  upstream headless default), **prefill-decode-rounds 8** (applied 2026-11-30
  night, Joker's order: keeps decode flowing during the 100-205K agent prefills
  that were starving it at the default 1; §7.3 experimental — cost is a slightly
  slower TTFT for the big prompt itself), **prefill-decode-share 50** (applied 2026-12-04,
  Joker's order: while a prefill owner and decode-ready lanes coexist, decode gets at least
  half of the wall time measured against the last prefill step; streams decoding during
  another request's prefill run 3.9× faster, the prefilling request's first token is delayed
  only while other streams decode, and single-stream speed and outputs are unchanged),
  max-concurrency 8, MTP4 + lm-head-draft,
  temperature 0.7, long attention, vision 32768, preserve-thinking,
  request-log JSONL, warmup-vision post-start.
- **Client contract unchanged**: :8009, model-id `mi-qwen38-27b-coldfusion-q4km`,
  same API key, OpenAI-compatible + vision. Consumers: local clients +
  `/srv/llm-eval/tbench/portfwd.py` (pure TCP forward on 10.0.0.1:8009).

## Measured (2026-11-30 campaign, server-side request log)

- single 161.8 tok/s committed (+55% vs the RESSL hybrid container), C5 84.7,
  C8 79.6; prefill/TTFT equal to the RESSL line.
- `--volta-fast-decode` over third-party PTQ scales: a measured regression on this TP2
  line (30.1 vs 20.9 ms/round, -26% single tok/s; the fast path did engage — see
  `docs/sabatech/RESEARCH-fast-decode-ptq.md`), and structurally near a no-op in TP2 because
  the round is weight-bandwidth bound and the flag moves no bytes. Not enabled in production.
  Superseded 2026-12-03: with upstream PR #24 the fast path is 3.6–4.3% faster per round but
  brings no committed-tok/s gain (see the 2026-12-03 section); still not enabled.
- Prefix-cache hits appear under the QUASAR profile + fast-decode (58,220
  tokens in the reuse probe); zero hits under the plain nvfp4 profile.

## Measured (2026-12-03 PR #24 A/B, server-side request log)

Same harness and prompts as the campaign above (20 requests per side, 27–29K-token
prompts, MTP4, prefill-chunk 2560, prefill-decode-rounds 8), one run per side, in one
maintenance window. A = `ninfer-v100:0.3.0-fork2` (previous production), B =
`ninfer-v100:0.3.1-fork` (this image), C = B + `--volta-fast-decode`.

| metric (mean per cell) | A single | B single | C single | A C5 | B C5 | C C5 | A C8 | B C8 | C C8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| decode ms/round | 21.30 | **19.91** | 19.18 | 21.18 | **19.76** | 19.05 | 21.38 | **19.91** | 19.05 |
| committed decode tok/s | 153.4 | 161.6 | 162.4 | 144.8 | 162.9 | 164.0 | 151.6 | 165.1 | 167.5 |
| MTP tokens/round | 3.27 | 3.22 | 3.11 | 3.07 | 3.22 | 3.12 | 3.24 | 3.29 | 3.19 |

- Engine speed per round: −6.5…−6.9% (B vs A) in every cell, beyond the ~2% day-to-day
  spread of this harness (the same configuration measured on 30-nov and 03-dic). Prefill is
  unchanged within noise (1444 → 1450 tok/s single). This is what justified the promotion.
- C only lowers the round time; acceptance moved the other way, so committed tok/s did not
  improve over B (+0.5% single, −7% reuse, +0.6% C5, +1.5% C8). `--volta-fast-decode` stays off.
- The C5/C8 cells offer concurrency but do not decode concurrently: 256-token outputs end
  before the next 19 s prefill finishes (maximum decode overlap 1). Wall-clock
  (`total − ttft`), a request decoding while another one prefills ran at 12–13 tok/s, because
  only `--prefill-decode-rounds 8` rounds run between 2560-token prefill steps. True
  multi-row decode was not measured.

## Measured (2026-12-04 decode time share, three maintenance windows)

Standard workload plus protocol legs on the same server: single stream, six parallel streams,
decode while a 32K prompt prefills (three streams), quality sniffs. One run per side.

| | production (rounds 8) | P=30 | P=35 | P=50 | rounds 32 | rounds 48 | P=75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| tok/s per stream during a 32K prefill | 14.0 | 25.3 | 28.3 | **54.3** | 30.8 | 44.1 | 66.7 |
| TTFT of that prompt | 22.9 s | 28.3 s | 30.3 s | 39.0 s | 26.3 s | 26.5 s | 40.3 s |
| C8: wall-clock tok/s per request | 30.4 | 53.9 | 52.6 | 56.6 | 43.4 | — | 61.2 |
| C8: mean TTFT / total per request | 90 / 101 s | 90 / 94 s | 90 / 94 s | 90 / 93 s | 91 / 96 s | — | 90 / 93 s |

- With short decode demand (C5/C8) every policy is close: 54–68 tok/s, unchanged TTFT, and
  each request finishes sooner. With continuous demand the curve is P=30 ×1.8, P=35 ×2.0,
  P=50 ×3.9; the prefilling prompt's TTFT is ×1/(1−P/100) in steady state. `rounds N` equals
  `P≈35` for 2560-token chunks and three streams; P and N together apply the larger of the two.
- Single stream and six streams without an interfering prefill do not change under any policy
  (17 ms per single-row round, 41 ms with six rows, 50–57 tok/s per stream). Greedy outputs are
  byte-identical.
- The per-row cost of the batch is inside the Program's decode unit (19 / 31 / 41 ms for 1 / 3 /
  6 rows; host share 0.5 / 1.5 / 3.5 ms), so overlapping CPU and GPU would recover at most ~8%.
- A three-turn tool-calling conversation on a fresh server reuses each previous turn
  (`append_frontier`), so the production pattern of two cold turns after every restart is not
  reproduced by a faithful client at short context.

## Rollback

To the previous image without the decode share (`ninfer-v100:0.3.1-fork`):

```
sudo cp ~/backups/2026-12-04-ninfer-decode-share-50/ninfer-orcarouter-multimodal.service.antes \
        /etc/systemd/system/ninfer-orcarouter-multimodal.service
sudo systemctl daemon-reload && sudo systemctl restart ninfer-orcarouter-multimodal
```

To the previous fork image (`ninfer-v100:0.3.0-fork2`, same CONFIG E):

```
sudo cp ~/backups/2026-12-03-ninfer-imagen-0.3.1-fork/ninfer-orcarouter-multimodal.service.antes \
        /etc/systemd/system/ninfer-orcarouter-multimodal.service
sudo systemctl daemon-reload && sudo systemctl restart ninfer-orcarouter-multimodal
```

To the superseded RESSL line:

```
sudo cp /srv/llm-models/ninfer-coder390/migration/legacy-units/ \
        ninfer-orcarouter-multimodal-0.2.2-ressl.service.bak \
        /etc/systemd/system/ninfer-orcarouter-multimodal.service
sudo systemctl daemon-reload && sudo systemctl restart ninfer-orcarouter-multimodal
```

The RESSL artifact and the official 0.2.2 image remain on disk.

## Provenance caveat (superseded container)

The previous production container (RESSL, 24-nov conversion) cites
`unsloth/Qwen3.8-27B-NVFP4@60e813d4` as its quantized source; that revision no
longer exists and the repository is the BASE model's partial quantization
(published before the RESSL tune). Its 112 NVFP4 projections are likely
base-model weights. The huihui CONFIG E container removes that concern (full
recipe from the tune's own published quantization).
