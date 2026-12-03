# Production deployment — 2× V100-32GB TP2 serving line (:8009)

Current production state (migrated 2026-11-30, Joker's order) after the
A/B/C/D/E measurement campaign (`workspace/reports/bench/ninfer-ab-20261130-FINAL.md`
on the ops workspace).

## Active configuration (CONFIG E)

- **Unit**: `ninfer-orcarouter-multimodal.service` (enabled, `Conflicts=ninfer-orcarouter.service`)
- **Image**: `ninfer-v100:0.3.0-fork2` — local build of this repo @ v0.3.0 + the
  `NINFER_ARTIFACT_PROFILE_OVERRIDE` operator mapping (upstream PR #20).
  Source-layout entrypoint: `/usr/local/bin/ninfer-serve`.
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
  slower TTFT for the big prompt itself), max-concurrency 8, MTP4 + lm-head-draft,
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
- Prefix-cache hits appear under the QUASAR profile + fast-decode (58,220
  tokens in the reuse probe); zero hits under the plain nvfp4 profile.

## Rollback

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
