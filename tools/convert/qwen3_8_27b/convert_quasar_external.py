#!/usr/bin/env python3
"""Assemble a QUASAR-profile .ninfer container from a third-party full-NVFP4 package.

Contract-driven builder: iterates the official QUASAR container's object table
(the contract), sourcing each object from

  1. the third-party NVFP4 package (packed linears, BF16 companions, divisors),
  2. the current RESSL container (GGUF-legacy draft head / vision / W8 pieces
     whose base weights are tune-invariant),
  3. the official QUASAR container (dormant DFlash2 W8 blocks under MTP serving),
  4. local W8G32 quantization of package BF16 tensors (vocab, output head).

Modes:
  --plan  print the sourcing resolution for every contract object (no writes)
  (default) build the container byte-exactly against the contract sizes
"""

from __future__ import annotations

import argparse
import json
import mmap
import struct
import sys
from collections import Counter
from pathlib import Path

import torch

REPO = Path("/srv/repos/ninfer-v100xN")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from tools.artifact.layouts import (  # noqa: E402
    encode_direct,
    encode_nvfp4,
    encode_row_split,
)
from tools.artifact.numeric import get_format  # noqa: E402
from tools.convert.common.safetensors import ShardReader  # noqa: E402
from tools.convert.qwen3_8_27b import inventory_nvfp4 as inventory  # noqa: E402
from tools.convert.qwen3_8_27b import recipe_nvfp4 as recipe  # noqa: E402

QUASAR_CONTAINER = Path("/srv/llm-models/quasar-nvfp4/qwen3_8_27b_nvfp4.ninfer")
PACKAGE_DIR = Path("/srv/llm-models/huihui-abliterated-nvfp4")
RESSL_CONTAINER = Path(
    "/srv/llm-models/ressl-uncensored-nvfp4-fork/qwen3_8_27b_nvfp4.ninfer"
)
OUT = Path("/srv/llm-models/huihui-abliterated-nvfp4/huihui-quasar-recipe.ninfer")

ALIGN = 8192

FORMAT_V2 = {
    "nvfp4": "NVFP4",
    "q8_g32_fp16": "W8G32_F16S",
    "q4_g64_fp16": "Q4G64_F16S",
    "q5_g64_fp16": "Q5G64_F16S",
    "q6_g64_fp16": "Q6G64_F16S",
    "bf16": "BF16",
    "fp32": "FP32",
    "int32": "I32",
}
LAYOUT_V2 = {
    "block_scale_k16_m128x4_v1": "blockscale-k16-m128x4-v1",
    "row_split_k128_v1": "row-split-k128-v1",
    "contiguous_le_v1": "contiguous-le-v1",
}
_QUANT_GROUP = {
    "q8_g32_fp16": "W8G32_F16S",
    "q4_g64_fp16": "Q4G64_F16S",
    "q5_g64_fp16": "Q5G64_F16S",
    "q6_g64_fp16": "Q6G64_F16S",
}
RESOURCE_FILES = {
    "frontend/tokenizer.json": "tokenizer.json",
    "frontend/tokenizer_config.json": "tokenizer_config.json",
    "frontend/chat_template.jinja": "chat_template.jinja",
    "frontend/generation_config.json": "generation_config.json",
    "frontend/preprocessor_config.json": "preprocessor_config.json",
    "frontend/video_preprocessor_config.json": "video_preprocessor_config.json",
}
# tune-invariant W8 pieces present in the RESSL container
RESSL_W8 = {
    "mtp/input_projection",
    "mtp/layer/attention/query_key_gate_value",
    "mtp/layer/attention/output",
    "mtp/layer/mlp/gate_up",
    "mtp/layer/mlp/down",
    "vision/merger/fc1",
    "vision/merger/fc2",
}

COMPANION_SOURCES: dict[str, tuple[str, ...]] = {
    "text/token_embedding": ("model.language_model.embed_tokens.weight",),
    "text/output_head": ("lm_head.weight",),
    "vision/merger/fc1": ("model.visual.merger.linear_fc1.weight",),
    "vision/merger/fc2": ("model.visual.merger.linear_fc2.weight",),
}


def build_companion_sources() -> None:
    prefix = "model.language_model."
    for layer in range(64):
        lp = f"{prefix}layers.{layer}."
        op = f"text/layers/{layer}/"
        COMPANION_SOURCES[op + "input_norm"] = (lp + "input_layernorm.weight",)
        COMPANION_SOURCES[op + "post_attention_norm"] = (
            lp + "post_attention_layernorm.weight",
        )
        if layer in inventory.FULL_ATTENTION_LAYERS:
            COMPANION_SOURCES[op + "attention/query_norm"] = (
                lp + "self_attn.q_norm.weight",
            )
            COMPANION_SOURCES[op + "attention/key_norm"] = (
                lp + "self_attn.k_norm.weight",
            )
        else:
            COMPANION_SOURCES[op + "gdn/a_log"] = (lp + "linear_attn.A_log",)
            COMPANION_SOURCES[op + "gdn/dt_bias"] = (lp + "linear_attn.dt_bias",)
            COMPANION_SOURCES[op + "gdn/convolution"] = (
                lp + "linear_attn.conv1d.weight",
            )
            COMPANION_SOURCES[op + "gdn/norm"] = (lp + "linear_attn.norm.weight",)


def read_json_directory(path: Path, header_len: int) -> tuple[dict, int, int]:
    """Return (directory, json_start, json_end) for a v2/v3 container."""
    data = path.open("rb").read(8 * 1024 * 1024)
    start = data.find(b"{", header_len - 1)
    directory, end = json.JSONDecoder().raw_decode(
        data[start:].decode("utf-8", "ignore")
    )
    return directory, start, start + end


def payload_base(json_end: int) -> int:
    return (json_end + ALIGN - 1) // ALIGN * ALIGN


def read_contract(path: Path) -> list[dict]:
    directory, _, json_end = read_json_directory(path, 16)
    base = payload_base(json_end)
    out = []
    for o in directory["objects"]:
        entry = {
            "id": o.get("name") or o.get("id"),
            "kind": o.get("kind", "tensor"),
            "format": o.get("format"),
            "shape": o.get("shape"),
            "layout": o.get("layout"),
            "bytes": o.get("bytes"),
            "encoding": o.get("encoding"),
            "offset": o.get("offset", 0) + base,
        }
        out.append(entry)
    return out


def read_v2_objects(path: Path) -> tuple[dict[str, dict], int]:
    directory, _, json_end = read_json_directory(path, 16)
    base = payload_base(json_end)
    objects = {}
    for o in directory["objects"]:
        e = dict(o)
        e["file_offset"] = o.get("offset", 0) + base
        objects[o.get("name") or o.get("id")] = e
    return objects, base


def quantize_grouped(
    tensor: torch.Tensor, format_name: str, rows_per_chunk: int = 4096
):
    spec = get_format(format_name)
    n, k = tensor.shape
    groups_per_row = k // spec.group_size
    code_chunks: list[torch.Tensor] = []
    scale_chunks: list[torch.Tensor] = []
    for begin in range(0, n, rows_per_chunk):
        end = min(n, begin + rows_per_chunk)
        g = (
            tensor[begin:end]
            .float()
            .reshape(end - begin, groups_per_row, spec.group_size)
        )
        amax = g.abs().amax(dim=-1, keepdim=True)
        scale = (amax / spec.qmax).clamp(min=1e-30).to(torch.float16)
        codes = (
            torch.round(g / scale.float()).clamp(spec.qmin, spec.qmax).to(torch.int8)
        )
        code_chunks.append(codes)
        scale_chunks.append(scale.squeeze(-1))
    codes = torch.cat(code_chunks).contiguous()
    scales = torch.cat(scale_chunks).contiguous().to(torch.float16)
    del code_chunks, scale_chunks
    return codes.reshape(n, groups_per_row, spec.group_size), scales


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()

    contract = read_contract(QUASAR_CONTAINER)
    build_companion_sources()

    package = ShardReader(PACKAGE_DIR)
    package_names = set(package.names)
    ressl, ressl_base = read_v2_objects(RESSL_CONTAINER)
    quasar, quasar_base = read_v2_objects(QUASAR_CONTAINER)

    ressl_file = RESSL_CONTAINER.open("rb")
    quasar_file = QUASAR_CONTAINER.open("rb")

    def container_bytes(handle, base: int, obj: dict) -> bytes:
        handle.seek(base + obj["offset"])
        return handle.read(obj["bytes"])

    # ---- sourcing resolution ------------------------------------------------
    sources: list[tuple[dict, str]] = []
    unresolved: list[str] = []
    for o in contract:
        name, fmt = o["id"], o["format"]
        if o["kind"] != "tensor":
            src = "package:resource"
        elif fmt == "nvfp4":
            if name in recipe.NVFP4_WEIGHTS_BY_NAME:
                src = "package:nvfp4"
            elif name in recipe.FP8_WEIGHTS_BY_NAME:
                src = "package:fp8-matrix-nvfp4"
            else:
                src = "UNRESOLVED"
        elif name.endswith("/input_scale_divisor"):
            parent = name[: -len("/input_scale_divisor")]
            _, _, layer_n, group, kind = parent.split("/")
            base_kind = kind.replace("_projection", "")
            if group == "mlp":
                matrix_name = f"text/layers/{layer_n}/mlp/{base_kind}"
            elif group == "gdn":
                matrix_name = f"text/layers/{layer_n}/gdn/" + (
                    "query_key_value_z" if base_kind == "input" else "output"
                )
            else:
                matrix_name = f"text/layers/{layer_n}/attention/" + (
                    "query_key_gate_value" if base_kind == "input" else "output"
                )
            src = (
                "package:divisor"
                if matrix_name in recipe.NVFP4_WEIGHTS_BY_NAME
                or matrix_name in recipe.FP8_WEIGHTS_BY_NAME
                else "UNRESOLVED"
            )
        elif fmt == "q8_g32_fp16":
            hf = COMPANION_SOURCES.get(name)
            if hf and all(h in package_names for h in hf):
                src = "package:w8quant"
            elif name in RESSL_W8 and name in ressl:
                src = "ressl:w8"
            elif name in quasar:
                src = "quasar:w8-dormant"
            else:
                src = "UNRESOLVED"
        elif fmt in ("q4_g64_fp16", "q5_g64_fp16", "q6_g64_fp16", "int32"):
            if (
                name in ressl
                and ressl[name].get("format") == FORMAT_V2[fmt]
                and ressl[name]["shape"] == o["shape"]
            ):
                src = "ressl:gguf-legacy"
            else:
                src = "UNRESOLVED"
        else:
            hf = COMPANION_SOURCES.get(name)
            if hf and all(h in package_names for h in hf):
                src = "package:direct"
            elif name in ressl:
                src = "ressl:companion"
            elif name in quasar:
                src = "quasar:companion"
            else:
                src = "UNRESOLVED"
        if src == "UNRESOLVED":
            unresolved.append(name)
        sources.append((o, src))

    kinds = Counter(src.split(":")[0] for _, src in sources)
    print("=== SOURCING ===")
    for k, v in kinds.most_common():
        print(f"  {k}: {v}")
    print(f"  total: {len(sources)} | sin resolver: {len(unresolved)}")
    if unresolved:
        for n in unresolved[:30]:
            print("  SIN RESOLVER:", n)
        ressl_file.close()
        quasar_file.close()
        return 1
    if args.plan:
        for o, src in sources:
            print(f"{o['id'][:64]:64} [{o['format']}] <- {src}")
        ressl_file.close()
        quasar_file.close()
        return 0

    # ---- build --------------------------------------------------------------
    ressl_mm = mmap.mmap(ressl_file.fileno(), 0, access=mmap.ACCESS_READ)
    quasar_mm = mmap.mmap(quasar_file.fileno(), 0, access=mmap.ACCESS_READ)

    def container_bytes(mm, base: int, obj: dict) -> bytes:
        return bytes(mm[base + obj["offset"] : base + obj["offset"] + obj["bytes"]])

    staged = Path(str(OUT) + ".payload")
    staged_out = staged.open("wb")
    entries: list[dict] = []
    span = 0

    for idx, (o, src) in enumerate(sources, start=1):
        name = o["id"]
        fmt, shape, layout = o["format"], o["shape"], o["layout"]
        payload: bytes
        if src == "package:resource":
            # Los seis recursos frontend son activos estandarizados del motor
            # ("all artifacts embed the same six frontend resources"): copia
            # byte-exacta del contrato a traves del RESSL (mismos bytes).
            payload = container_bytes(ressl_mm, ressl_base, ressl[name])
            entry = {
                "name": name,
                "kind": "resource",
                "encoding": "raw-bytes-v1",
                "offset": span,
                "bytes": len(payload),
            }
        else:
            if src in ("package:nvfp4", "package:fp8-matrix-nvfp4"):
                matrix = (
                    recipe.NVFP4_WEIGHTS_BY_NAME.get(name)
                    or recipe.FP8_WEIGHTS_BY_NAME[name]
                )
                codes_parts: list[torch.Tensor] = []
                scale_parts: list[torch.Tensor] = []
                for part in matrix.parts:
                    base_t = part.source.name
                    pc = package.get(base_t + ".weight_packed")
                    if pc.dtype != torch.uint8:
                        pc = pc.view(torch.uint8)
                    ws = package.get(base_t + ".weight_scale")
                    if ws.dtype != torch.uint8:
                        ws = ws.view(torch.uint8)
                    for rng in part.rows:
                        codes_parts.append(pc[rng.begin : rng.end].contiguous())
                        scale_parts.append(ws[rng.begin : rng.end].contiguous())
                packed = torch.cat(codes_parts).contiguous()
                scales = torch.cat(scale_parts).contiguous()
                del codes_parts, scale_parts
                divisor = package.get(
                    matrix.parts[0].source.name + ".weight_global_scale"
                ).reshape(-1)[0]
                payload = encode_nvfp4(packed, scales, divisor, tuple(shape))
                del packed, scales
                entry = {
                    "name": name,
                    "kind": "tensor",
                    "shape": shape,
                    "format": FORMAT_V2[fmt],
                    "layout": LAYOUT_V2[layout],
                }
            elif src == "package:divisor":
                parent = name[: -len("/input_scale_divisor")]
                _, _, layer_n, group, kind = parent.split("/")
                base_kind = kind.replace("_projection", "")
                if group == "mlp":
                    matrix_name = f"text/layers/{layer_n}/mlp/{base_kind}"
                elif group == "gdn":
                    matrix_name = f"text/layers/{layer_n}/gdn/" + (
                        "query_key_value_z" if base_kind == "input" else "output"
                    )
                else:
                    matrix_name = f"text/layers/{layer_n}/attention/" + (
                        "query_key_gate_value" if base_kind == "input" else "output"
                    )
                matrix = (
                    recipe.NVFP4_WEIGHTS_BY_NAME.get(matrix_name)
                    or recipe.FP8_WEIGHTS_BY_NAME[matrix_name]
                )
                words: set[float] = set()
                for part in matrix.parts:
                    t = package.get(part.source.name + ".input_global_scale").reshape(
                        -1
                    )[0]
                    words.add(float(t))
                if len(words) != 1:
                    raise ValueError(f"{name}: part divisors disagree: {words}")
                payload = struct.pack("<f", next(iter(words)))
                entry = {
                    "name": name,
                    "kind": "tensor",
                    "shape": shape,
                    "format": FORMAT_V2[fmt],
                    "layout": LAYOUT_V2[layout],
                }
            elif src == "package:w8quant":
                hf = COMPANION_SOURCES[name]
                parts = [package.get(h).float() for h in hf]
                tensor = torch.cat(parts) if len(parts) > 1 else parts[0]
                assert list(tensor.shape) == list(shape), (name, tensor.shape, shape)
                codes, scales = quantize_grouped(tensor, _QUANT_GROUP[fmt])
                payload = encode_row_split(
                    codes, scales, _QUANT_GROUP[fmt], tuple(shape)
                )
                del tensor, codes, scales
                entry = {
                    "name": name,
                    "kind": "tensor",
                    "shape": shape,
                    "format": FORMAT_V2[fmt],
                    "layout": LAYOUT_V2[layout],
                }
            elif src == "package:direct":
                hf = COMPANION_SOURCES[name]
                parts = [package.get(h) for h in hf]
                tensor = (
                    torch.cat([p.to(torch.float32) for p in parts], dim=0)
                    if len(parts) > 1
                    else parts[0]
                )
                if name.endswith("/gdn/convolution"):
                    tensor = tensor.squeeze(1).transpose(0, 1)
                target = torch.bfloat16 if FORMAT_V2[fmt] == "BF16" else torch.float32
                tensor = tensor.to(target).contiguous()
                assert list(tensor.shape) == list(shape), (name, tensor.shape, shape)
                payload = encode_direct(tensor, FORMAT_V2[fmt])
                del tensor
                entry = {
                    "name": name,
                    "kind": "tensor",
                    "shape": shape,
                    "format": FORMAT_V2[fmt],
                    "layout": LAYOUT_V2[layout],
                }
            elif src == "ressl:w8":
                payload = container_bytes(ressl_mm, ressl_base, ressl[name])
                entry = {
                    "name": name,
                    "kind": "tensor",
                    "shape": shape,
                    "format": FORMAT_V2[fmt],
                    "layout": LAYOUT_V2[layout],
                }
            elif (
                src == "ressl:gguf-legacy"
                or src == "ressl:i32"
                or src == "ressl:companion"
            ):
                payload = container_bytes(ressl_mm, ressl_base, ressl[name])
                entry = {
                    "name": name,
                    "kind": o["kind"],
                    "shape": shape if o["kind"] == "tensor" else None,
                    "format": FORMAT_V2[fmt] if o["kind"] == "tensor" else None,
                    "layout": LAYOUT_V2[layout] if o["kind"] == "tensor" else None,
                    "encoding": (o["encoding"] or "").replace("_", "-") or None,
                }
            elif src == "quasar:w8-dormant" or src == "quasar:companion":
                payload = container_bytes(quasar_mm, quasar_base, quasar[name])
                if o["kind"] == "tensor":
                    entry = {
                        "name": name,
                        "kind": "tensor",
                        "shape": shape,
                        "format": FORMAT_V2[fmt],
                        "layout": LAYOUT_V2[layout],
                    }
                else:
                    entry = {
                        "name": name,
                        "kind": o["kind"],
                        "encoding": (o["encoding"] or "").replace("_", "-") or None,
                    }
            else:
                raise RuntimeError(f"fuente no implementada: {name} {src}")

        if o["bytes"] is not None and len(payload) != o["bytes"]:
            if o["kind"] == "resource":
                print(
                    f"  [recurso] {name}: {len(payload)} bytes del paquete "
                    f"(contrato: {o['bytes']} del base) — se conserva el del tune"
                )
            else:
                raise ValueError(
                    f"{name}: {len(payload)} bytes producidos, contrato exige {o['bytes']}"
                )
        pad = (ALIGN - (span % ALIGN)) % ALIGN
        if pad:
            staged_out.write(b"\x00" * pad)
            span += pad
        entry["offset"] = span
        entry["bytes"] = len(payload)
        entries.append(entry)
        staged_out.write(payload)
        span += len(payload)
        del payload
        if idx % 100 == 0:
            print(f"[{idx}/{len(contract)}] {name}", flush=True)

    staged_out.close()

    for e in entries:
        if e["kind"] == "tensor" and "encoding" in e:
            del e["encoding"]
    accepted = {
        ("bytes", "format", "kind", "layout", "name", "offset", "shape"),
        ("bytes", "encoding", "kind", "name", "offset"),
    }
    for e in entries:
        keys = tuple(sorted(e.keys()))
        if keys not in accepted:
            raise ValueError(f"entrada con miembros inesperados: {e['name']} {keys}")

    json_bytes = json.dumps(
        {
            "identity": {
                "model_id": inventory.MODEL_ID,
                "weights_id": inventory.WEIGHTS_ID,
            },
            "objects": entries,
        },
        separators=(",", ":"),
    ).encode()
    base = payload_base(16 + len(json_bytes))
    with RESSL_CONTAINER.open("rb") as rh:
        header = bytearray(rh.read(16))
    struct.pack_into("<Q", header, 8, len(json_bytes))
    json_bytes = json_bytes + b"\x00" * (base - 16 - len(json_bytes))

    out = OUT.open("wb")
    out.write(bytes(header))
    out.write(json_bytes)
    with staged.open("rb") as s:
        while True:
            chunk = s.read(8 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    staged.unlink(missing_ok=True)
    out.close()
    ressl_mm.close()
    quasar_mm.close()
    ressl_file.close()
    quasar_file.close()
    print(f"[done] {OUT} ({OUT.stat().st_size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
