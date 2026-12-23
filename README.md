# `qhn-train` — Production Continual Pretraining & Quantized Training for QHN

[![CI](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml/badge.svg)](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml)

**Pure-Zig production pretraining harness for [`quaternion-householder-network`](https://github.com/arailiousss/quaternion-householder-network).**  
Imports canonical lossless `qhn` (`v0.1.0`) directly via `build.zig.zon` with zero Python, zero core duplication, and a hard **`<= 3,500` Zig LoC** complexity ceiling (currently **`2,402 / 3,500` LoC**, reserving headroom for Stage 2 Blackwell `MXFP8` / low-precision training backends).

---

## Capabilities

- **Pure-Zig Streaming Corpus Packer (`qhn-train pack`):**
  - Natively reads **Apache Parquet** (`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`; `DATA_PAGE` v1/v2; `PLAIN`, `RLE_DICTIONARY`, `DELTA_LENGTH_BYTE_ARRAY`), **JSONL** (plain, `.gz`, `.zst`), and raw UTF-8 text — **zero Python, zero external libraries**.
  - Writes contiguous `<prefix>.bin` (raw UTF-8 bytes) + `<prefix>.idx` (`"QHNIDX01"` + `(n_docs + 1) * u64` little-endian offsets) with UTF-8 validation, minimum-length filtering, exact Wyhash deduplication, and `--max-bytes` budget capping.
- **Multi-Domain Positional Blender (`src/corpus.zig`):**
  - Streams `10 GB`–`100+ GB` corpora via positional `pread` (`< 4 MB` RAM footprint) with weighted domain mixtures (`--data web:0.45:data/web.bin,code:0.25:data/code.bin,math:0.20:data/math.bin,long:0.10:data/long.bin`).
  - Supports exact document-boundary lane resets (`mod.resetLane`, default) or continuous `--pack-docs` packing.
- **Bit-Exact Continual Checkpointing (`src/state.zig`):**
  - Crash-safe atomic `.safetensors` weights + `.qstate` binary sidecar (`"QHNST001"`) capturing live `1D`/`2D` recurrent state `H_t`, exact `Z_1D`/`Z_2D` RTRL Jacobian traces, full `Resolvent Muon` optimizer moments (`m`, `r`, `c`, `inv_mean_c`, `vb`, `scale_norm`), `opt_step`, `total_bytes`, RNG state, and per-lane `(domain, doc, offset)` cursors.
  - Streams GPU ↔ disk in `16 MB` chunks (bounded host RAM even at `T4` scale), supports `--keep-last N` rotation, and handles `SIGINT`/`SIGTERM` by atomically flushing `latest.safetensors` + `latest.qstate` before exit.
- **Multi-Domain Validation, `4:1` Dyadic Expansion & Model Merging (`src/eval.zig`, `src/loop.zig`):**
  - Zero-contamination `--val-every` across multiple held-out domains with automatic `best.safetensors` tracking and `metrics.jsonl` telemetry.
  - Built-in `expand` (`4:1` block-diagonal `T_k -> T_{k+1}`) and `merge` (weighted linear soup or `SLERP`).

---

## Quick Start

```bash
# Build (auto-detects local CUDA/ptxas/libcublas; use -Dcuda=false for pure zero-libc CPU)
zig build -Doptimize=ReleaseFast
zig build test

# 1. Pack Parquet / JSONL(.zst/.gz) shards into bin+idx (e.g. capped at 10 GiB)
./zig-out/bin/qhn-train pack data/web part_000000.parquet part_000001.parquet --column text --max-bytes 10G

# 2. Continual multi-domain pretraining with periodic validation & atomic resume
./zig-out/bin/qhn-train train t1_init.safetensors \
  --data web:0.45:data/web.bin,code:0.25:data/code.bin,math:0.20:data/math.bin,long:0.10:data/long.bin \
  --val web:data/val_web.bin,code:data/val_code.bin,math:data/val_math.bin \
  --out-dir runs/t1_spine --batch 32 --tile 128 --accum 1 \
  --save-every 1000 --val-every 500 --keep-last 3 --resume

# 3. 4:1 dyadic expansion (T_k -> T_{k+1}) & checkpoint merging
./zig-out/bin/qhn-train expand lo_a.safetensors lo_b.safetensors hi_a.safetensors hi_b.safetensors t2_init.safetensors
./zig-out/bin/qhn-train merge merged.safetensors a.safetensors b.safetensors --slerp 0.5
```

---

## Architecture & LoC Budget (`<= 3,500` LoC)

| File | Responsibility |
|---|---|
| `build.zig` / `build.zig.zon` | Imports pinned `qhn` (`v0.1.0`), forwards CUDA / `gpu-arch` options |
| `src/pack.zig` | Pure-Zig Parquet (`UNCOMPRESSED`/`SNAPPY`/`GZIP`/`ZSTD`) & JSONL/text → `bin+idx` packer |
| `src/corpus.zig` | Multi-domain weighted positional `bin+idx` streamer + deterministic lane cursors |
| `src/state.zig` | Atomic `.safetensors` + chunked `.qstate` continual state save/load + rotation ring |
| `src/eval.zig` | Multi-domain CPU/GPU validation + linear & `SLERP` checkpoint merging |
| `src/loop.zig` | Continual training loop, `SIGINT`/`SIGTERM` atomic flush, `metrics.jsonl` |
| `src/main.zig` / `src/root.zig` | CLI (`pack`, `train`, `eval`, `expand`, `merge`, `info`) + unit & GPU resume parity tests |

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
