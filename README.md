# `qhn-train` — Production Continual Pretraining & Quantized Training for QHN

[![CI](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml/badge.svg)](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml)

**Pure-Zig production continual pretraining & Blackwell `MXFP8` training harness for [`quaternion-householder-network`](https://github.com/arailiousss/quaternion-householder-network).**  
Imports canonical lossless `qhn` (`v0.1.0`) directly via `build.zig.zon` with zero Python, zero core edits, enforced `zig fmt --check` (zero line-packing), and a hard **`<= 4,500` Zig LoC** complexity ceiling (currently **`4,422 / 4,500` LoC**).

---

## Capabilities

- **Blackwell Native `MXFP8` Training Backend (`--precision mxfp8`, `sm_120a` / `sm_100a`):**
  - Combines `cuBLASLt` `VEC32_UE8M0` linear projections (`W_in`, `W_out`, `E`) with 64-bit/32-bit vectorized `quant_mxfp8_bf16` (`19` regs, `0` spills) + single-read dual-layout `quant_mxfp8_dual_bf16` (`26` regs, `0` spills), once-per-step cached `MXFP8` weights (`W_N` + `W_T`), `64x128`-tiled `MXFP8` `Z_1D` RTRL (`rtrl_q1d_fused_update_mxfp8`, `128` regs, `0` spills), and `MXFP8` `Z_2D` RTRL (`64x128` software-pipelined `rtrl_q2d_grad_mxfp8` + SRAM-resident full-`M_h<=64` chunk-fused `rtrl_q2d_chunk_fused_mxfp8`, `56`/`198` regs, `0` spills), while reusing `qhn`'s exact `1D` Cayley, `2D` Compact WY (`BF16`), and `Resolvent Muon` (`FP16` SYRK) unchanged.
  - **Measured RTX 5090 (`T4`, `2048xL32xM256`, `516.8M` params, `ReleaseFast`, live `nvidia-smi` power):**
    - Lossless `BF16` (`B=32 C=128 K=8`): `26.8 kB/s` (`~51.8 B/J`), `9.1 GiB` `.qstate`
    - Blackwell `MXFP8` (`B=32 C=128 K=8`): **`44.8 kB/s` (`+67%`)**, **`82.9 B/J` (`+60%`)**, `5.7 GiB` `.qstate`
    - Blackwell `MXFP8` (`B=48 C=128 K=8`): **`46.8 kB/s` (`+75%`)**, **`85.6 B/J` (`+65%`)**, `7.5 GiB` `.qstate`
    - Blackwell `MXFP8` (`B=32 C=256 K=4`): **`47.4–47.5 kB/s` (`+77%`)**, **`88.8–94.4 B/J` (`+71–82%` vs `BF16`)**, `5.7 GiB` `.qstate`, `0.00e0` exact `.qstate` save/resume parity (`512xL4xM256` `4step_update_cos = 0.95112`).
  - Auto-disables cleanly on pure CPU (`-Dcuda=false`) and Ampere (`-Dgpu-arch=sm_86`) builds with zero `cuBLASLt` dependency.
- **Pure-Zig Streaming Corpus Packer (`qhn-train pack`):**
  - Natively reads **Apache Parquet** (`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`; `DATA_PAGE` v1/v2; `PLAIN`, `RLE_DICTIONARY`, `DELTA_LENGTH_BYTE_ARRAY`), **JSONL** (plain, `.gz`, `.zst`), and raw UTF-8 text — **zero Python, zero external libraries**.
  - Writes contiguous `<prefix>.bin` + `<prefix>.idx` (`"QHNIDX01"` + `(n_docs + 1) * u64` little-endian offsets) with UTF-8 validation, minimum-length filtering, exact Wyhash deduplication, and `--max-bytes` capping.
- **Multi-Domain Positional Blender (`src/corpus.zig`):**
  - Streams `10 GB`–`100+ GB` corpora via positional `pread` (`< 4 MB` RAM) with weighted domain mixtures and exact document-boundary lane resets (`mod.resetLane`) or continuous `--pack-docs` packing.
- **Bit-Exact Continual Checkpointing (`src/state.zig`):**
  - Crash-safe atomic `.safetensors` weights + `.qstate` binary sidecar (`"QHNST001"`) capturing live `1D`/`2D` `H_t`, `Z_1D`/`Z_2D` (`BF16` or `MXFP8` `E4M3+UE8M0`), full `Resolvent Muon` moments (`m`, `r`, `c`, `inv_mean_c`, `vb`, `scale_norm`), `opt_step`, `total_bytes`, RNG state, and per-lane cursors.
  - Streams GPU ↔ disk in `16 MB` chunks, supports `--keep-last N` rotation, and handles `SIGINT`/`SIGTERM` with atomic final flush.
- **Multi-Domain Validation, `4:1` Dyadic Expansion & Model Merging (`src/eval.zig`, `src/loop.zig`):**
  - Zero-contamination `--val-every` with automatic `best.safetensors` tracking, `metrics.jsonl`, `4:1` `expand`, and linear/`SLERP` `merge`.

---

## Quick Start

```bash
# Build (auto-enables Blackwell MXFP8 on sm_120a/sm_100a; use -Dgpu-arch=sm_86 or -Dcuda=false otherwise)
zig build -Doptimize=ReleaseFast
zig build test

# 1. Pack Parquet / JSONL(.zst/.gz) shards into bin+idx (e.g. capped at 10 GiB)
./zig-out/bin/qhn-train pack data/web part_000000.parquet part_000001.parquet --column text --max-bytes 10G

# 2. Continual multi-domain pretraining (add --precision mxfp8 for Blackwell T4 acceleration)
./zig-out/bin/qhn-train train t4_init.safetensors \
  --data web:0.45:data/web.bin,code:0.25:data/code.bin,math:0.20:data/math.bin,long:0.10:data/long.bin \
  --val web:data/val_web.bin,code:data/val_code.bin,math:data/val_math.bin \
  --out-dir runs/t4_mxfp8 --batch 32 --tile 128 --accum 8 --precision mxfp8 \
  --save-every 500 --val-every 250 --keep-last 3 --resume

# 3. 4:1 dyadic expansion (T_k -> T_{k+1}) & checkpoint merging
./zig-out/bin/qhn-train expand lo_a.safetensors lo_b.safetensors hi_a.safetensors hi_b.safetensors t2_init.safetensors
./zig-out/bin/qhn-train merge merged.safetensors a.safetensors b.safetensors --slerp 0.5
```

---

## Architecture & LoC Budget (`4,422 / 4,500` `zig fmt` LoC)

| File | Responsibility |
|---|---|
| `build.zig` / `build.zig.zon` | Imports pinned `qhn` (`v0.1.0`), auto-enables `mxfp8.cubin` + `cuBLASLt` on Blackwell |
| `src/ptx.zig` | Reusable `sm_120a` NVPTX intrinsics, `E4M3`/`UE8M0` packing, `BF16` MMA, quaternion math |
| `src/mxfp8_kernels.zig` | Pure-Zig `sm_120a` PTX kernels: `quant_mxfp8_*`, `1D` & SRAM-fused `2D` `MXFP8` RTRL (`0` spills) |
| `src/mxfp8.zig` | `cuBLASLt VEC32_UE8M0` linear GEMM + `1D`/`2D` `MXFP8` RTRL + CUDA-graph `stepBatchTiles` |
| `src/pack.zig` | Pure-Zig Parquet (`UNCOMPRESSED`/`SNAPPY`/`GZIP`/`ZSTD`) & JSONL/text → `bin+idx` packer |
| `src/corpus.zig` | Multi-domain weighted positional `bin+idx` streamer + deterministic lane cursors |
| `src/state.zig` | Atomic `.safetensors` + chunked `.qstate` (`BF16`/`MXFP8`) continual state + rotation ring |
| `src/eval.zig` | Multi-domain CPU/GPU validation + linear & `SLERP` checkpoint merging |
| `src/loop.zig` | Continual training loop, `SIGINT`/`SIGTERM` atomic flush, `metrics.jsonl` |
| `src/main.zig` / `src/root.zig` | CLI (`pack`, `train`, `eval`, `expand`, `merge`, `info`) + unit & GPU resume parity tests |

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
