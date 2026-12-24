# `qhn-train` — Production Continual Pretraining & Quantized Training for QHN

[![CI](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml/badge.svg)](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml)

**Pure-Zig production continual pretraining & Blackwell `MXFP8` training harness for [`quaternion-householder-network`](https://github.com/arailiousss/quaternion-householder-network).**  
Imports canonical lossless `qhn` (`v0.2.0`: `32× Q-GLU`, Real `2D` Householder `128×512`, `Hamilton-4` MTP, `H66`–`H72`) directly via `build.zig.zon` with zero Python, zero core edits, enforced `zig fmt --check` (zero line-packing), and a hard **`<= 4,500` Zig LoC** complexity ceiling (currently **`4,304 / 4,500` LoC**).

---

## Capabilities

- **Blackwell Native `MXFP8` Training Backend (`--precision mxfp8`, `sm_120a` / `sm_100a`):**
  - Implements the empirically locked per-component precision floor stack for `qhn v0.2.0`:
    - **Trunk Linear Projections (`W_in`, `W_out`, `W_gu`, `W_down` — 100% of trunk GEMMs):** `cuBLASLt` `VEC32_UE8M0` `E4M3 × E4M3` with vectorized `quant_mxfp8_bf16` (`19` regs, `0` spills), single-read dual-layout `quant_mxfp8_dual_bf16` (`26` regs, `0` spills), and once-per-step cached `MXFP8` weights (`W_N` + `W_T`).
    - **Persistent RTRL Traces:** `64×128`-tiled `MXFP8` `Z_1D` (`rtrl_q1d_fused_update_mxfp8`, `128` regs, `0` spills, `-1.45 GiB` VRAM & `-12.1 W` on `T1 B=16`) + `BF16` real `Z_2D` (`256 MiB`, reusing `qhn v0.2.0`'s `22.5 KiB` SRAM-fused `rtrl_q2d_chunk_fused`).
    - **`Hamilton-4` MTP Head (`E4 [1024, D]`):** lossless `BF16` (eliminates `1024`-row quant overhead and `w_e4` cache).
    - **`Resolvent Muon`:** in-place `BF16` Nesterov matrix momentum `m` (`muon_nesterov_sq_bf16` `32` regs, `muon_norm_to_f16_bf16` `30` regs, `0` spills; `-50%` nest/norm DRAM traffic), locked `FP16` `PE-3+1` (Polar Express floor), and `FP32` `E`/`b_g` Factored Resolvent Adam + master `W`.
    - **Recurrent Cores:** reuses `qhn v0.2.0`'s exact `FP32`-state `1D` Cayley (`H72`), Real `2D` Compact WY (`H68`), and `0D` Q-GLU unchanged.
  - **Measured RTX 5090 (`T1`, `2048×L32×M512`, `932.0M` params, `ReleaseFast`, live `nvidia-smi` power):**
    - Lossless `BF16` (`B=16 C=256 K=8`, `32,768 B/step`): `23.1 kB/s` (`2.00 GB/day`), `27,732 MiB` VRAM, `509.9 W` (`46.4 B/J`)
    - Blackwell `MXFP8` (`B=16 C=256 K=8`, `32,768 B/step`): `37.9 kB/s` (`+64.1%`, `3.27 GB/day`), `28,242 MiB` VRAM, `518.9 W` (`74.8 B/J`)
    - Blackwell `MXFP8` (`B=8 C=512 K=8`, `32,768 B/step` — **recommended**): **`38.45 kB/s` (`+66.5%`, `3.32 GB/day`)**, **`27,244 MiB`** VRAM (`-998 MiB`), **`508.0 W`** (**`77.5 B/J`**, `2×` longer BPTT tile)
    - Blackwell `MXFP8` (`B=8 C=512 K=16`, `65,536 B/step`): **`40.58 kB/s` (`+75.7%`, `3.51 GB/day`)**, **`27,290 MiB`** VRAM, `542.7 W` (`76.6 B/J`)
    - Disjoint multi-domain validation (`58.5M` `1024×L8×M256`, `1,000` steps / `8.19 MB`): **`2.2538 BPB`** (`prose=2.2239`, `code=2.2838`) vs `BF16` `2.2517 BPB` (`+0.0021` mean, `-0.0015` code) in `26.6s` vs `34.9s` (`-23.8%` wall time); `0.00e0` exact `.qstate` save/resume parity (`512×L4×M256` `4step_update_cos = 0.91329`).
  - Auto-disables cleanly on pure CPU (`-Dcuda=false`) and Ampere (`-Dgpu-arch=sm_86`) builds with zero `cuBLASLt` dependency.
- **Pure-Zig Streaming Corpus Packer (`qhn-train pack`):**
  - Natively reads **Apache Parquet** (`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`; `DATA_PAGE` v1/v2; `PLAIN`, `RLE_DICTIONARY`, `DELTA_LENGTH_BYTE_ARRAY`), **JSONL** (plain, `.gz`, `.zst`), and raw UTF-8 text — **zero Python, zero external libraries**.
  - Writes contiguous `<prefix>.bin` + `<prefix>.idx` (`"QHNIDX01"` + `(n_docs + 1) * u64` little-endian offsets) with UTF-8 validation, minimum-length filtering, exact Wyhash deduplication, and `--max-bytes` capping.
- **Multi-Domain Positional Blender (`src/corpus.zig`):**
  - Streams `10 GB`–`100+ GB` corpora via positional `pread` (`< 4 MB` RAM) with weighted domain mixtures and exact document-boundary lane resets (`mod.resetLane`) or continuous `--pack-docs` packing.
- **Power-Loss-Safe Bit-Exact Continual Checkpointing (`src/state.zig`):**
  - `fsync` + parent-dir-synced atomic step-first `.safetensors` + `.qstate` (`"QHNST001"` v2) checkpoints capturing live `1D`/`2D` `H_t`, `Z_1D` (`BF16` or `MXFP8` `E4M3+UE8M0`), real `Z_2D` (`BF16`), full `Resolvent Muon` moments (`m`, `r`, `c`, `inv_mean_c`, `vb`, `scale_norm`), `opt_step`, `total_bytes`, RNG state, 64-bit corpus fingerprint, and per-lane cursors.
  - Streams GPU ↔ disk in `16 MB` chunks, enforces strict `(opt_step, B, precision, corpus_hash, file_size)` validation on `--resume` (auto-recovering the highest intact `step_*` pair if `latest` is split-brain), supports `--keep-last N` rotation, and handles `SIGINT`/`SIGTERM` with atomic final flush.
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

# 2. Continual multi-domain pretraining (add --precision mxfp8 for Blackwell T1 acceleration)
./zig-out/bin/qhn-train train t1_init.safetensors \
  --data web:0.45:data/web.bin,code:0.25:data/code.bin,math:0.20:data/math.bin,long:0.10:data/long.bin \
  --val web:data/val_web.bin,code:data/val_code.bin,math:data/val_math.bin \
  --out-dir runs/t1_mxfp8 --batch 8 --tile 512 --accum 8 --precision mxfp8 \
  --save-every 500 --val-every 250 --keep-last 3 --resume

# 3. 4:1 dyadic expansion (T_k -> T_{k+1}) & checkpoint merging
./zig-out/bin/qhn-train expand lo_a.safetensors lo_b.safetensors hi_a.safetensors hi_b.safetensors t2_init.safetensors
./zig-out/bin/qhn-train merge merged.safetensors a.safetensors b.safetensors --slerp 0.5
```

---

## Architecture & LoC Budget (`4,304 / 4,500` `zig fmt` LoC)

| File | Responsibility |
|---|---|
| `build.zig` / `build.zig.zon` | Imports pinned `qhn` (`v0.2.0`), auto-enables `mxfp8.cubin` + `cuBLASLt` on Blackwell |
| `src/ptx.zig` | Reusable `sm_120a` NVPTX intrinsics, `E4M3`/`UE8M0`/`BF16`/`FP16` packing, `BF16` MMA |
| `src/mxfp8_kernels.zig` | Pure-Zig `sm_120a` PTX kernels: `quant_mxfp8_*`, `1D` `MXFP8` RTRL, `BF16` Muon nest/norm (`0` spills) |
| `src/mxfp8.zig` | `cuBLASLt VEC32_UE8M0` trunk GEMMs + `BF16` `E4`/Muon-`m` + `MXFP8` `Z_1D` + CUDA-graph `stepBatchTiles` |
| `src/pack.zig` | Pure-Zig Parquet (`UNCOMPRESSED`/`SNAPPY`/`GZIP`/`ZSTD`) & JSONL/text → `bin+idx` packer |
| `src/corpus.zig` | Multi-domain weighted positional `bin+idx` streamer + deterministic lane cursors |
| `src/state.zig` | Atomic `.safetensors` + chunked `.qstate` (`BF16`/`MXFP8`) continual state + rotation ring |
| `src/eval.zig` | Multi-domain CPU/GPU validation + linear & `SLERP` checkpoint merging |
| `src/loop.zig` | Continual training loop, `SIGINT`/`SIGTERM` atomic flush, `metrics.jsonl` |
| `src/main.zig` / `src/root.zig` | CLI (`pack`, `train`, `eval`, `expand`, `merge`, `info`) + unit & GPU resume parity tests |

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
