# `qhn-train` — Production Continual Pretraining & Quantized Training for QHN

[![CI](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml/badge.svg)](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml)

**Pure-Zig production continual pretraining & Blackwell `MXFP8` training harness for [`quaternion-householder-network`](https://github.com/arailiousss/quaternion-householder-network).**  
Imports canonical lossless `qhn` (`v0.3.0` / `8c637ec`: `3B E1B` `T1`, `k = 4` Quaternion FIR, `3:1` `1D` Cayley + `2D` Real Householder `128×512`, `0D` Q-GLU, CPU-resident `524K` Static Quaternionic Engram, Reversible `FP32` `SO(4)` mHC, Untied Born-Cayley `k = 4` head) directly via `build.zig.zon` with zero Python, zero core edits, enforced `zig fmt --check` (zero line-packing), and a hard **`<= 4,500` Zig LoC** complexity ceiling (currently **`4,492 / 4,500` LoC**).

---

## Capabilities

- **Blackwell Native `MXFP8` Training Backend (`--precision mxfp8`, `sm_120a` / `sm_100a`):**
  - Implements the empirically locked per-component precision floor & fused kernel stack for `qhn v0.3.0` — **12 pure-Zig `sm_120a` PTX kernels, all `0` stack frames and `0` register spills** (`ptxas -arch=sm_120a -O3 -v`):
    - **Trunk Linear Projections (`W_in`, `W_out`, `W_gu`, `W_down` — 100% of trunk GEMMs, `352` GEMMs/tile at `T1`):** `cuBLASLt` `VEC32_UE8M0` `E4M3 × E4M3` (`36.1 ms/tile` vs `115.4 ms/tile` `BF16`, `3.2×` GEMM speedup) with `quant_mxfp8_bf16` (`21` regs, `2,112 B` smem), single-read dual-layout `quant_mxfp8_dual_bf16` (`26` regs, `2,112 B` smem), and once-per-step cached `W_N + W_T` weights.
    - **Register-Fused Forward Activation Quantization (`-96` quant launches/tile at `T1`):** `qfir_fwd_mxfp8` (`63` regs, `0` barriers; fuses `k = 4` Quaternion FIR + `BF16 d_Xfir` + direct `E4M3+UE8M0/32` output for `W_in`), `mhc_post_pre_fwd_mxfp8` (`78` regs, `32 KiB` smem; fuses exact `FP32` `SO(4)` `d_X4` + `BF16 d_proj_all` + direct `E4M3+UE8M0/32` output for `W_gu`), and `qglu_fwd_mxfp8` (`24` regs, `0` barriers; skips `d_ff_h` write and emits direct `E4M3+UE8M0/32` output for `W_down`).
    - **Exact-`FP32` Reversal + `BF16` Residual/FIR Backward:** `qfir_bwd_bf16` (`79` regs), `mhc_top_bwd_bf16` (`44` regs), `mhc_pre_post_bwd_bf16` (`120` regs, `256 B` smem; exact `FP32` `d_X4` reversal with `BF16` `d_proj_all`/`d_dX4`/`d_dXn`, cutting `mHC` backward from `27.02 → 19.01 ms/tile` at `1,508 GB/s` GDDR7 and saving `1.00 GiB` VRAM), and `mhc_pre0_embed_bwd_bf16` (`47` regs, `256 B` smem).
    - **Persistent RTRL Traces:** `64×128` double-buffered Tensor-Core `MXFP8` `Z_1D` (`rtrl_q1d_fused_update_mxfp8`, `128` regs, `33,024 B` smem; `-768 MiB` at `T1 B=8`) + canonical `BF16` real `Z_2D`.
    - **`Resolvent Muon` + Zero-Extra-VRAM Weight Cache Aliasing:** in-place `BF16` Nesterov matrix momentum `m` (`muon_nesterov_sq_bf16` `32` regs, `muon_norm_to_f16_bf16` `30` regs) stored in the lower half of `opt.d_m_f32`; the `1.74 GiB` `W_N + W_T` `MXFP8` weight cache (`d_w_pool`) **aliases the unused upper half of `opt.d_m_f32`** (`0` extra `cuMemAlloc`), paired with locked `FP16` `PE-3+1` (`~121 ms/step`) and lossless `BF16`/`FP32` untied Born-Cayley `k = 4` head (`E`, `W_head`, `b_out`) + `W_sq`/`W_so` Engram projections.
    - **Split `FB + Muon` CUDA Graphs + Overlapped `524K` CPU Engram:** `graph_fb` + `graph_muon` (capture gated on `local_step >= 2` for deterministic resume) overlap host-side Static Quaternionic Engram (`copy_stream` async PCIe DMA + multi-threaded CSR sparse RMSProp) behind GPU `Muon` (`0.4–0.5%` wall overhead over pure GPU graph execution).
  - **Measured RTX 5090 (`sm_120a`, `450 W` cap, `ReleaseFast`) on Canonical `T1` (`3B E1B`, `2048×L32×M512`, `3,088,647,424` params = `941.2M` dense + `2.15B` CPU Engram):**

    | Precision | Shape `(B, C, K)` | Step Bytes | `ms/step` | Throughput | `FB/tile` | `Muon` | GPU VRAM |
    | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
    | `BF16` | `B=8 C=512 K=1` | `4,096 B` | `317.50` | `12.90 kB/s` (`1.11 GB/d`) | `197.19 ms` | `118.75 ms` | `28,018 MiB` |
    | `MXFP8` | `B=8 C=512 K=1` | `4,096 B` | `242.35` | `16.90 kB/s` (`1.46 GB/d`, `+31.0%`) | `123.28 ms` | `118.02 ms` | `26,382 MiB` |
    | `BF16` | `B=8 C=512 K=8` | `32,768 B` | `1726.75` | `18.98 kB/s` (`1.64 GB/d`) | `199.89 ms` | `121.61 ms` | `28,046 MiB` |
    | **`MXFP8`** | **`B=8 C=512 K=8` (recommended)** | **`32,768 B`** | **`1112.01`** | **`29.47 kB/s` (`2.55 GB/d`, `+55.3%`)** | **`123.36 ms`** | **`121.11 ms`** | **`26,426 MiB` (`-1.58 GiB`)** |
    | `MXFP8` | `B=8 C=512 K=16` | `65,536 B` | `2109.38` | `31.07 kB/s` (`2.68 GB/d`) | `123.56 ms` | `121.64 ms` | `26,984 MiB` |
    | `BF16` | `B=10 C=512 K=8` | `40,960 B` | `2103.12` | `19.48 kB/s` (`1.68 GB/d`) | `246.35 ms` | `125.46 ms` | `31,570 MiB` |
    | `MXFP8` | `B=10 C=512 K=8` | `40,960 B` | `1344.09` | `30.47 kB/s` (`2.63 GB/d`, `+56.4%`) | `151.94 ms` | `123.42 ms` | `29,472 MiB` (`-2.05 GiB`) |
    | **`MXFP8`** | **`B=10 C=512 K=16` (peak)** | **`81,920 B`** | **`2566.38`** | **`31.92 kB/s` (`2.76 GB/d`)** | **`152.00 ms`** | **`123.79 ms`** | **`30,114 MiB`** |
    | `MXFP8` | `B=6 C=512 K=8` (`24 GiB` GPU) | `24,576 B` | `884.10` | `27.80 kB/s` (`2.40 GB/d`) | `94.67 ms` | `124.29 ms` | `23,472 MiB` |
    | `BF16` | `B=4 C=512 K=16` (`24 GiB` GPU) | `32,768 B` | `1854.50` | `17.67 kB/s` (`1.53 GB/d`) | `107.75 ms` | `126.44 ms` | `21,462 MiB` |
    | `MXFP8` | `B=4 C=512 K=16` (`24 GiB` GPU) | `32,768 B` | `1190.02` | `27.54 kB/s` (`2.38 GB/d`, `+55.9%`) | `66.37 ms` | `124.80 ms` | `20,736 MiB` (`-726 MiB`) |

  - **Paired 1,000-Step Multi-Domain Convergence & Resume Parity (`512×L16×M128`, `96.8M` params, `B=16 C=256 K=1`, held-out prose + code):**
    - Step `500` val BPB: `MXFP8 = 2.4525` (`prose=2.5983`, `code=2.3067`) vs `BF16 = 2.4536` (`prose=2.5925`, `code=2.3147`, **`-0.0011 BPB`**).
    - Step `1000` val BPB: `MXFP8 = 2.2056` (`prose=2.3523`, `code=2.0588`) vs `BF16 = 2.2009` (`prose=2.3521`, `code=2.0497`, **`+0.0047 BPB`**, `+0.0002` prose), at `293.7 kB/s` vs `250.4 kB/s` (`+17.3%`).
    - Multi-tile `K=2` GPU suite (`512×L4×M256` `MXFP8` / `64×L4×M16` `BF16` + crash recovery): `4step_update_cos = 0.95835` (`BF16` vs `MXFP8`) and `.qstate` v3 save/resume max parameter diff `< 1e-6` (`9.65e-7`).
  - Auto-disables cleanly on pure CPU (`-Dcuda=false`) and Ampere (`-Dgpu-arch=sm_86`) builds with zero `cuBLASLt` dependency.
- **Pure-Zig Streaming Corpus Packer (`qhn-train pack`):**
  - Natively reads **Apache Parquet** (`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`; `DATA_PAGE` v1/v2; `PLAIN`, `RLE_DICTIONARY`, `DELTA_LENGTH_BYTE_ARRAY`), **JSONL** (plain, `.gz`, `.zst`), and raw UTF-8 text — **zero Python, zero external libraries**.
  - Writes contiguous `<prefix>.bin` + `<prefix>.idx` (`"QHNIDX01"` + `(n_docs + 1) * u64` little-endian offsets) with UTF-8 validation, minimum-length filtering, exact Wyhash deduplication, and `--max-bytes` capping.
- **Multi-Domain Positional Blender (`src/corpus.zig`):**
  - Streams `10 GB`–`100+ GB` corpora via positional `pread` (`< 4 MB` RAM) with weighted domain mixtures and exact document-boundary lane resets (`mod.resetLane`) or continuous `--pack-docs` packing.
- **Power-Loss-Safe Continual Checkpointing (`src/state.zig`):**
  - `fsync` + parent-dir-synced atomic step-first `.safetensors` + `.qstate` (`"QHNST001"` **v3**) checkpoints capturing live `1D`/`2D` `H_t`, `k = 4` FIR carries, host `CpuEngram` rolling `6`-byte windows and sparse `vs_f32` RMSProp state, `Z_1D` (`BF16` or `MXFP8` `E4M3+UE8M0`), real `Z_2D` (`BF16`), full `v0.3.0` dual `E + W_head` `Resolvent Muon` moments (`BF16` matrix momentum under `--precision mxfp8` saves `1.79 GB` on disk at `T1`), `opt_step`, `total_bytes`, RNG state, 64-bit corpus fingerprint, and per-lane cursors.
  - Streams GPU ↔ disk in `16 MB` chunks, enforces strict `(opt_step, B, precision, corpus_hash, file_size)` validation on `--resume` (auto-recovering the highest intact `step_*` pair if `latest` is split-brain), supports `--keep-last N` rotation, and handles `SIGINT`/`SIGTERM` with atomic final flush.
- **Multi-Domain Validation, `4:1` Dyadic Expansion & Model Merging (`src/eval.zig`, `src/loop.zig`):**
  - Zero-contamination `--val-every` with automatic `best.safetensors` tracking, `metrics.jsonl`, `4:1` `expand`, and linear/`SLERP` `merge`.

---

## Quick Start

```bash
# Build (auto-enables Blackwell MXFP8 on sm_120a/sm_100a; use -Dgpu-arch=sm_86 or -Dcuda=false otherwise)
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast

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

## Architecture & LoC Budget (`4,492 / 4,500` `zig fmt` LoC)

| File | Responsibility |
|---|---|
| `build.zig` / `build.zig.zon` | Imports pinned `qhn` (`v0.3.0` / `8c637ec`), auto-enables `mxfp8.cubin` + `cuBLASLt` on Blackwell |
| `src/ptx.zig` | Reusable `sm_120a` NVPTX intrinsics, `E4M3`/`UE8M0`/`BF16`/`FP16` packing, `BF16` MMA, warp reductions |
| `src/mxfp8_kernels.zig` | 12 pure-Zig `sm_120a` PTX kernels (`0` spills): `quant_mxfp8_*`, `qfir_*`, `mhc_*`, `qglu_fwd_mxfp8`, `rtrl_q1d_fused_update_mxfp8`, `muon_*_bf16` |
| `src/mxfp8.zig` | `cuBLASLt VEC32_UE8M0` trunk GEMMs + aliased `d_w_pool` + `BF16` `mHC`/`Muon-m` + `MXFP8` `Z_1D` + split CUDA Graphs (`graph_fb` + `graph_muon`) overlapping `CpuEngram` |
| `src/pack.zig` | Pure-Zig Parquet (`UNCOMPRESSED`/`SNAPPY`/`GZIP`/`ZSTD`) & JSONL/text → `bin+idx` packer |
| `src/corpus.zig` | Multi-domain weighted positional `bin+idx` streamer + deterministic lane cursors |
| `src/state.zig` | Atomic `.safetensors` + chunked `.qstate` v3 (`BF16`/`MXFP8`, `CpuEngram` `win_slots` + `vs_f32`) + rotation ring |
| `src/eval.zig` | Multi-domain CPU/GPU validation + linear & `SLERP` checkpoint merging |
| `src/loop.zig` | Continual training loop, `SIGINT`/`SIGTERM` atomic flush, `metrics.jsonl` |
| `src/main.zig` / `src/root.zig` | CLI (`pack`, `train`, `eval`, `expand`, `merge`, `info`) + unit, multi-tile `MXFP8`, & crash-recovery parity tests |

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
