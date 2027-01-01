# `qhn-train` — Production Continual Pretraining & Quantized Training for QHN

[![CI](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml/badge.svg)](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml)

**Pure-Zig production continual pretraining & Blackwell `MXFP8` training harness for [`quaternion-householder-network`](https://github.com/arailiousss/quaternion-householder-network).**  
Imports canonical lossless `qhn` (`v0.4.0`: `3.091B E1B` `T1`, `k = 4` Quaternion FIR, Fractal `3:1` Period-16 `1D` Cayley + `L2D` `SKR2K` `SO(m_h)` Real Householder `128×512` + chunked `O(C)` `Q2D` Gated Quadratic KV Bank, `0D` Q-GLU, CPU-resident `524K` Static + `1,024`-row `H100` Dynamic Episodic 4-way LRU Quaternionic Engram, Reversible `FP32` `SO(4)` mHC, Untied Born-Cayley `k = 4` head) directly via `build.zig.zon` with zero Python, zero core edits, enforced `zig fmt --check` (zero line-packing), and a hard **`<= 4,500` Zig LoC** complexity ceiling (currently **`4,487 / 4,500` LoC**).

---

## Capabilities

- **Blackwell Native `MXFP8` Training Backend (`--precision mxfp8`, `sm_120a` / `sm_100a`):**
  - Implements the empirically locked per-component precision floor & fused kernel stack for canonical `qhn` — **15 pure-Zig `sm_120a` PTX kernels, all `0` stack frames and `0` register spills** (`ptxas -arch=sm_120a -O3 -v`):
    - **Trunk Linear Projections (`W_in` [`1D`/`L2D`/`Q2D`], `W_out`, `W_gu`, `W_down` — 100% of trunk GEMMs, `352` GEMMs/tile at `T1`):** `cuBLASLt` `VEC32_UE8M0` `E4M3 × E4M3` with `quant_mxfp8_bf16` (`21` regs, `2,112 B` smem), single-read dual-layout `quant_mxfp8_dual_bf16` (`26` regs, `2,112 B` smem), forward-cached transposed `d_Y^T` `E4M3+UE8M0` (`-248 MiB`, `-32` backward `quantMat` launches/tile), and once-per-step cached `W_N + W_T` weights (paired with `BF16` `d_UG_1d` `1D` Cayley pre-activations via `8`-warp `quat_1d_fwd_bf16` `72` regs / `quat_1d_bwd_bf16` `128` regs [`-1.44 GiB` VRAM, `-57.5 GiB/step` DRAM], `WY_CHUNK = 16` `L2D` `SKR2K`, and chunked `O(C)` `Q2D` `q_c <= 128`).
    - **Register-Fused Forward & Backward Activation Quantization (`-192` quant/QGLU launches/tile at `T1`):** `qfir_fwd_mxfp8` (`63` regs, `0` barriers; fuses `k = 4` Quaternion FIR + `BF16 d_Xfir` + direct `E4M3+UE8M0/32` output for `W_in`), `mhc_post_pre_fwd_mxfp8` (`78` regs, `32 KiB` smem; fuses exact `FP32` `SO(4)` `d_X4` + `BF16 d_proj_all` + direct `E4M3+UE8M0/32` output for `W_gu`), `qglu_fwd_mxfp8` (`24` regs, `0` barriers; skips `d_ff_h` write and emits direct `E4M3+UE8M0/32` for `W_down`), and `qglu_bwd_mxfp8` (`40` regs, `2,112 B` smem; fuses Q-GLU backward + direct `H^T` + dual `dGU`/`dGU^T` `E4M3+UE8M0/32` emission, cutting `20.5 GiB/step` DRAM).
    - **Exact-`FP32` Reversal + `BF16` Residual/FIR Backward:** `qfir_bwd_bf16` (`79` regs, `32`-thread `pos_step=64`), `mhc_top_bwd_bf16` (`44` regs), `mhc_pre_post_bwd_bf16` (`120` regs, `256 B` smem; exact `FP32` `d_X4` reversal with `BF16` `d_proj_all`/`d_dX4`/`d_dXn`), and `mhc_pre0_embed_bwd_bf16` (`47` regs, `256 B` smem).
    - **Persistent RTRL Traces & Exact Memory Arenas:** `64×64×64` (`256`-thread, `3` CTAs/SM, `B`-parallel, `sm_z` aliased) double-buffered Tensor-Core `MXFP8` `Z_1D` (`rtrl_q1d_fused_update_mxfp8`, `78` regs, `32,768 B` smem; `-768 MiB` at `T1 B=8`) + canonical `BF16` real `Z_2D` (`L2D`) + `BF16` slot-input bank `X_q2d` (`Q2D`), paired with `KC`-exact `perm_arena`, `d_P_tmp`/`bwd_loop_mark` scratch reuse, and tight `work_arena` sizing (`-2.3` to `-3.2 GiB` VRAM vs `BF16`).
    - **`Resolvent Muon` + Zero-Extra-VRAM Weight Cache Aliasing:** in-place `BF16` Nesterov matrix momentum `m` (`muon_nesterov_sq_bf16` `32` regs, `muon_norm_to_f16_bf16` `30` regs) stored in the lower half of `opt.d_m_f32`; the `1.74 GiB` `W_N + W_T` `MXFP8` weight cache (`d_w_pool`) **aliases the unused upper half of `opt.d_m_f32`** (`0` extra `cuMemAlloc`), paired with locked `FP16` `PE-3+1` and lossless `BF16`/`FP32` untied Born-Cayley `k = 4` head (`E`, `W_head`, `b_out`) + `W_sq`/`W_so` Engram projections.
    - **Split `FB + Muon` CUDA Graphs + Overlapped Static+Episodic CPU Engram (`H100`):** `graph_fb` + `graph_muon` (capture gated on `local_step >= 2` for deterministic resume) overlap host-side Static (`524,288` rows/block) + Dynamic Episodic (`1,024` rows/block + per-lane `4.25 MiB` 4-way LRU exact-tag suffix cache `N ∈ {3,4,6,8}`) Quaternionic Engram (`copy_stream` async PCIe DMA + multi-threaded CSR sparse RMSProp) behind GPU `Muon` (`0 B` extra GPU VRAM).
  - **Measured RTX 5090 (`sm_120a`, `ReleaseFast`, `--pack-docs`, end-to-end wall-clock) on Canonical `T1 v0.4.0` (`3.091B E1B`, `2048×L32×M512`, `24:6:2` `1D:L2D:Q2D`, `3,090,744,576` params = `939.1M` dense + `2.15B` CPU Engram in `8.02 GiB` RAM + `4.25 MiB/lane` CPU cache):**

    | Precision | Shape `(B, C, K)` | Step Bytes | Throughput (`KiB/s`, `1024 B`) | Daily Volume | Peak GPU VRAM |
    | :--- | :--- | ---: | ---: | ---: | ---: |
    | `BF16` | `B=8 C=512 K=1` | `4,096 B` | `14.0 KiB/s` | `1.24 GB/d` | `26,421 MiB` |
    | `MXFP8` | `B=8 C=512 K=1` | `4,096 B` | `19.5 KiB/s` (`+39.3%`) | `1.73 GB/d` | `23,429 MiB` (`-2,992 MiB`) |
    | `BF16` | `B=8 C=512 K=8` | `32,768 B` | `19.7 KiB/s` | `1.74 GB/d` | `26,441 MiB` |
    | **`MXFP8`** | **`B=8 C=512 K=8` (`24 GiB` GPU)** | **`32,768 B`** | **`32.2 KiB/s` (`+63.5%`)** | **`2.85 GB/d`** | **`23,913 MiB` (`-2,528 MiB`)** |
    | `BF16` | `B=10 C=512 K=8` | `40,960 B` | `20.3 KiB/s` | `1.80 GB/d` | `29,575 MiB` |
    | **`MXFP8`** | **`B=10 C=512 K=8` (peak)** | **`40,960 B`** | **`33.9 KiB/s` (`+67.0%`)** | **`3.00 GB/d`** | **`26,413 MiB` (`-3,162 MiB`)** |
    | `MXFP8` | `B=10 C=512 K=16` | `81,920 B` | `33.9 KiB/s` | `3.00 GB/d` | `27,099 MiB` |
    | `MXFP8` | `B=12 C=512 K=8` (`32 GiB` max batch) | `49,152 B` | `32.9 KiB/s` | `2.91 GB/d` | `28,913 MiB` |
    | `MXFP8` | `B=12 C=512 K=16` (`96 KiB/step`) | `98,304 B` | `33.1 KiB/s` | `2.93 GB/d` | `29,727 MiB` |
    | `MXFP8` | `B=4 C=512 K=16` (`20 GiB` headroom) | `32,768 B` | `28.9 KiB/s` | `2.56 GB/d` | `19,217 MiB` |

  - **Fractal Period-16 (`L = 16`, `Q2D + L2D SKR2K + 1D + Engram`) `.qstate` v5 Resume & Parity Suite (`zig build test -Doptimize=ReleaseFast`, `7/7` PASS):**
    - `256×L16×M128` (`24.71M` params, `B=2 C=64 K=2`): `MXFP8` vs `BF16` `4step_update_cos = 0.909–0.910` and `.qstate` **v5** save/resume parity **`resume_max_diff = 4.80e-4, resume_cos = 0.99998`** (full `1D`/`L2D`/`Q2D` state + `Z_1D`/`Z_2D`/`X_q2d` RTRL + `EpisodicCache` + `vs_f32` + `BF16` Muon momentum); `512×L16×M128` 25-step convergence parity `Δ EMA = 0.0115 BPB` vs `BF16`; `64×L16×M32` `BF16` `.qstate` v5 resume & `64×L4×M16` split-brain crash recovery (`< 1e-5`).
  - Auto-disables cleanly on pure CPU (`-Dcuda=false`) and Ampere (`-Dgpu-arch=sm_86`) builds with zero `cuBLASLt` dependency.
- **Pure-Zig Streaming Corpus Packer (`qhn-train pack`):**
  - Natively reads **Apache Parquet** (`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`; `DATA_PAGE` v1/v2; `PLAIN`, `RLE_DICTIONARY`, `DELTA_LENGTH_BYTE_ARRAY`), **JSONL** (plain, `.gz`, `.zst`), and raw UTF-8 text — **zero Python, zero external libraries**.
  - Writes contiguous `<prefix>.bin` + `<prefix>.idx` (`"QHNIDX01"` + `(n_docs + 1) * u64` little-endian offsets) with UTF-8 validation, minimum-length filtering, exact Wyhash deduplication, and `--max-bytes` capping.
- **Multi-Domain Positional Blender (`src/corpus.zig`):**
  - Streams `10 GB`–`100+ GB` corpora via positional `pread` (`< 4 MB` RAM) with weighted domain mixtures and exact document-boundary lane resets (`mod.resetLane`, resetting GPU state + `O(1)` epoch-16 `EpisodicCache`) or continuous `--pack-docs` packing.
- **Power-Loss-Safe Continual Checkpointing (`src/state.zig`):**
  - `fsync` + parent-dir-synced atomic step-first `.safetensors` + `.qstate` (`"QHNST001"` **v5**) checkpoints capturing live `1D`/`L2D`/`Q2D` `H_t`, `k = 4` FIR carries, host `CpuEngram` `8`-byte rolling windows (`wins`, `wlens`), per-lane `4.25 MiB` `EpisodicCache` (`epoch` + `557,056` `u64` LRU slots) and sparse `vs_f32` (`sTotalRows = s_rows + 1,024`) RMSProp state, `Z_1D` (`BF16` or `MXFP8` `E4M3+UE8M0`), real `Z_2D` (`BF16`), `Q2D` slot-input `X_q2d` (`BF16`), full dual `E + W_head` `Resolvent Muon` moments (`BF16` matrix momentum under `--precision mxfp8`), `opt_step`, `total_bytes`, RNG state, 64-bit corpus fingerprint, and per-lane cursors.
  - Streams GPU ↔ disk in `16 MB` chunks, enforces strict `(opt_step, B, precision, corpus_hash, file_size)` validation on `--resume` (auto-recovering the highest intact `step_*` pair if `latest` is split-brain), supports `--keep-last N` rotation and `--new-corpus` wave switching, and handles `SIGINT`/`SIGTERM` with atomic final flush.
- **Zero-Overhead Live Mechanistic Telemetry, Validation, `4:1` Expansion & Merging (`src/eval.zig`, `src/loop.zig`):**
  - Piggybacks on `--log-every`'s already-synced GPU state (`< 2 ms`, `0` extra kernels, `0` allocs) to log `metrics.jsonl` fields covering dense vs. Engram gradient norms (`gnorm_d`, `gnorm_e`), Tier-1 Static (`eng_uniq`, `eng_fill`, `eng_v_rms`) & Tier-2 Episodic (`ep_hit`, `ep_fill`, `ep_v_rms`) Engram diagnostics, `k = 4` FIR tap norms & imaginary energy (`fir_c`, `fir_im`), `SO(4)` mHC rotation/post-gain/entropy (`so4_deg`, `hpost`, `hpre_ent`), `1D`/`L2D`/`Q2D` gate & state norms (`mu_1d`, `q1d_im`, `al_2d`, `q2_beta`, `st1d_rms`, `st1d_im`, `st2d_rms`, `stq2_rms`, `q2_eta_rms`, `q2_fill`), `E`/`W_head` cosine & RMS (`eh_cos`, `e_rms`, `wh_rms`, `bout_std`), per-byte BPB quantiles (`bpb_p50/p90/p99/max`), and intra-step `tile_gain`.
  - Zero-contamination multi-domain `--val-every` with automatic `best.safetensors` tracking, `4:1` `expand`, and linear/`SLERP` `merge`.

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

## Architecture & LoC Budget (`4,487 / 4,500` `zig fmt` LoC)

| File | Responsibility |
|---|---|
| `build.zig` / `build.zig.zon` | Imports pinned `qhn` (`v0.4.0`), auto-enables `mxfp8.cubin` + `cuBLASLt` on Blackwell |
| `src/ptx.zig` | Reusable `sm_120a` NVPTX intrinsics, `E4M3`/`UE8M0`/`BF16`/`FP16` packing, `BF16` MMA, warp reductions, 1D Cayley/readout algebra |
| `src/mxfp8_kernels.zig` | 15 pure-Zig `sm_120a` PTX kernels (`0` spills): `quant_mxfp8_*`, `qfir_*`, `mhc_*`, `qglu_{fwd,bwd}_mxfp8`, `rtrl_q1d_fused_update_mxfp8`, `quat_1d_{fwd,bwd}_bf16`, `muon_*_bf16` |
| `src/mxfp8.zig` | `cuBLASLt VEC32_UE8M0` trunk GEMMs (`1D` `BF16 UG` / `L2D SKR2K` / `Q2D`) + forward-cached `d_Y^T` `E4M3` + aliased `d_w_pool` + `BF16` `mHC`/`Muon-m` + `64×64×64` `MXFP8` `Z_1D` + `BF16` `Z_2D`/`X_q2d` + exact arenas + split CUDA Graphs (`graph_fb` + `graph_muon`) overlapping Static+Episodic `CpuEngram` |
| `src/pack.zig` | Pure-Zig Parquet (`UNCOMPRESSED`/`SNAPPY`/`GZIP`/`ZSTD`) & JSONL/text → `bin+idx` packer |
| `src/corpus.zig` | Multi-domain weighted positional `bin+idx` streamer + deterministic lane cursors |
| `src/state.zig` | Atomic `.safetensors` + chunked `.qstate` v5 (`BF16`/`MXFP8`, `1D`/`L2D`/`Q2D` `H_t` + `Z_1D`/`Z_2D`/`X_q2d`, `CpuEngram` `wins`/`wlens`/`EpisodicCache` + `vs_f32`) + rotation ring |
| `src/eval.zig` | Multi-domain CPU/GPU validation, zero-overhead live mechanistic telemetry (`probeLive`, incl. `Q2D` & Tier-2 Episodic), + linear & `SLERP` merging |
| `src/loop.zig` | Continual training loop, `SIGINT`/`SIGTERM` atomic flush, rich `metrics.jsonl` |
| `src/main.zig` / `src/root.zig` | CLI (`pack`, `train`, `eval`, `expand`, `merge`, `info`) + unit, `L = 16` `Q2D` `MXFP8`/`BF16` `.qstate` v5, & crash-recovery parity tests |

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
