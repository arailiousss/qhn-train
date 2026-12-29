# `qhn-train` — Production Continual Pretraining & Quantized Training for QHN

[![CI](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml/badge.svg)](https://github.com/arailiousss/qhn-train/actions/workflows/ci.yml)

**Pure-Zig production continual pretraining & Blackwell `MXFP8` training harness for [`quaternion-householder-network`](https://github.com/arailiousss/quaternion-householder-network).**  
Imports canonical lossless `qhn` (`v0.3.1`: `3.09B E1B` `T1`, `k = 4` Quaternion FIR, `3:1` `1D` Cayley + `2D` Real Householder `128×512`, `0D` Q-GLU, CPU-resident `524K` Static + `1,024`-row `H100` Dynamic Episodic 4-way LRU Quaternionic Engram, Reversible `FP32` `SO(4)` mHC, Untied Born-Cayley `k = 4` head) directly via `build.zig.zon` with zero Python, zero core edits, enforced `zig fmt --check` (zero line-packing), and a hard **`<= 4,500` Zig LoC** complexity ceiling (currently **`4,500 / 4,500` LoC**).

---

## Capabilities

- **Blackwell Native `MXFP8` Training Backend (`--precision mxfp8`, `sm_120a` / `sm_100a`):**
  - Implements the empirically locked per-component precision floor & fused kernel stack for canonical `qhn` — **12 pure-Zig `sm_120a` PTX kernels, all `0` stack frames and `0` register spills** (`ptxas -arch=sm_120a -O3 -v`):
    - **Trunk Linear Projections (`W_in`, `W_out`, `W_gu`, `W_down` — 100% of trunk GEMMs, `352` GEMMs/tile at `T1`):** `cuBLASLt` `VEC32_UE8M0` `E4M3 × E4M3` with `quant_mxfp8_bf16` (`21` regs, `2,112 B` smem), single-read dual-layout `quant_mxfp8_dual_bf16` (`26` regs, `2,112 B` smem), and once-per-step cached `W_N + W_T` weights.
    - **Register-Fused Forward Activation Quantization (`-96` quant launches/tile at `T1`):** `qfir_fwd_mxfp8` (`63` regs, `0` barriers; fuses `k = 4` Quaternion FIR + `BF16 d_Xfir` + direct `E4M3+UE8M0/32` output for `W_in`), `mhc_post_pre_fwd_mxfp8` (`78` regs, `32 KiB` smem; fuses exact `FP32` `SO(4)` `d_X4` + `BF16 d_proj_all` + direct `E4M3+UE8M0/32` output for `W_gu`), and `qglu_fwd_mxfp8` (`24` regs, `0` barriers; skips `d_ff_h` write and emits direct `E4M3+UE8M0/32` output for `W_down`).
    - **Exact-`FP32` Reversal + `BF16` Residual/FIR Backward:** `qfir_bwd_bf16` (`79` regs), `mhc_top_bwd_bf16` (`44` regs), `mhc_pre_post_bwd_bf16` (`120` regs, `256 B` smem; exact `FP32` `d_X4` reversal with `BF16` `d_proj_all`/`d_dX4`/`d_dXn`, saving `1.00 GiB` VRAM), and `mhc_pre0_embed_bwd_bf16` (`47` regs, `256 B` smem).
    - **Persistent RTRL Traces:** `64×128` double-buffered Tensor-Core `MXFP8` `Z_1D` (`rtrl_q1d_fused_update_mxfp8`, `128` regs, `33,024 B` smem; `-768 MiB` at `T1 B=8`) + canonical `BF16` real `Z_2D`.
    - **`Resolvent Muon` + Zero-Extra-VRAM Weight Cache Aliasing:** in-place `BF16` Nesterov matrix momentum `m` (`muon_nesterov_sq_bf16` `32` regs, `muon_norm_to_f16_bf16` `30` regs) stored in the lower half of `opt.d_m_f32`; the `1.74 GiB` `W_N + W_T` `MXFP8` weight cache (`d_w_pool`) **aliases the unused upper half of `opt.d_m_f32`** (`0` extra `cuMemAlloc`), paired with locked `FP16` `PE-3+1` and lossless `BF16`/`FP32` untied Born-Cayley `k = 4` head (`E`, `W_head`, `b_out`) + `W_sq`/`W_so` Engram projections.
    - **Split `FB + Muon` CUDA Graphs + Overlapped Static+Episodic CPU Engram (`H100`):** `graph_fb` + `graph_muon` (capture gated on `local_step >= 2` for deterministic resume) overlap host-side Static (`524,288` rows/block) + Dynamic Episodic (`1,024` rows/block + per-lane `4.25 MiB` 4-way LRU exact-tag suffix cache `N ∈ {3,4,6,8}`) Quaternionic Engram (`copy_stream` async PCIe DMA + multi-threaded CSR sparse RMSProp) behind GPU `Muon` (`0 B` extra GPU VRAM, `+0.7%` end-to-end wall-clock over static-only `v0.3.0`).
  - **Measured RTX 5090 (`sm_120a`, `450 W` cap, `ReleaseFast`, `--pack-docs`, end-to-end wall-clock) on Canonical `T1` (`3.09B E1B` + `H100`, `2048×L32×M512`, `3,092,841,728` params = `941.2M` dense + `2.15B` CPU Engram in `8.02 GiB` RAM + `4.25 MiB/lane` CPU cache):**

    | Precision | Shape `(B, C, K)` | Step Bytes | `ms/step` | Throughput (`KiB/s`, `1024 B`) | Daily Volume | GPU VRAM |
    | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
    | `BF16` | `B=8 C=512 K=1` | `4,096 B` | `320.00` | `12.51 KiB/s` | `1.11 GB/d` | `28,036 MiB` |
    | `MXFP8` | `B=8 C=512 K=1` | `4,096 B` | `242.50` | `16.45 KiB/s` (`+31.5%`) | `1.46 GB/d` | `26,400 MiB` |
    | `BF16` | `B=8 C=512 K=8` | `32,768 B` | `1,735.00` | `18.43 KiB/s` | `1.63 GB/d` | `28,054 MiB` |
    | **`MXFP8`** | **`B=8 C=512 K=8` (recommended)** | **`32,768 B`** | **`1,120.00`** | **`28.57 KiB/s` (`+55.0%`)** | **`2.53 GB/d`** | **`26,436 MiB` (`-1.58 GiB`)** |
    | `MXFP8` | `B=8 C=512 K=16` | `65,536 B` | `2,135.00` | `29.94 KiB/s` | `2.65 GB/d` | `26,994 MiB` |
    | `BF16` | `B=10 C=512 K=8` | `40,960 B` | `2,115.00` | `18.90 KiB/s` | `1.67 GB/d` | `31,512 MiB` |
    | `MXFP8` | `B=10 C=512 K=8` | `40,960 B` | `1,355.00` | `29.54 KiB/s` (`+56.3%`) | `2.61 GB/d` | `29,436 MiB` (`-2.03 GiB`) |
    | **`MXFP8`** | **`B=10 C=512 K=16` (peak)** | **`81,920 B`** | **`2,615.00`** | **`30.58 KiB/s`** | **`2.71 GB/d`** | **`30,122 MiB`** |
    | `MXFP8` | `B=6 C=512 K=8` (`24 GiB` GPU) | `24,576 B` | `890.00` | `26.95 KiB/s` | `2.38 GB/d` | `23,436 MiB` |
    | `BF16` | `B=4 C=512 K=16` (`24 GiB` GPU) | `32,768 B` | `1,860.00` | `17.22 KiB/s` | `1.52 GB/d` | `21,416 MiB` |
    | `MXFP8` | `B=4 C=512 K=16` (`24 GiB` GPU) | `32,768 B` | `1,195.00` | `26.78 KiB/s` (`+55.5%`) | `2.37 GB/d` | `20,736 MiB` (`-680 MiB`) |

  - **Paired 1,000-Step 4-Domain Convergence & Resume Parity (`512×L16×M128`, `97,329,920` params, `B=16 C=256 K=1`, held-out `prose`, `science`, `code`, `qa_long`):**
    - Step `500` val BPB: `MXFP8 = 2.2459` (`prose=2.2749`, `science=1.8060`, `code=2.2645`, `qa_long=2.6381`) vs `BF16 = 2.2461` (`prose=2.2728`, `science=1.8173`, `code=2.2561`, `qa_long=2.6382`, **`-0.0002 BPB`**), at `265.4 KiB/s` vs `227.8 KiB/s` (`+16.5%`).
    - Step `1000` val BPB: `MXFP8 = 2.0642` (`prose=2.0681`, `science=1.6434`, `code=2.1595`, `qa_long=2.3860`) vs `BF16 = 2.0675` (`prose=2.0651`, `science=1.6506`, `code=2.1635`, `qa_long=2.3908`, **`-0.0033 BPB`**).
    - Multi-tile `K=2` GPU suite (`512×L4×M256` `MXFP8` / `64×L4×M16` `BF16` + crash recovery): `4step_update_cos = 0.9586` (`BF16` vs `MXFP8`) and `.qstate` **v4** (full `EpisodicCache` + `wlens` + `vs_f32`) save/resume parity (`resume_cos = 1.00000`, `max_diff = 1.49e-8–1.23e-7` bit-exact, or `resume_cos = 0.99791` / `1.96e-3` across single-block `UE8M0` atomic-tie flips; strict `< 1e-5` on `BF16` + crash-recovery).
  - Auto-disables cleanly on pure CPU (`-Dcuda=false`) and Ampere (`-Dgpu-arch=sm_86`) builds with zero `cuBLASLt` dependency.
- **Pure-Zig Streaming Corpus Packer (`qhn-train pack`):**
  - Natively reads **Apache Parquet** (`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`; `DATA_PAGE` v1/v2; `PLAIN`, `RLE_DICTIONARY`, `DELTA_LENGTH_BYTE_ARRAY`), **JSONL** (plain, `.gz`, `.zst`), and raw UTF-8 text — **zero Python, zero external libraries**.
  - Writes contiguous `<prefix>.bin` + `<prefix>.idx` (`"QHNIDX01"` + `(n_docs + 1) * u64` little-endian offsets) with UTF-8 validation, minimum-length filtering, exact Wyhash deduplication, and `--max-bytes` capping.
- **Multi-Domain Positional Blender (`src/corpus.zig`):**
  - Streams `10 GB`–`100+ GB` corpora via positional `pread` (`< 4 MB` RAM) with weighted domain mixtures and exact document-boundary lane resets (`mod.resetLane`, resetting GPU state + `O(1)` epoch-16 `EpisodicCache`) or continuous `--pack-docs` packing.
- **Power-Loss-Safe Continual Checkpointing (`src/state.zig`):**
  - `fsync` + parent-dir-synced atomic step-first `.safetensors` + `.qstate` (`"QHNST001"` **v4**) checkpoints capturing live `1D`/`2D` `H_t`, `k = 4` FIR carries, host `CpuEngram` `8`-byte rolling windows (`wins`, `wlens`), per-lane `4.25 MiB` `EpisodicCache` (`epoch` + `557,056` `u64` LRU slots) and sparse `vs_f32` (`sTotalRows = s_rows + 1,024`) RMSProp state, `Z_1D` (`BF16` or `MXFP8` `E4M3+UE8M0`), real `Z_2D` (`BF16`), full dual `E + W_head` `Resolvent Muon` moments (`BF16` matrix momentum under `--precision mxfp8` keeps `T1 B=8` `.qstate` v4 at `~2.8 GiB`), `opt_step`, `total_bytes`, RNG state, 64-bit corpus fingerprint, and per-lane cursors.
  - Streams GPU ↔ disk in `16 MB` chunks, enforces strict `(opt_step, B, precision, corpus_hash, file_size)` validation on `--resume` (auto-recovering the highest intact `step_*` pair if `latest` is split-brain), supports `--keep-last N` rotation and `--new-corpus` wave switching, and handles `SIGINT`/`SIGTERM` with atomic final flush.
- **Zero-Overhead Live Mechanistic Telemetry, Validation, `4:1` Expansion & Merging (`src/eval.zig`, `src/loop.zig`):**
  - Piggybacks on `--log-every`'s already-synced GPU state (`< 2 ms`, `0` extra kernels, `0` allocs) to log `metrics.jsonl` fields covering dense vs. Engram gradient norms (`gnorm_d`, `gnorm_e`), Static+Episodic Engram hit uniqueness/fill/RMS (`eng_uniq`, `eng_fill`, `eng_v_rms`), `k = 4` FIR tap norms & imaginary energy (`fir_c`, `fir_im`), `SO(4)` mHC rotation/post-gain/entropy (`so4_deg`, `hpost`, `hpre_ent`), `1D`/`2D` gate/state norms (`mu_1d`, `q1d_im`, `al_2d`, `st1d_rms`, `st1d_im`, `st2d_rms`), `E`/`W_head` cosine & RMS (`eh_cos`, `e_rms`, `wh_rms`, `bout_std`), per-byte BPB quantiles (`bpb_p50/p90/p99/max`), and intra-step `tile_gain`.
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

## Architecture & LoC Budget (`4,500 / 4,500` `zig fmt` LoC)

| File | Responsibility |
|---|---|
| `build.zig` / `build.zig.zon` | Imports pinned `qhn` (`v0.3.1`), auto-enables `mxfp8.cubin` + `cuBLASLt` on Blackwell |
| `src/ptx.zig` | Reusable `sm_120a` NVPTX intrinsics, `E4M3`/`UE8M0`/`BF16`/`FP16` packing, `BF16` MMA, warp reductions |
| `src/mxfp8_kernels.zig` | 12 pure-Zig `sm_120a` PTX kernels (`0` spills): `quant_mxfp8_*`, `qfir_*`, `mhc_*`, `qglu_fwd_mxfp8`, `rtrl_q1d_fused_update_mxfp8`, `muon_*_bf16` |
| `src/mxfp8.zig` | `cuBLASLt VEC32_UE8M0` trunk GEMMs + aliased `d_w_pool` + `BF16` `mHC`/`Muon-m` + `MXFP8` `Z_1D` + split CUDA Graphs (`graph_fb` + `graph_muon`) overlapping Static+Episodic `CpuEngram` |
| `src/pack.zig` | Pure-Zig Parquet (`UNCOMPRESSED`/`SNAPPY`/`GZIP`/`ZSTD`) & JSONL/text → `bin+idx` packer |
| `src/corpus.zig` | Multi-domain weighted positional `bin+idx` streamer + deterministic lane cursors |
| `src/state.zig` | Atomic `.safetensors` + chunked `.qstate` v4 (`BF16`/`MXFP8`, `CpuEngram` `wins`/`wlens`/`EpisodicCache` + `vs_f32`) + rotation ring |
| `src/eval.zig` | Multi-domain CPU/GPU validation, zero-overhead live mechanistic telemetry (`probeLive`), + linear & `SLERP` merging |
| `src/loop.zig` | Continual training loop, `SIGINT`/`SIGTERM` atomic flush, rich `metrics.jsonl` |
| `src/main.zig` / `src/root.zig` | CLI (`pack`, `train`, `eval`, `expand`, `merge`, `info`) + unit, multi-tile `MXFP8`, & crash-recovery parity tests |

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
