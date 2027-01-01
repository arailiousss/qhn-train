//! Pure-Zig Blackwell Native MXFP8 (`sm_120a` / `sm_100a`) PTX Kernels (`src/mxfp8_kernels.zig`).
//!   1. `quant_mxfp8_bf16` / `quant_mxfp8_dual_bf16`: vectorized `E4M3` + swizzled `UE8M0`/32 quantizers.
//!   2. `qglu_fwd_mxfp8`, `qfir_fwd_mxfp8`, `qfir_bwd_bf16`: register-fused forward `E4M3` emission + `BF16` FIR backward.
//!   3. `mhc_{post_pre_fwd_mxfp8,top_bwd_bf16,pre_post_bwd_bf16,pre0_embed_bwd_bf16}`: exact `FP32` `X4` reversal with `BF16` `d_proj`/`d_dX4`/`d_dXn` & fused `E4M3` output.
//!   4. `rtrl_q1d_fused_update_mxfp8` + `quat_1d_{fwd,bwd}_bf16`: `64x64x64` (`3` CTA/SM) `MXFP8` `Z_1D` RTRL & `8`-warp `BF16 UG` 1D Cayley.
//!   5. `muon_{nesterov_sq,norm_to_f16}_bf16`: in-place `BF16` matrix momentum (`-50%` DRAM).

const ptx = @import("ptx.zig");
const Quat = ptx.Quat;
const zq = Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };

var sm_tr_buf: [32 * 33]u16 align(128) addrspace(.shared) = undefined;
var sm_rtrl1d_buf: [16384]u16 align(128) addrspace(.shared) = undefined;
var sm_muon_sq: [8]f32 align(128) addrspace(.shared) = undefined;
var sm_hc_red: [4 * 16]f32 align(16) addrspace(.shared) = undefined;
var sm_mhc_u: [4 * 2048]f32 align(16) addrspace(.shared) = undefined;
var sm_q1d: [8 * 2 * 4 * 32]f32 align(16) addrspace(.shared) = undefined;

inline fn emitMxfp8Quad(active: bool, v0: f32, v1: f32, v2: f32, v3: f32, dst_ptr: u64, dst_sf: [*]addrspace(.global) u8, r_out: u32, kb: u32, n_tiles_k: u32, K_pad: u32, k_idx: u32, sub: u32) void {
    const mx = ptx.grp8MaxF32(if (active) @max(@max(@abs(v0), @abs(v1)), @max(@abs(v2), @abs(v3))) else 0.0);
    if (!active) return;
    const sf: u8 = if (mx > 1.0e-30) ptx.cvtUe8m0Rp(mx * (1.0 / 448.0)) else 127;
    const inv_s = ptx.ue8m0ToInvF32(sf);
    ptx.stGlobalU32(dst_ptr + @as(u64, r_out) * @as(u64, K_pad) + @as(u64, k_idx), ptx.packE4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s));
    if (sub == 0) dst_sf[ptx.sfSwizzleOffset(r_out, kb, n_tiles_k)] = sf;
}

inline fn emitTransposedTile(p0: u32, p1: u32, r_loc: u32, sub: u32, out_row: u32, out_limit: u32, kb: u32, n_tiles_k: u32, k_pad: u32, k_blk: u32, dst_e4: u64, dst_sf: [*]addrspace(.global) u8) void {
    const sm_tr = ptx.smemPtrU32(&sm_tr_buf);
    const sm_w = sm_tr + (r_loc * 33 + sub * 4) * 2;
    inline for (.{ @as(u16, @truncate(p0)), @as(u16, @truncate(p0 >> 16)), @as(u16, @truncate(p1)), @as(u16, @truncate(p1 >> 16)) }, 0..) |v, j| ptx.stShared(u16, sm_w + @as(u32, @intCast(j)) * 2, v);
    ptx.barSync();
    const k0 = sub * 4;
    var tv: [4]f32 = @splat(0.0);
    if (out_row < out_limit) inline for (0..4) |j| {
        tv[j] = ptx.bf16BitsToF32(ptx.ldShared(u16, sm_tr + ((k0 + @as(u32, @intCast(j))) * 33 + r_loc) * 2));
    };
    emitMxfp8Quad(out_row < out_limit, tv[0], tv[1], tv[2], tv[3], dst_e4, dst_sf, out_row, kb, n_tiles_k, k_pad, k_blk + k0, sub);
}

export fn quant_mxfp8_bf16(noalias src_bf16: [*]addrspace(.global) const u16, is_trans: u32, noalias dst_e4m3: [*]addrspace(.global) u8, noalias dst_sf: [*]addrspace(.global) u8, Rows: u32, K: u32, K_pad: u32) callconv(.nvptx_kernel) void {
    const tid, const kb, const k_blocks = .{ ptx.tidX(), ptx.ctaidX(), K_pad >> 5 };
    if (kb >= k_blocks) return;
    const n_tiles_k, const k_blk, const r_loc, const sub, const r_blk = .{ (k_blocks + 3) >> 2, kb << 5, tid >> 3, tid & 7, ptx.ctaidY() * 32 };
    const r_out, const dst_ptr: u64 = .{ r_blk + r_loc, @intFromPtr(dst_e4m3) };

    if (is_trans == 0) {
        const k_idx = k_blk + sub * 4;
        var p = [2]u32{ 0, 0 };
        if (r_out < Rows and k_idx < K) p = ptx.ldGlobalV2U32Mode(false, @intFromPtr(src_bf16) + (@as(u64, r_out) * @as(u64, K) + @as(u64, k_idx)) * 2);
        const a, const b = .{ ptx.unpackBf16x2(p[0]), ptx.unpackBf16x2(p[1]) };
        emitMxfp8Quad(r_out < Rows, a[0], a[1], b[0], b[1], dst_ptr, dst_sf, r_out, kb, n_tiles_k, K_pad, k_idx, sub);
    } else {
        var p = [2]u32{ 0, 0 };
        if (k_blk + r_loc < K and r_blk + sub * 4 < Rows) p = ptx.ldGlobalV2U32Mode(false, @intFromPtr(src_bf16) + (@as(u64, k_blk + r_loc) * @as(u64, Rows) + @as(u64, r_blk + sub * 4)) * 2);
        emitTransposedTile(p[0], p[1], r_loc, sub, r_out, Rows, kb, n_tiles_k, K_pad, k_blk, dst_ptr, dst_sf);
    }
}

export fn quant_mxfp8_dual_bf16(noalias src_bf16: [*]addrspace(.global) const u16, noalias dst_n_e4: [*]addrspace(.global) u8, noalias dst_n_sf: [*]addrspace(.global) u8, noalias dst_t_e4: [*]addrspace(.global) u8, noalias dst_t_sf: [*]addrspace(.global) u8, M: u32, N: u32, M_pad: u32, N_pad: u32) callconv(.nvptx_kernel) void {
    const tid, const nb, const mb, const n_blocks, const m_blocks = .{ ptx.tidX(), ptx.ctaidX(), ptx.ctaidY(), N_pad >> 5, M_pad >> 5 };
    if (nb >= n_blocks or mb >= m_blocks) return;
    const r_loc, const sub, const m_blk, const n_blk = .{ tid >> 3, tid & 7, mb << 5, nb << 5 };
    const m_idx, const n_idx = .{ m_blk + r_loc, n_blk + sub * 4 };
    var p = [2]u32{ 0, 0 };
    if (m_idx < M and n_idx < N) p = ptx.ldGlobalV2U32Mode(false, @intFromPtr(src_bf16) + (@as(u64, m_idx) * @as(u64, N) + @as(u64, n_idx)) * 2);
    const a, const b = .{ ptx.unpackBf16x2(p[0]), ptx.unpackBf16x2(p[1]) };
    emitMxfp8Quad(m_idx < M, a[0], a[1], b[0], b[1], @intFromPtr(dst_n_e4), dst_n_sf, m_idx, nb, (n_blocks + 3) >> 2, N_pad, n_idx, sub);
    emitTransposedTile(p[0], p[1], r_loc, sub, n_blk + r_loc, N, mb, (m_blocks + 3) >> 2, M_pad, m_blk, @intFromPtr(dst_t_e4), dst_t_sf);
}

// --- Fused Forward MXFP8 Emitters & BF16 FIR / mHC Kernels ---

export fn qglu_fwd_mxfp8(noalias GU_bf16: [*]addrspace(.global) const u16, noalias dst_e4: [*]addrspace(.global) u8, noalias dst_sf: [*]addrspace(.global) u8, T: u32, D: u32) callconv(.nvptx_kernel) void {
    const qd: u32 = D >> 2;
    const idx = ptx.ctaidX() * 256 + ptx.tidX();
    const active = idx < T * qd;
    const t: u32 = if (active) idx / qd else 0;
    const k: u32 = if (active) idx - t * qd else 0;
    var h = zq;
    if (active) {
        const d_u: usize = D;
        const gu_off = @as(usize, t) * (2 * d_u) + 4 * @as(usize, k);
        h = ptx.qgluFwdQ(ptx.ldQuatBf16Mode(false, GU_bf16, gu_off), ptx.ldQuatBf16Mode(false, GU_bf16, gu_off + d_u));
    }
    emitMxfp8Quad(active, h.r, h.x, h.y, h.z, @intFromPtr(dst_e4), dst_sf, t, k >> 3, ((D >> 5) + 3) >> 2, D, k * 4, idx & 7);
}

inline fn packQuatBf16(q: Quat) [2]u32 {
    return .{ ptx.packBf16x2(q.r, q.x), ptx.packBf16x2(q.y, q.z) };
}

export fn qglu_bwd_mxfp8(noalias dH_f32: [*]addrspace(.global) const f32, noalias GU_bf16: [*]addrspace(.global) const u16, noalias dst_ht_e4: [*]addrspace(.global) u8, noalias dst_ht_sf: [*]addrspace(.global) u8, noalias dst_dp_n_e4: [*]addrspace(.global) u8, noalias dst_dp_n_sf: [*]addrspace(.global) u8, noalias dst_dp_t_e4: [*]addrspace(.global) u8, noalias dst_dp_t_sf: [*]addrspace(.global) u8, T: u32, D: u32, T_pad: u32) callconv(.nvptx_kernel) void {
    const tid, const db, const tb, const d_blocks, const t_blocks = .{ ptx.tidX(), ptx.ctaidX(), ptx.ctaidY(), D >> 5, T_pad >> 5 };
    if (db >= d_blocks or tb >= t_blocks) return;
    const r_loc, const sub, const t_blk, const d_blk = .{ tid >> 3, tid & 7, tb << 5, db << 5 };
    const t, const col = .{ t_blk + r_loc, d_blk + sub * 4 };
    const active = t < T and col < D;
    var h, var dz, var du = .{ zq, zq, zq };
    if (active) {
        const d_u: usize = D;
        const off = @as(usize, t) * d_u + @as(usize, col);
        const gu_off = @as(usize, t) * (2 * d_u) + @as(usize, col);
        const bw = ptx.qgluBwdQ(ptx.ldQuatBf16Mode(false, GU_bf16, gu_off), ptx.ldQuatBf16Mode(false, GU_bf16, gu_off + d_u), ptx.ldQuatMode(false, dH_f32, off));
        h, dz, du = .{ bw.h, bw.dz, bw.du };
    }
    const n_tiles_2d, const n_tiles_t = .{ ((2 * d_blocks) + 3) >> 2, (t_blocks + 3) >> 2 };
    const dp_n_ptr, const dp_t_ptr = .{ @intFromPtr(dst_dp_n_e4), @intFromPtr(dst_dp_t_e4) };
    emitMxfp8Quad(active, dz.r, dz.x, dz.y, dz.z, dp_n_ptr, dst_dp_n_sf, t, db, n_tiles_2d, 2 * D, col, sub);
    emitMxfp8Quad(active, du.r, du.x, du.y, du.z, dp_n_ptr, dst_dp_n_sf, t, d_blocks + db, n_tiles_2d, 2 * D, D + col, sub);
    const hp, const dzp, const dup = .{ packQuatBf16(h), packQuatBf16(dz), packQuatBf16(du) };
    emitTransposedTile(hp[0], hp[1], r_loc, sub, d_blk + r_loc, D, tb, n_tiles_t, T_pad, t_blk, @intFromPtr(dst_ht_e4), dst_ht_sf);
    ptx.barSync();
    emitTransposedTile(dzp[0], dzp[1], r_loc, sub, d_blk + r_loc, 2 * D, tb, n_tiles_t, T_pad, t_blk, dp_t_ptr, dst_dp_t_sf);
    ptx.barSync();
    emitTransposedTile(dup[0], dup[1], r_loc, sub, D + d_blk + r_loc, 2 * D, tb, n_tiles_t, T_pad, t_blk, dp_t_ptr, dst_dp_t_sf);
}

inline fn qfirLoadHist(Xn_bf16: [*]addrspace(.global) const u16, H_prev_f32: [*]addrspace(.global) const f32, base_t: usize, hbase: usize, pos0: u32, d_u: usize, k4: usize) [3]Quat {
    if (pos0 == 0) return .{ ptx.ldQuatMode(false, H_prev_f32, hbase), ptx.ldQuatMode(false, H_prev_f32, hbase + d_u), ptx.ldQuatMode(false, H_prev_f32, hbase + 2 * d_u) };
    return .{ ptx.ldQuatBf16Mode(false, Xn_bf16, (base_t + @as(usize, pos0 - 3)) * d_u + k4), ptx.ldQuatBf16Mode(false, Xn_bf16, (base_t + @as(usize, pos0 - 2)) * d_u + k4), ptx.ldQuatBf16Mode(false, Xn_bf16, (base_t + @as(usize, pos0 - 1)) * d_u + k4) };
}

export fn qfir_fwd_mxfp8(noalias Xn_bf16: [*]addrspace(.global) const u16, noalias H_prev_f32: [*]addrspace(.global) const f32, noalias H_out_f32: [*]addrspace(.global) f32, noalias W_fir_f32: [*]addrspace(.global) const f32, noalias out_Xfir_bf16: [*]addrspace(.global) u16, noalias dst_e4: [*]addrspace(.global) u8, noalias dst_sf: [*]addrspace(.global) u8, B: u32, C: u32, D: u32) callconv(.nvptx_kernel) void {
    const tid = ptx.tidX();
    const k = ptx.ctaidX() * 32 + tid;
    const b = ptx.ctaidY();
    const pos0 = ptx.ctaidZ() * 16;
    if (b >= B or pos0 >= C) return;
    const active = k < (D >> 2);
    const d_u: usize = D;
    const k4: usize = 4 * @as(usize, k);
    const hbase = @as(usize, b) * 3 * d_u + k4;
    const base_t: usize = @as(usize, b) * @as(usize, C);
    var c: [4]Quat = @splat(zq);
    var h: [3]Quat = @splat(zq);
    if (active) {
        inline for (0..4) |tau| c[tau] = ptx.ldQuatMode(false, W_fir_f32, tau * d_u + k4);
        h = qfirLoadHist(Xn_bf16, H_prev_f32, base_t, hbase, pos0, d_u, k4);
    }
    const n_tiles_k = ((D >> 5) + 3) >> 2;
    const dst_ptr: u64 = @intFromPtr(dst_e4);
    const pos_end: u32 = @min(C, pos0 + 16);
    for (pos0..pos_end) |pos| {
        var y = zq;
        if (active) {
            const off = (base_t + pos) * d_u + k4;
            const xn = ptx.ldQuatBf16Mode(false, Xn_bf16, off);
            y = ptx.qAdd(ptx.qAdd(ptx.qMul(c[0], xn), ptx.qMul(c[1], h[2])), ptx.qAdd(ptx.qMul(c[2], h[1]), ptx.qMul(c[3], h[0])));
            ptx.stQuatBf16Mode(false, out_Xfir_bf16, off, y);
            h = .{ h[1], h[2], xn };
        }
        emitMxfp8Quad(active, y.r, y.x, y.y, y.z, dst_ptr, dst_sf, @intCast(base_t + pos), k >> 3, n_tiles_k, D, k * 4, tid & 7);
    }
    if (active and pos_end == C) inline for (0..3) |j| ptx.stQuatMode(false, H_out_f32, hbase + j * d_u, h[j]);
}

export fn qfir_bwd_bf16(noalias dXfir_bf16: [*]addrspace(.global) const u16, noalias Xn_bf16: [*]addrspace(.global) const u16, noalias H_prev_f32: [*]addrspace(.global) const f32, noalias W_fir_f32: [*]addrspace(.global) const f32, noalias out_dXn_bf16: [*]addrspace(.global) u16, noalias gW_fir_f32: [*]addrspace(.global) f32, B: u32, C: u32, D: u32) callconv(.nvptx_kernel) void {
    const k = ptx.ctaidX() * 32 + ptx.tidX();
    const b = ptx.ctaidY();
    const pos0 = ptx.ctaidZ() * 64;
    if (k >= (D >> 2) or b >= B or pos0 >= C) return;
    const d_u: usize = D;
    const k4: usize = 4 * @as(usize, k);
    var cc: [4]Quat = undefined;
    inline for (0..4) |tau| cc[tau] = ptx.qConj(ptx.ldQuatMode(false, W_fir_f32, tau * d_u + k4));
    const hbase = @as(usize, b) * 3 * d_u + k4;
    const base_t: usize = @as(usize, b) * @as(usize, C);
    var h = qfirLoadHist(Xn_bf16, H_prev_f32, base_t, hbase, pos0, d_u, k4);
    var dy0 = ptx.ldQuatBf16Mode(false, dXfir_bf16, (base_t + @as(usize, pos0)) * d_u + k4);
    var dy1 = zq;
    if (pos0 + 1 < C) dy1 = ptx.ldQuatBf16Mode(false, dXfir_bf16, (base_t + @as(usize, pos0 + 1)) * d_u + k4);
    var dy2 = zq;
    if (pos0 + 2 < C) dy2 = ptx.ldQuatBf16Mode(false, dXfir_bf16, (base_t + @as(usize, pos0 + 2)) * d_u + k4);
    var dc: [4]Quat = @splat(zq);
    for (pos0..@min(C, pos0 + 64)) |pos| {
        const off = (base_t + pos) * d_u + k4;
        var dy3 = zq;
        if (pos + 3 < C) dy3 = ptx.ldQuatBf16Mode(false, dXfir_bf16, (base_t + pos + 3) * d_u + k4);
        const xn = ptx.ldQuatBf16Mode(false, Xn_bf16, off);
        ptx.stQuatBf16Mode(false, out_dXn_bf16, off, ptx.qAdd(ptx.qAdd(ptx.qMul(cc[0], dy0), ptx.qMul(cc[1], dy1)), ptx.qAdd(ptx.qMul(cc[2], dy2), ptx.qMul(cc[3], dy3))));
        dc[0] = ptx.qAdd(dc[0], ptx.qMul(dy0, ptx.qConj(xn)));
        dc[1] = ptx.qAdd(dc[1], ptx.qMul(dy0, ptx.qConj(h[2])));
        dc[2] = ptx.qAdd(dc[2], ptx.qMul(dy0, ptx.qConj(h[1])));
        dc[3] = ptx.qAdd(dc[3], ptx.qMul(dy0, ptx.qConj(h[0])));
        h = .{ h[1], h[2], xn };
        dy0 = dy1;
        dy1 = dy2;
        dy2 = dy3;
    }
    inline for (0..4) |tau| ptx.redAddQuat(@intFromPtr(gW_fir_f32 + tau * d_u + k4), dc[tau]);
}

inline fn smSum4(sm_ptr: u32, col: u32, stride: u32) f32 {
    var acc: f32 = 0.0;
    inline for (0..4) |w| acc += ptx.ldSharedF32(sm_ptr, @as(u32, @intCast(w)) * stride + col);
    return acc;
}
inline fn ldSm4(sm_ptr: u32, off: u32) [4]f32 {
    return .{ ptx.ldSharedF32(sm_ptr, off), ptx.ldSharedF32(sm_ptr, off + 1), ptx.ldSharedF32(sm_ptr, off + 2), ptx.ldSharedF32(sm_ptr, off + 3) };
}
inline fn stSmQuat(sm_ptr: u32, off: u32, q: Quat) void {
    inline for (.{ q.r, q.x, q.y, q.z }, 0..) |v, j| ptx.stSharedF32(sm_ptr, off + @as(u32, @intCast(j)), v);
}

export fn mhc_post_pre_fwd_mxfp8(inout_X4_f32: [*]addrspace(.global) f32, proj_bf16: [*]addrspace(.global) const u16, b_cur_f32: [*]addrspace(.global) const f32, b_nxt_f32: ?[*]addrspace(.global) const f32, out_Xn_bf16: [*]addrspace(.global) u16, out_rstd_f32: [*]addrspace(.global) f32, out_Xf_f32: ?[*]addrspace(.global) f32, out_e4: ?[*]addrspace(.global) u8, out_sf: ?[*]addrspace(.global) u8, T: u32, D: u32, is_last: u32) callconv(.nvptx_kernel) void {
    const warp, const lane = .{ ptx.tidX() >> 5, ptx.tidX() & 31 };
    const bt = ptx.ctaidX() * 4 + warp;
    if (bt >= T) return;
    const d_u: usize, const row_off = .{ D, @as(usize, bt) * @as(usize, D) };
    const row4_off = row_off * 4;
    const ho = [4]f32{ 2.0 * ptx.sigAlgF32(b_cur_f32[4]), 2.0 * ptx.sigAlgF32(b_cur_f32[5]), 2.0 * ptx.sigAlgF32(b_cur_f32[6]), 2.0 * ptx.sigAlgF32(b_cur_f32[7]) };
    const hp: [4]f32 = if (is_last != 0) .{ 0.25, 0.25, 0.25, 0.25 } else .{ 0.5 * ptx.sigAlgF32(b_nxt_f32.?[0]), 0.5 * ptx.sigAlgF32(b_nxt_f32.?[1]), 0.5 * ptx.sigAlgF32(b_nxt_f32.?[2]), 0.5 * ptx.sigAlgF32(b_nxt_f32.?[3]) };
    const cols = ptx.so4Cols(ptx.unitQuat1F32(b_cur_f32[8], b_cur_f32[9], b_cur_f32[10]).q, ptx.unitQuat1F32(b_cur_f32[11], b_cur_f32[12], b_cur_f32[13]).q);
    const qd = D >> 2;
    const use_sm = D <= 2048;
    const sm_w: usize = @as(usize, warp) * 2048 + @as(usize, lane);
    var sq_sum: f32 = 0.0;
    var k: u32 = lane;
    while (k < qd) : (k += 32) {
        const d4 = @as(usize, k) * 4;
        const x = ptx.ldQuat4Mode(true, inout_X4_f32, row4_off + d4, d_u);
        const pv = ptx.ldQuatBf16Mode(true, proj_bf16, row_off + d4);
        const y = [4]Quat{
            ptx.qAdd(ptx.qLin4Arr(.{ cols[0].r, cols[1].r, cols[2].r, cols[3].r }, x), ptx.qScale(pv, ho[0])),
            ptx.qAdd(ptx.qLin4Arr(.{ cols[0].x, cols[1].x, cols[2].x, cols[3].x }, x), ptx.qScale(pv, ho[1])),
            ptx.qAdd(ptx.qLin4Arr(.{ cols[0].y, cols[1].y, cols[2].y, cols[3].y }, x), ptx.qScale(pv, ho[2])),
            ptx.qAdd(ptx.qLin4Arr(.{ cols[0].z, cols[1].z, cols[2].z, cols[3].z }, x), ptx.qScale(pv, ho[3])),
        };
        ptx.stQuat4Mode(true, inout_X4_f32, row4_off + d4, d_u, y);
        const u = ptx.qLin4Arr(hp, y);
        if (is_last != 0) ptx.stQuatMode(false, out_Xf_f32.?, row_off + d4, u);
        if (use_sm) {
            const sb = sm_w + @as(usize, k & ~@as(u32, 31)) * 4;
            sm_mhc_u[sb] = u.r;
            sm_mhc_u[sb + 32] = u.x;
            sm_mhc_u[sb + 64] = u.y;
            sm_mhc_u[sb + 96] = u.z;
        }
        sq_sum += ptx.quatNormSq(u);
    }
    const rstd = ptx.rsqrtExactF32(ptx.fmaF32(ptx.warpSumF32(sq_sum), ptx.rcpExactF32(@as(f32, @floatFromInt(D))), 1.0e-6));
    if (lane == 0) out_rstd_f32[bt] = rstd;
    const n_tiles_k = ((D >> 5) + 3) >> 2;
    const emit_e4 = out_e4 != null;
    const e4_ptr: u64 = if (out_e4) |p| @intFromPtr(p) else 0;
    var kb32: u32 = 0;
    while (kb32 < qd) : (kb32 += 32) {
        const ki = kb32 + lane;
        const active = ki < qd;
        var qn = zq;
        if (active) {
            const d4 = @as(usize, ki) * 4;
            const u: Quat = if (use_sm) blk: {
                const sb = sm_w + @as(usize, kb32) * 4;
                break :blk .{ .r = sm_mhc_u[sb], .x = sm_mhc_u[sb + 32], .y = sm_mhc_u[sb + 64], .z = sm_mhc_u[sb + 96] };
            } else if (is_last != 0)
                ptx.ldQuatMode(false, out_Xf_f32.?, row_off + d4)
            else
                ptx.qLin4Arr(hp, ptx.ldQuat4Mode(true, inout_X4_f32, row4_off + d4, d_u));
            qn = ptx.qScale(u, rstd);
            ptx.stQuatBf16Mode(false, out_Xn_bf16, row_off + d4, qn);
        }
        if (emit_e4) emitMxfp8Quad(active, qn.r, qn.x, qn.y, qn.z, e4_ptr, out_sf.?, bt, ki >> 3, n_tiles_k, D, ki * 4, lane & 7);
    }
}

export fn mhc_top_bwd_bf16(dXn_f32: [*]addrspace(.global) const f32, Xf_f32: [*]addrspace(.global) const f32, rstd_f: [*]addrspace(.global) const f32, out_dX4_bf16: [*]addrspace(.global) u16, T: u32, D: u32) callconv(.nvptx_kernel) void {
    const tid = ptx.tidX();
    const lane = tid & 31;
    const bt = ptx.ctaidX() * 4 + (tid >> 5);
    if (bt >= T) return;
    const d_u: usize = D;
    const row_off = @as(usize, bt) * d_u;
    const row4_off = row_off * 4;
    const rstd = rstd_f[bt];
    const qd = D >> 2;
    var gx_sum: f32 = 0.0;
    var k: u32 = lane;
    while (k < qd) : (k += 32) {
        const idx = row_off + @as(usize, k) * 4;
        gx_sum += ptx.qDot(ptx.ldQuatMode(false, dXn_f32, idx), ptx.ldQuatMode(false, Xf_f32, idx));
    }
    const mgx = ptx.warpSumF32(gx_sum) * rstd * rstd * ptx.rcpExactF32(@as(f32, @floatFromInt(D)));
    k = lane;
    while (k < qd) : (k += 32) {
        const d4 = @as(usize, k) * 4;
        const dx = ptx.qScale(ptx.qRmsNormBwd(ptx.ldQuatMode(false, dXn_f32, row_off + d4), ptx.ldQuatMode(false, Xf_f32, row_off + d4), rstd, mgx), 0.25);
        ptx.stQuat4Bf16Mode(true, out_dX4_bf16, row4_off + d4, d_u, .{ dx, dx, dx, dx });
    }
}

export fn mhc_pre_post_bwd_bf16(inout_X4_f32: [*]addrspace(.global) f32, proj_bf16: [*]addrspace(.global) const u16, b_cur_f32: [*]addrspace(.global) const f32, b_nxt_f32: ?[*]addrspace(.global) const f32, dXn_nxt_bf16: ?[*]addrspace(.global) const u16, Xn_nxt_bf16: ?[*]addrspace(.global) const u16, rstd_nxt_f32: ?[*]addrspace(.global) const f32, inout_dX4_bf16: [*]addrspace(.global) u16, out_dproj_bf16: [*]addrspace(.global) u16, out_gb_cur_f32: [*]addrspace(.global) f32, out_gb_nxt_f32: ?[*]addrspace(.global) f32, T: u32, D: u32, has_pre_nxt: u32) callconv(.nvptx_kernel) void {
    @setEvalBranchQuota(10000);
    const tid, const warp, const lane = .{ ptx.tidX(), ptx.tidX() >> 5, ptx.tidX() & 31 };
    const d_u: usize, const qd = .{ D, D >> 2 };
    const inv_d = ptx.rcpExactF32(@as(f32, @floatFromInt(D)));
    const has_nxt = has_pre_nxt != 0;
    const sm_ptr = ptx.smemPtrU32(&sm_hc_red);
    if (tid == 0) {
        const cols = ptx.so4Cols(ptx.unitQuat1F32(b_cur_f32[8], b_cur_f32[9], b_cur_f32[10]).q, ptx.unitQuat1F32(b_cur_f32[11], b_cur_f32[12], b_cur_f32[13]).q);
        inline for (0..4) |j| stSmQuat(sm_ptr, @intCast(j * 4), cols[j]);
        inline for (0..4) |s| ptx.stSharedF32(sm_ptr, @intCast(16 + s), 2.0 * ptx.sigAlgF32(b_cur_f32[4 + s]));
        inline for (0..4) |s| ptx.stSharedF32(sm_ptr, @intCast(20 + s), if (has_nxt) 0.5 * ptx.sigAlgF32(b_nxt_f32.?[s]) else 0.0);
    }
    ptx.barSync();
    var dhp = [_]f32{ 0, 0, 0, 0 };
    var dho = [_]f32{ 0, 0, 0, 0 };
    var w: [6]f32 = @splat(0.0);
    const bt_stride = ptx.gridDimX() * 4;
    var bt = ptx.ctaidX() * 4 + warp;
    while (bt < T) : (bt += bt_stride) {
        const row_off = @as(usize, bt) * d_u;
        const row4_off = row_off * 4;
        var rstd_n: f32 = 0.0;
        var mdot_n: f32 = 0.0;
        if (has_nxt) {
            rstd_n = rstd_nxt_f32.?[bt];
            var gx: f32 = 0.0;
            var k0: u32 = lane;
            while (k0 < qd) : (k0 += 32) gx += ptx.qDot(ptx.ldQuatBf16Mode(false, dXn_nxt_bf16.?, row_off + @as(usize, k0) * 4), ptx.ldQuatBf16Mode(false, Xn_nxt_bf16.?, row_off + @as(usize, k0) * 4));
            mdot_n = ptx.warpSumF32(gx) * inv_d;
        }
        var k: u32 = lane;
        while (k < qd) : (k += 32) {
            const d4 = @as(usize, k) * 4;
            const idx = row_off + d4;
            const idx4 = row4_off + d4;
            var y = ptx.ldQuat4Mode(true, inout_X4_f32, idx4, d_u);
            var dy = ptx.ldQuat4Bf16Mode(true, inout_dX4_bf16, idx4, d_u);
            if (has_nxt) {
                const du = ptx.qScale(ptx.qSub(ptx.ldQuatBf16Mode(false, dXn_nxt_bf16.?, idx), ptx.qScale(ptx.ldQuatBf16Mode(false, Xn_nxt_bf16.?, idx), mdot_n)), rstd_n);
                inline for (0..4) |s| {
                    dy[s] = ptx.qAdd(dy[s], ptx.qScale(du, ptx.ldSharedF32(sm_ptr, @intCast(20 + s))));
                    dhp[s] += ptx.qDot(du, y[s]);
                }
            }
            const pv = ptx.ldQuatBf16Mode(true, proj_bf16, idx);
            const ho = ldSm4(sm_ptr, 16);
            inline for (0..4) |s| {
                y[s] = ptx.qSub(y[s], ptx.qScale(pv, ho[s]));
                dho[s] += ptx.qDot(dy[s], pv);
            }
            ptx.stQuatBf16Mode(false, out_dproj_bf16, idx, ptx.qLin4Arr(ho, dy));
            w[0] += ptx.qDot(dy[1], y[0]) - ptx.qDot(dy[0], y[1]);
            w[1] += ptx.qDot(dy[2], y[3]) - ptx.qDot(dy[3], y[2]);
            w[2] += ptx.qDot(dy[2], y[0]) - ptx.qDot(dy[0], y[2]);
            w[3] += ptx.qDot(dy[3], y[1]) - ptx.qDot(dy[1], y[3]);
            w[4] += ptx.qDot(dy[3], y[0]) - ptx.qDot(dy[0], y[3]);
            w[5] += ptx.qDot(dy[1], y[2]) - ptx.qDot(dy[2], y[1]);
            inline for (0..4) |j| ptx.stQuatMode(true, inout_X4_f32, idx4 + j * d_u, ptx.qLin4Arr(ldSm4(sm_ptr, @intCast(j * 4)), y));
            inline for (0..4) |j| ptx.stQuatBf16Mode(true, inout_dX4_bf16, idx4 + j * d_u, ptx.qLin4Arr(ldSm4(sm_ptr, @intCast(j * 4)), dy));
        }
    }
    ptx.barSync();
    const acc14 = [14]f32{ dhp[0], dhp[1], dhp[2], dhp[3], dho[0], dho[1], dho[2], dho[3], w[0], w[1], w[2], w[3], w[4], w[5] };
    inline for (0..14) |i| {
        const vs = ptx.warpSumF32(acc14[i]);
        if (lane == 0) ptx.stSharedF32(sm_ptr, warp * 16 + @as(u32, @intCast(i)), vs);
    }
    ptx.barSync();
    if (tid == 0) {
        if (has_nxt) inline for (0..4) |s| ptx.redAddGlobalF32(@intFromPtr(out_gb_nxt_f32.? + s), smSum4(sm_ptr, @intCast(s), 16) * 0.5 * ptx.sigAlgDerivF32(b_nxt_f32.?[s]));
        inline for (0..4) |s| ptx.redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + 4 + s), smSum4(sm_ptr, @intCast(4 + s), 16) * 2.0 * ptx.sigAlgDerivF32(b_cur_f32[4 + s]));
        const pu = ptx.unitQuat1F32(b_cur_f32[8], b_cur_f32[9], b_cur_f32[10]);
        const qu = ptx.unitQuat1F32(b_cur_f32[11], b_cur_f32[12], b_cur_f32[13]);
        const w01, const w23, const w02 = .{ smSum4(sm_ptr, 8, 16), smSum4(sm_ptr, 9, 16), smSum4(sm_ptr, 10, 16) };
        const w31, const w03, const w12 = .{ smSum4(sm_ptr, 11, 16), smSum4(sm_ptr, 12, 16), smSum4(sm_ptr, 13, 16) };
        const dp_p = ptx.qMul(.{ .r = 0.0, .x = w01 - w23, .y = w02 - w31, .z = w03 - w12 }, pu.q);
        const dq_p = ptx.qMul(qu.q, .{ .r = 0.0, .x = w01 + w23, .y = w02 + w31, .z = w03 + w12 });
        inline for (.{ pu.r * dp_p.x, pu.r * dp_p.y, pu.r * dp_p.z, qu.r * dq_p.x, qu.r * dq_p.y, qu.r * dq_p.z }, 8..) |gv, idx| ptx.redAddGlobalF32(@intFromPtr(out_gb_cur_f32 + idx), gv);
    }
}

export fn mhc_pre0_embed_bwd_bf16(dXn_bf16: [*]addrspace(.global) const u16, X4_0_f32: [*]addrspace(.global) const f32, b_hc0_f32: [*]addrspace(.global) const f32, rstd0_f32: [*]addrspace(.global) const f32, dX4_0_bf16: [*]addrspace(.global) const u16, out_dX_emb_f32: [*]addrspace(.global) f32, out_gb0_f32: [*]addrspace(.global) f32, T: u32, D: u32) callconv(.nvptx_kernel) void {
    const tid, const warp, const lane = .{ ptx.tidX(), ptx.tidX() >> 5, ptx.tidX() & 31 };
    const bt, const d_u: usize = .{ ptx.ctaidX() * 4 + warp, D };
    const row_off, const row4_off = .{ @as(usize, bt) * d_u, @as(usize, bt) * d_u * 4 };
    const c0 = [4]f32{ b_hc0_f32[0], b_hc0_f32[1], b_hc0_f32[2], b_hc0_f32[3] };
    const s_hp = 0.5 * (ptx.sigAlgF32(c0[0]) + ptx.sigAlgF32(c0[1]) + ptx.sigAlgF32(c0[2]) + ptx.sigAlgF32(c0[3]));
    const qd = D >> 2;
    var dhp_s: f32 = 0.0;
    if (bt < T) {
        const rstd = rstd0_f32[bt];
        var gx: f32 = 0.0;
        var k: u32 = lane;
        while (k < qd) : (k += 32) {
            const d4 = @as(usize, k) * 4;
            gx += ptx.qDot(ptx.ldQuatBf16Mode(false, dXn_bf16, row_off + d4), ptx.qScale(ptx.ldQuatMode(false, X4_0_f32, row4_off + d4), s_hp));
        }
        const mgx = ptx.warpSumF32(gx) * rstd * rstd * ptx.rcpExactF32(@as(f32, @floatFromInt(D)));
        k = lane;
        while (k < qd) : (k += 32) {
            const d4 = @as(usize, k) * 4;
            const x = ptx.ldQuatMode(false, X4_0_f32, row4_off + d4);
            const du = ptx.qRmsNormBwd(ptx.ldQuatBf16Mode(false, dXn_bf16, row_off + d4), ptx.qScale(x, s_hp), rstd, mgx);
            dhp_s += ptx.qDot(du, x);
            const dx4 = ptx.ldQuat4Bf16Mode(true, dX4_0_bf16, row4_off + d4, d_u);
            ptx.stQuatMode(false, out_dX_emb_f32, row_off + d4, ptx.qAdd(ptx.qAdd(ptx.qAdd(dx4[0], dx4[1]), ptx.qAdd(dx4[2], dx4[3])), ptx.qScale(du, s_hp)));
        }
    }
    const sm_ptr = ptx.smemPtrU32(&sm_hc_red);
    const ws = ptx.warpSumF32(dhp_s);
    if (lane == 0) ptx.stSharedF32(sm_ptr, warp, ws);
    ptx.barSync();
    if (tid == 0) {
        const acc = smSum4(sm_ptr, 0, 1);
        inline for (0..4) |s| ptx.redAddGlobalF32(@intFromPtr(out_gb0_f32 + s), acc * 0.5 * ptx.sigAlgDerivF32(c0[s]));
    }
}

// --- 64x64x64 Double-Buffered Tensor-Core 1D RTRL over MXFP8 Z_1D (256 threads, 3 CTAs/SM) ---

inline fn smZ1dMxfp8Addr(sm_z: u32, r_loc: u32, c_u16: u32) u32 {
    return sm_z + r_loc * 64 + ((c_u16 >> 3) ^ (r_loc & 3)) * 16 + (c_u16 & 7) * 2;
}

inline fn loadRtrl1dStage(sm_stage: u32, K_bf16: [*]addrspace(.global) const u16, Xn_bf16: [*]addrspace(.global) const u16, b: u32, C: u32, D: u32, kt: u32, row_blk: u32, col_blk: u32, tid: u32) void {
    const bc: u64, const d_u: u64 = .{ @as(u64, b) * @as(u64, C), D };
    const tr0: u32, const tc: u32 = .{ tid >> 3, tid & 7 };
    const gk_m: u32, const gx: u32 = .{ row_blk + tc * 8, col_blk + tc * 8 };
    const vk, const vx = .{ gk_m < D, gx < D };
    inline for (0..2) |half| {
        const tr: u32 = tr0 + @as(u32, @intCast(half)) * 32;
        const vt = kt + tr < C;
        const sm_off = tr * 128 + (tc ^ (tr & 7)) * 16;
        const row_off: u64 = (bc + @as(u64, if (vt) kt + tr else 0)) * d_u;
        ptx.cpAsync16(sm_stage + sm_off, @intFromPtr(K_bf16) + (row_off + @as(u64, if (vk) gk_m else 0)) * 2, if (vk and vt) 16 else 0);
        ptx.cpAsync16(sm_stage + 8192 + sm_off, @intFromPtr(Xn_bf16) + (row_off + @as(u64, if (vx) gx else 0)) * 2, if (vx and vt) 16 else 0);
    }
    ptx.cpAsyncCommit();
}

inline fn rtrl1dAccumRowMxfp8(comptime half: usize, dh0_f32: [*]addrspace(.global) const f32, P_f32: [*]addrspace(.global) const f32, grad_wu_f32: [*]addrspace(.global) f32, b_d: usize, r_g: u32, col_blk: u32, B: u32, D: u32, comp: u32, sm_z: u32, sm_sf: u32, r_loc: u32, wn: u32, tid_g: u32, lb: u32, delta: [4][4]f32) void {
    const q_off = r_g & ~@as(u32, 3);
    var d0, var p0 = .{ zq, zq };
    if (q_off < D) {
        d0 = ptx.ldQuatMode(false, dh0_f32, b_d + q_off);
        p0 = ptx.ldQuatMode(false, P_f32, b_d + q_off);
    }
    const dr: [4]f32 = switch (comp) {
        0 => .{ d0.r, d0.x, d0.y, d0.z },
        1 => .{ d0.x, -d0.r, -d0.z, d0.y },
        2 => .{ d0.y, d0.z, -d0.r, -d0.x },
        else => .{ d0.z, -d0.y, d0.x, -d0.r },
    };
    const pr: [4]f32 = switch (comp) {
        0 => .{ p0.r, -p0.x, -p0.y, -p0.z },
        1 => .{ p0.x, p0.r, -p0.z, p0.y },
        2 => .{ p0.y, p0.z, p0.r, -p0.x },
        else => .{ p0.z, -p0.y, p0.x, p0.r },
    };
    const sf_addr = sm_sf + r_loc * 2 + (wn >> 5);
    const s_old = ptx.ue8m0ToF32(ptx.ldShared(u8, sf_addr));
    const gw_ptr: u64, const gw_row: u64 = .{ @intFromPtr(grad_wu_f32), @as(u64, r_g) * @as(u64, D) };
    var zn: [4][2]f32 = undefined;
    var mx: f32 = 0.0;
    inline for (0..4) |ns| {
        const sz_a = smZ1dMxfp8Addr(sm_z, r_loc, (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g);
        const z = ptx.unpackE4m3x2(ptx.ldShared(u16, sz_a));
        const zv0, const zv1 = .{ ptx.shflQuat4(z[0] * s_old, lb), ptx.shflQuat4(z[1] * s_old, lb) };
        const c0 = col_blk + wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
        if (r_g < D and c0 < D) {
            const g0, const g1 = .{ ptx.dot4F32(dr, zv0), ptx.dot4F32(dr, zv1) };
            if (B == 1) {
                grad_wu_f32[@intCast(gw_row + c0)] += g0;
                grad_wu_f32[@intCast(gw_row + c0 + 1)] += g1;
            } else {
                ptx.redAddGlobalF32(gw_ptr + (gw_row + c0) * 4, g0);
                ptx.redAddGlobalF32(gw_ptr + (gw_row + c0 + 1) * 4, g1);
            }
        }
        zn[ns] = .{ ptx.dot4F32(pr, zv0) + delta[ns][half * 2], ptx.dot4F32(pr, zv1) + delta[ns][half * 2 + 1] };
        mx = @max(mx, @max(@abs(zn[ns][0]), @abs(zn[ns][1])));
    }
    mx = @max(mx, ptx.shflXorF32(mx, 1));
    mx = @max(mx, ptx.shflXorF32(mx, 2));
    const sf_new: u8 = if (mx > 1.0e-30) ptx.cvtUe8m0Rp(mx * (1.0 / 448.0)) else 0;
    const inv_new = ptx.ue8m0ToInvF32(sf_new);
    inline for (0..4) |ns| ptx.stShared(u16, smZ1dMxfp8Addr(sm_z, r_loc, (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g), ptx.packE4m3x2(zn[ns][0] * inv_new, zn[ns][1] * inv_new));
    if (tid_g == 0) ptx.stShared(u8, sf_addr, sf_new);
}

export fn rtrl_q1d_fused_update_mxfp8(noalias dh0_f32: [*]addrspace(.global) const f32, noalias P_f32: [*]addrspace(.global) const f32, noalias K_bf16: [*]addrspace(.global) const u16, noalias Xn_bf16: [*]addrspace(.global) const u16, noalias z1d_e4m3: [*]addrspace(.global) u8, noalias z1d_sf: [*]addrspace(.global) u8, noalias grad_wu_f32: [*]addrspace(.global) f32, B: u32, C: u32, D: u32) callconv(.nvptx_kernel) void {
    const col_blk, const row_blk, const b = .{ ptx.ctaidX() * 64, ptx.ctaidY() * 64, ptx.ctaidZ() };
    if (b >= B) return;
    const tid = ptx.tidX();
    const warp, const lane = .{ tid >> 5, tid & 31 };
    const wm, const wn, const grp, const tid_g, const lb = .{ (warp >> 1) * 16, (warp & 1) * 32, lane >> 2, lane & 3, lane & ~@as(u32, 12) };
    const comp, const r0_g = .{ grp & 3, row_blk + wm + grp };
    const r1_g, const sm_root = .{ r0_g + 8, ptx.smemPtrU32(&sm_rtrl1d_buf) };
    const sm_z, const sm_sf = .{ sm_root, sm_root + 4096 };
    const zr, const zc = .{ tid >> 2, tid & 3 };
    const z_rg, const z_cg, const z_sm_off = .{ row_blk + zr, col_blk + zc * 16, sm_z + zr * 64 + (zc ^ (zr & 3)) * 16 };
    const z_valid = z_rg < D and z_cg < D;
    const sf_rg, const sf_kb = .{ row_blk + (tid >> 1), (col_blk >> 5) + (tid & 1) };
    const sf_valid = tid < 128 and sf_rg < D and sf_kb < (D >> 5);
    const d_u: u64, const d_sf: u64 = .{ D, D >> 5 };
    const z_base: u64 = @intFromPtr(z1d_e4m3) + @as(u64, b) * d_u * d_u;
    const sf_off: usize = @intCast((@as(u64, b) * d_u + @as(u64, sf_rg)) * d_sf + @as(u64, sf_kb));

    var stage: u32 = 0;
    loadRtrl1dStage(sm_root, K_bf16, Xn_bf16, b, C, D, 0, row_blk, col_blk, tid);

    var delta: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
    var kt: u32 = 0;
    while (kt < C) : (kt += 64) {
        if (kt + 64 < C) {
            loadRtrl1dStage(sm_root + (stage ^ 1) * 16384, K_bf16, Xn_bf16, b, C, D, kt + 64, row_blk, col_blk, tid);
            ptx.cpAsyncWait(1);
        } else ptx.cpAsyncWait(0);
        ptx.barSync();
        const sm_cur = sm_root + stage * 16384;
        inline for (0..2) |kh| ptx.tileMma64x64Bf16(&delta, sm_cur + @as(u32, @intCast(kh)) * 4096, sm_cur + 8192 + @as(u32, @intCast(kh)) * 4096, wm, wn, lane);
        ptx.barSync();
        stage ^= 1;
    }
    ptx.cpAsync16(z_sm_off, z_base + (@as(u64, if (z_valid) z_rg else 0) * d_u + @as(u64, if (z_valid) z_cg else 0)), if (z_valid) 16 else 0);
    ptx.cpAsyncCommit();
    if (tid < 128) ptx.stShared(u8, sm_sf + tid, if (sf_valid) z1d_sf[sf_off] else 0);
    ptx.cpAsyncWait(0);
    ptx.barSync();
    const b_d: usize = @as(usize, b) * @as(usize, D);
    rtrl1dAccumRowMxfp8(0, dh0_f32, P_f32, grad_wu_f32, b_d, r0_g, col_blk, B, D, comp, sm_z, sm_sf, wm + grp, wn, tid_g, lb, delta);
    rtrl1dAccumRowMxfp8(1, dh0_f32, P_f32, grad_wu_f32, b_d, r1_g, col_blk, B, D, comp, sm_z, sm_sf, wm + grp + 8, wn, tid_g, lb, delta);
    ptx.barSync();
    if (z_valid) ptx.stGlobalV4U32Mode(false, z_base + (@as(u64, z_rg) * d_u + @as(u64, z_cg)), ptx.ldSharedV4U32(z_sm_off));
    if (sf_valid) z1d_sf[sf_off] = ptx.ldShared(u8, sm_sf + tid);
}

// --- 1D Quaternion Cayley Forward & Backward over `BF16 UG` (`8` warps, `-1.47 GiB` VRAM) ---

inline fn stSm1dQ(sm: u32, w: u32, slot: u32, lane: u32, q: Quat) void {
    const base = (w * 2 + slot) * 128 + lane;
    inline for (.{ q.r, q.x, q.y, q.z }, 0..) |v, j| ptx.stSharedF32(sm, base + @as(u32, @intCast(j)) * 32, v);
}
inline fn ldSm1dQ(sm: u32, w: u32, slot: u32, lane: u32) Quat {
    const base = (w * 2 + slot) * 128 + lane;
    return .{ .r = ptx.ldSharedF32(sm, base), .x = ptx.ldSharedF32(sm, base + 32), .y = ptx.ldSharedF32(sm, base + 64), .z = ptx.ldSharedF32(sm, base + 96) };
}
inline fn ld1dGateBf16(UG_bf16: [*]addrspace(.global) const u16, ug: usize, d_u: usize, qd: u32, k: u32, bg: Quat) Quat {
    return .{
        .r = ptx.bf16BitsToF32(UG_bf16[ug + d_u + k]) + bg.r,
        .x = ptx.bf16BitsToF32(UG_bf16[ug + d_u + qd + k]) + bg.x,
        .y = ptx.bf16BitsToF32(UG_bf16[ug + d_u + 2 * qd + k]) + bg.y,
        .z = ptx.bf16BitsToF32(UG_bf16[ug + d_u + 3 * qd + k]) + bg.z,
    };
}

inline fn q1dSetup(bg_f32: [*]addrspace(.global) const f32, C: u32, D: u32) struct { warp: u32, lane: u32, qd: u32, k: u32, active: bool, d_u: usize, bg: Quat, b_off: usize, t0_b: usize, sm: u32 } {
    const tid = ptx.tidX();
    const warp, const lane, const qd = .{ tid >> 5, tid & 31, D >> 2 };
    const k, const b, const d_u: usize = .{ ptx.ctaidX() * 32 + lane, ptx.ctaidY(), D };
    const active = k < qd;
    var bg = zq;
    if (active) bg = .{ .r = bg_f32[k], .x = bg_f32[qd + k], .y = bg_f32[2 * qd + k], .z = bg_f32[3 * qd + k] };
    return .{ .warp = warp, .lane = lane, .qd = qd, .k = k, .active = active, .d_u = d_u, .bg = bg, .b_off = @as(usize, b) * d_u + 4 * @as(usize, k), .t0_b = @as(usize, b) * @as(usize, C), .sm = ptx.smemPtrU32(&sm_q1d) };
}

export fn quat_1d_fwd_bf16(noalias UG_bf16: [*]addrspace(.global) const u16, noalias bg_f32: [*]addrspace(.global) const f32, noalias h_state: [*]addrspace(.global) f32, noalias out_H_f32: [*]addrspace(.global) f32, noalias out_Yb_bf16: [*]addrspace(.global) u16, C: u32, D: u32, n_tc: u32) callconv(.nvptx_kernel) void {
    const g = q1dSetup(bg_f32, C, D);
    var h_carry = zq;
    if (g.warp == 0 and g.active) h_carry = ptx.ldQuatMode(false, h_state, g.b_off);

    var tc0: u32 = 0;
    while (tc0 < n_tc) : (tc0 += 8) {
        const tc, const cnt = .{ tc0 + g.warp, @min(@as(u32, 8), n_tc - tc0) };
        const t_start, const t_end = .{ tc * 32, @min(tc * 32 + 32, C) };
        if (g.active and tc < n_tc) {
            var a, var bb = .{ Quat{ .r = 1, .x = 0, .y = 0, .z = 0 }, zq };
            var t_loc = t_start;
            while (t_loc < t_end) : (t_loc += 1) {
                const ug = (g.t0_b + t_loc) * 3 * g.d_u;
                const gv = ld1dGateBf16(UG_bf16, ug, g.d_u, g.qd, g.k, g.bg);
                const m = ptx.quatCayleyMu(gv.r, gv.x, gv.y, gv.z);
                a = ptx.qMul(m.mu, a);
                bb = ptx.qMulAdd(m.mu, bb, ptx.qMul(m.gamma, ptx.ldQuatBf16Mode(false, UG_bf16, ug + 4 * @as(usize, g.k))));
            }
            stSm1dQ(g.sm, g.warp, 0, g.lane, a);
            stSm1dQ(g.sm, g.warp, 1, g.lane, bb);
        }
        ptx.barSync();
        if (g.warp == 0 and g.active) {
            var w: u32 = 0;
            while (w < cnt) : (w += 1) {
                const a, const bb = .{ ldSm1dQ(g.sm, w, 0, g.lane), ldSm1dQ(g.sm, w, 1, g.lane) };
                stSm1dQ(g.sm, w, 0, g.lane, h_carry);
                h_carry = ptx.qMulAdd(a, h_carry, bb);
            }
        }
        ptx.barSync();
        if (g.active and tc < n_tc) {
            var h = ldSm1dQ(g.sm, g.warp, 0, g.lane);
            var t_loc = t_start;
            while (t_loc < t_end) : (t_loc += 1) {
                const t = g.t0_b + t_loc;
                const ug = t * 3 * g.d_u;
                const gv = ld1dGateBf16(UG_bf16, ug, g.d_u, g.qd, g.k, g.bg);
                const m = ptx.quatCayleyMu(gv.r, gv.x, gv.y, gv.z);
                h = ptx.qMulAdd(m.mu, h, ptx.qMul(m.gamma, ptx.ldQuatBf16Mode(false, UG_bf16, ug + 4 * @as(usize, g.k))));
                const o_t = t * g.d_u + 4 * @as(usize, g.k);
                ptx.stQuatMode(false, out_H_f32, o_t, h);
                ptx.stQuatBf16Mode(false, out_Yb_bf16, o_t, ptx.qMul(h, ptx.readoutZHat(ptx.ldQuatBf16Mode(false, UG_bf16, ug + 2 * g.d_u + 4 * @as(usize, g.k))).zh));
            }
        }
        if (tc0 + 8 < n_tc) ptx.barSync();
    }
    if (g.warp == 0 and g.active) ptx.stQuatMode(false, h_state, g.b_off, h_carry);
}

export fn quat_1d_bwd_bf16(noalias UG_bf16: [*]addrspace(.global) const u16, noalias bg_f32: [*]addrspace(.global) const f32, noalias H_f32: [*]addrspace(.global) const f32, noalias h_init: [*]addrspace(.global) const f32, noalias inout_dY_f32: [*]addrspace(.global) f32, noalias out_dUG_bf16: [*]addrspace(.global) u16, noalias inout_grad_bg: [*]addrspace(.global) f32, noalias out_dh0: [*]addrspace(.global) f32, noalias out_K_bf16: [*]addrspace(.global) u16, noalias out_P_f32: [*]addrspace(.global) f32, C: u32, D: u32, n_tc: u32) callconv(.nvptx_kernel) void {
    const g, const n_warps = .{ q1dSetup(bg_f32, C, D), ptx.blockDimX() >> 5 };
    var c_carry, var s_carry, var sum_db = .{ zq, Quat{ .r = 1, .x = 0, .y = 0, .z = 0 }, zq };

    var m_tile: u32 = (n_tc + 7) >> 3;
    while (m_tile > 0) {
        m_tile -= 1;
        const tc0 = m_tile * 8;
        const tc, const cnt = .{ tc0 + g.warp, @min(@as(u32, 8), n_tc - tc0) };
        const t_start, const t_end = .{ tc * 32, @min(tc * 32 + 32, C) };
        if (g.active and tc < n_tc) {
            var a, var bb = .{ Quat{ .r = 1, .x = 0, .y = 0, .z = 0 }, zq };
            var t_loc = t_end;
            while (t_loc > t_start) {
                t_loc -= 1;
                const t = g.t0_b + t_loc;
                const ug = t * 3 * g.d_u;
                const y_off, const z_off = .{ t * g.d_u + 4 * @as(usize, g.k), ug + 2 * g.d_u + 4 * @as(usize, g.k) };
                const rg = ptx.readoutGateBwd(ptx.ldQuatBf16Mode(false, UG_bf16, z_off), ptx.ldQuatMode(false, H_f32, y_off), ptx.ldQuatMode(false, inout_dY_f32, y_off));
                ptx.stQuatMode(false, inout_dY_f32, y_off, rg.dy);
                ptx.stQuatBf16Mode(false, out_dUG_bf16, z_off, rg.dz);
                const gv = ld1dGateBf16(UG_bf16, ug, g.d_u, g.qd, g.k, g.bg);
                const cmu = ptx.qConj(ptx.quatCayleyMu(gv.r, gv.x, gv.y, gv.z).mu);
                a = ptx.qMul(cmu, a);
                bb = ptx.qMul(cmu, ptx.qAdd(bb, rg.dy));
            }
            stSm1dQ(g.sm, g.warp, 0, g.lane, a);
            stSm1dQ(g.sm, g.warp, 1, g.lane, bb);
        }
        ptx.barSync();
        if (g.warp == 0 and g.active) {
            var w = cnt;
            while (w > 0) {
                w -= 1;
                const a, const bb = .{ ldSm1dQ(g.sm, w, 0, g.lane), ldSm1dQ(g.sm, w, 1, g.lane) };
                stSm1dQ(g.sm, w, 0, g.lane, c_carry);
                c_carry = ptx.qMulAdd(a, c_carry, bb);
                stSm1dQ(g.sm, w, 1, g.lane, s_carry);
                s_carry = ptx.qMul(s_carry, ptx.qConj(a));
            }
        }
        ptx.barSync();
        if (g.active and tc < n_tc) {
            var carry, var s_rtrl = .{ ldSm1dQ(g.sm, g.warp, 0, g.lane), ldSm1dQ(g.sm, g.warp, 1, g.lane) };
            var t_loc = t_end;
            while (t_loc > t_start) {
                t_loc -= 1;
                const t = g.t0_b + t_loc;
                const ug = t * 3 * g.d_u;
                const y_off = t * g.d_u + 4 * @as(usize, g.k);
                const dy_raw = ptx.ldQuatMode(false, inout_dY_f32, y_off);
                const u = ptx.ldQuatBf16Mode(false, UG_bf16, ug + 4 * @as(usize, g.k));
                const gv = ld1dGateBf16(UG_bf16, ug, g.d_u, g.qd, g.k, g.bg);
                const m = ptx.quatCayleyMu(gv.r, gv.x, gv.y, gv.z);
                ptx.stQuatBf16Mode(false, out_K_bf16, y_off, ptx.qMul(s_rtrl, m.gamma));
                s_rtrl = ptx.qMul(s_rtrl, m.mu);
                const gh = ptx.qAdd(dy_raw, carry);
                carry = ptx.qMul(ptx.qConj(m.mu), gh);
                ptx.stQuatBf16Mode(false, out_dUG_bf16, ug + 4 * @as(usize, g.k), ptx.qMul(ptx.qConj(m.gamma), gh));
                var hp = zq;
                if (t_loc > 0) hp = ptx.ldQuatMode(false, H_f32, (t - 1) * g.d_u + 4 * @as(usize, g.k)) else hp = ptx.ldQuatMode(false, h_init, g.b_off);
                const dgm = ptx.qMul(gh, ptx.qConj(u));
                const dmu = ptx.qAdd(ptx.qMul(gh, ptx.qConj(hp)), ptx.qScale(dgm, m.r));
                const two_inv = 2.0 * m.inv;
                const dp_ex = ptx.fmaF32(dgm.r, two_inv * m.p, ptx.fmaF32(dgm.x, m.mu.x, ptx.fmaF32(dgm.y, m.mu.y, dgm.z * m.mu.z)));
                const two_den = -4.0 * (m.inv * m.inv) * ptx.fmaF32(m.p, dmu.r, ptx.fmaF32(-gv.x, dmu.x, ptx.fmaF32(-gv.y, dmu.y, -(gv.z * dmu.z))));
                const db = Quat{ .r = 2.0 * gv.r * (ptx.fmaF32(two_inv, dmu.r, m.p * two_den) + dp_ex), .x = ptx.fmaF32(-two_inv, dmu.x, gv.x * two_den), .y = ptx.fmaF32(-two_inv, dmu.y, gv.y * two_den), .z = ptx.fmaF32(-two_inv, dmu.z, gv.z * two_den) };
                inline for (.{ db.r, db.x, db.y, db.z }, 0..) |v, j| out_dUG_bf16[ug + g.d_u + @as(usize, @intCast(j)) * g.qd + g.k] = ptx.f32ToBf16Bits(v);
                sum_db = ptx.qAdd(sum_db, db);
            }
            if (tc == 0) ptx.stQuatMode(false, out_dh0, g.b_off, carry);
        }
        if (m_tile > 0) ptx.barSync();
    }
    var tot = sum_db;
    if (n_warps > 1) {
        if (g.active) stSm1dQ(g.sm, g.warp, 0, g.lane, sum_db);
        ptx.barSync();
        if (g.warp == 0 and g.active) {
            tot = ldSm1dQ(g.sm, 0, 0, g.lane);
            var w: u32 = 1;
            while (w < n_warps) : (w += 1) tot = ptx.qAdd(tot, ldSm1dQ(g.sm, w, 0, g.lane));
        }
    }
    if (g.warp == 0 and g.active) {
        ptx.stQuatMode(false, out_P_f32, g.b_off, s_carry);
        inline for (.{ tot.r, tot.x, tot.y, tot.z }, 0..) |v, j| ptx.redAddGlobalF32(@intFromPtr(inout_grad_bg + @as(usize, @intCast(j)) * g.qd + g.k), v);
    }
}

// --- In-place BF16 Matrix Momentum Muon Pre-Step ---

export fn muon_nesterov_sq_bf16(noalias grad_f32: [*]addrspace(.global) const f32, noalias m_bf16: [*]addrspace(.global) u16, m_base_elem: u32, s: f32, noalias mat_offs: [*]addrspace(.global) const u64, noalias out_part_sq: [*]addrspace(.global) f32, noalias out_g_sq: [*]addrspace(.global) f32, mat_elems: u32, beta1: f32, n_by: u32) callconv(.nvptx_kernel) void {
    const mat, const blk, const tid = .{ ptx.ctaidX(), ptx.ctaidY(), ptx.tidX() };
    const warp, const lane, const src_base: usize = .{ tid >> 5, tid & 31, @intCast(mat_offs[mat]) };
    const m_ptr: u64, const m_sub: u64, const n4: u32, const stride: u32, const one_m_b: f32 = .{ @intFromPtr(m_bf16), m_base_elem, mat_elems >> 2, n_by * 256, 1.0 - beta1 };
    var iv: u32, var acc: f32, var gsq: f32 = .{ blk * 256 + tid, 0.0, 0.0 };
    while (iv < n4) : (iv += stride) {
        const sidx = src_base + @as(usize, iv) * 4;
        const midx: u64 = @as(u64, sidx) - m_sub;
        const gq, const mp = .{ ptx.ldQuatMode(false, grad_f32, sidx), ptx.ldGlobalV2U32Mode(false, m_ptr + midx * 2) };
        const m01, const m23 = .{ ptx.unpackBf16x2(mp[0]), ptx.unpackBf16x2(mp[1]) };
        const g = [4]f32{ gq.r * s, gq.x * s, gq.y * s, gq.z * s };
        const m0 = [4]f32{ m01[0], m01[1], m23[0], m23[1] };
        var mn: [4]f32 = undefined;
        inline for (0..4) |j| {
            gsq = ptx.fmaF32(g[j], g[j], gsq);
            mn[j] = ptx.fmaF32(beta1, m0[j], one_m_b * g[j]);
            const b = ptx.fmaF32(beta1, mn[j], one_m_b * g[j]);
            acc = ptx.fmaF32(b, b, acc);
        }
        ptx.stGlobalV2U32Mode(false, m_ptr + midx * 2, .{ ptx.packBf16x2(mn[0], mn[1]), ptx.packBf16x2(mn[2], mn[3]) });
    }
    const sm, const ws, const wgs = .{ ptx.smemPtrU32(&sm_muon_sq), ptx.warpSumF32(acc), ptx.warpSumF32(gsq) };
    if (lane == 0) {
        ptx.stSharedF32(sm, warp, ws);
        if (wgs != 0.0) ptx.redAddGlobalF32(@intFromPtr(out_g_sq + ((mat * n_by + blk) & 255)), wgs);
    }
    ptx.barSync();
    if (tid == 0) {
        var tot: f32 = 0.0;
        inline for (0..8) |w| tot += ptx.ldSharedF32(sm, @as(u32, @intCast(w)));
        out_part_sq[@as(usize, mat) * @as(usize, n_by) + @as(usize, blk)] = tot;
    }
}

export fn muon_norm_to_f16_bf16(noalias grad_f32: [*]addrspace(.global) const f32, noalias m_bf16: [*]addrspace(.global) const u16, m_base_elem: u32, s: f32, noalias mat_offs: [*]addrspace(.global) const u64, noalias part_sq: [*]addrspace(.global) const f32, noalias out_X_f16: [*]addrspace(.global) u16, mat_elems: u32, beta1: f32, n_by: u32) callconv(.nvptx_kernel) void {
    const mat, const blk, const tid = .{ ptx.ctaidX(), ptx.ctaidY(), ptx.tidX() };
    const lane, const pbase: usize = .{ tid & 31, @as(usize, mat) * @as(usize, n_by) };
    var p_loc: f32, var pi: u32 = .{ 0.0, lane };
    while (pi < n_by) : (pi += 32) p_loc += part_sq[pbase + pi];
    const inv_n = ptx.rsqrtApproxF32(ptx.warpSumF32(p_loc) * (1.02 * 1.02) + 1.0e-12);
    const src_base: usize, const dst_base: usize, const m_ptr: u64, const m_sub: u64 = .{ @intCast(mat_offs[mat]), @as(usize, mat) * @as(usize, mat_elems), @intFromPtr(m_bf16), m_base_elem };
    const n8: u32, const stride: u32, const one_m_b: f32 = .{ mat_elems >> 3, n_by * 256, 1.0 - beta1 };
    var iv: u32 = blk * 256 + tid;
    while (iv < n8) : (iv += stride) {
        const off = @as(usize, iv) * 8;
        const sidx = src_base + off;
        const g0, const g1 = .{ ptx.ldQuatMode(true, grad_f32, sidx), ptx.ldQuatMode(true, grad_f32, sidx + 4) };
        const mv = ptx.ldGlobalV4U32(m_ptr + (@as(u64, sidx) - m_sub) * 2);
        const m01, const m23, const m45, const m67 = .{ ptx.unpackBf16x2(mv[0]), ptx.unpackBf16x2(mv[1]), ptx.unpackBf16x2(mv[2]), ptx.unpackBf16x2(mv[3]) };
        ptx.stGlobalV4U32Mode(true, @intFromPtr(out_X_f16 + dst_base + off), .{
            ptx.packF16x2(ptx.fmaF32(beta1, m01[0], one_m_b * (g0.r * s)) * inv_n, ptx.fmaF32(beta1, m01[1], one_m_b * (g0.x * s)) * inv_n),
            ptx.packF16x2(ptx.fmaF32(beta1, m23[0], one_m_b * (g0.y * s)) * inv_n, ptx.fmaF32(beta1, m23[1], one_m_b * (g0.z * s)) * inv_n),
            ptx.packF16x2(ptx.fmaF32(beta1, m45[0], one_m_b * (g1.r * s)) * inv_n, ptx.fmaF32(beta1, m45[1], one_m_b * (g1.x * s)) * inv_n),
            ptx.packF16x2(ptx.fmaF32(beta1, m67[0], one_m_b * (g1.y * s)) * inv_n, ptx.fmaF32(beta1, m67[1], one_m_b * (g1.z * s)) * inv_n),
        });
    }
}
