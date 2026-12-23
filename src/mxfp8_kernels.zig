//! Pure-Zig Blackwell Native MXFP8 (`sm_120a` / `sm_100a`) PTX Kernels (`src/mxfp8_kernels.zig`).
//!   1. `quant_mxfp8_bf16`: vectorized `E4M3` + swizzled `UE8M0`/32 quantizer (normal & `32x32` transpose).
//!   2. `quant_mxfp8_dual_bf16`: single-read dual-layout (`N` + `T`) `MXFP8` quantizer.
//!   3. `rtrl_q1d_fused_update_mxfp8`: double-buffered Tensor-Core 1D RTRL over `MXFP8` `Z_1D`.
//!   4. `rtrl_q2d_grad_mxfp8`: Tensor-Core 2D RTRL gradient accumulation over `MXFP8` `Z_2D`.
//!   5. `rtrl_q2d_chunk_fused_mxfp8`: SRAM-resident chunk-fused 2D RTRL advance (`AZ -> T^{-1} -> advance`).

const ptx = @import("ptx.zig");
const Quat = ptx.Quat;

var sm_tr_buf: [32 * 33]u16 align(128) addrspace(.shared) = undefined;
var sm_rtrl1d_buf: [16512]u16 align(128) addrspace(.shared) = undefined;
var sm_rtrl2d_grad_buf: [12288]u16 align(128) addrspace(.shared) = undefined;
var sm_rtrl2d_fused: [12288]u32 align(128) addrspace(.shared) = undefined;

inline fn emitMxfp8Quad(
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
    dst_ptr: u64,
    dst_sf: [*]addrspace(.global) u8,
    r_out: u32,
    kb: u32,
    n_tiles_k: u32,
    K_pad: u32,
    k_idx: u32,
    sub: u32,
) void {
    const mx = ptx.grp8MaxF32(@max(@max(@abs(v0), @abs(v1)), @max(@abs(v2), @abs(v3))));
    const sf: u8 = if (mx > 1.0e-30) ptx.cvtUe8m0Rp(mx * (1.0 / 448.0)) else 127;
    const inv_s = ptx.ue8m0ToInvF32(sf);
    ptx.stGlobalU32(
        dst_ptr + @as(u64, r_out) * @as(u64, K_pad) + @as(u64, k_idx),
        ptx.packE4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s),
    );
    if (sub == 0) dst_sf[ptx.sfSwizzleOffset(r_out, kb, n_tiles_k)] = sf;
}

export fn quant_mxfp8_bf16(
    noalias src_bf16: [*]addrspace(.global) const u16,
    is_trans: u32,
    noalias dst_e4m3: [*]addrspace(.global) u8,
    noalias dst_sf: [*]addrspace(.global) u8,
    Rows: u32,
    K: u32,
    K_pad: u32,
) callconv(.nvptx_kernel) void {
    const tid = ptx.tidX();
    const kb = ptx.ctaidX();
    const k_blocks = K_pad >> 5;
    if (kb >= k_blocks) return;
    const n_tiles_k = (k_blocks + 3) >> 2;
    const k_blk = kb << 5;
    const r_loc = tid >> 3;
    const sub = tid & 7;
    const r_blk = ptx.ctaidY() * 32;
    const r_out = r_blk + r_loc;
    const dst_ptr: u64 = @intFromPtr(dst_e4m3);

    if (is_trans == 0) {
        if (r_out >= Rows) return;
        const k_idx = k_blk + sub * 4;
        var v0: f32 = 0.0;
        var v1: f32 = 0.0;
        var v2: f32 = 0.0;
        var v3: f32 = 0.0;
        if (k_idx < K) {
            const p = ptx.ldGlobalV2U32(@intFromPtr(src_bf16) + (@as(u64, r_out) * @as(u64, K) + @as(u64, k_idx)) * 2);
            const a = ptx.unpackBf16x2(p[0]);
            const b = ptx.unpackBf16x2(p[1]);
            v0 = a[0];
            v1 = a[1];
            v2 = b[0];
            v3 = b[1];
        }
        emitMxfp8Quad(v0, v1, v2, v3, dst_ptr, dst_sf, r_out, kb, n_tiles_k, K_pad, k_idx, sub);
    } else {
        const sm_tr = ptx.smemPtrU32(&sm_tr_buf);
        var p0: u32 = 0;
        var p1: u32 = 0;
        if (k_blk + r_loc < K and r_blk + sub * 4 < Rows) {
            const raw = ptx.ldGlobalV2U32(
                @intFromPtr(src_bf16) + (@as(u64, k_blk + r_loc) * @as(u64, Rows) + @as(u64, r_blk + sub * 4)) * 2,
            );
            p0 = raw[0];
            p1 = raw[1];
        }
        const sm_w = sm_tr + (r_loc * 33 + sub * 4) * 2;
        ptx.stSharedU16(sm_w, @truncate(p0));
        ptx.stSharedU16(sm_w + 2, @truncate(p0 >> 16));
        ptx.stSharedU16(sm_w + 4, @truncate(p1));
        ptx.stSharedU16(sm_w + 6, @truncate(p1 >> 16));
        ptx.barSync();
        if (r_out < Rows) {
            const k0 = sub * 4;
            const v0 = ptx.bf16BitsToF32(ptx.ldSharedU16(sm_tr + ((k0 + 0) * 33 + r_loc) * 2));
            const v1 = ptx.bf16BitsToF32(ptx.ldSharedU16(sm_tr + ((k0 + 1) * 33 + r_loc) * 2));
            const v2 = ptx.bf16BitsToF32(ptx.ldSharedU16(sm_tr + ((k0 + 2) * 33 + r_loc) * 2));
            const v3 = ptx.bf16BitsToF32(ptx.ldSharedU16(sm_tr + ((k0 + 3) * 33 + r_loc) * 2));
            emitMxfp8Quad(v0, v1, v2, v3, dst_ptr, dst_sf, r_out, kb, n_tiles_k, K_pad, k_blk + k0, sub);
        }
    }
}

/// Single-read dual-layout MXFP8 quantizer: emits both row-wise `N` (`[M, N_pad]`) and transposed `T` (`[N, M_pad]`).
export fn quant_mxfp8_dual_bf16(
    noalias src_bf16: [*]addrspace(.global) const u16,
    noalias dst_n_e4: [*]addrspace(.global) u8,
    noalias dst_n_sf: [*]addrspace(.global) u8,
    noalias dst_t_e4: [*]addrspace(.global) u8,
    noalias dst_t_sf: [*]addrspace(.global) u8,
    M: u32,
    N: u32,
    M_pad: u32,
    N_pad: u32,
) callconv(.nvptx_kernel) void {
    const tid = ptx.tidX();
    const nb = ptx.ctaidX();
    const mb = ptx.ctaidY();
    const n_blocks = N_pad >> 5;
    const m_blocks = M_pad >> 5;
    if (nb >= n_blocks or mb >= m_blocks) return;
    const r_loc = tid >> 3;
    const sub = tid & 7;
    const m_blk = mb << 5;
    const n_blk = nb << 5;
    const m_idx = m_blk + r_loc;
    const n_idx = n_blk + sub * 4;
    var p0: u32 = 0;
    var p1: u32 = 0;
    if (m_idx < M and n_idx < N) {
        const raw = ptx.ldGlobalV2U32(@intFromPtr(src_bf16) + (@as(u64, m_idx) * @as(u64, N) + @as(u64, n_idx)) * 2);
        p0 = raw[0];
        p1 = raw[1];
    }
    if (m_idx < M) {
        const a = ptx.unpackBf16x2(p0);
        const b = ptx.unpackBf16x2(p1);
        emitMxfp8Quad(a[0], a[1], b[0], b[1], @intFromPtr(dst_n_e4), dst_n_sf, m_idx, nb, (n_blocks + 3) >> 2, N_pad, n_idx, sub);
    }
    const sm_tr = ptx.smemPtrU32(&sm_tr_buf);
    const sm_w = sm_tr + (r_loc * 33 + sub * 4) * 2;
    ptx.stSharedU16(sm_w, @truncate(p0));
    ptx.stSharedU16(sm_w + 2, @truncate(p0 >> 16));
    ptx.stSharedU16(sm_w + 4, @truncate(p1));
    ptx.stSharedU16(sm_w + 6, @truncate(p1 >> 16));
    ptx.barSync();
    const n_out = n_blk + r_loc;
    if (n_out < N) {
        const m0 = sub * 4;
        const v0 = ptx.bf16BitsToF32(ptx.ldSharedU16(sm_tr + ((m0 + 0) * 33 + r_loc) * 2));
        const v1 = ptx.bf16BitsToF32(ptx.ldSharedU16(sm_tr + ((m0 + 1) * 33 + r_loc) * 2));
        const v2 = ptx.bf16BitsToF32(ptx.ldSharedU16(sm_tr + ((m0 + 2) * 33 + r_loc) * 2));
        const v3 = ptx.bf16BitsToF32(ptx.ldSharedU16(sm_tr + ((m0 + 3) * 33 + r_loc) * 2));
        emitMxfp8Quad(v0, v1, v2, v3, @intFromPtr(dst_t_e4), dst_t_sf, n_out, mb, (m_blocks + 3) >> 2, M_pad, m_blk + m0, sub);
    }
}

inline fn smZ1dMxfp8Addr(sm_z: u32, r_loc: u32, c_u16: u32) u32 {
    return sm_z + r_loc * 128 + ((c_u16 >> 3) ^ (r_loc & 7)) * 16 + (c_u16 & 7) * 2;
}

inline fn smZ2dOutAddr(sm_w: u32, r_loc: u32, c_u16: u32) u32 {
    return sm_w + r_loc * 64 + ((c_u16 >> 3) ^ ((r_loc >> 1) & 3)) * 16 + (c_u16 & 7) * 2;
}

inline fn loadRtrl1dStage(
    sm_stage: u32,
    K_bf16: [*]addrspace(.global) const u16,
    Xn_bf16: [*]addrspace(.global) const u16,
    b: u32,
    C: u32,
    D: u32,
    kt: u32,
    row_blk: u32,
    col_blk: u32,
    tid: u32,
) void {
    const bc: u64 = @as(u64, b) * @as(u64, C);
    const d_u: u64 = D;
    if (tid < 256) {
        const kr: u32 = tid >> 3;
        const kc: u32 = tid & 7;
        const gk_m: u32 = row_blk + kc * 8;
        const vk = gk_m < D;
        ptx.cpAsync16(
            sm_stage + kr * 128 + (kc ^ (kr & 7)) * 16,
            @intFromPtr(K_bf16) + ((bc + @as(u64, kt + kr)) * d_u + @as(u64, if (vk) gk_m else 0)) * 2,
            if (vk) 16 else 0,
        );
    }
    const xr: u32 = tid >> 4;
    const xc: u32 = tid & 15;
    const gx: u32 = col_blk + xc * 8;
    const vx = gx < D;
    ptx.cpAsync16(
        sm_stage + 4096 + xr * 256 + (xc ^ (xr & 7)) * 16,
        @intFromPtr(Xn_bf16) + ((bc + @as(u64, kt + xr)) * d_u + @as(u64, if (vx) gx else 0)) * 2,
        if (vx) 16 else 0,
    );
    ptx.cpAsyncCommit();
}

inline fn rtrl1dAccumRowMxfp8(
    comptime half: usize,
    dh0_f32: [*]addrspace(.global) const f32,
    P_f32: [*]addrspace(.global) const f32,
    b_d: usize,
    q_off: u32,
    D: u32,
    comp: u32,
    sm_z: u32,
    sm_sf: u32,
    r_loc: u32,
    wn: u32,
    tid_g: u32,
    lb: u32,
    delta: [4][4]f32,
    g_acc: *[4][4]f32,
) void {
    const d0 = if (q_off < D) ptx.ldQuat(dh0_f32, b_d + q_off) else Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    const p0 = if (q_off < D) ptx.ldQuat(P_f32, b_d + q_off) else Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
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
    const sf_addr = sm_sf + r_loc * 4 + (wn >> 5);
    const s_old = ptx.ue8m0ToF32(ptx.ldSharedU8(sf_addr));
    var zn: [4][2]f32 = undefined;
    var mx: f32 = 0.0;
    inline for (0..4) |ns| {
        const sz_a = smZ1dMxfp8Addr(sm_z, r_loc, (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g);
        const z = ptx.unpackE4m3x2(ptx.ldSharedU16(sz_a));
        const zv0 = ptx.shflQuat4(z[0] * s_old, lb);
        const zv1 = ptx.shflQuat4(z[1] * s_old, lb);
        g_acc[ns][half * 2] += ptx.dot4F32(dr, zv0);
        g_acc[ns][half * 2 + 1] += ptx.dot4F32(dr, zv1);
        zn[ns] = .{
            ptx.dot4F32(pr, zv0) + delta[ns][half * 2],
            ptx.dot4F32(pr, zv1) + delta[ns][half * 2 + 1],
        };
        mx = @max(mx, @max(@abs(zn[ns][0]), @abs(zn[ns][1])));
    }
    mx = @max(mx, ptx.shflXorF32(mx, 1));
    mx = @max(mx, ptx.shflXorF32(mx, 2));
    const sf_new: u8 = if (mx > 1.0e-30) ptx.cvtUe8m0Rp(mx * (1.0 / 448.0)) else 0;
    const inv_new = ptx.ue8m0ToInvF32(sf_new);
    inline for (0..4) |ns| {
        ptx.stSharedU16(
            smZ1dMxfp8Addr(sm_z, r_loc, (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g),
            ptx.packE4m3x2(zn[ns][0] * inv_new, zn[ns][1] * inv_new),
        );
    }
    if (tid_g == 0) ptx.stSharedU8(sf_addr, sf_new);
}

export fn rtrl_q1d_fused_update_mxfp8(
    noalias dh0_f32: [*]addrspace(.global) const f32,
    noalias P_f32: [*]addrspace(.global) const f32,
    noalias K_bf16: [*]addrspace(.global) const u16,
    noalias Xn_bf16: [*]addrspace(.global) const u16,
    noalias z1d_e4m3: [*]addrspace(.global) u8,
    noalias z1d_sf: [*]addrspace(.global) u8,
    noalias grad_wu_f32: [*]addrspace(.global) f32,
    B: u32,
    C: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const col_blk = ptx.ctaidX() * 128;
    const row_blk = ptx.ctaidY() * 64;
    const bz = ptx.ctaidZ();
    if (bz >= B) return;
    const n_bz = ptx.gridDimZ();
    const tid = ptx.tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const wm = (warp >> 2) * 16;
    const wn = (warp & 3) * 32;
    const grp = lane >> 2;
    const tid_g = lane & 3;
    const lb = lane & ~@as(u32, 12);
    const comp = grp & 3;
    const r0_g = row_blk + wm + grp;
    const r1_g = r0_g + 8;
    const sm_root = ptx.smemPtrU32(&sm_rtrl1d_buf);
    const sm_z = sm_root + 24576;
    const sm_sf = sm_z + 8192;
    const zr = tid >> 3;
    const zc = tid & 7;
    const z_rg = row_blk + zr;
    const z_cg = col_blk + zc * 16;
    const z_valid = z_rg < D and z_cg < D;
    const z_sm_off = sm_z + zr * 128 + (zc ^ (zr & 7)) * 16;
    const sf_rg = row_blk + (tid >> 2);
    const sf_kb = (col_blk >> 5) + (tid & 3);
    const sf_valid = tid < 256 and sf_rg < D and sf_kb < (D >> 5);

    var g_acc: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
    var stage: u32 = 0;
    loadRtrl1dStage(sm_root, K_bf16, Xn_bf16, bz, C, D, 0, row_blk, col_blk, tid);
    var b: u32 = bz;
    while (b < B) : (b += n_bz) {
        const d_u: u64 = D;
        const d_sf: u64 = D >> 5;
        const z_base: u64 = @intFromPtr(z1d_e4m3) + @as(u64, b) * d_u * d_u;
        const sf_off: usize = @intCast((@as(u64, b) * d_u + @as(u64, sf_rg)) * d_sf + @as(u64, sf_kb));
        ptx.cpAsync16(
            z_sm_off,
            z_base + (@as(u64, if (z_valid) z_rg else 0) * d_u + @as(u64, if (z_valid) z_cg else 0)),
            if (z_valid) 16 else 0,
        );
        ptx.cpAsyncCommit();
        if (tid < 256) ptx.stSharedU8(sm_sf + tid, if (sf_valid) z1d_sf[sf_off] else 0);
        var delta: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
        var kt: u32 = 0;
        while (kt < C) : (kt += 32) {
            const has_next_kt = (kt + 32 < C);
            if (has_next_kt or (b + n_bz < B)) {
                loadRtrl1dStage(
                    sm_root + (stage ^ 1) * 12288,
                    K_bf16,
                    Xn_bf16,
                    if (has_next_kt) b else (b + n_bz),
                    C,
                    D,
                    if (has_next_kt) (kt + 32) else 0,
                    row_blk,
                    col_blk,
                    tid,
                );
                if (kt == 0) ptx.cpAsyncWait(2) else ptx.cpAsyncWait(1);
            } else if (kt == 0) {
                ptx.cpAsyncWait(1);
            } else {
                ptx.cpAsyncWait(0);
            }
            ptx.barSync();
            const sm_cur = sm_root + stage * 12288;
            ptx.tileMma64x128Bf16(&delta, sm_cur, sm_cur + 4096, wm, wn, lane);
            ptx.barSync();
            stage ^= 1;
        }
        if (b + n_bz < B) ptx.cpAsyncWait(1) else ptx.cpAsyncWait(0);
        ptx.barSync();
        const b_d: usize = @as(usize, b) * @as(usize, D);
        rtrl1dAccumRowMxfp8(0, dh0_f32, P_f32, b_d, r0_g & ~@as(u32, 3), D, comp, sm_z, sm_sf, wm + grp, wn, tid_g, lb, delta, &g_acc);
        rtrl1dAccumRowMxfp8(1, dh0_f32, P_f32, b_d, r1_g & ~@as(u32, 3), D, comp, sm_z, sm_sf, wm + grp + 8, wn, tid_g, lb, delta, &g_acc);
        ptx.barSync();
        if (z_valid) ptx.stGlobalV4U32(z_base + (@as(u64, z_rg) * d_u + @as(u64, z_cg)), ptx.ldSharedV4U32(z_sm_off));
        if (sf_valid) z1d_sf[sf_off] = ptx.ldSharedU8(sm_sf + tid);
        if (b + n_bz < B) ptx.barSync();
    }
    const d_u: u64 = D;
    const gw_ptr: u64 = @intFromPtr(grad_wu_f32);
    const gw0: u64 = @as(u64, r0_g) * d_u;
    const gw1: u64 = @as(u64, r1_g) * d_u;
    inline for (0..4) |ns| {
        const c0 = col_blk + wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
        if (c0 < D) {
            if (n_bz == 1) {
                if (r0_g < D) {
                    grad_wu_f32[@intCast(gw0 + c0)] += g_acc[ns][0];
                    grad_wu_f32[@intCast(gw0 + c0 + 1)] += g_acc[ns][1];
                }
                if (r1_g < D) {
                    grad_wu_f32[@intCast(gw1 + c0)] += g_acc[ns][2];
                    grad_wu_f32[@intCast(gw1 + c0 + 1)] += g_acc[ns][3];
                }
            } else {
                if (r0_g < D) {
                    ptx.redAddGlobalF32(gw_ptr + (gw0 + c0) * 4, g_acc[ns][0]);
                    ptx.redAddGlobalF32(gw_ptr + (gw0 + c0 + 1) * 4, g_acc[ns][1]);
                }
                if (r1_g < D) {
                    ptx.redAddGlobalF32(gw_ptr + (gw1 + c0) * 4, g_acc[ns][2]);
                    ptx.redAddGlobalF32(gw_ptr + (gw1 + c0 + 1) * 4, g_acc[ns][3]);
                }
            }
        }
    }
}

const Z2dFetch = struct { raw: [2]u32, s: f32 };

inline fn prefetchZ2d64x128(
    z_ptr: u64,
    z_sf: [*]addrspace(.global) const u8,
    kt: u32,
    K_rows: u32,
    col_blk: u32,
    N_cols: u32,
    zr: u32,
    zc: u32,
) Z2dFetch {
    const rg: u32 = kt + zr;
    const cg: u32 = col_blk + zc * 8;
    if (rg < K_rows and cg < N_cols) {
        return .{
            .raw = ptx.ldGlobalV2U32(z_ptr + @as(u64, rg) * @as(u64, N_cols) + @as(u64, cg)),
            .s = ptx.ue8m0ToF32(z_sf[@as(usize, rg) * @as(usize, N_cols >> 5) + @as(usize, cg >> 5)]),
        };
    }
    return .{ .raw = .{ 0, 0 }, .s = 0.0 };
}

inline fn storeZ2d64x128(smB: u32, f: Z2dFetch, zr: u32, zc: u32) void {
    const p0 = ptx.unpackE4m3x2(@truncate(f.raw[0]));
    const p1 = ptx.unpackE4m3x2(@truncate(f.raw[0] >> 16));
    const p2 = ptx.unpackE4m3x2(@truncate(f.raw[1]));
    const p3 = ptx.unpackE4m3x2(@truncate(f.raw[1] >> 16));
    ptx.stSharedV4U32(smB + zr * 256 + (zc ^ (zr & 7)) * 16, .{
        ptx.packBf16x2(p0[0] * f.s, p0[1] * f.s),
        ptx.packBf16x2(p1[0] * f.s, p1[1] * f.s),
        ptx.packBf16x2(p2[0] * f.s, p2[1] * f.s),
        ptx.packBf16x2(p3[0] * f.s, p3[1] * f.s),
    });
}

/// Software-pipelined double-buffered `64x128` 2D RTRL gradient accumulation over MXFP8 `Z_2D`.
export fn rtrl_q2d_grad_mxfp8(
    noalias Dpack_bf16: [*]addrspace(.global) const u16,
    noalias z2d_e4m3: [*]addrspace(.global) const u8,
    noalias z2d_sf: [*]addrspace(.global) const u8,
    noalias grad_win_f32: [*]addrspace(.global) f32,
    K: u32,
    d_h: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    const col_blk = ptx.ctaidX() * 128;
    const row_blk = ptx.ctaidY() * 64;
    const h = ptx.ctaidZ();
    const tid = ptx.tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const wm = (warp >> 2) * 16;
    const wn = (warp & 3) * 32;
    const grp = lane >> 2;
    const tid_g = lane & 3;
    const sm_root = ptx.smemPtrU32(&sm_rtrl2d_grad_buf);
    const dp_ptr: u64 = @intFromPtr(Dpack_bf16) + @as(u64, h) * @as(u64, K) * @as(u64, d_h) * 2;
    const z_ptr: u64 = @intFromPtr(z2d_e4m3) + @as(u64, h) * @as(u64, K) * @as(u64, D);
    const z_sf_h = z2d_sf + @as(usize, h) * @as(usize, K) * @as(usize, D >> 5);
    const kr: u32 = tid >> 3;
    const kc: u32 = tid & 7;
    const gc: u32 = row_blk + kc * 8;
    const a_sm_rel: u32 = kr * 128 + (kc ^ (kr & 7)) * 16;
    const zr: u32 = tid >> 4;
    const zc: u32 = tid & 15;

    var acc: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
    var stage: u32 = 0;
    if (K > 0) {
        if (tid < 256) {
            const ok = kr < K and gc < d_h;
            ptx.cpAsync16(
                sm_root + a_sm_rel,
                dp_ptr + (@as(u64, if (ok) kr else 0) * @as(u64, d_h) + @as(u64, if (ok) gc else 0)) * 2,
                if (ok) 16 else 0,
            );
        }
        ptx.cpAsyncCommit();
        storeZ2d64x128(sm_root + 4096, prefetchZ2d64x128(z_ptr, z_sf_h, 0, K, col_blk, D, zr, zc), zr, zc);
        ptx.cpAsyncWait(0);
        ptx.barSync();
    }
    var kt: u32 = 0;
    while (kt < K) : (kt += 32) {
        const has_next = (kt + 32 < K);
        const sm_next = sm_root + (stage ^ 1) * 12288;
        var next_z: Z2dFetch = undefined;
        if (has_next) {
            if (tid < 256) {
                const gk = kt + 32 + kr;
                const ok = gk < K and gc < d_h;
                ptx.cpAsync16(
                    sm_next + a_sm_rel,
                    dp_ptr + (@as(u64, if (ok) gk else 0) * @as(u64, d_h) + @as(u64, if (ok) gc else 0)) * 2,
                    if (ok) 16 else 0,
                );
            }
            ptx.cpAsyncCommit();
            next_z = prefetchZ2d64x128(z_ptr, z_sf_h, kt + 32, K, col_blk, D, zr, zc);
        }
        const sm_cur = sm_root + stage * 12288;
        ptx.tileMma64x128Bf16(&acc, sm_cur, sm_cur + 4096, wm, wn, lane);
        if (has_next) {
            storeZ2d64x128(sm_next + 4096, next_z, zr, zc);
            ptx.cpAsyncWait(0);
            ptx.barSync();
            stage ^= 1;
        }
    }
    const r0_g = row_blk + wm + grp;
    const r1_g = r0_g + 8;
    const gw_base: usize = @as(usize, h) * @as(usize, d_h) * @as(usize, D);
    inline for (0..4) |ns| {
        const c0 = col_blk + wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
        if (c0 < D) {
            if (r0_g < d_h) {
                grad_win_f32[gw_base + @as(usize, r0_g) * @as(usize, D) + c0] += acc[ns][0];
                grad_win_f32[gw_base + @as(usize, r0_g) * @as(usize, D) + c0 + 1] += acc[ns][1];
            }
            if (r1_g < d_h) {
                grad_win_f32[gw_base + @as(usize, r1_g) * @as(usize, D) + c0] += acc[ns][2];
                grad_win_f32[gw_base + @as(usize, r1_g) * @as(usize, D) + c0 + 1] += acc[ns][3];
            }
        }
    }
}

inline fn rank8TermFwd(smA: u32, smB: u32, comptime t_id: u32, r0: u32, bn: u32, tid_g: u32, k_end: u32) [4]f32 {
    var acc = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
    const a_t = t_id * 512;
    const b_t = t_id * 256 + bn * 16;
    const ar0 = a_t + r0 * 16;
    const ar1 = ar0 + 8 * 16;
    const sa0 = (r0 & 3) << 2;
    const sb = (bn & 3) << 2;
    var k_blk: u32 = 0;
    while (k_blk < k_end) : (k_blk += 1) {
        const kp0 = k_blk * 8 + tid_g;
        const kp1 = kp0 + 4;
        const a: [4]u32 = .{
            ptx.ldSharedU32(smA, ar0 + (kp0 ^ sa0)),
            ptx.ldSharedU32(smA, ar1 + (kp0 ^ sa0)),
            ptx.ldSharedU32(smA, ar0 + (kp1 ^ sa0)),
            ptx.ldSharedU32(smA, ar1 + (kp1 ^ sa0)),
        };
        ptx.mmaM16N8K16Bf16(&acc, a, ptx.ldSharedU32(smB, b_t + (kp0 ^ sb)), ptx.ldSharedU32(smB, b_t + (kp1 ^ sb)));
    }
    return acc;
}

inline fn loadRank8TinvFwd(smA: u32, Tinv_f32: [*]addrspace(.global) const f32, ti_base: usize, tid: u32) void {
    inline for (0..4) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const i: u32 = idx >> 4;
        const jp: u32 = idx & 15;
        const o0 = ti_base + @as(usize, i) * 32 + @as(usize, jp) * 2;
        const a0 = Quat{ .r = Tinv_f32[o0], .x = Tinv_f32[o0 + 1024], .y = Tinv_f32[o0 + 2048], .z = Tinv_f32[o0 + 3072] };
        const a1 = Quat{ .r = Tinv_f32[o0 + 1], .x = Tinv_f32[o0 + 1025], .y = Tinv_f32[o0 + 2049], .z = Tinv_f32[o0 + 3073] };
        const dst_a = i * 16 + (jp ^ ((i & 3) << 2));
        ptx.stSharedU32(smA, 0 * 512 + dst_a, ptx.packBf16x2(a0.r + a0.x, a1.r + a1.x));
        ptx.stSharedU32(smA, 1 * 512 + dst_a, ptx.packBf16x2(a0.z - a0.y, a1.z - a1.y));
        ptx.stSharedU32(smA, 2 * 512 + dst_a, ptx.packBf16x2(a0.r - a0.x, a1.r - a1.x));
        ptx.stSharedU32(smA, 3 * 512 + dst_a, ptx.packBf16x2(a0.y + a0.z, a1.y + a1.z));
        ptx.stSharedU32(smA, 4 * 512 + dst_a, ptx.packBf16x2(a0.x + a0.z, a1.x + a1.z));
        ptx.stSharedU32(smA, 5 * 512 + dst_a, ptx.packBf16x2(a0.x - a0.z, a1.x - a1.z));
        ptx.stSharedU32(smA, 6 * 512 + dst_a, ptx.packBf16x2(a0.r + a0.y, a1.r + a1.y));
        ptx.stSharedU32(smA, 7 * 512 + dst_a, ptx.packBf16x2(a0.r - a0.y, a1.r - a1.y));
    }
}

inline fn packRank8B(smB: u32, dst_b: u32, q0: Quat, q1: Quat) void {
    ptx.stSharedU32(smB, 0 * 256 + dst_b, ptx.packBf16x2(q0.r + q0.x, q1.r + q1.x));
    ptx.stSharedU32(smB, 1 * 256 + dst_b, ptx.packBf16x2(q0.y - q0.z, q1.y - q1.z));
    ptx.stSharedU32(smB, 2 * 256 + dst_b, ptx.packBf16x2(q0.y + q0.z, q1.y + q1.z));
    ptx.stSharedU32(smB, 3 * 256 + dst_b, ptx.packBf16x2(q0.r - q0.x, q1.r - q1.x));
    ptx.stSharedU32(smB, 4 * 256 + dst_b, ptx.packBf16x2(q0.x + q0.y, q1.x + q1.y));
    ptx.stSharedU32(smB, 5 * 256 + dst_b, ptx.packBf16x2(q0.x - q0.y, q1.x - q1.y));
    ptx.stSharedU32(smB, 6 * 256 + dst_b, ptx.packBf16x2(q0.r - q0.z, q1.r - q1.z));
    ptx.stSharedU32(smB, 7 * 256 + dst_b, ptx.packBf16x2(q0.r + q0.z, q1.r + q1.z));
}

inline fn evalRank8Fwd(smA: u32, smB: u32, warp: u32, lane: u32) [4][4]f32 {
    const m_blk: u32 = warp & 1;
    const n_warp: u32 = (warp >> 1) * 8;
    const grp = lane >> 2;
    const tid_g = lane & 3;
    const r0 = m_blk * 16 + grp;
    const bn = n_warp + grp;
    const k_end: u32 = if (m_blk == 0) 1 else 2;

    var cx = rank8TermFwd(smA, smB, 0, r0, bn, tid_g, k_end);
    var cr = rank8TermFwd(smA, smB, 1, r0, bn, tid_g, k_end);
    var cy = rank8TermFwd(smA, smB, 2, r0, bn, tid_g, k_end);
    var cz = rank8TermFwd(smA, smB, 3, r0, bn, tid_g, k_end);
    const t5 = rank8TermFwd(smA, smB, 4, r0, bn, tid_g, k_end);
    const t6 = rank8TermFwd(smA, smB, 5, r0, bn, tid_g, k_end);
    const t7 = rank8TermFwd(smA, smB, 6, r0, bn, tid_g, k_end);
    const t8 = rank8TermFwd(smA, smB, 7, r0, bn, tid_g, k_end);

    inline for (0..4) |e| {
        const s56 = 0.5 * (t5[e] + t6[e]);
        const d56 = 0.5 * (t5[e] - t6[e]);
        const s78 = 0.5 * (t7[e] + t8[e]);
        const d78 = 0.5 * (t7[e] - t8[e]);
        cr[e] += s78 - s56;
        cx[e] -= s78 + s56;
        cy[e] += d56 + d78;
        cz[e] += d56 - d78;
    }
    return .{ cr, cx, cy, cz };
}

inline fn smSwzBf16(base: u32, row: u32, col: u32) u32 {
    return base + row * 128 + ((col >> 3) ^ (row & 7)) * 16 + (col & 7) * 2;
}

/// Chunk-fused SRAM-resident 2D RTRL advance over MXFP8 `Z_2D` (`M_h <= 64`):
/// loads `Z_2D` once into `48 KiB` static SRAM, sweeps all `n_ch` chunks (`AZ -> T^{-1} -> advance`),
/// and quantizes/stores `Z_2D` once at tile exit (eliminating intermediate HBM bounces).
export fn rtrl_q2d_chunk_fused_mxfp8(
    noalias A_init_f32: [*]addrspace(.global) const f32,
    noalias A_end_f32: [*]addrspace(.global) const f32,
    noalias Tinv_f32: [*]addrspace(.global) const f32,
    noalias G_end_f32: [*]addrspace(.global) const f32,
    noalias Xn_bf16: [*]addrspace(.global) const u16,
    noalias gw_f32: [*]addrspace(.global) const f32,
    noalias z2d_e4m3: [*]addrspace(.global) u8,
    noalias z2d_sf: [*]addrspace(.global) u8,
    B: u32,
    C: u32,
    n_ch: u32,
    M_h: u32,
    D: u32,
) callconv(.nvptx_kernel) void {
    @setEvalBranchQuota(10000);
    const d_blk: u32 = ptx.ctaidX() * 32;
    const bh: u32 = ptx.ctaidY();
    const tid: u32 = ptx.tidX();
    const warp: u32 = tid >> 5;
    const lane: u32 = tid & 31;
    const wm: u32 = (warp >> 1) * 16;
    const wn: u32 = (warp & 1) * 32;
    const grp: u32 = lane >> 2;
    const tid_g: u32 = lane & 3;
    const r0: u32 = wm + grp;
    const r1: u32 = r0 + 8;
    const row0_r8: u32 = (warp & 1) * 16 + grp;
    const row1_r8: u32 = row0_r8 + 8;
    const n_warp_r8: u32 = (warp >> 1) * 8;

    const sm_root: u32 = ptx.smemPtrU32(&sm_rtrl2d_fused);
    const sm_z: u32 = sm_root;
    const sm_w: u32 = sm_z + 16384;
    const sm_r8_A: u32 = sm_w + 8192;
    const sm_r8_B: u32 = sm_r8_A + 16384;

    const b: u32 = bh % B;
    const d_u: u64 = D;
    const d_sf_u: u64 = D >> 5;
    const d4_u: u64 = 4 * d_u;
    const d4_sf_u: u64 = 4 * d_sf_u;
    const z_bh_ptr: u64 = @intFromPtr(z2d_e4m3) + @as(u64, bh) * @as(u64, M_h) * d4_u;
    const z_sf_bh = z2d_sf + @as(usize, bh) * @as(usize, M_h) * @as(usize, d4_sf_u);

    // 1. Load MXFP8 `Z_2D[bh, 0..M_h, 0..4, d_blk..+32]` ONCE into swizzled `BF16` SRAM (`sm_z`).
    const zr: u32 = tid >> 2;
    const zc: u32 = tid & 3;
    var m_slab: u32 = 0;
    while (m_slab < M_h) : (m_slab += 32) {
        const sm_zs = sm_z + (m_slab >> 5) * 8192;
        const m_g: u32 = m_slab + zr;
        inline for (0..2) |h2| {
            const sm_zh = sm_zs + @as(u32, @intCast(h2)) * 4096;
            if (m_g < M_h) {
                const q_idx: u64 = @as(u64, @intCast(h2)) * 2 + (zc >> 1);
                const c_off: u64 = @as(u64, d_blk) + @as(u64, (zc & 1) * 16);
                const raw = ptx.ldGlobalV4U32(z_bh_ptr + (@as(u64, m_g) * 4 + q_idx) * d_u + c_off);
                const s = ptx.ue8m0ToF32(z_sf_bh[@intCast((@as(u64, m_g) * 4 + q_idx) * d_sf_u + @as(u64, d_blk >> 5))]);
                inline for (0..2) |half| {
                    const w0 = raw[half * 2];
                    const w1 = raw[half * 2 + 1];
                    const p0 = ptx.unpackE4m3x2(@truncate(w0));
                    const p1 = ptx.unpackE4m3x2(@truncate(w0 >> 16));
                    const p2 = ptx.unpackE4m3x2(@truncate(w1));
                    const p3 = ptx.unpackE4m3x2(@truncate(w1 >> 16));
                    const xc: u32 = zc * 2 + @as(u32, @intCast(half));
                    ptx.stSharedV4U32(sm_zh + zr * 128 + (xc ^ (zr & 7)) * 16, .{
                        ptx.packBf16x2(p0[0] * s, p0[1] * s),
                        ptx.packBf16x2(p1[0] * s, p1[1] * s),
                        ptx.packBf16x2(p2[0] * s, p2[1] * s),
                        ptx.packBf16x2(p3[0] * s, p3[1] * s),
                    });
                }
            } else {
                inline for (0..2) |half| {
                    const xc: u32 = zc * 2 + @as(u32, @intCast(half));
                    ptx.stSharedV4U32(sm_zh + zr * 128 + (xc ^ (zr & 7)) * 16, .{ 0, 0, 0, 0 });
                }
            }
        }
    }
    ptx.barSync();

    // 2. Sweep all `n_ch` chunks strictly inside SRAM (`AZ -> Rank-8 T^{-1} -> G_end * Z + A_end^T @ W`).
    const a_sm_off: u32 = sm_r8_B + zr * 64 + (zc ^ ((zr >> 1) & 3)) * 16;
    var ch_i: u32 = 0;
    while (ch_i < n_ch) : (ch_i += 1) {
        const ch_g: usize = @as(usize, bh) * @as(usize, n_ch) + @as(usize, ch_i);
        const a_base: usize = ch_g * 32 * @as(usize, M_h);

        // 2a. `AZ = sum_{m_slab} A_init[bh, ch_i, :, m_slab..+32] @ Z_2D[m_slab..+32]` (`sm_z -> sm_w`)
        m_slab = 0;
        while (m_slab < M_h) : (m_slab += 32) {
            const sm_zs = sm_z + (m_slab >> 5) * 8192;
            const m_g: u32 = m_slab + zr;
            var av_init: [4]u32 = .{ 0, 0, 0, 0 };
            if (m_g < M_h) {
                inline for (0..4) |p| {
                    const t0: u32 = zc * 8 + @as(u32, @intCast(p)) * 2;
                    av_init[p] = ptx.packBf16x2(
                        A_init_f32[a_base + @as(usize, t0) * @as(usize, M_h) + m_g],
                        A_init_f32[a_base + @as(usize, t0 + 1) * @as(usize, M_h) + m_g],
                    );
                }
            }
            ptx.stSharedV4U32(a_sm_off, av_init);
            ptx.barSync();

            inline for (0..2) |h2| {
                var az: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
                ptx.tileMma32x64Bf16(&az, sm_r8_B, sm_zs + @as(u32, @intCast(h2)) * 4096, wm, wn, lane);
                const sm_wh = sm_w + @as(u32, @intCast(h2)) * 4096;
                inline for (0..4) |ns| {
                    const col = wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
                    const sw0 = smSwzBf16(sm_wh, r0, col);
                    const sw1 = smSwzBf16(sm_wh, r1, col);
                    if (m_slab == 0) {
                        ptx.stSharedU32Byte(sw0, ptx.packBf16x2(az[ns][0], az[ns][1]));
                        ptx.stSharedU32Byte(sw1, ptx.packBf16x2(az[ns][2], az[ns][3]));
                    } else {
                        const prev0 = ptx.unpackBf16x2(ptx.ldSharedU32Byte(sw0));
                        const prev1 = ptx.unpackBf16x2(ptx.ldSharedU32Byte(sw1));
                        ptx.stSharedU32Byte(sw0, ptx.packBf16x2(prev0[0] + az[ns][0], prev0[1] + az[ns][1]));
                        ptx.stSharedU32Byte(sw1, ptx.packBf16x2(prev1[0] + az[ns][2], prev1[1] + az[ns][3]));
                    }
                }
            }
            ptx.barSync();
        }

        // 2b. `W_rtrl = T^{-1}[bh, ch_i] * (gamma * Xn - beta * AZ)` (`sm_w -> sm_w` in-place)
        loadRank8TinvFwd(sm_r8_A, Tinv_f32, ch_g * 4096, tid);
        ptx.barSync();

        const gw_ch_base: usize = (@as(usize, bh) * @as(usize, C) + @as(usize, ch_i) * 32) * 4;
        const xn_base: usize = (@as(usize, b) * @as(usize, C) + @as(usize, ch_i) * 32) * @as(usize, D);
        inline for (0..2) |tile| {
            const t_off: u32 = @as(u32, @intCast(tile)) * 16;
            inline for (0..2) |it| {
                const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
                const kp: u32 = idx >> 4;
                const nl: u32 = idx & 15;
                const c_loc: u32 = t_off + nl;
                const col_g: u32 = d_blk + c_loc;
                const t0: u32 = 2 * kp;
                const t1: u32 = t0 + 1;
                const gw0 = ptx.ldQuat(gw_f32, gw_ch_base + @as(usize, t0) * 4);
                const gw1 = ptx.ldQuat(gw_f32, gw_ch_base + @as(usize, t1) * 4);
                const qm0 = ptx.quatCayleyMu(gw0.r, gw0.x, gw0.y, gw0.z);
                const qm1 = ptx.quatCayleyMu(gw1.r, gw1.x, gw1.y, gw1.z);
                const x0 = ptx.bf16BitsToF32(Xn_bf16[xn_base + @as(usize, t0) * @as(usize, D) + col_g]);
                const x1 = ptx.bf16BitsToF32(Xn_bf16[xn_base + @as(usize, t1) * @as(usize, D) + col_g]);
                const az0 = Quat{
                    .r = ptx.bf16BitsToF32(ptx.ldSharedU16(smSwzBf16(sm_w, t0, c_loc))),
                    .x = ptx.bf16BitsToF32(ptx.ldSharedU16(smSwzBf16(sm_w, t0, 32 + c_loc))),
                    .y = ptx.bf16BitsToF32(ptx.ldSharedU16(smSwzBf16(sm_w + 4096, t0, c_loc))),
                    .z = ptx.bf16BitsToF32(ptx.ldSharedU16(smSwzBf16(sm_w + 4096, t0, 32 + c_loc))),
                };
                const az1 = Quat{
                    .r = ptx.bf16BitsToF32(ptx.ldSharedU16(smSwzBf16(sm_w, t1, c_loc))),
                    .x = ptx.bf16BitsToF32(ptx.ldSharedU16(smSwzBf16(sm_w, t1, 32 + c_loc))),
                    .y = ptx.bf16BitsToF32(ptx.ldSharedU16(smSwzBf16(sm_w + 4096, t1, c_loc))),
                    .z = ptx.bf16BitsToF32(ptx.ldSharedU16(smSwzBf16(sm_w + 4096, t1, 32 + c_loc))),
                };
                const b0 = Quat{ .r = 1.0 - qm0.mu.r, .x = -qm0.mu.x, .y = -qm0.mu.y, .z = -qm0.mu.z };
                const b1 = Quat{ .r = 1.0 - qm1.mu.r, .x = -qm1.mu.x, .y = -qm1.mu.y, .z = -qm1.mu.z };
                const ba0 = ptx.qMul(b0, az0);
                const ba1 = ptx.qMul(b1, az1);
                const q0 = Quat{
                    .r = ptx.fmaF32(qm0.gamma.r, x0, -ba0.r),
                    .x = ptx.fmaF32(qm0.gamma.x, x0, -ba0.x),
                    .y = ptx.fmaF32(qm0.gamma.y, x0, -ba0.y),
                    .z = ptx.fmaF32(qm0.gamma.z, x0, -ba0.z),
                };
                const q1 = Quat{
                    .r = ptx.fmaF32(qm1.gamma.r, x1, -ba1.r),
                    .x = ptx.fmaF32(qm1.gamma.x, x1, -ba1.x),
                    .y = ptx.fmaF32(qm1.gamma.y, x1, -ba1.y),
                    .z = ptx.fmaF32(qm1.gamma.z, x1, -ba1.z),
                };
                packRank8B(sm_r8_B, nl * 16 + (kp ^ ((nl & 3) << 2)), q0, q1);
            }
            ptx.barSync();

            const out_c = evalRank8Fwd(sm_r8_A, sm_r8_B, warp, lane);
            const c0: u32 = t_off + n_warp_r8 + 2 * tid_g;
            inline for (0..4) |p| {
                const sm_wp = sm_w + @as(u32, @intCast(p >> 1)) * 4096;
                const col64 = @as(u32, @intCast(p & 1)) * 32 + c0;
                ptx.stSharedU32Byte(smSwzBf16(sm_wp, row0_r8, col64), ptx.packBf16x2(out_c[p][0], out_c[p][1]));
                ptx.stSharedU32Byte(smSwzBf16(sm_wp, row1_r8, col64), ptx.packBf16x2(out_c[p][2], out_c[p][3]));
            }
            ptx.barSync();
        }

        // 2c. `Z_2D[m_slab..+32] = G_end * Z_2D + A_end^T @ W_rtrl` (`sm_z` in-place)
        const ge_base: usize = ch_g * @as(usize, M_h);
        m_slab = 0;
        while (m_slab < M_h) : (m_slab += 32) {
            const sm_zs = sm_z + (m_slab >> 5) * 8192;
            const g_end0: f32 = if (m_slab + r0 < M_h) G_end_f32[ge_base + m_slab + r0] else 0.0;
            const g_end1: f32 = if (m_slab + r1 < M_h) G_end_f32[ge_base + m_slab + r1] else 0.0;
            var av_end: [4]u32 = undefined;
            inline for (0..4) |p| {
                const m0: u32 = m_slab + zc * 8 + @as(u32, @intCast(p)) * 2;
                av_end[p] = ptx.packBf16x2(
                    if (m0 < M_h) A_end_f32[a_base + @as(usize, zr) * @as(usize, M_h) + m0] else 0.0,
                    if (m0 + 1 < M_h) A_end_f32[a_base + @as(usize, zr) * @as(usize, M_h) + m0 + 1] else 0.0,
                );
            }
            ptx.stSharedV4U32(a_sm_off, av_end);
            ptx.barSync();

            inline for (0..2) |h2| {
                var delta: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
                ptx.tileMma32x64Bf16(&delta, sm_r8_B, sm_w + @as(u32, @intCast(h2)) * 4096, wm, wn, lane);
                const sm_zh = sm_zs + @as(u32, @intCast(h2)) * 4096;
                inline for (0..4) |ns| {
                    const col = wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
                    const sz0 = smSwzBf16(sm_zh, r0, col);
                    const sz1 = smSwzBf16(sm_zh, r1, col);
                    const z0 = ptx.unpackBf16x2(ptx.ldSharedU32Byte(sz0));
                    const z1 = ptx.unpackBf16x2(ptx.ldSharedU32Byte(sz1));
                    ptx.stSharedU32Byte(sz0, ptx.packBf16x2(ptx.fmaF32(g_end0, z0[0], delta[ns][0]), ptx.fmaF32(g_end0, z0[1], delta[ns][1])));
                    ptx.stSharedU32Byte(sz1, ptx.packBf16x2(ptx.fmaF32(g_end1, z1[0], delta[ns][2]), ptx.fmaF32(g_end1, z1[1], delta[ns][3])));
                }
            }
            ptx.barSync();
        }
    }

    // 3. Quantize & write MXFP8 `Z_2D[bh, 0..M_h, 0..4, d_blk..+32]` ONCE to HBM (coalesced via `sm_w`).
    const z_sm_off: u32 = sm_w + zr * 64 + (zc ^ ((zr >> 1) & 3)) * 16;
    m_slab = 0;
    while (m_slab < M_h) : (m_slab += 32) {
        const sm_zs = sm_z + (m_slab >> 5) * 8192;
        const m_g: u32 = m_slab + zr;
        inline for (0..2) |h2| {
            const sm_zh = sm_zs + @as(u32, @intCast(h2)) * 4096;
            const q_idx: u64 = @as(u64, @intCast(h2)) * 2 + (wn >> 5);
            inline for (0..2) |half| {
                const r_loc: u32 = if (half == 0) r0 else r1;
                var zn: [4][2]f32 = undefined;
                var mx: f32 = 0.0;
                inline for (0..4) |ns| {
                    const col = wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
                    const zv = ptx.unpackBf16x2(ptx.ldSharedU32Byte(smSwzBf16(sm_zh, r_loc, col)));
                    zn[ns] = zv;
                    mx = @max(mx, @max(@abs(zv[0]), @abs(zv[1])));
                }
                mx = @max(mx, ptx.shflXorF32(mx, 1));
                mx = @max(mx, ptx.shflXorF32(mx, 2));
                const sf_new: u8 = if (mx > 1.0e-30) ptx.cvtUe8m0Rp(mx * (1.0 / 448.0)) else 0;
                const inv_new = ptx.ue8m0ToInvF32(sf_new);
                inline for (0..4) |ns| {
                    ptx.stSharedU16(
                        smZ2dOutAddr(sm_w, r_loc, (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g),
                        ptx.packE4m3x2(zn[ns][0] * inv_new, zn[ns][1] * inv_new),
                    );
                }
                if (tid_g == 0 and m_slab + r_loc < M_h) {
                    z_sf_bh[@intCast((@as(u64, m_slab + r_loc) * 4 + q_idx) * d_sf_u + @as(u64, d_blk >> 5))] = sf_new;
                }
            }
            ptx.barSync();
            if (m_g < M_h) {
                const q_store: u64 = @as(u64, @intCast(h2)) * 2 + (zc >> 1);
                const c_off: u64 = @as(u64, d_blk) + @as(u64, (zc & 1) * 16);
                ptx.stGlobalV4U32(z_bh_ptr + (@as(u64, m_g) * 4 + q_store) * d_u + c_off, ptx.ldSharedV4U32(z_sm_off));
            }
            ptx.barSync();
        }
    }
}
