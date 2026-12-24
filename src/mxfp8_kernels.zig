//! Pure-Zig Blackwell Native MXFP8 (`sm_120a` / `sm_100a`) PTX Kernels (`src/mxfp8_kernels.zig`).
//!   1. `quant_mxfp8_bf16`: vectorized `E4M3` + swizzled `UE8M0`/32 quantizer (normal & `32x32` transpose).
//!   2. `quant_mxfp8_dual_bf16`: single-read dual-layout (`N` + `T`) `MXFP8` quantizer.
//!   3. `rtrl_q1d_fused_update_mxfp8`: double-buffered `64x128` Tensor-Core 1D RTRL over `MXFP8` `Z_1D`.

const ptx = @import("ptx.zig");
const Quat = ptx.Quat;

var sm_tr_buf: [32 * 33]u16 align(128) addrspace(.shared) = undefined;
var sm_rtrl1d_buf: [16512]u16 align(128) addrspace(.shared) = undefined;
var sm_muon_sq: [8]f32 align(128) addrspace(.shared) = undefined;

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

export fn muon_nesterov_sq_bf16(
    noalias grad_f32: [*]addrspace(.global) const f32,
    noalias m_bf16: [*]addrspace(.global) u16,
    m_base_elem: u32,
    s: f32,
    noalias mat_offs: [*]addrspace(.global) const u64,
    noalias out_part_sq: [*]addrspace(.global) f32,
    noalias out_g_sq: [*]addrspace(.global) f32,
    mat_elems: u32,
    beta1: f32,
    n_by: u32,
) callconv(.nvptx_kernel) void {
    const mat = ptx.ctaidX();
    const blk = ptx.ctaidY();
    const tid = ptx.tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const src_base: usize = @intCast(mat_offs[mat]);
    const m_ptr: u64 = @intFromPtr(m_bf16);
    const m_sub: u64 = m_base_elem;
    const n4: u32 = mat_elems >> 2;
    const stride: u32 = n_by * 256;
    const one_m_b: f32 = 1.0 - beta1;
    var iv: u32 = blk * 256 + tid;
    var acc: f32 = 0.0;
    var gsq: f32 = 0.0;
    while (iv < n4) : (iv += stride) {
        const sidx = src_base + @as(usize, iv) * 4;
        const midx: u64 = @as(u64, sidx) - m_sub;
        const gq = ptx.ldQuat(grad_f32, sidx);
        const mp = ptx.ldGlobalV2U32(m_ptr + midx * 2);
        const m01 = ptx.unpackBf16x2(mp[0]);
        const m23 = ptx.unpackBf16x2(mp[1]);
        const g0 = gq.r * s;
        const g1 = gq.x * s;
        const g2 = gq.y * s;
        const g3 = gq.z * s;
        gsq = ptx.fmaF32(g0, g0, ptx.fmaF32(g1, g1, ptx.fmaF32(g2, g2, ptx.fmaF32(g3, g3, gsq))));
        const mr = ptx.fmaF32(beta1, m01[0], one_m_b * g0);
        const mx = ptx.fmaF32(beta1, m01[1], one_m_b * g1);
        const my = ptx.fmaF32(beta1, m23[0], one_m_b * g2);
        const mz = ptx.fmaF32(beta1, m23[1], one_m_b * g3);
        ptx.stGlobalV2U32(m_ptr + midx * 2, .{ ptx.packBf16x2(mr, mx), ptx.packBf16x2(my, mz) });
        const br = ptx.fmaF32(beta1, mr, one_m_b * g0);
        const bx = ptx.fmaF32(beta1, mx, one_m_b * g1);
        const by = ptx.fmaF32(beta1, my, one_m_b * g2);
        const bz = ptx.fmaF32(beta1, mz, one_m_b * g3);
        acc = ptx.fmaF32(br, br, ptx.fmaF32(bx, bx, ptx.fmaF32(by, by, ptx.fmaF32(bz, bz, acc))));
    }
    const sm = ptx.smemPtrU32(&sm_muon_sq);
    const ws = ptx.warpSumF32(acc);
    const wgs = ptx.warpSumF32(gsq);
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

export fn muon_norm_to_f16_bf16(
    noalias grad_f32: [*]addrspace(.global) const f32,
    noalias m_bf16: [*]addrspace(.global) const u16,
    m_base_elem: u32,
    s: f32,
    noalias mat_offs: [*]addrspace(.global) const u64,
    noalias part_sq: [*]addrspace(.global) const f32,
    noalias out_X_f16: [*]addrspace(.global) u16,
    mat_elems: u32,
    beta1: f32,
    n_by: u32,
) callconv(.nvptx_kernel) void {
    const mat = ptx.ctaidX();
    const blk = ptx.ctaidY();
    const tid = ptx.tidX();
    const lane = tid & 31;
    var p_loc: f32 = 0.0;
    const pbase: usize = @as(usize, mat) * @as(usize, n_by);
    var pi: u32 = lane;
    while (pi < n_by) : (pi += 32) p_loc += part_sq[pbase + pi];
    const tot = ptx.warpSumF32(p_loc);
    const inv_n = ptx.rsqrtExactF32(tot * (1.02 * 1.02) + 1.0e-12);
    const src_base: usize = @intCast(mat_offs[mat]);
    const dst_base: usize = @as(usize, mat) * @as(usize, mat_elems);
    const m_ptr: u64 = @intFromPtr(m_bf16);
    const m_sub: u64 = m_base_elem;
    const n8: u32 = mat_elems >> 3;
    const stride: u32 = n_by * 256;
    const one_m_b: f32 = 1.0 - beta1;
    var iv: u32 = blk * 256 + tid;
    while (iv < n8) : (iv += stride) {
        const off = @as(usize, iv) * 8;
        const sidx = src_base + off;
        const g0 = ptx.ldQuatCs(grad_f32, sidx);
        const g1 = ptx.ldQuatCs(grad_f32, sidx + 4);
        const mv = ptx.ldGlobalV4U32(m_ptr + (@as(u64, sidx) - m_sub) * 2);
        const m01 = ptx.unpackBf16x2(mv[0]);
        const m23 = ptx.unpackBf16x2(mv[1]);
        const m45 = ptx.unpackBf16x2(mv[2]);
        const m67 = ptx.unpackBf16x2(mv[3]);
        ptx.stGlobalV4U32Cs(@intFromPtr(out_X_f16 + dst_base + off), .{
            ptx.packF16x2(ptx.fmaF32(beta1, m01[0], one_m_b * (g0.r * s)) * inv_n, ptx.fmaF32(beta1, m01[1], one_m_b * (g0.x * s)) * inv_n),
            ptx.packF16x2(ptx.fmaF32(beta1, m23[0], one_m_b * (g0.y * s)) * inv_n, ptx.fmaF32(beta1, m23[1], one_m_b * (g0.z * s)) * inv_n),
            ptx.packF16x2(ptx.fmaF32(beta1, m45[0], one_m_b * (g1.r * s)) * inv_n, ptx.fmaF32(beta1, m45[1], one_m_b * (g1.x * s)) * inv_n),
            ptx.packF16x2(ptx.fmaF32(beta1, m67[0], one_m_b * (g1.y * s)) * inv_n, ptx.fmaF32(beta1, m67[1], one_m_b * (g1.z * s)) * inv_n),
        });
    }
}
