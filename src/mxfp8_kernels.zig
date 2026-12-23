//! Pure-Zig Blackwell Native MXFP8 (`sm_120a` / `sm_100a`) PTX Kernels (`src/mxfp8_kernels.zig`).
//!   1. `quant_mxfp8_bf16`: coalesced `E4M3` + swizzled `UE8M0`/32 quantizer (normal & `32x32` smem transpose).
//!   2. `rtrl_q1d_fused_update_mxfp8`: double-buffered Tensor-Core 1D RTRL with MXFP8 `Z_1D` (`0` spills).

const Quat = struct { r: f32, x: f32, y: f32, z: f32 };
extern fn @"llvm.nvvm.barrier0"() void;

inline fn tidX() u32 { return asm ("mov.u32 %[r], %%tid.x;" : [r] "=r" (-> u32)); }
inline fn ctaidX() u32 { return asm ("mov.u32 %[r], %%ctaid.x;" : [r] "=r" (-> u32)); }
inline fn ctaidY() u32 { return asm ("mov.u32 %[r], %%ctaid.y;" : [r] "=r" (-> u32)); }
inline fn ctaidZ() u32 { return asm ("mov.u32 %[r], %%ctaid.z;" : [r] "=r" (-> u32)); }
inline fn gridDimZ() u32 { return asm ("mov.u32 %[r], %%nctaid.z;" : [r] "=r" (-> u32)); }
inline fn barSync() void { @"llvm.nvvm.barrier0"(); }
inline fn smemPtrU32(ptr: anytype) u32 { return asm ("cvt.u32.u64 %[r], %[p];" : [r] "=r" (-> u32) : [p] "l" (@intFromPtr(ptr))); }
inline fn fmaF32(a: f32, b: f32, c: f32) f32 { return @mulAdd(f32, a, b, c); }
inline fn shflXorF32(val: f32, mask: u32) f32 { return asm volatile ("shfl.sync.bfly.b32 %[r], %[v], %[m], 31, 0xffffffff;" : [r] "=f" (-> f32) : [v] "f" (val), [m] "r" (mask)); }
inline fn shflIdxF32(val: f32, s: u32) f32 { return asm volatile ("shfl.sync.idx.b32 %[r], %[v], %[s], 31, 0xffffffff;" : [r] "=f" (-> f32) : [v] "f" (val), [s] "r" (s)); }
inline fn bf16BitsToF32(bits: u16) f32 { return @bitCast(@as(u32, bits) << 16); }
inline fn f16BitsToF32(bits: u16) f32 { return asm ("cvt.f32.f16 %[r], %[x];" : [r] "=f" (-> f32) : [x] "h" (bits)); }
inline fn unpackF16x2(v: u32) [2]f32 { return .{ f16BitsToF32(@truncate(v)), f16BitsToF32(@truncate(v >> 16)) }; }
inline fn ldSharedU16(a: u32) u16 { return asm volatile ("ld.shared.u16 %[r], [%[a]];" : [r] "=h" (-> u16) : [a] "r" (a)); }
inline fn stSharedU16(a: u32, v: u16) void { asm volatile ("st.shared.u16 [%[a]], %[v];" :: [a] "r" (a), [v] "h" (v)); }
inline fn stSharedU8(a: u32, val: u8) void { const v: u16 = val; asm volatile ("st.shared.u8 [%[a]], %[v];" :: [a] "r" (a), [v] "h" (v)); }
inline fn ldSharedU8(a: u32) u8 { var v: u16 = undefined; asm volatile ("ld.shared.u8 %[r], [%[a]];" : [r] "=h" (v) : [a] "r" (a)); return @truncate(v); }
inline fn redAddGlobalF32(a: u64, v: f32) void { asm volatile ("red.relaxed.gpu.global.add.f32 [%[a]], %[v];" :: [a] "l" (a), [v] "f" (v)); }
inline fn stGlobalU32(a: u64, v: u32) void { asm volatile ("st.global.u32 [%[a]], %[v];" :: [a] "l" (a), [v] "r" (v)); }
inline fn ldGlobalV2U32(a: u64) [2]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    asm volatile ("ld.global.v2.u32 {%[r0], %[r1]}, [%[a]];" : [r0] "=r" (r0), [r1] "=r" (r1) : [a] "l" (a));
    return .{ r0, r1 };
}
inline fn stGlobalV4U32(a: u64, v: [4]u32) void { asm volatile ("st.global.v4.u32 [%[a]], {%[v0], %[v1], %[v2], %[v3]};" :: [a] "l" (a), [v0] "r" (v[0]), [v1] "r" (v[1]), [v2] "r" (v[2]), [v3] "r" (v[3])); }
inline fn cpAsync16(d: u32, s: u64, sz: u32) void { asm volatile ("cp.async.cg.shared.global [%[d]], [%[s]], 16, %[sz];" :: [d] "r" (d), [s] "l" (s), [sz] "r" (sz)); }
inline fn cpAsyncCommit() void { asm volatile ("cp.async.commit_group;"); }
inline fn cpAsyncWait(comptime n: comptime_int) void { asm volatile (switch (n) { 0 => "cp.async.wait_group 0;", 1 => "cp.async.wait_group 1;", else => "cp.async.wait_group 2;" }); }
inline fn packE4m3x2(lo: f32, hi: f32) u16 { return asm ("cvt.rn.satfinite.e4m3x2.f32 %[r], %[hi], %[lo];" : [r] "=h" (-> u16) : [hi] "f" (hi), [lo] "f" (lo)); }
inline fn unpackE4m3x2(v: u16) [2]f32 { return unpackF16x2(asm ("cvt.rn.f16x2.e4m3x2 %[r], %[x];" : [r] "=r" (-> u32) : [x] "h" (v))); }
inline fn cvtUe8m0Rp(x: f32) u8 { return @truncate(asm ("cvt.rp.satfinite.ue8m0x2.f32 %[r], 0f00000000, %[x];" : [r] "=h" (-> u16) : [x] "f" (x))); }
inline fn ue8m0ToF32(e: u8) f32 { return if (e == 0) 0.0 else @bitCast(@as(u32, e) << 23); }
inline fn ue8m0ToInvF32(e: u8) f32 { return if (e == 0) 0.0 else if (e >= 254) @bitCast(@as(u32, 0x00400000)) else @bitCast((254 - @as(u32, e)) << 23); }
inline fn unpackBf16x2(v: u32) [2]f32 { return .{ @bitCast(v << 16), @bitCast(v & 0xffff0000) }; }
inline fn packE4m3x4(v0: f32, v1: f32, v2: f32, v3: f32) u32 { return @as(u32, packE4m3x2(v0, v1)) | (@as(u32, packE4m3x2(v2, v3)) << 16); }
inline fn grp8MaxF32(val: f32) f32 {
    var v = @max(val, shflXorF32(val, 4));
    v = @max(v, shflXorF32(v, 2));
    return @max(v, shflXorF32(v, 1));
}
inline fn sfSwizzleOffset(outer: u32, inner: u32, n_tiles_k: u32) usize {
    const om: usize = outer & 127;
    return (@as(usize, outer >> 7) * @as(usize, n_tiles_k) + @as(usize, inner >> 2)) * 512 + (om & 31) * 16 + (om >> 5) * 4 + @as(usize, inner & 3);
}
inline fn ldQuat(ptr: [*]addrspace(.global) const f32, off: usize) Quat {
    var r: f32 = undefined;
    var x: f32 = undefined;
    var y: f32 = undefined;
    var z: f32 = undefined;
    asm volatile ("ld.global.v4.f32 {%[r], %[x], %[y], %[z]}, [%[a]];" : [r] "=f" (r), [x] "=f" (x), [y] "=f" (y), [z] "=f" (z) : [a] "l" (@intFromPtr(ptr + off)));
    return .{ .r = r, .x = x, .y = y, .z = z };
}
inline fn ldSharedV4U32(a: u32) [4]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.shared.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];" : [r0] "=r" (r0), [r1] "=r" (r1), [r2] "=r" (r2), [r3] "=r" (r3) : [a] "r" (a));
    return .{ r0, r1, r2, r3 };
}
inline fn ldMatrixX4Trans(smem_addr: u32) [4]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];" : [r0] "=r" (r0), [r1] "=r" (r1), [r2] "=r" (r2), [r3] "=r" (r3) : [a] "r" (smem_addr));
    return .{ r0, r1, r2, r3 };
}
inline fn mmaM16N8K16Bf16(d: *[4]f32, a: [4]u32, b0: u32, b1: u32) void {
    var d0 = d[0];
    var d1 = d[1];
    var d2 = d[2];
    var d3 = d[3];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0), [d1] "=f" (d1), [d2] "=f" (d2), [d3] "=f" (d3)
        : [a0] "r" (a[0]), [a1] "r" (a[1]), [a2] "r" (a[2]), [a3] "r" (a[3]), [b0] "r" (b0), [b1] "r" (b1), [c0] "f" (d0), [c1] "f" (d1), [c2] "f" (d2), [c3] "f" (d3),
    );
    d.* = .{ d0, d1, d2, d3 };
}

var sm_tr_buf: [32 * 33]u16 align(128) addrspace(.shared) = undefined;
var sm_rtrl1d_buf: [7296]u16 align(128) addrspace(.shared) = undefined;

export fn quant_mxfp8_bf16(
    noalias src_bf16: [*]addrspace(.global) const u16,
    is_trans: u32,
    noalias dst_e4m3: [*]addrspace(.global) u8,
    noalias dst_sf: [*]addrspace(.global) u8,
    Rows: u32,
    K: u32,
    K_pad: u32,
) callconv(.nvptx_kernel) void {
    const tid = tidX();
    const kb = ctaidX();
    const k_blocks = K_pad >> 5;
    if (kb >= k_blocks) return;
    const n_tiles_k = (k_blocks + 3) >> 2;
    const k_blk = kb << 5;
    const r_loc = tid >> 3;
    const sub = tid & 7;
    const r_blk = ctaidY() * 32;
    const r_out = r_blk + r_loc;
    const dst_ptr: u64 = @intFromPtr(dst_e4m3);

    if (is_trans == 0) {
        if (r_out >= Rows) return;
        const k_idx = k_blk + sub * 4;
        var v0: f32 = 0.0; var v1: f32 = 0.0; var v2: f32 = 0.0; var v3: f32 = 0.0;
        if (k_idx < K) {
            const p = ldGlobalV2U32(@intFromPtr(src_bf16) + (@as(u64, r_out) * @as(u64, K) + @as(u64, k_idx)) * 2);
            const a = unpackBf16x2(p[0]);
            const b = unpackBf16x2(p[1]);
            v0 = a[0]; v1 = a[1]; v2 = b[0]; v3 = b[1];
        }
        const mx = grp8MaxF32(@max(@max(@abs(v0), @abs(v1)), @max(@abs(v2), @abs(v3))));
        const sf: u8 = if (mx > 1.0e-30) cvtUe8m0Rp(mx * (1.0 / 448.0)) else 127;
        const inv_s = ue8m0ToInvF32(sf);
        stGlobalU32(dst_ptr + @as(u64, r_out) * @as(u64, K_pad) + @as(u64, k_idx), packE4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s));
        if (sub == 0) dst_sf[sfSwizzleOffset(r_out, kb, n_tiles_k)] = sf;
    } else {
        const sm_tr = smemPtrU32(&sm_tr_buf);
        const warp = tid >> 5;
        const lane = tid & 31;
        const col = r_blk + lane;
        inline for (0..4) |s| {
            const k_loc = warp * 4 + @as(u32, @intCast(s));
            const kg = k_blk + k_loc;
            const raw: u16 = if (kg < K and col < Rows) src_bf16[@as(usize, kg) * @as(usize, Rows) + @as(usize, col)] else 0;
            stSharedU16(sm_tr + (k_loc * 33 + lane) * 2, raw);
        }
        barSync();
        if (r_out < Rows) {
            const k0 = sub * 4;
            const v0 = bf16BitsToF32(ldSharedU16(sm_tr + ((k0 + 0) * 33 + r_loc) * 2));
            const v1 = bf16BitsToF32(ldSharedU16(sm_tr + ((k0 + 1) * 33 + r_loc) * 2));
            const v2 = bf16BitsToF32(ldSharedU16(sm_tr + ((k0 + 2) * 33 + r_loc) * 2));
            const v3 = bf16BitsToF32(ldSharedU16(sm_tr + ((k0 + 3) * 33 + r_loc) * 2));
            const mx = grp8MaxF32(@max(@max(@abs(v0), @abs(v1)), @max(@abs(v2), @abs(v3))));
            const sf: u8 = if (mx > 1.0e-30) cvtUe8m0Rp(mx * (1.0 / 448.0)) else 127;
            const inv_s = ue8m0ToInvF32(sf);
            stGlobalU32(dst_ptr + @as(u64, r_out) * @as(u64, K_pad) + @as(u64, k_blk + k0), packE4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s));
            if (sub == 0) dst_sf[sfSwizzleOffset(r_out, kb, n_tiles_k)] = sf;
        }
    }
}

inline fn tileMma32x64Bf16(delta: *[4][4]f32, smA: u32, smB: u32, wm: u32, wn: u32, lane: u32) void {
    const a_k_l: u32 = ((lane >> 4) << 3) | (lane & 7);
    const a_c_l: u32 = (lane >> 3) & 1;
    const b_k_l: u32 = lane & 15;
    const b_c_l: u32 = lane >> 4;
    inline for (0..2) |ks| {
        const k_off: u32 = @as(u32, @intCast(ks)) * 16;
        const ak = k_off + a_k_l;
        const af = ldMatrixX4Trans(smA + ak * 64 + (((wm >> 3) + a_c_l) ^ ((ak >> 1) & 3)) * 16);
        const bk = k_off + b_k_l;
        inline for (0..2) |np| {
            const bf = ldMatrixX4Trans(smB + bk * 128 + (((wn >> 3) + @as(u32, @intCast(np)) * 2 + b_c_l) ^ (bk & 7)) * 16);
            mmaM16N8K16Bf16(&delta[np * 2], af, bf[0], bf[1]);
            mmaM16N8K16Bf16(&delta[np * 2 + 1], af, bf[2], bf[3]);
        }
    }
}
inline fn shflQuat4(v: f32, lb: u32) [4]f32 { return .{ shflIdxF32(v, lb), shflIdxF32(v, lb | 4), shflIdxF32(v, lb | 8), shflIdxF32(v, lb | 12) }; }
inline fn dot4F32(a: [4]f32, b: [4]f32) f32 { return fmaF32(a[0], b[0], fmaF32(a[1], b[1], fmaF32(a[2], b[2], a[3] * b[3]))); }
inline fn smZ1dMxfp8Addr(sm_z: u32, r_loc: u32, c_u16: u32) u32 { return sm_z + r_loc * 64 + ((c_u16 >> 3) ^ ((r_loc >> 1) & 3)) * 16 + (c_u16 & 7) * 2; }
inline fn loadRtrl1dStage(sm_stage: u32, K_ptr: u64, X_ptr: u64, b_u: u64, c_u: u64, d_u: u64, kt: u32, row_blk: u32, col_blk: u32, D: u32, tid: u32) void {
    const kr: u32 = tid >> 2;
    const kc: u32 = tid & 3;
    const gk_m: u32 = row_blk + kc * 8;
    const vk = gk_m < D;
    cpAsync16(sm_stage + kr * 64 + (kc ^ ((kr >> 1) & 3)) * 16, K_ptr + ((b_u * c_u + @as(u64, kt + kr)) * d_u + @as(u64, if (vk) gk_m else 0)) * 2, if (vk) 16 else 0);
    inline for (0..2) |it| {
        const idx: u32 = tid + @as(u32, @intCast(it)) * 128;
        const xr: u32 = idx >> 3;
        const xc: u32 = idx & 7;
        const gx: u32 = col_blk + xc * 8;
        const vx = gx < D;
        cpAsync16(sm_stage + 2048 + xr * 128 + (xc ^ (xr & 7)) * 16, X_ptr + ((b_u * c_u + @as(u64, kt + xr)) * d_u + @as(u64, if (vx) gx else 0)) * 2, if (vx) 16 else 0);
    }
    cpAsyncCommit();
}
inline fn rtrl1dAccumRowMxfp8(comptime half: usize, dh0_f32: [*]addrspace(.global) const f32, P_f32: [*]addrspace(.global) const f32, b_d: usize, q_off: u32, D: u32, comp: u32, sm_z: u32, sm_sf: u32, r_loc: u32, wn: u32, tid_g: u32, lb: u32, delta: [4][4]f32, g_acc: *[4][4]f32) void {
    const d0 = if (q_off < D) ldQuat(dh0_f32, b_d + q_off) else Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    const p0 = if (q_off < D) ldQuat(P_f32, b_d + q_off) else Quat{ .r = 0, .x = 0, .y = 0, .z = 0 };
    const dr: [4]f32 = switch (comp) { 0 => .{ d0.r, d0.x, d0.y, d0.z }, 1 => .{ d0.x, -d0.r, -d0.z, d0.y }, 2 => .{ d0.y, d0.z, -d0.r, -d0.x }, else => .{ d0.z, -d0.y, d0.x, -d0.r } };
    const pr: [4]f32 = switch (comp) { 0 => .{ p0.r, -p0.x, -p0.y, -p0.z }, 1 => .{ p0.x, p0.r, -p0.z, p0.y }, 2 => .{ p0.y, p0.z, p0.r, -p0.x }, else => .{ p0.z, -p0.y, p0.x, p0.r } };
    const sf_addr = sm_sf + r_loc * 2 + (wn >> 5);
    const s_old = ue8m0ToF32(ldSharedU8(sf_addr));
    var zn: [4][2]f32 = undefined;
    var mx: f32 = 0.0;
    inline for (0..4) |ns| {
        const sz_a = smZ1dMxfp8Addr(sm_z, r_loc, (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g);
        const z = unpackE4m3x2(ldSharedU16(sz_a));
        const zv0 = shflQuat4(z[0] * s_old, lb);
        const zv1 = shflQuat4(z[1] * s_old, lb);
        g_acc[ns][half * 2] += dot4F32(dr, zv0);
        g_acc[ns][half * 2 + 1] += dot4F32(dr, zv1);
        zn[ns] = .{ dot4F32(pr, zv0) + delta[ns][half * 2], dot4F32(pr, zv1) + delta[ns][half * 2 + 1] };
        mx = @max(mx, @max(@abs(zn[ns][0]), @abs(zn[ns][1])));
    }
    mx = @max(mx, shflXorF32(mx, 1));
    mx = @max(mx, shflXorF32(mx, 2));
    const sf_new: u8 = if (mx > 1.0e-30) cvtUe8m0Rp(mx * (1.0 / 448.0)) else 0;
    const inv_new = ue8m0ToInvF32(sf_new);
    inline for (0..4) |ns| stSharedU16(smZ1dMxfp8Addr(sm_z, r_loc, (wn >> 1) + @as(u32, @intCast(ns)) * 4 + tid_g), packE4m3x2(zn[ns][0] * inv_new, zn[ns][1] * inv_new));
    if (tid_g == 0) stSharedU8(sf_addr, sf_new);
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
    const col_blk = ctaidX() * 64;
    const row_blk = ctaidY() * 32;
    const bz = ctaidZ();
    if (bz >= B) return;
    const n_bz = gridDimZ();
    const tid = tidX();
    const warp = tid >> 5;
    const lane = tid & 31;
    const wm = (warp >> 1) * 16;
    const wn = (warp & 1) * 32;
    const grp = lane >> 2;
    const tid_g = lane & 3;
    const lb = lane & ~@as(u32, 12);
    const comp = grp & 3;
    const r0_g = row_blk + wm + grp;
    const r1_g = r0_g + 8;
    const d_u: u64 = D;
    const d_sf: u64 = D >> 5;
    const c_u: u64 = C;
    const dd: u64 = d_u * d_u;
    const d_dsf: u64 = d_u * d_sf;
    const K_ptr: u64 = @intFromPtr(K_bf16);
    const X_ptr: u64 = @intFromPtr(Xn_bf16);
    const Z_ptr: u64 = @intFromPtr(z1d_e4m3);
    const sm_root = smemPtrU32(&sm_rtrl1d_buf);
    const sm_z = sm_root + 12288;
    const sm_sf = sm_z + 2048;
    const zr = tid >> 2;
    const zc = tid & 3;
    const z_rg = row_blk + zr;
    const z_cg = col_blk + zc * 16;
    const z_valid = z_rg < D and z_cg < D;
    const z_sm_off = sm_z + zr * 64 + (zc ^ ((zr >> 1) & 3)) * 16;
    const sf_rg = row_blk + (tid >> 1);
    const sf_kb = (col_blk >> 5) + (tid & 1);
    const sf_valid = tid < 64 and sf_rg < D and sf_kb < (D >> 5);

    var g_acc: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
    var stage: u32 = 0;
    loadRtrl1dStage(sm_root, K_ptr, X_ptr, bz, c_u, d_u, 0, row_blk, col_blk, D, tid);
    var b: u32 = bz;
    while (b < B) : (b += n_bz) {
        const b_u: u64 = b;
        const z_base: u64 = Z_ptr + b_u * dd;
        cpAsync16(z_sm_off, z_base + (@as(u64, if (z_valid) z_rg else 0) * d_u + @as(u64, if (z_valid) z_cg else 0)), if (z_valid) 16 else 0);
        cpAsyncCommit();
        if (tid < 64) stSharedU8(sm_sf + tid, if (sf_valid) z1d_sf[@intCast(b_u * d_dsf + @as(u64, sf_rg) * d_sf + @as(u64, sf_kb))] else 0);
        var delta: [4][4]f32 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
        var kt: u32 = 0;
        while (kt < C) : (kt += 32) {
            const has_next_kt = (kt + 32 < C);
            if (has_next_kt or (b + n_bz < B)) {
                loadRtrl1dStage(sm_root + (stage ^ 1) * 6144, K_ptr, X_ptr, if (has_next_kt) b_u else @as(u64, b + n_bz), c_u, d_u, if (has_next_kt) (kt + 32) else 0, row_blk, col_blk, D, tid);
                if (kt == 0) cpAsyncWait(2) else cpAsyncWait(1);
            } else if (kt == 0) cpAsyncWait(1) else cpAsyncWait(0);
            barSync();
            const sm_cur = sm_root + stage * 6144;
            tileMma32x64Bf16(&delta, sm_cur, sm_cur + 2048, wm, wn, lane);
            barSync();
            stage ^= 1;
        }
        if (b + n_bz < B) cpAsyncWait(1) else cpAsyncWait(0);
        barSync();
        const b_d: usize = @as(usize, b) * @as(usize, D);
        rtrl1dAccumRowMxfp8(0, dh0_f32, P_f32, b_d, r0_g & ~@as(u32, 3), D, comp, sm_z, sm_sf, wm + grp, wn, tid_g, lb, delta, &g_acc);
        rtrl1dAccumRowMxfp8(1, dh0_f32, P_f32, b_d, r1_g & ~@as(u32, 3), D, comp, sm_z, sm_sf, wm + grp + 8, wn, tid_g, lb, delta, &g_acc);
        barSync();
        if (z_valid) stGlobalV4U32(z_base + (@as(u64, z_rg) * d_u + @as(u64, z_cg)), ldSharedV4U32(z_sm_off));
        if (sf_valid) z1d_sf[@intCast(b_u * d_dsf + @as(u64, sf_rg) * d_sf + @as(u64, sf_kb))] = ldSharedU8(sm_sf + tid);
        if (b + n_bz < B) barSync();
    }
    const gw_ptr: u64 = @intFromPtr(grad_wu_f32);
    const gw0: u64 = @as(u64, r0_g) * d_u;
    const gw1: u64 = @as(u64, r1_g) * d_u;
    inline for (0..4) |ns| {
        const c0 = col_blk + wn + @as(u32, @intCast(ns)) * 8 + tid_g * 2;
        if (c0 < D) {
            if (n_bz == 1) {
                if (r0_g < D) { grad_wu_f32[@intCast(gw0 + c0)] += g_acc[ns][0]; grad_wu_f32[@intCast(gw0 + c0 + 1)] += g_acc[ns][1]; }
                if (r1_g < D) { grad_wu_f32[@intCast(gw1 + c0)] += g_acc[ns][2]; grad_wu_f32[@intCast(gw1 + c0 + 1)] += g_acc[ns][3]; }
            } else {
                if (r0_g < D) { redAddGlobalF32(gw_ptr + (gw0 + c0) * 4, g_acc[ns][0]); redAddGlobalF32(gw_ptr + (gw0 + c0 + 1) * 4, g_acc[ns][1]); }
                if (r1_g < D) { redAddGlobalF32(gw_ptr + (gw1 + c0) * 4, g_acc[ns][2]); redAddGlobalF32(gw_ptr + (gw1 + c0 + 1) * 4, g_acc[ns][3]); }
            }
        }
    }
}
