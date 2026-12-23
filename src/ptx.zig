//! Pure-Zig Blackwell NVPTX (`sm_120a` / `sm_100a`) hardware intrinsics,
//! `MXFP8` (`E4M3` + `UE8M0`) packing, `BF16` Tensor-Core MMA, and quaternion primitives.

pub const Quat = struct { r: f32, x: f32, y: f32, z: f32 };
extern fn @"llvm.nvvm.barrier0"() void;

// --- Thread / CTA coordinates & synchronization ---
pub inline fn tidX() u32 {
    return asm ("mov.u32 %[r], %%tid.x;"
        : [r] "=r" (-> u32),
    );
}
pub inline fn ctaidX() u32 {
    return asm ("mov.u32 %[r], %%ctaid.x;"
        : [r] "=r" (-> u32),
    );
}
pub inline fn ctaidY() u32 {
    return asm ("mov.u32 %[r], %%ctaid.y;"
        : [r] "=r" (-> u32),
    );
}
pub inline fn ctaidZ() u32 {
    return asm ("mov.u32 %[r], %%ctaid.z;"
        : [r] "=r" (-> u32),
    );
}
pub inline fn gridDimZ() u32 {
    return asm ("mov.u32 %[r], %%nctaid.z;"
        : [r] "=r" (-> u32),
    );
}
pub inline fn barSync() void {
    @"llvm.nvvm.barrier0"();
}
pub inline fn smemPtrU32(ptr: anytype) u32 {
    return asm ("cvt.u32.u64 %[r], %[p];"
        : [r] "=r" (-> u32),
        : [p] "l" (@intFromPtr(ptr)),
    );
}

// --- Scalar math & warp shuffles ---
pub inline fn fmaF32(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}
pub inline fn rcpExactF32(x: f32) f32 {
    return asm ("rcp.rn.f32 %[r], %[x];"
        : [r] "=f" (-> f32),
        : [x] "f" (x),
    );
}
pub inline fn shflXorF32(val: f32, mask: u32) f32 {
    return asm volatile ("shfl.sync.bfly.b32 %[r], %[v], %[m], 31, 0xffffffff;"
        : [r] "=f" (-> f32),
        : [v] "f" (val),
          [m] "r" (mask),
    );
}
pub inline fn shflIdxF32(val: f32, s: u32) f32 {
    return asm volatile ("shfl.sync.idx.b32 %[r], %[v], %[s], 31, 0xffffffff;"
        : [r] "=f" (-> f32),
        : [v] "f" (val),
          [s] "r" (s),
    );
}
pub inline fn shflQuat4(v: f32, lb: u32) [4]f32 {
    return .{ shflIdxF32(v, lb), shflIdxF32(v, lb | 4), shflIdxF32(v, lb | 8), shflIdxF32(v, lb | 12) };
}
pub inline fn dot4F32(a: [4]f32, b: [4]f32) f32 {
    return fmaF32(a[0], b[0], fmaF32(a[1], b[1], fmaF32(a[2], b[2], a[3] * b[3])));
}
pub inline fn grp8MaxF32(val: f32) f32 {
    var v = @max(val, shflXorF32(val, 4));
    v = @max(v, shflXorF32(v, 2));
    return @max(v, shflXorF32(v, 1));
}

// --- BF16 / FP16 / MXFP8 (E4M3 + UE8M0) packing ---
pub inline fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}
pub inline fn f16BitsToF32(bits: u16) f32 {
    return asm ("cvt.f32.f16 %[r], %[x];"
        : [r] "=f" (-> f32),
        : [x] "h" (bits),
    );
}
pub inline fn unpackF16x2(v: u32) [2]f32 {
    return .{ f16BitsToF32(@truncate(v)), f16BitsToF32(@truncate(v >> 16)) };
}
pub inline fn unpackBf16x2(v: u32) [2]f32 {
    return .{ @bitCast(v << 16), @bitCast(v & 0xffff0000) };
}
pub inline fn packBf16x2(lo: f32, hi: f32) u32 {
    return asm ("cvt.rn.bf16x2.f32 %[r], %[hi], %[lo];"
        : [r] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}
pub inline fn packE4m3x2(lo: f32, hi: f32) u16 {
    return asm ("cvt.rn.satfinite.e4m3x2.f32 %[r], %[hi], %[lo];"
        : [r] "=h" (-> u16),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}
pub inline fn packE4m3x4(v0: f32, v1: f32, v2: f32, v3: f32) u32 {
    return @as(u32, packE4m3x2(v0, v1)) | (@as(u32, packE4m3x2(v2, v3)) << 16);
}
pub inline fn unpackE4m3x2(v: u16) [2]f32 {
    return unpackF16x2(asm ("cvt.rn.f16x2.e4m3x2 %[r], %[x];"
        : [r] "=r" (-> u32),
        : [x] "h" (v),
    ));
}
pub inline fn cvtUe8m0Rp(x: f32) u8 {
    return @truncate(asm ("cvt.rp.satfinite.ue8m0x2.f32 %[r], 0f00000000, %[x];"
        : [r] "=h" (-> u16),
        : [x] "f" (x),
    ));
}
pub inline fn ue8m0ToF32(e: u8) f32 {
    return if (e == 0) 0.0 else @bitCast(@as(u32, e) << 23);
}
pub inline fn ue8m0ToInvF32(e: u8) f32 {
    return if (e == 0) 0.0 else if (e >= 254) @bitCast(@as(u32, 0x00400000)) else @bitCast((254 - @as(u32, e)) << 23);
}
pub inline fn sfSwizzleOffset(outer: u32, inner: u32, n_tiles_k: u32) usize {
    const om: usize = outer & 127;
    return (@as(usize, outer >> 7) * @as(usize, n_tiles_k) + @as(usize, inner >> 2)) * 512 +
        (om & 31) * 16 + (om >> 5) * 4 + @as(usize, inner & 3);
}

// --- Shared memory loads & stores ---
pub inline fn ldSharedU8(a: u32) u8 {
    var v: u16 = undefined;
    asm volatile ("ld.shared.u8 %[r], [%[a]];"
        : [r] "=h" (v),
        : [a] "r" (a),
    );
    return @truncate(v);
}
pub inline fn stSharedU8(a: u32, val: u8) void {
    const v: u16 = val;
    asm volatile ("st.shared.u8 [%[a]], %[v];"
        :
        : [a] "r" (a),
          [v] "h" (v),
    );
}
pub inline fn ldSharedU16(a: u32) u16 {
    return asm volatile ("ld.shared.u16 %[r], [%[a]];"
        : [r] "=h" (-> u16),
        : [a] "r" (a),
    );
}
pub inline fn stSharedU16(a: u32, v: u16) void {
    asm volatile ("st.shared.u16 [%[a]], %[v];"
        :
        : [a] "r" (a),
          [v] "h" (v),
    );
}
pub inline fn ldSharedU32(base: u32, idx: u32) u32 {
    return asm volatile ("ld.shared.u32 %[r], [%[a]];"
        : [r] "=r" (-> u32),
        : [a] "r" (base + (idx << 2)),
    );
}
pub inline fn stSharedU32(base: u32, idx: u32, v: u32) void {
    asm volatile ("st.shared.u32 [%[a]], %[v];"
        :
        : [a] "r" (base + (idx << 2)),
          [v] "r" (v),
    );
}
pub inline fn ldSharedU32Byte(a: u32) u32 {
    return asm volatile ("ld.shared.u32 %[r], [%[a]];"
        : [r] "=r" (-> u32),
        : [a] "r" (a),
    );
}
pub inline fn stSharedU32Byte(a: u32, v: u32) void {
    asm volatile ("st.shared.u32 [%[a]], %[v];"
        :
        : [a] "r" (a),
          [v] "r" (v),
    );
}
pub inline fn ldSharedF32(base: u32, idx: u32) f32 {
    return asm volatile ("ld.shared.f32 %[r], [%[a]];"
        : [r] "=f" (-> f32),
        : [a] "r" (base + (idx << 2)),
    );
}
pub inline fn stSharedF32(base: u32, idx: u32, v: f32) void {
    asm volatile ("st.shared.f32 [%[a]], %[v];"
        :
        : [a] "r" (base + (idx << 2)),
          [v] "f" (v),
    );
}
pub inline fn ldSharedV4U32(a: u32) [4]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.shared.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [a] "r" (a),
    );
    return .{ r0, r1, r2, r3 };
}
pub inline fn stSharedV4U32(a: u32, v: [4]u32) void {
    asm volatile ("st.shared.v4.u32 [%[a]], {%[v0], %[v1], %[v2], %[v3]};"
        :
        : [a] "r" (a),
          [v0] "r" (v[0]),
          [v1] "r" (v[1]),
          [v2] "r" (v[2]),
          [v3] "r" (v[3]),
    );
}

// --- Global memory loads, stores, atomics & cp.async ---
pub inline fn redAddGlobalF32(a: u64, v: f32) void {
    asm volatile ("red.relaxed.gpu.global.add.f32 [%[a]], %[v];"
        :
        : [a] "l" (a),
          [v] "f" (v),
    );
}
pub inline fn stGlobalU32(a: u64, v: u32) void {
    asm volatile ("st.global.u32 [%[a]], %[v];"
        :
        : [a] "l" (a),
          [v] "r" (v),
    );
}
pub inline fn ldGlobalV2U32(a: u64) [2]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    asm volatile ("ld.global.v2.u32 {%[r0], %[r1]}, [%[a]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
        : [a] "l" (a),
    );
    return .{ r0, r1 };
}
pub inline fn ldGlobalV4U32(a: u64) [4]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ld.global.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [a] "l" (a),
    );
    return .{ r0, r1, r2, r3 };
}
pub inline fn stGlobalV4U32(a: u64, v: [4]u32) void {
    asm volatile ("st.global.v4.u32 [%[a]], {%[v0], %[v1], %[v2], %[v3]};"
        :
        : [a] "l" (a),
          [v0] "r" (v[0]),
          [v1] "r" (v[1]),
          [v2] "r" (v[2]),
          [v3] "r" (v[3]),
    );
}
pub inline fn ldQuat(ptr: [*]addrspace(.global) const f32, off: usize) Quat {
    var r: f32 = undefined;
    var x: f32 = undefined;
    var y: f32 = undefined;
    var z: f32 = undefined;
    asm volatile ("ld.global.v4.f32 {%[r], %[x], %[y], %[z]}, [%[a]];"
        : [r] "=f" (r),
          [x] "=f" (x),
          [y] "=f" (y),
          [z] "=f" (z),
        : [a] "l" (@intFromPtr(ptr + off)),
    );
    return .{ .r = r, .x = x, .y = y, .z = z };
}
pub inline fn cpAsync16(d: u32, s: u64, sz: u32) void {
    asm volatile ("cp.async.cg.shared.global [%[d]], [%[s]], 16, %[sz];"
        :
        : [d] "r" (d),
          [s] "l" (s),
          [sz] "r" (sz),
    );
}
pub inline fn cpAsyncCommit() void {
    asm volatile ("cp.async.commit_group;");
}
pub inline fn cpAsyncWait(comptime n: comptime_int) void {
    asm volatile (switch (n) {
            0 => "cp.async.wait_group 0;",
            1 => "cp.async.wait_group 1;",
            else => "cp.async.wait_group 2;",
        });
}

// --- Tensor-Core MMA & Quaternion Cayley helpers ---
pub inline fn ldMatrixX4Trans(smem_addr: u32) [4]u32 {
    var r0: u32 = undefined;
    var r1: u32 = undefined;
    var r2: u32 = undefined;
    var r3: u32 = undefined;
    asm volatile ("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [a] "r" (smem_addr),
    );
    return .{ r0, r1, r2, r3 };
}
pub inline fn mmaM16N8K16Bf16(d: *[4]f32, a: [4]u32, b0: u32, b1: u32) void {
    var d0 = d[0];
    var d1 = d[1];
    var d2 = d[2];
    var d3 = d[3];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a[0]),
          [a1] "r" (a[1]),
          [a2] "r" (a[2]),
          [a3] "r" (a[3]),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (d0),
          [c1] "f" (d1),
          [c2] "f" (d2),
          [c3] "f" (d3),
    );
    d.* = .{ d0, d1, d2, d3 };
}
pub inline fn tileMma32x64Bf16(delta: *[4][4]f32, smA: u32, smB: u32, wm: u32, wn: u32, lane: u32) void {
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
pub inline fn tileMma64x128Bf16(delta: *[4][4]f32, smA: u32, smB: u32, wm: u32, wn: u32, lane: u32) void {
    const a_k_l: u32 = ((lane >> 4) << 3) | (lane & 7);
    const a_c_l: u32 = (lane >> 3) & 1;
    const b_k_l: u32 = lane & 15;
    const b_c_l: u32 = lane >> 4;
    inline for (0..2) |ks| {
        const k_off: u32 = @as(u32, @intCast(ks)) * 16;
        const ak = k_off + a_k_l;
        const af = ldMatrixX4Trans(smA + ak * 128 + (((wm >> 3) + a_c_l) ^ (ak & 7)) * 16);
        const bk = k_off + b_k_l;
        inline for (0..2) |np| {
            const bf = ldMatrixX4Trans(smB + bk * 256 + (((wn >> 3) + @as(u32, @intCast(np)) * 2 + b_c_l) ^ (bk & 7)) * 16);
            mmaM16N8K16Bf16(&delta[np * 2], af, bf[0], bf[1]);
            mmaM16N8K16Bf16(&delta[np * 2 + 1], af, bf[2], bf[3]);
        }
    }
}
pub inline fn qMul(a: Quat, b: Quat) Quat {
    return .{
        .r = fmaF32(a.r, b.r, fmaF32(-a.x, b.x, fmaF32(-a.y, b.y, -(a.z * b.z)))),
        .x = fmaF32(a.r, b.x, fmaF32(a.x, b.r, fmaF32(a.y, b.z, -(a.z * b.y)))),
        .y = fmaF32(a.r, b.y, fmaF32(-a.x, b.z, fmaF32(a.y, b.r, a.z * b.x))),
        .z = fmaF32(a.r, b.z, fmaF32(a.x, b.y, fmaF32(-a.y, b.x, a.z * b.r))),
    };
}
pub inline fn quatCayleyMu(g: f32, wx: f32, wy: f32, wz: f32) struct { mu: Quat, gamma: Quat } {
    const r = g * g;
    const p = 1.0 + r;
    const w2 = fmaF32(wx, wx, fmaF32(wy, wy, wz * wz));
    const inv = rcpExactF32(fmaF32(p, p, w2));
    const opm_r = 2.0 * p * inv;
    const neg_2inv = -2.0 * inv;
    const mx = wx * neg_2inv;
    const my = wy * neg_2inv;
    const mz = wz * neg_2inv;
    return .{
        .mu = .{ .r = opm_r - 1.0, .x = mx, .y = my, .z = mz },
        .gamma = .{ .r = r * opm_r, .x = r * mx, .y = r * my, .z = r * mz },
    };
}
