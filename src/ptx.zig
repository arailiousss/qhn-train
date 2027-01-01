//! Pure-Zig Blackwell NVPTX (`sm_120a` / `sm_100a`) hardware intrinsics,
//! `MXFP8` (`E4M3` + `UE8M0`) packing, exact quaternion/SO(4) math, and `BF16` Tensor-Core MMA primitives.

pub const Quat = struct { r: f32, x: f32, y: f32, z: f32 };
extern fn @"llvm.nvvm.barrier0"() void;

// --- Thread / CTA coordinates & synchronization ---
inline fn ptxU32(comptime reg: []const u8) u32 {
    return asm ("mov.u32 %[r], " ++ reg ++ ";"
        : [r] "=r" (-> u32),
    );
}
pub inline fn tidX() u32 {
    return ptxU32("%%tid.x");
}
pub inline fn ctaidX() u32 {
    return ptxU32("%%ctaid.x");
}
pub inline fn ctaidY() u32 {
    return ptxU32("%%ctaid.y");
}
pub inline fn ctaidZ() u32 {
    return ptxU32("%%ctaid.z");
}
pub inline fn blockDimX() u32 {
    return ptxU32("%%ntid.x");
}
pub inline fn gridDimX() u32 {
    return ptxU32("%%nctaid.x");
}
pub inline fn gridDimZ() u32 {
    return ptxU32("%%nctaid.z");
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

// --- Scalar math, warp shuffles & quaternion / SO(4) algebra ---
pub inline fn fmaF32(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}
inline fn ptxUnaryF32(comptime op: []const u8, x: f32) f32 {
    return asm (op ++ ".f32 %[r], %[x];"
        : [r] "=f" (-> f32),
        : [x] "f" (x),
    );
}
pub inline fn rsqrtApproxF32(x: f32) f32 {
    return ptxUnaryF32("rsqrt.approx", x);
}
pub inline fn rcpExactF32(x: f32) f32 {
    return ptxUnaryF32("rcp.rn", x);
}
pub inline fn rsqrtExactF32(x: f32) f32 {
    return ptxUnaryF32("rcp.rn", ptxUnaryF32("sqrt.rn", x));
}
inline fn shflF32(comptime mode: []const u8, val: f32, arg: u32) f32 {
    return asm volatile ("shfl.sync." ++ mode ++ ".b32 %[r], %[v], %[a], 31, 0xffffffff;"
        : [r] "=f" (-> f32),
        : [v] "f" (val),
          [a] "r" (arg),
    );
}
pub inline fn shflXorF32(val: f32, mask: u32) f32 {
    return shflF32("bfly", val, mask);
}
pub inline fn shflIdxF32(val: f32, s: u32) f32 {
    return shflF32("idx", val, s);
}
pub inline fn warpSumF32(val: f32) f32 {
    var v = val;
    inline for (.{ 16, 8, 4, 2, 1 }) |m| v += shflXorF32(v, m);
    return v;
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
pub inline fn qMul(a: Quat, b: Quat) Quat {
    return .{
        .r = fmaF32(a.r, b.r, fmaF32(-a.x, b.x, fmaF32(-a.y, b.y, -(a.z * b.z)))),
        .x = fmaF32(a.r, b.x, fmaF32(a.x, b.r, fmaF32(a.y, b.z, -(a.z * b.y)))),
        .y = fmaF32(a.r, b.y, fmaF32(-a.x, b.z, fmaF32(a.y, b.r, a.z * b.x))),
        .z = fmaF32(a.r, b.z, fmaF32(a.x, b.y, fmaF32(-a.y, b.x, a.z * b.r))),
    };
}
pub inline fn qConj(a: Quat) Quat {
    return .{ .r = a.r, .x = -a.x, .y = -a.y, .z = -a.z };
}
pub inline fn qAdd(a: Quat, b: Quat) Quat {
    return .{ .r = a.r + b.r, .x = a.x + b.x, .y = a.y + b.y, .z = a.z + b.z };
}
pub inline fn qMulAdd(a: Quat, b: Quat, c: Quat) Quat {
    return qAdd(qMul(a, b), c);
}
pub inline fn qSub(a: Quat, b: Quat) Quat {
    return .{ .r = a.r - b.r, .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
}
pub inline fn quatNormSq(q: Quat) f32 {
    return fmaF32(q.r, q.r, fmaF32(q.x, q.x, fmaF32(q.y, q.y, q.z * q.z)));
}
pub inline fn qScale(q: Quat, s: f32) Quat {
    return .{ .r = q.r * s, .x = q.x * s, .y = q.y * s, .z = q.z * s };
}
pub inline fn qDot(a: Quat, b: Quat) f32 {
    return fmaF32(a.r, b.r, fmaF32(a.x, b.x, fmaF32(a.y, b.y, a.z * b.z)));
}
pub inline fn qLin4Arr(c: [4]f32, x: [4]Quat) Quat {
    return .{
        .r = fmaF32(c[0], x[0].r, fmaF32(c[1], x[1].r, fmaF32(c[2], x[2].r, c[3] * x[3].r))),
        .x = fmaF32(c[0], x[0].x, fmaF32(c[1], x[1].x, fmaF32(c[2], x[2].x, c[3] * x[3].x))),
        .y = fmaF32(c[0], x[0].y, fmaF32(c[1], x[1].y, fmaF32(c[2], x[2].y, c[3] * x[3].y))),
        .z = fmaF32(c[0], x[0].z, fmaF32(c[1], x[1].z, fmaF32(c[2], x[2].z, c[3] * x[3].z))),
    };
}
pub inline fn sigAlgF32(z: f32) f32 {
    return 0.5 * (1.0 + z * rsqrtExactF32(fmaF32(z, z, 1.0)));
}
pub inline fn sigAlgDerivF32(z: f32) f32 {
    const r = rsqrtExactF32(fmaF32(z, z, 1.0));
    return 0.5 * r * r * r;
}
pub inline fn unitQuat1F32(vx: f32, vy: f32, vz: f32) struct { q: Quat, r: f32 } {
    const r = rsqrtExactF32(fmaF32(vx, vx, fmaF32(vy, vy, fmaF32(vz, vz, 1.0))));
    return .{ .q = .{ .r = r, .x = vx * r, .y = vy * r, .z = vz * r }, .r = r };
}
inline fn basisQuat(comptime j: usize) Quat {
    return .{ .r = if (j == 0) 1 else 0, .x = if (j == 1) 1 else 0, .y = if (j == 2) 1 else 0, .z = if (j == 3) 1 else 0 };
}
pub inline fn so4Cols(p: Quat, q: Quat) [4]Quat {
    return .{ qMul(qMul(p, basisQuat(0)), q), qMul(qMul(p, basisQuat(1)), q), qMul(qMul(p, basisQuat(2)), q), qMul(qMul(p, basisQuat(3)), q) };
}
pub inline fn qRmsNormBwd(g: Quat, u: Quat, rstd: f32, mgx: f32) Quat {
    return .{ .r = rstd * fmaF32(-u.r, mgx, g.r), .x = rstd * fmaF32(-u.x, mgx, g.x), .y = rstd * fmaF32(-u.y, mgx, g.y), .z = rstd * fmaF32(-u.z, mgx, g.z) };
}
pub inline fn qgluFwdQ(z: Quat, u: Quat) Quat {
    return qMul(u, qScale(z, 0.25 * (1.0 + z.r * rsqrtExactF32(1.0 + quatNormSq(z)))));
}
pub inline fn qgluBwdQ(z: Quat, u: Quat, dh: Quat) struct { h: Quat, dz: Quat, du: Quat } {
    const r = rsqrtExactF32(1.0 + quatNormSq(z));
    const s = 0.25 * (1.0 + z.r * r);
    const psi = qScale(z, s);
    const dpsi = qMul(qConj(u), dh);
    const alpha = 0.25 * qDot(dpsi, z) * r;
    const beta = -alpha * z.r * r * r;
    return .{
        .h = qMul(u, psi),
        .du = qMul(dh, qConj(psi)),
        .dz = .{ .r = fmaF32(s, dpsi.r, fmaF32(beta, z.r, alpha)), .x = fmaF32(s, dpsi.x, beta * z.x), .y = fmaF32(s, dpsi.y, beta * z.y), .z = fmaF32(s, dpsi.z, beta * z.z) },
    };
}

pub inline fn quatCayleyMu(g: f32, wx: f32, wy: f32, wz: f32) struct { mu: Quat, gamma: Quat, r: f32, inv: f32, p: f32 } {
    const r = g * g;
    const p, const w2 = .{ 1.0 + r, fmaF32(wx, wx, fmaF32(wy, wy, wz * wz)) };
    const inv = rcpExactF32(fmaF32(p, p, w2));
    const opm_r, const neg_2inv = .{ 2.0 * p * inv, -2.0 * inv };
    const mx, const my, const mz = .{ wx * neg_2inv, wy * neg_2inv, wz * neg_2inv };
    return .{ .mu = .{ .r = opm_r - 1.0, .x = mx, .y = my, .z = mz }, .gamma = .{ .r = r * opm_r, .x = r * mx, .y = r * my, .z = r * mz }, .r = r, .inv = inv, .p = p };
}
pub inline fn readoutZHat(z0: Quat) struct { zh: Quat, r: f32 } {
    const z = Quat{ .r = 1.0 + z0.r, .x = z0.x, .y = z0.y, .z = z0.z };
    const r = rsqrtExactF32(fmaF32(z.r, z.r, fmaF32(z.x, z.x, fmaF32(z.y, z.y, fmaF32(z.z, z.z, 1.0)))));
    return .{ .zh = .{ .r = z.r * r, .x = z.x * r, .y = z.y * r, .z = z.z * r }, .r = r };
}
pub inline fn readoutGateBwd(z0: Quat, y: Quat, dyg: Quat) struct { dy: Quat, dz: Quat } {
    const z = readoutZHat(z0);
    const dzh = qMul(qConj(y), dyg);
    return .{ .dy = qMul(dyg, qConj(z.zh)), .dz = qRmsNormBwd(dzh, z.zh, z.r, qDot(dzh, z.zh)) };
}
pub inline fn f32ToBf16Bits(v: f32) u16 {
    return @truncate(packBf16x2(v, 0.0));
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
inline fn packHalf2(comptime fmt: []const u8, lo: f32, hi: f32) u32 {
    return asm ("cvt.rn." ++ fmt ++ ".f32 %[r], %[hi], %[lo];"
        : [r] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}
pub inline fn packBf16x2(lo: f32, hi: f32) u32 {
    return packHalf2("bf16x2", lo, hi);
}
pub inline fn packF16x2(lo: f32, hi: f32) u32 {
    return packHalf2("f16x2", lo, hi);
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
    return (@as(usize, outer >> 7) * @as(usize, n_tiles_k) + @as(usize, inner >> 2)) * 512 + (om & 31) * 16 + (om >> 5) * 4 + @as(usize, inner & 3);
}

// --- Shared & global memory helpers ---
inline fn ldSharedV4Op(comptime op: []const u8, a: u32) [4]u32 {
    var r0: u32, var r1: u32, var r2: u32, var r3: u32 = .{ undefined, undefined, undefined, undefined };
    asm volatile (op ++ " {%[r0], %[r1], %[r2], %[r3]}, [%[a]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [a] "r" (a),
    );
    return .{ r0, r1, r2, r3 };
}
pub inline fn ldGlobalV4U32(a: u64) [4]u32 {
    var r0: u32, var r1: u32, var r2: u32, var r3: u32 = .{ undefined, undefined, undefined, undefined };
    asm volatile ("ld.global.v4.u32 {%[r0], %[r1], %[r2], %[r3]}, [%[a]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
          [r2] "=r" (r2),
          [r3] "=r" (r3),
        : [a] "l" (a),
    );
    return .{ r0, r1, r2, r3 };
}
pub inline fn ldSharedV4U32(a: u32) [4]u32 {
    return ldSharedV4Op("ld.shared.v4.u32", a);
}
pub inline fn ldMatrixX4Trans(a: u32) [4]u32 {
    return ldSharedV4Op("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16", a);
}
pub inline fn ldShared(comptime T: type, a: u32) T {
    if (T == f32) return asm volatile ("ld.shared.f32 %[r], [%[a]];"
        : [r] "=f" (-> f32),
        : [a] "r" (a),
    );
    const v = asm volatile ((if (T == u8) "ld.shared.u8" else "ld.shared.u16") ++ " %[r], [%[a]];"
        : [r] "=h" (-> u16),
        : [a] "r" (a),
    );
    return @truncate(v);
}
pub inline fn stShared(comptime T: type, a: u32, val: T) void {
    if (T == f32) {
        asm volatile ("st.shared.f32 [%[a]], %[v];"
            :
            : [a] "r" (a),
              [v] "f" (val),
        );
    } else {
        const v: u16 = val;
        asm volatile ((if (T == u8) "st.shared.u8" else "st.shared.u16") ++ " [%[a]], %[v];"
            :
            : [a] "r" (a),
              [v] "h" (v),
        );
    }
}
pub inline fn ldSharedF32(base: u32, idx: u32) f32 {
    return ldShared(f32, base + (idx << 2));
}
pub inline fn stSharedF32(base: u32, idx: u32, v: f32) void {
    stShared(f32, base + (idx << 2), v);
}
pub inline fn redAddGlobalF32(a: u64, v: f32) void {
    asm volatile ("red.relaxed.gpu.global.add.f32 [%[a]], %[v];"
        :
        : [a] "l" (a),
          [v] "f" (v),
    );
}
pub inline fn redAddQuat(a: u64, q: Quat) void {
    inline for (.{ q.r, q.x, q.y, q.z }, 0..) |v, j| redAddGlobalF32(a + @as(u64, j) * 4, v);
}
pub inline fn stGlobalU32(a: u64, v: u32) void {
    asm volatile ("st.global.u32 [%[a]], %[v];"
        :
        : [a] "l" (a),
          [v] "r" (v),
    );
}
pub inline fn ldGlobalV2U32Mode(comptime cs: bool, a: u64) [2]u32 {
    var r0: u32, var r1: u32 = .{ undefined, undefined };
    asm volatile ((if (cs) "ld.global.cs.v2.u32" else "ld.global.v2.u32") ++ " {%[r0], %[r1]}, [%[a]];"
        : [r0] "=r" (r0),
          [r1] "=r" (r1),
        : [a] "l" (a),
    );
    return .{ r0, r1 };
}
pub inline fn stGlobalV2U32Mode(comptime cs: bool, a: u64, v: [2]u32) void {
    asm volatile ((if (cs) "st.global.cs.v2.u32" else "st.global.v2.u32") ++ " [%[a]], {%[v0], %[v1]};"
        :
        : [a] "l" (a),
          [v0] "r" (v[0]),
          [v1] "r" (v[1]),
    );
}
pub inline fn stGlobalV4U32Mode(comptime cs: bool, a: u64, v: [4]u32) void {
    asm volatile ((if (cs) "st.global.cs.v4.u32" else "st.global.v4.u32") ++ " [%[a]], {%[v0], %[v1], %[v2], %[v3]};"
        :
        : [a] "l" (a),
          [v0] "r" (v[0]),
          [v1] "r" (v[1]),
          [v2] "r" (v[2]),
          [v3] "r" (v[3]),
    );
}
pub inline fn ldQuatMode(comptime cs: bool, ptr: [*]addrspace(.global) const f32, off: usize) Quat {
    var r: f32, var x: f32, var y: f32, var z: f32 = .{ undefined, undefined, undefined, undefined };
    asm volatile ((if (cs) "ld.global.cs.v4.f32" else "ld.global.v4.f32") ++ " {%[r], %[x], %[y], %[z]}, [%[a]];"
        : [r] "=f" (r),
          [x] "=f" (x),
          [y] "=f" (y),
          [z] "=f" (z),
        : [a] "l" (@intFromPtr(ptr + off)),
    );
    return .{ .r = r, .x = x, .y = y, .z = z };
}
pub inline fn stQuatMode(comptime cs: bool, ptr: [*]addrspace(.global) f32, off: usize, q: Quat) void {
    asm volatile ((if (cs) "st.global.cs.v4.f32" else "st.global.v4.f32") ++ " [%[a]], {%[r], %[x], %[y], %[z]};"
        :
        : [a] "l" (@intFromPtr(ptr + off)),
          [r] "f" (q.r),
          [x] "f" (q.x),
          [y] "f" (q.y),
          [z] "f" (q.z),
    );
}
pub inline fn ldQuatBf16Mode(comptime cs: bool, ptr: [*]addrspace(.global) const u16, off: usize) Quat {
    const p = ldGlobalV2U32Mode(cs, @intFromPtr(ptr + off));
    return .{ .r = @bitCast(p[0] << 16), .x = @bitCast(p[0] & 0xFFFF_0000), .y = @bitCast(p[1] << 16), .z = @bitCast(p[1] & 0xFFFF_0000) };
}
pub inline fn stQuatBf16Mode(comptime cs: bool, ptr: [*]addrspace(.global) u16, off: usize, q: Quat) void {
    stGlobalV2U32Mode(cs, @intFromPtr(ptr + off), .{ packBf16x2(q.r, q.x), packBf16x2(q.y, q.z) });
}
pub inline fn ldQuat4Mode(comptime cs: bool, ptr: [*]addrspace(.global) const f32, idx: usize, td: usize) [4]Quat {
    return .{ ldQuatMode(cs, ptr, idx), ldQuatMode(cs, ptr, td + idx), ldQuatMode(cs, ptr, 2 * td + idx), ldQuatMode(cs, ptr, 3 * td + idx) };
}
pub inline fn stQuat4Mode(comptime cs: bool, ptr: [*]addrspace(.global) f32, idx: usize, td: usize, qs: [4]Quat) void {
    inline for (0..4) |s| stQuatMode(cs, ptr, s * td + idx, qs[s]);
}
pub inline fn ldQuat4Bf16Mode(comptime cs: bool, ptr: [*]addrspace(.global) const u16, idx: usize, td: usize) [4]Quat {
    return .{ ldQuatBf16Mode(cs, ptr, idx), ldQuatBf16Mode(cs, ptr, td + idx), ldQuatBf16Mode(cs, ptr, 2 * td + idx), ldQuatBf16Mode(cs, ptr, 3 * td + idx) };
}
pub inline fn stQuat4Bf16Mode(comptime cs: bool, ptr: [*]addrspace(.global) u16, idx: usize, td: usize, qs: [4]Quat) void {
    inline for (0..4) |s| stQuatBf16Mode(cs, ptr, s * td + idx, qs[s]);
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

// --- Tensor-Core MMA helpers ---
pub inline fn mmaM16N8K16Bf16(d: *[4]f32, a: [4]u32, b0: u32, b1: u32) void {
    var d0, var d1, var d2, var d3 = .{ d[0], d[1], d[2], d[3] };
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
pub inline fn tileMma64x64Bf16(delta: *[4][4]f32, smA: u32, smB: u32, wm: u32, wn: u32, lane: u32) void {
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
            const bf = ldMatrixX4Trans(smB + bk * 128 + (((wn >> 3) + @as(u32, @intCast(np)) * 2 + b_c_l) ^ (bk & 7)) * 16);
            mmaM16N8K16Bf16(&delta[np * 2], af, bf[0], bf[1]);
            mmaM16N8K16Bf16(&delta[np * 2 + 1], af, bf[2], bf[3]);
        }
    }
}
