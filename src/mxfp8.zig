//! Blackwell Native MXFP8 (`E4M3` + `UE8M0`/32) Training Backend for `qhn` (`src/mxfp8.zig`).
//!
//! Combines `cuBLASLt` `VEC32_UE8M0` trunk GEMMs (`W_in`, `W_out`, `W_gu`, `W_down`), register-fused
//! forward/backward `E4M3` emission (`qfir_fwd_mxfp8`, `mhc_post_pre_fwd_mxfp8`, `qglu_{fwd,bwd}_mxfp8`),
//! forward-cached `d_Y^T` `E4M3` (`-248 MiB`), exact-FP32 reversible `SO(4)` mHC with `BF16` `d_proj_all`/`d_dX4`/`d_dXn`,
//! `64x64` `MXFP8` `Z_1D` RTRL, in-place `BF16` Muon momentum aliasing `E4M3` weights, and exact arenas.

const std = @import("std");
const qhn = @import("qhn");
const train_options = @import("train_options");

pub const enabled: bool = train_options.enable_mxfp8 and qhn.build_options.enable_cuda;
pub const Mxfp8Runner = if (enabled) BlackwellMxfp8Runner else struct {};

pub fn estimatePermBytesMxfp8(lay: qhn.ckpt.Layout, B: u32, KC: usize, extra_states: usize) usize {
    const b_u: usize = B;
    const param_bytes = lay.n_dense * 2 * @sizeOf(f32) + lay.n_decay * @sizeOf(u16) + 64;
    const s2d_kv_tok = lay.nSparse2d() * 2 * lay.d_s * @sizeOf(u16);
    const muon_bytes = lay.n_dense * @sizeOf(f32) + (512 + 2 * lay.D + (lay.n_dense - lay.n_decay) + 64) * @sizeOf(f32) + b_u * KC * (12 + 2 * s2d_kv_tok);
    const z1d_bytes = lay.n1d() * b_u * lay.D * (lay.D + (lay.D >> 5));
    const z2d_bytes = (lay.n2d() + lay.nQ2d()) * lay.nHeads() * b_u * lay.mHead() * lay.D * @sizeOf(u16);
    return param_bytes + muon_bytes + z1d_bytes + z2d_bytes + 1024 + lay.stateFloats() * @sizeOf(f32) * (b_u + extra_states) + 16 * 1024 * 1024;
}

pub fn estimateWorkBytesMxfp8(lay: qhn.ckpt.Layout, B: u32, C: u32) usize {
    const b_u: usize, const c_u: usize, const d_u: usize, const l_u: usize = .{ B, C, lay.D, lay.L };
    const t_u: usize, const h_u: usize, const mh_u: usize, const dh_u: usize = .{ b_u * c_u, lay.nHeads(), lay.mHead(), lay.dHead() };
    const bh_u, const th_u, const n_ch = .{ b_u * h_u, t_u * h_u, @max(@as(usize, 1), c_u / qhn.gpu.WY_CHUNK) };
    const nch_u, const td_f32, const td_bf16, const tmh_f32 = .{ bh_u * n_ch, t_u * d_u * 4, t_u * d_u * 2, th_u * mh_u * 4 };
    const n1d, const n2d, const n_q2d = .{ lay.n1d(), @max(@as(usize, 1), lay.n2d()), lay.nQ2d() };
    const t_pad: usize = (t_u + 31) & ~@as(usize, 31);
    const yt_bytes = l_u * (((d_u * t_pad + 255) & ~@as(usize, 255)) + (((d_u + 127) >> 7) * (((t_pad >> 5) + 3) >> 2) * 512 + 255));
    const d_dp_sz = t_u * @max(@max(lay.P, lay.P_q2d), 3 * d_u) * 2;
    const p_tmp_sz = @max(t_u * @max(lay.P, lay.P_q2d) * 4, ((d_dp_sz + 255) & ~@as(usize, 255)) + td_f32);
    const nch_mat, const nch_md, const bd_bytes = .{ nch_u * 1024 * 4, nch_u * mh_u * dh_u * 2, b_u * d_u * 4 };
    var fwd: usize = 9 * td_f32 + (7 * l_u + 2) * td_bf16 + l_u * 3 * bd_bytes + (2 * l_u + 1) * t_u * 4 + @max(@as(usize, 1), lay.nSparse2d()) * t_u * lay.d_s * 2 + p_tmp_sz + yt_bytes;
    fwd += n1d * (t_u * 3 * d_u * 2 + td_f32 + bd_bytes) + n2d * (5 * td_bf16 + 5 * tmh_f32 + 13 * th_u * 4 + nch_u * mh_u * 4 + (nch_mat * 3) / 2 + nch_md);
    var bwd_loop: usize = 2 * td_f32 + 9 * tmh_f32 + (if (n_ch > 1) nch_md else 0) + (nch_mat * 3) / 2 + 4 * th_u * 4 + t_u * (h_u + h_u * mh_u) * 4;
    if (n_q2d > 0) {
        const qc: usize = if ((c_u & 127) == 0) 128 else if ((c_u & 63) == 0) 64 else 32;
        const n_qch, const pc, const qr, const qth = .{ c_u / qc, mh_u + qc, mh_u + 2 * qc, bh_u * qc };
        const q_sv = 18 * qth + bh_u * (qr * mh_u * 2 + pc * dh_u * 2 + 3 * qc * pc * 2 + mh_u * 4) + qth * mh_u * 6;
        fwd += n_q2d * 2 * td_bf16 + n_q2d * n_qch * q_sv;
        bwd_loop += 8 * qth + bh_u * (3 * qc * pc * 2 + 2 * pc * dh_u * 2 + pc * mh_u * 4) + qth * mh_u * 12 + (if (n_qch > 1) bh_u * (8 * mh_u * dh_u + 8 * mh_u * mh_u + 4 * mh_u) else 0);
    }
    const mtp_sz = t_u * 1024 * 6 + 1024 * d_u * 6;
    const bwd_keep = 8 * td_bf16 + bh_u * mh_u * dh_u * 4 + 4 * bd_bytes + b_u * mh_u * d_u * 2;
    const de_sz = ((t_u + 127) / 128) * 256 * d_u * 4;
    const max_chunk: usize = if (d_u >= 2048) 16 else 64;
    const muon_floor = max_chunk * @max(d_u * d_u, (lay.P - 2 * d_u) * d_u) * 8 + max_chunk * 64 + 1024;
    return @max(fwd + @max(mtp_sz, bwd_keep + @max(bwd_loop, de_sz)), muon_floor) + 16 * 1024 * 1024;
}

const BlackwellMxfp8Runner = struct {
    const cu = qhn.cuda;
    const gpu = qhn.gpu;
    const ckpt = qhn.ckpt;
    const optim = qhn.optim;
    const quat = qhn.quat;
    const mxfp8_cubin = @embedFile("mxfp8_cubin");

    const LtHandle = ?*anyopaque;
    const LtDesc = ?*anyopaque;
    const LtLayout = ?*anyopaque;
    const LtPref = ?*anyopaque;
    const LtAlgo = extern struct { data: [8]u64 = @splat(0) };
    const LtHeur = extern struct { algo: LtAlgo = .{}, workspaceSize: usize = 0, state: c_int = 0, wavesCount: f32 = 0, reserved: [4]c_int = @splat(0) };

    const CUDA_R_8F_E4M3: c_int = 28;
    const DESC_PTR_MODE: c_int = 2;
    const DESC_TRANSA: c_int = 3;
    const DESC_TRANSB: c_int = 4;
    const DESC_A_SCALE_PTR: c_int = 17;
    const DESC_B_SCALE_PTR: c_int = 18;
    const DESC_A_SCALE_MODE: c_int = 31;
    const DESC_B_SCALE_MODE: c_int = 32;
    const PREF_MAX_WS: c_int = 1;
    const PTR_MODE_DEVICE: i32 = 1;
    const SCALE_VEC32_UE8M0: i32 = 2;

    extern "c" fn cublasLtCreate(h: *LtHandle) cu.cublasStatus_t;
    extern "c" fn cublasLtDestroy(h: LtHandle) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulDescCreate(d: *LtDesc, ct: c_int, st: c_int) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulDescDestroy(d: LtDesc) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulDescSetAttribute(d: LtDesc, attr: c_int, buf: *const anyopaque, sz: usize) cu.cublasStatus_t;
    extern "c" fn cublasLtMatrixLayoutCreate(l: *LtLayout, t: c_int, rows: u64, cols: u64, ld: i64) cu.cublasStatus_t;
    extern "c" fn cublasLtMatrixLayoutDestroy(l: LtLayout) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulPreferenceCreate(p: *LtPref) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulPreferenceDestroy(p: LtPref) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulPreferenceSetAttribute(p: LtPref, attr: c_int, buf: *const anyopaque, sz: usize) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulAlgoGetHeuristic(h: LtHandle, d: LtDesc, A: LtLayout, B: LtLayout, C: LtLayout, D: LtLayout, p: LtPref, req: c_int, res: [*]LtHeur, ret: *c_int) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmul(h: LtHandle, d: LtDesc, al: *const anyopaque, A: cu.CUdeviceptr, Ad: LtLayout, B: cu.CUdeviceptr, Bd: LtLayout, be: *const anyopaque, C: cu.CUdeviceptr, Cd: LtLayout, D: cu.CUdeviceptr, Dd: LtLayout, algo: ?*const LtAlgo, ws: cu.CUdeviceptr, ws_sz: usize, s: cu.CUstream) cu.cublasStatus_t;

    const LtCacheEntry = struct { used: bool = false, m: u32 = 0, n: u32 = 0, k_pad: u32 = 0, out_bf16: bool = false, desc: LtDesc = null, lA: LtLayout = null, lB: LtLayout = null, lC: LtLayout = null, algo: LtAlgo = .{} };
    const WSlot = struct { e4: cu.CUdeviceptr = 0, sf: cu.CUdeviceptr = 0 };
    const LayerW = struct { in: [2]WSlot = @splat(.{}), out: [2]WSlot = @splat(.{}), gu: [2]WSlot = @splat(.{}), down: [2]WSlot = @splat(.{}) };
    const MxKernels = struct {
        quant_mxfp8_bf16: cu.CUfunction = null,
        quant_mxfp8_dual_bf16: cu.CUfunction = null,
        qglu_fwd_mxfp8: cu.CUfunction = null,
        qglu_bwd_mxfp8: cu.CUfunction = null,
        qfir_fwd_mxfp8: cu.CUfunction = null,
        qfir_bwd_bf16: cu.CUfunction = null,
        mhc_post_pre_fwd_mxfp8: cu.CUfunction = null,
        mhc_top_bwd_bf16: cu.CUfunction = null,
        mhc_pre_post_bwd_bf16: cu.CUfunction = null,
        mhc_pre0_embed_bwd_bf16: cu.CUfunction = null,
        rtrl_q1d_fused_update_mxfp8: cu.CUfunction = null,
        quat_1d_fwd_bf16: cu.CUfunction = null,
        quat_1d_bwd_bf16: cu.CUfunction = null,
        muon_nesterov_sq_bf16: cu.CUfunction = null,
        muon_norm_to_f16_bf16: cu.CUfunction = null,
    };
    const MAX_LAYERS: usize = 64;

    cmod: cu.CUmodule = null,
    k: MxKernels = .{},
    lt: LtHandle = null,
    pref: LtPref = null,
    d_ws: cu.CUdeviceptr = 0,
    ws_sz: usize = 32 * 1024 * 1024,
    d_buf: [3]cu.CUdeviceptr = @splat(0),
    d_sf: [3]cu.CUdeviceptr = @splat(0),
    d_w_pool: cu.CUdeviceptr = 0,
    w_pool_owned: bool = true,
    d_wsf_pool: cu.CUdeviceptr = 0,
    w: [MAX_LAYERS]LayerW = @splat(.{}),
    d_consts: cu.CUdeviceptr = 0,
    cache: [64]LtCacheEntry = @splat(.{}),

    lay: ckpt.Layout,
    rtrl_b_cap: u32 = 0,
    d_rtrl_z1d: cu.CUdeviceptr = 0,
    d_rtrl_z1d_sf: cu.CUdeviceptr = 0,
    d_rtrl_z2d: cu.CUdeviceptr = 0,
    d_rtrl_xq2d: cu.CUdeviceptr = 0,

    graph_fb: cu.CUgraphExec = null,
    graph_muon: cu.CUgraphExec = null,
    local_step: u64 = 0,
    graph_B: u32 = 0,
    graph_C: u32 = 0,
    graph_K: u32 = 0,
    graph_state: cu.CUdeviceptr = 0,
    graph_cfg: optim.MuonConfig = .{},

    inline fn align256(n: usize) usize {
        return (n + 255) & ~@as(usize, 255);
    }
    inline fn sfBytes(rows: usize, k_pad: usize) usize {
        return align256(((rows + 127) >> 7) * ((((k_pad >> 5) + 3) >> 2)) * 512);
    }
    inline fn ptrOff(base: cu.CUdeviceptr, off: usize, comptime sz: usize) cu.CUdeviceptr {
        return base + off * sz;
    }

    pub fn init(eng: *gpu.GpuEngine, lay: ckpt.Layout, B: u32, C: u32, opt_d_m_f32: cu.CUdeviceptr) BlackwellMxfp8Runner {
        std.debug.assert(lay.L <= MAX_LAYERS and lay.mHead() <= 128 and (lay.D & 31) == 0);
        var self = BlackwellMxfp8Runner{ .lay = lay, .rtrl_b_cap = B };
        cu.checkCu(cu.cuModuleLoadData(&self.cmod, mxfp8_cubin.ptr), "cuModuleLoadData(mxfp8)");
        inline for (@typeInfo(MxKernels).@"struct".field_names) |name| cu.checkCu(cu.cuModuleGetFunction(&@field(self.k, name), self.cmod, name), name);

        cu.checkCu(cublasLtCreate(&self.lt), "cublasLtCreate");
        cu.checkCu(cublasLtMatmulPreferenceCreate(&self.pref), "cublasLtPref");
        var ws_u64: u64 = self.ws_sz;
        cu.checkCu(cublasLtMatmulPreferenceSetAttribute(self.pref, PREF_MAX_WS, &ws_u64, 8), "lt_pref_ws");

        const max_t: usize = @as(usize, B) * @as(usize, C);
        const max_p: usize = @max(@max(lay.P, lay.P_q2d), @max(3 * lay.D, 1024));
        const max_t_pad = (max_t + 31) & ~@as(usize, 31);
        const max_p_pad = (max_p + 31) & ~@as(usize, 31);
        const buf_szs = [3]usize{ max_t_pad * max_p_pad, max_t_pad * lay.D, max_t_pad * max_p_pad };
        const sf_sz: usize = @max(sfBytes(max_t, max_p_pad), sfBytes(max_p, max_t_pad)) + 4096;

        cu.checkCu(cu.cuMemAlloc_v2(&self.d_ws, self.ws_sz), "lt_ws");
        for (&self.d_buf, &self.d_sf, buf_szs) |*bp, *sp, bsz| {
            cu.checkCu(cu.cuMemAlloc_v2(bp, bsz), "lt_buf");
            cu.checkCu(cu.cuMemAlloc_v2(sp, sf_sz), "lt_sf");
            cu.checkCu(cu.cuMemsetD8Async(sp.*, 127, sf_sz, eng.stream), "lt_sf_z");
        }

        var w_off: usize, var sf_off: usize = .{ 0, 0 };
        for (0..lay.L) |l| {
            const specs = .{ .{ "in", lay.wInRows(l) }, .{ "out", lay.D }, .{ "gu", 2 * lay.D }, .{ "down", lay.D } };
            inline for (specs) |sp| {
                const rows, const k = .{ sp[1], lay.D };
                const kp, const rp = .{ (k + 31) & ~@as(usize, 31), (rows + 31) & ~@as(usize, 31) };
                const n_s = WSlot{ .e4 = w_off, .sf = sf_off };
                w_off += align256(rows * kp);
                sf_off += sfBytes(rows, kp);
                const t_s = WSlot{ .e4 = w_off, .sf = sf_off };
                w_off += align256(k * rp);
                sf_off += sfBytes(k, rp);
                @field(self.w[l], sp[0]) = .{ n_s, t_s };
            }
        }
        const n_emb: usize = 512 * lay.D;
        const m_bf16_end = align256(n_emb * 4 + (lay.n_decay - n_emb) * 2);
        const m_decay_end = lay.n_decay * 4;
        if (opt_d_m_f32 != 0 and m_decay_end > m_bf16_end and w_off <= (m_decay_end - m_bf16_end)) {
            self.d_w_pool = opt_d_m_f32 + m_bf16_end;
            self.w_pool_owned = false;
        } else {
            cu.checkCu(cu.cuMemAlloc_v2(&self.d_w_pool, w_off), "lt_w_pool");
            self.w_pool_owned = true;
        }
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_wsf_pool, sf_off), "lt_wsf_pool");
        cu.checkCu(cu.cuMemsetD8Async(self.d_wsf_pool, 127, sf_off, eng.stream), "lt_wsf_z");
        for (0..lay.L) |l| inline for (.{ "in", "out", "gu", "down" }) |fld| for (&@field(self.w[l], fld)) |*s| {
            s.e4 += self.d_w_pool;
            s.sf += self.d_wsf_pool;
        };

        cu.checkCu(cu.cuMemAlloc_v2(&self.d_consts, 64), "lt_consts");
        const c_vals = [2]f32{ 1.0, 0.0 };
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_consts, &c_vals, 8, eng.stream), "lt_consts_up");

        const b_u: usize = B;
        self.d_rtrl_z1d = eng.perm_arena.alloc(lay.n1d() * b_u * lay.D * lay.D);
        self.d_rtrl_z1d_sf = eng.perm_arena.alloc(lay.n1d() * b_u * lay.D * (lay.D >> 5));
        self.d_rtrl_z2d = eng.perm_arena.alloc(@max(@as(usize, 1), lay.n2d()) * lay.nHeads() * b_u * lay.mHead() * lay.D * 2);
        self.d_rtrl_xq2d = if (lay.nQ2d() > 0) eng.perm_arena.alloc(lay.nQ2d() * lay.nHeads() * b_u * lay.mHead() * lay.D * 2) else 0;
        self.zeroRtrlState(eng);
        eng.sync();
        return self;
    }

    fn destroyGraphs(self: *BlackwellMxfp8Runner) void {
        for ([_]*cu.CUgraphExec{ &self.graph_fb, &self.graph_muon }) |gp| if (gp.* != null) {
            _ = cu.cuGraphExecDestroy(gp.*);
            gp.* = null;
        };
    }

    pub fn deinit(self: *BlackwellMxfp8Runner) void {
        self.destroyGraphs();
        for (&self.cache) |*e| if (e.used) {
            if (e.desc != null) _ = cublasLtMatmulDescDestroy(e.desc);
            for ([_]LtLayout{ e.lA, e.lB, e.lC }) |l| if (l != null) {
                _ = cublasLtMatrixLayoutDestroy(l);
            };
            e.used = false;
        };
        if (self.pref != null) _ = cublasLtMatmulPreferenceDestroy(self.pref);
        if (self.lt != null) _ = cublasLtDestroy(self.lt);
        if (self.w_pool_owned and self.d_w_pool != 0) _ = cu.cuMemFree_v2(self.d_w_pool);
        for ([_]cu.CUdeviceptr{ self.d_ws, self.d_wsf_pool, self.d_consts, self.d_buf[0], self.d_buf[1], self.d_buf[2], self.d_sf[0], self.d_sf[1], self.d_sf[2] }) |p| if (p != 0) {
            _ = cu.cuMemFree_v2(p);
        };
    }

    pub fn zeroRtrlState(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine) void {
        const b_u: usize = self.rtrl_b_cap;
        const z2_one = self.lay.nHeads() * b_u * self.lay.mHead() * self.lay.D * 2;
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d, 0, self.lay.n1d() * b_u * self.lay.D * self.lay.D, eng.stream), "mx z1d");
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d_sf, 0, self.lay.n1d() * b_u * self.lay.D * (self.lay.D >> 5), eng.stream), "mx z1dsf");
        if (self.lay.n2d() > 0) cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d, 0, self.lay.n2d() * z2_one, eng.stream), "mx z2d");
        if (self.lay.nQ2d() > 0) cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_xq2d, 0, self.lay.nQ2d() * z2_one, eng.stream), "mx xq2d");
    }

    pub fn resetLane(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, mod: *gpu.GpuModel, d_batch_state: cu.CUdeviceptr, B: u32, lane: u32) void {
        mod.resetLane(eng, d_batch_state, B, lane);
        const b_u: usize, const ln: usize = .{ B, lane };
        const dd, const d_sf, const h_u, const z2_one = .{ self.lay.D * self.lay.D, self.lay.D * (self.lay.D >> 5), self.lay.nHeads(), self.lay.mHead() * self.lay.D * 2 };
        for (0..self.lay.n1d()) |i| {
            cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d + (i * b_u + ln) * dd, 0, dd, eng.stream), "mx rst z1d");
            cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d_sf + (i * b_u + ln) * d_sf, 0, d_sf, eng.stream), "mx rst z1dsf");
        }
        for (0..self.lay.n2d()) |i| for (0..h_u) |h| cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d + ((i * h_u + h) * b_u + ln) * z2_one, 0, z2_one, eng.stream), "mx rst z2d");
        for (0..self.lay.nQ2d()) |i| for (0..h_u) |h| cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_xq2d + ((i * h_u + h) * b_u + ln) * z2_one, 0, z2_one, eng.stream), "mx rst xq2d");
    }

    fn getOrCreate(self: *BlackwellMxfp8Runner, m: u32, n: u32, k_pad: u32, out_bf16: bool) *const LtCacheEntry {
        for (&self.cache) |*e| if (e.used and e.m == m and e.n == n and e.k_pad == k_pad and e.out_bf16 == out_bf16) return e;
        for (&self.cache) |*e| if (!e.used) {
            var desc: LtDesc, var pmode: i32, var opT: i32, var opN: i32, var smode: i32 = .{ null, PTR_MODE_DEVICE, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, SCALE_VEC32_UE8M0 };
            var sf_a: cu.CUdeviceptr, var sf_b: cu.CUdeviceptr = .{ self.d_sf[1], self.d_sf[0] };
            cu.checkCu(cublasLtMatmulDescCreate(&desc, cu.CUBLAS_COMPUTE_32F, cu.CUDA_R_32F), "lt_desc");
            inline for (.{ .{ DESC_PTR_MODE, &pmode, 4 }, .{ DESC_TRANSA, &opT, 4 }, .{ DESC_TRANSB, &opN, 4 }, .{ DESC_A_SCALE_MODE, &smode, 4 }, .{ DESC_B_SCALE_MODE, &smode, 4 }, .{ DESC_A_SCALE_PTR, &sf_a, 8 }, .{ DESC_B_SCALE_PTR, &sf_b, 8 } }) |kv| {
                cu.checkCu(cublasLtMatmulDescSetAttribute(desc, kv[0], kv[1], kv[2]), "lt_attr");
            }
            var lA: LtLayout, var lB: LtLayout, var lC: LtLayout = .{ null, null, null };
            cu.checkCu(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, k_pad, n, k_pad), "lt_lA");
            cu.checkCu(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, k_pad, m, k_pad), "lt_lB");
            cu.checkCu(cublasLtMatrixLayoutCreate(&lC, if (out_bf16) cu.CUDA_R_16BF else cu.CUDA_R_32F, n, m, n), "lt_lC");
            var heur: [4]LtHeur = undefined;
            var n_found: c_int = 0;
            const hrc = cublasLtMatmulAlgoGetHeuristic(self.lt, desc, lA, lB, lC, lC, self.pref, 4, &heur, &n_found);
            if (hrc != 0 or n_found == 0) std.debug.panic("cuBLASLt MXFP8 no algo M={d} N={d} K_pad={d} bf16={} rc={d} n={d}", .{ m, n, k_pad, out_bf16, hrc, n_found });
            e.* = .{ .used = true, .m = m, .n = n, .k_pad = k_pad, .out_bf16 = out_bf16, .desc = desc, .lA = lA, .lB = lB, .lC = lC, .algo = heur[0].algo };
            return e;
        };
        @panic("Mxfp8Runner cuBLASLt descriptor cache full");
    }

    inline fn quantMat(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, src: cu.CUdeviceptr, is_tr: u32, dst_e4: cu.CUdeviceptr, dst_sf: cu.CUdeviceptr, rows: u32, k: u32) void {
        const k_pad: u32 = (k + 31) & ~@as(u32, 31);
        cu.launch(self.k.quant_mxfp8_bf16, .{ k_pad >> 5, (rows + 31) / 32, 1 }, 256, eng.stream, .{ src, is_tr, dst_e4, dst_sf, rows, k, k_pad }, "q_mxfp8");
    }

    inline fn quantDual(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, src: cu.CUdeviceptr, dst_n: WSlot, dst_t: WSlot, m: u32, n: u32) void {
        const mp: u32 = (m + 31) & ~@as(u32, 31);
        const np: u32 = (n + 31) & ~@as(u32, 31);
        cu.launch(self.k.quant_mxfp8_dual_bf16, .{ np >> 5, mp >> 5, 1 }, 256, eng.stream, .{ src, dst_n.e4, dst_n.sf, dst_t.e4, dst_t.sf, m, n, mp, np }, "q_dual");
    }

    fn quantizeWeightsOnce(self: *const BlackwellMxfp8Runner, eng: *gpu.GpuEngine, mod: *const gpu.GpuModel) void {
        const lay = mod.lay;
        const D: u32 = @intCast(lay.D);
        for (0..lay.L) |l| {
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWIn(l), 2), self.w[l].in[0], self.w[l].in[1], @intCast(lay.wInRows(l)), D);
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWOut(l), 2), self.w[l].out[0], self.w[l].out[1], D, D);
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWGu(l), 2), self.w[l].gu[0], self.w[l].gu[1], 2 * D, D);
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWDown(l), 2), self.w[l].down[0], self.w[l].down[1], D, D);
        }
    }

    fn dispatchLt(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k_pad: u32, d_a_e4: cu.CUdeviceptr, d_a_sf: cu.CUdeviceptr, d_b_e4: cu.CUdeviceptr, d_b_sf: cu.CUdeviceptr, beta: f32, d_C: cu.CUdeviceptr, out_bf16: bool) void {
        const entry = self.getOrCreate(m, n, k_pad, out_bf16);
        var sf_a: cu.CUdeviceptr = d_b_sf;
        var sf_b: cu.CUdeviceptr = d_a_sf;
        cu.checkCu(cublasLtMatmulDescSetAttribute(entry.desc, DESC_A_SCALE_PTR, &sf_a, 8), "lt_asp");
        cu.checkCu(cublasLtMatmulDescSetAttribute(entry.desc, DESC_B_SCALE_PTR, &sf_b, 8), "lt_bsp");
        const d_be: cu.CUdeviceptr = if (beta != 0.0) self.d_consts else self.d_consts + 4;
        cu.checkCu(cublasLtMatmul(self.lt, entry.desc, @ptrFromInt(@as(usize, @intCast(self.d_consts))), d_b_e4, entry.lA, d_a_e4, entry.lB, @ptrFromInt(@as(usize, @intCast(d_be))), d_C, entry.lC, d_C, entry.lC, &entry.algo, self.d_ws, self.ws_sz, eng.stream), "cublasLtMatmul(MXFP8)");
    }

    inline fn linGemmDwPreA(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k: u32, d_B: cu.CUdeviceptr, beta: f32, d_C: cu.CUdeviceptr) void {
        self.quantMat(eng, d_B, 1, self.d_buf[1], self.d_sf[1], n, k);
        self.dispatchLt(eng, m, n, (k + 31) & ~@as(u32, 31), self.d_buf[0], self.d_sf[0], self.d_buf[1], self.d_sf[1], beta, d_C, false);
    }

    inline fn linGemmPre(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, comptime slot: usize, m: u32, n: u32, k: u32, w: WSlot, d_C: cu.CUdeviceptr, out_bf16: bool) void {
        self.dispatchLt(eng, m, n, (k + 31) & ~@as(u32, 31), self.d_buf[slot], self.d_sf[slot], w.e4, w.sf, 0.0, d_C, out_bf16);
    }

    inline fn allocIf(wa: anytype, active: bool, bytes: usize) cu.CUdeviceptr {
        return if (active) wa.alloc(bytes) else 0;
    }
    inline fn allocN(wa: anytype, comptime N: comptime_int, active: bool, bytes: usize) [N]cu.CUdeviceptr {
        var out: [N]cu.CUdeviceptr = @splat(0);
        if (active) for (&out) |*p| {
            p.* = wa.alloc(bytes);
        };
        return out;
    }

    inline fn q2GemmBf16(eng: *const gpu.GpuEngine, opA: c_int, opB: c_int, m: u32, n: u32, k: u32, a: cu.CUdeviceptr, sa: usize, b: cu.CUdeviceptr, sb: usize, c: cu.CUdeviceptr, typeC: c_int, sc: usize, bh: u32) void {
        cu.gemmStridedBatchedRowMajor(eng.blas, opA, opB, m, n, k, 1.0, a, cu.CUDA_R_16BF, sa, b, cu.CUDA_R_16BF, sb, 0.0, c, typeC, sc, bh);
    }

    inline fn rtrl2dGradAccum(eng: *const gpu.GpuEngine, mod: *const gpu.GpuModel, d_src_f32: cu.CUdeviceptr, d_tmp_bf16: cu.CUdeviceptr, d_z_bf16: cu.CUdeviceptr, l_rev: usize, B: u32, H: u32, m_h: u32, d_h: u32, n_rows: u32, row_q: u32, src_stride_q: u32) void {
        const b_u: usize, const mh_u: usize, const dh_u: usize, const d_u: usize = .{ B, m_h, d_h, mod.lay.D };
        cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_rtrl2_go");
        cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_rtrl2_go");
        cu.launch(eng.k.f32_to_bf16, .{ (n_rows * row_q + 255) / 256, 1, 1 }, 256, eng.rtrl_stream, .{ d_src_f32, d_tmp_bf16, n_rows, row_q, src_stride_q }, "rtrl_2d_f2b");
        cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_2d_done, eng.rtrl_stream), "ev_rtrl2_q");
        cu.gemmStridedBatchedRowMajor(eng.rtrl_blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_h, @intCast(d_u), B * m_h, 1.0, d_tmp_bf16, cu.CUDA_R_16BF, b_u * mh_u * dh_u, d_z_bf16, cu.CUDA_R_16BF, b_u * mh_u * d_u, 1.0, ptrOff(mod.d_grad_f32, mod.lay.offWIn(l_rev), 4), cu.CUDA_R_32F, dh_u * d_u, H);
    }

    pub fn enqueueForwardBackwardDevice(self: *BlackwellMxfp8Runner, eng: *gpu.GpuEngine, mod: *const gpu.GpuModel, d_seq: cu.CUdeviceptr, d_tgt: cu.CUdeviceptr, d_s2d_kv: cu.CUdeviceptr, d_s2d_dkv: cu.CUdeviceptr, s2d_blk_stride_elems: usize, d_batch_state: cu.CUdeviceptr, B: u32, C: u32, accum_grad: bool, d_loss_out: cu.CUdeviceptr) void {
        @setEvalBranchQuota(10000);
        const lay = mod.lay;
        const d_u, const l_u, const p_u, const p_q2d_u, const mh_u, const dh_u = .{ lay.D, lay.L, lay.P, lay.P_q2d, lay.mHead(), lay.dHead() };
        const D: u32, const P: u32, const P_q2d: u32, const H: u32 = .{ @intCast(d_u), @intCast(p_u), @intCast(p_q2d_u), @intCast(lay.nHeads()) };
        const m_h: u32, const d_h: u32, const d_s: u32 = .{ @intCast(mh_u), @intCast(dh_u), @intCast(lay.d_s) };
        const qd: u32, const qd_h: u32, const n_ch: u32, const B_h: u32, const T: u32 = .{ D >> 2, d_h >> 2, C / gpu.WY_CHUNK, B * H, B * C };
        const NC_h: u32, const T_h: u32, const c1d_ntc: u32 = .{ B_h * n_ch, B_h * C, (C + 31) / 32 };
        const q1d_grid: u32, const q1d_blk: u32 = .{ (qd + 31) / 32, @as(u32, @min(c1d_ntc, 8)) * 32 };
        const t_u: usize, const th_u: usize, const b_u: usize, const bh_u: usize, const nch_u: usize = .{ T, T_h, B, B_h, NC_h };
        const n1d, const n2d, const n_q2d = .{ lay.n1d(), @max(@as(usize, 1), lay.n2d()), lay.nQ2d() };
        const has_q2d = n_q2d > 0;
        const q2d_hf: u32, const q2d_sf: u32 = .{ @intCast(lay.q2dHeadFloats()), @intCast(lay.q2dStateFloats()) };
        const q_c: u32 = if ((C & 127) == 0) 128 else if ((C & 63) == 0) 64 else 32;
        const qc_u: usize = q_c;
        const n_qch: usize, const q2_pc: usize, const q2_qr: usize, const q2_th: usize = .{ @as(usize, C) / qc_u, mh_u + qc_u, mh_u + 2 * qc_u, bh_u * qc_u };
        const Q2_PC: u32, const q2_sim_blk: u32, const th_qch: u32 = .{ @intCast(q2_pc), @max(@as(u32, 32), (m_h + 31) & ~@as(u32, 31)), @intCast(q2_th) };
        const q2_ap_b, const q2_up_b, const q2_g_b, const q2_wr_b = .{ bh_u * q2_qr * mh_u * 2, bh_u * q2_pc * dh_u * 2, bh_u * 2 * qc_u * q2_pc * 2, bh_u * qc_u * q2_pc * 2 };
        const q2_em_b, const q2_sm_b, const q2_e0_b = .{ q2_th * mh_u * 4, q2_th * mh_u * 2, bh_u * mh_u * 4 };
        const tds_bf16, const s2d_blk_bytes = .{ t_u * lay.d_s * 2, s2d_blk_stride_elems * 2 };
        const td_f32, const td_bf16, const tmh_f32 = .{ t_u * d_u * 4, t_u * d_u * 2, th_u * mh_u * 4 };
        const t_f32, const th_f32, const mhdh_bytes, const bd_bytes = .{ t_u * 4, th_u * 4, mh_u * dh_u * 4, b_u * d_u * 4 };
        const nch_mat, const nch_md = .{ nch_u * 1024 * 4, nch_u * mh_u * dh_u * 2 };

        const wa = &eng.work_arena;
        const mark = wa.mark();
        defer wa.resetTo(mark);

        const d_X4, const d_proj_all = .{ wa.alloc(4 * td_f32), wa.alloc(2 * l_u * td_bf16) };
        const d_Xn, const d_Xfir, const d_fir_prev, const d_rstd = .{ wa.alloc((2 * l_u + 1) * td_bf16), wa.alloc(l_u * td_bf16), wa.alloc(l_u * 3 * bd_bytes), wa.alloc((2 * l_u + 1) * t_f32) };
        const d_X_final, const d_proj = allocN(wa, 2, true, td_f32);
        const d_ff_gu, const d_ff_h = .{ wa.alloc(l_u * 2 * td_bf16), wa.alloc(td_bf16) };
        const d_dp_sz = align256(t_u * @max(@max(p_u, p_q2d_u), 3 * d_u) * 2);
        const d_s2d_q, const d_P_tmp = .{ wa.alloc(@max(@as(usize, 1), lay.nSparse2d()) * tds_bf16), wa.alloc(@max(t_u * @max(p_u, p_q2d_u) * 4, d_dp_sz + td_f32)) };
        const t_pad: u32 = (T + 31) & ~@as(u32, 31);
        const yt_e4_one, const yt_sf_one = .{ align256(d_u * t_pad), sfBytes(d_u, t_pad) };
        const d_Yt_e4, const d_Yt_sf = .{ wa.alloc(l_u * yt_e4_one), wa.alloc(l_u * yt_sf_one) };
        const d_UG_1d, const d_H1d_f32, const d_h1d_init = .{ wa.alloc(n1d * t_u * 3 * d_u * 2), wa.alloc(n1d * td_f32), wa.alloc(n1d * bd_bytes) };

        const d_Z_2d, const d_Y2d_raw, const d_U_2d = allocN(wa, 3, true, n2d * td_bf16);
        const d_W_eff = wa.alloc(n2d * 2 * td_bf16);
        const d_A, const d_Q, const d_d_2d, const d_V_init, const d_V_end = allocN(wa, 5, true, n2d * tmh_f32);
        const d_a_rs, const d_q_rs, const d_g_2d, const d_tau_2d, const d_bt = allocN(wa, 5, true, n2d * th_f32);
        const d_Mp = wa.alloc(n2d * 8 * th_f32);
        const d_G_end, const d_TiL, const d_C_2d, const d_Hh, const d_dY_pad, const d_dB = .{ wa.alloc(n2d * nch_u * mh_u * 4), wa.alloc(n2d * (nch_mat / 2)), wa.alloc(n2d * nch_mat), wa.alloc(n2d * nch_md), wa.alloc(td_f32), wa.alloc(2 * td_f32) };

        const nq_sv: usize = n_q2d * n_qch;
        const d_Q2_qrs, const d_Q2_ars, const d_Q2_g, const d_Q2_beta = allocN(wa, 4, has_q2d, nq_sv * q2_th * 4);
        const d_Q2_Z, const d_Q2_Yraw = allocN(wa, 2, has_q2d, n_q2d * td_bf16);
        const d_Q2_Ap, const d_Q2_Up, const d_Q2_G, const d_Q2_Wr = .{ allocIf(wa, has_q2d, nq_sv * q2_ap_b), allocIf(wa, has_q2d, nq_sv * q2_up_b), allocIf(wa, has_q2d, nq_sv * q2_g_b), allocIf(wa, has_q2d, nq_sv * q2_wr_b) };
        const d_Q2_eo, const d_Q2_so, const d_Q2_e0, const d_Q2_wr = .{ allocIf(wa, has_q2d, nq_sv * q2_em_b), allocIf(wa, has_q2d, nq_sv * q2_sm_b), allocIf(wa, has_q2d, nq_sv * q2_e0_b), allocIf(wa, has_q2d, nq_sv * q2_th * 2) };

        cu.launch(eng.k.mhc_embed_pre0_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ ptrOff(mod.d_W_f32, lay.offE(), 4), d_seq, ptrOff(mod.d_W_f32, lay.offBHc(0), 4), d_X4, d_Xn, d_rstd, T, D }, "mhc_emb0");

        for (0..l_u) |l| {
            const k0 = 2 * l;
            const k1 = k0 + 1;
            const d_fir_st_l = d_batch_state + lay.offFirState(l) * b_u * 4;
            const d_fir_prev_l = d_fir_prev + l * 3 * bd_bytes;
            const d_Xn_m = d_Xn + k1 * td_bf16;
            const d_st_l = d_batch_state + lay.offState(l) * b_u * 4;

            cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_fir_prev_l, d_fir_st_l, 3 * bd_bytes, eng.stream), "qfir_sv_hi");
            cu.launch(self.k.qfir_fwd_mxfp8, .{ (qd + 31) / 32, B, (C + 15) / 16 }, 32, eng.stream, .{ d_Xn + k0 * td_bf16, d_fir_prev_l, d_fir_st_l, ptrOff(mod.d_W_f32, lay.offWFir(l), 4), d_Xfir + l * td_bf16, self.d_buf[0], self.d_sf[0], B, C, D }, "qfir_fwd_mx");

            if (lay.is1d(l)) {
                const idx1 = lay.idx1d(l);
                const d_UG_l = d_UG_1d + idx1 * t_u * 3 * d_u * 2;
                cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_h1d_init + idx1 * bd_bytes, d_st_l, bd_bytes, eng.stream), "q1d_sv_hi");
                self.linGemmPre(eng, 0, T, 3 * D, D, self.w[l].in[0], d_UG_l, true);
                cu.launch(self.k.quat_1d_fwd_bf16, .{ q1d_grid, B, 1 }, q1d_blk, eng.stream, .{ d_UG_l, ptrOff(mod.d_W_f32, lay.offBG(l), 4), d_st_l, d_H1d_f32 + idx1 * td_f32, d_ff_h, C, D, c1d_ntc }, "q1d_fwd_bf16");
            } else if (lay.is2d(l)) {
                const j2 = lay.idx2d(l);
                const g_end_l = d_G_end + j2 * nch_u * mh_u * 4;
                self.linGemmPre(eng, 0, T, P, D, self.w[l].in[0], d_P_tmp, false);
                cu.launch(eng.k.q2d_prep_fwd_wy, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_P_tmp, ptrOff(mod.d_W_f32, lay.offBG(l), 4), d_dY_pad, d_U_2d + j2 * td_bf16, d_Z_2d + j2 * td_bf16, d_A + j2 * tmh_f32, d_Q + j2 * tmh_f32, d_a_rs + j2 * th_f32, d_q_rs + j2 * th_f32, d_g_2d + j2 * th_f32, d_tau_2d + j2 * th_f32, d_bt + j2 * th_f32, d_d_2d + j2 * tmh_f32, B, C, H, d_h, m_h, P }, "q2d_prep");
                cu.launch(eng.k.q2d_build_T_inv_L_and_QA, .{ NC_h, 1, 1 }, 256, eng.stream, .{ d_A + j2 * tmh_f32, d_Q + j2 * tmh_f32, d_bt + j2 * th_f32, d_tau_2d + j2 * th_f32, d_d_2d + j2 * tmh_f32, d_TiL + j2 * (nch_mat / 2), d_C_2d + j2 * nch_mat, d_Mp + j2 * 8 * th_f32, d_V_init + j2 * tmh_f32, d_V_end + j2 * tmh_f32, g_end_l, NC_h, m_h }, "q2d_tinv");
                cu.launch(eng.k.q2d_wy_fwd_fused, .{ (d_h + 63) / 64, B_h, 1 }, 128, eng.stream, .{ d_dY_pad, d_V_init + j2 * tmh_f32, d_V_end + j2 * tmh_f32, g_end_l, d_TiL + j2 * (nch_mat / 2), d_C_2d + j2 * nch_mat, d_Mp + j2 * 8 * th_f32, d_st_l, d_Hh + j2 * nch_md, d_W_eff + j2 * 2 * td_bf16, d_dB, n_ch, m_h, d_h }, "q2d_wy_fwd");
                cu.launch(eng.k.q2d_readout_fwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dB, d_Z_2d + j2 * td_bf16, d_Y2d_raw + j2 * td_bf16, d_ff_h, T_h, d_h, H, B, C }, "q2d_ro_fwd");
            } else {
                const iq = lay.idxQ2d(l);
                self.linGemmPre(eng, 0, T, P_q2d, D, self.w[l].in[0], d_P_tmp, true);
                for (0..n_qch) |qc| {
                    const cs: usize = iq * n_qch + qc;
                    const d_Ap_c, const d_Up_c, const d_G_c, const d_Wr_c = .{ d_Q2_Ap + cs * q2_ap_b, d_Q2_Up + cs * q2_up_b, d_Q2_G + cs * q2_g_b, d_Q2_Wr + cs * q2_wr_b };
                    const d_eo_c, const d_so_c, const d_wr_c, const d_bt_c = .{ d_Q2_eo + cs * q2_em_b, d_Q2_so + cs * q2_sm_b, d_Q2_wr + cs * q2_th * 2, d_Q2_beta + cs * q2_th * 4 };
                    cu.launch(eng.k.hq2d_prep_fwd, .{ (th_qch + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_P_tmp, ptrOff(mod.d_W_f32, lay.offBG(l), 4), d_st_l, d_Q2_qrs + cs * q2_th * 4, d_Ap_c, d_Q2_ars + cs * q2_th * 4, d_Up_c, d_Q2_Z + iq * td_bf16, d_Q2_g + cs * q2_th * 4, d_bt_c, B, q_c, C, @as(u32, @intCast(qc)) * q_c, H, m_h, d_h, P_q2d, q2d_hf, q2d_sf }, "hq2d_prep_fwd");
                    q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 2 * q_c, Q2_PC, m_h, d_Ap_c + mh_u * mh_u * 2, q2_qr * mh_u, d_Ap_c, q2_qr * mh_u, d_G_c, cu.CUDA_R_16BF, 2 * qc_u * q2_pc, B_h);
                    cu.launch(eng.k.hq2d_bank_sim_fwd, .{ B_h, 1, 1 }, q2_sim_blk, eng.stream, .{ d_G_c, d_bt_c, d_st_l, d_Q2_e0 + cs * q2_e0_b, d_eo_c, d_so_c, d_wr_c, B, q_c, m_h, d_h, q2d_hf, q2d_sf }, "hq2d_sim_fwd");
                    cu.launch(eng.k.hq2d_build_Wr_fwd, .{ (th_qch + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_G_c, d_eo_c, d_so_c, d_wr_c, d_bt_c, d_Ap_c, d_Up_c, d_st_l, d_Wr_c, B, q_c, H, m_h, d_h, q2d_hf, q2d_sf }, "hq2d_wr_fwd");
                    q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, q_c, d_h, Q2_PC, d_Wr_c, qc_u * q2_pc, d_Up_c, q2_pc * dh_u, d_dB + qc * qc_u * dh_u * 4, cu.CUDA_R_32F, @as(usize, C) * dh_u, B_h);
                }
                cu.launch(eng.k.q2d_readout_fwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dB, d_Q2_Z + iq * td_bf16, d_Q2_Yraw + iq * td_bf16, d_ff_h, T_h, d_h, H, B, C }, "hq2d_ro_fwd");
            }

            const p0_ptr, const p1_ptr, const d_fgu_l = .{ d_proj_all + k0 * td_bf16, d_proj_all + k1 * td_bf16, d_ff_gu + l * 2 * td_bf16 };
            const is_last: u32 = if (l + 1 == l_u) 1 else 0;
            self.quantDual(eng, d_ff_h, .{ .e4 = self.d_buf[0], .sf = self.d_sf[0] }, .{ .e4 = d_Yt_e4 + l * yt_e4_one, .sf = d_Yt_sf + l * yt_sf_one }, T, D);
            self.linGemmPre(eng, 0, T, D, D, self.w[l].out[0], p0_ptr, true);
            cu.launch(self.k.mhc_post_pre_fwd_mxfp8, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X4, p0_ptr, ptrOff(mod.d_W_f32, lay.offBHc(k0), 4), ptrOff(mod.d_W_f32, lay.offBHc(k1), 4), d_Xn_m, d_rstd + k1 * t_f32, @as(cu.CUdeviceptr, 0), self.d_buf[0], self.d_sf[0], T, D, @as(u32, 0) }, "mhc_pp0_mx");
            self.linGemmPre(eng, 0, T, 2 * D, D, self.w[l].gu[0], d_fgu_l, true);
            cu.launch(self.k.qglu_fwd_mxfp8, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_fgu_l, self.d_buf[0], self.d_sf[0], T, D }, "qglu_fwd_mx");
            self.linGemmPre(eng, 0, T, D, D, self.w[l].down[0], p1_ptr, true);
            if (lay.isSparse2d(l)) {
                const si = lay.idxSparse2d(l);
                const d_sq_l = d_s2d_q + si * tds_bf16;
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, d_s, D, 1.0, d_Xn_m, cu.CUDA_R_16BF, ptrOff(mod.d_W_bf16, lay.offWSq(si), 2), cu.CUDA_R_16BF, 0.0, d_sq_l, cu.CUDA_R_16BF);
                cu.launch(eng.k.sparse_2d_fwd_bf16, .{ (T * (d_s >> 2) + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_sq_l, d_s2d_kv + si * s2d_blk_bytes, d_ff_h, T, d_s }, "s2d_fwd");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, d_s, 1.0, d_ff_h, cu.CUDA_R_16BF, ptrOff(mod.d_W_bf16, lay.offWSo(si), 2), cu.CUDA_R_16BF, 1.0, p1_ptr, cu.CUDA_R_16BF);
            }
            cu.launch(self.k.mhc_post_pre_fwd_mxfp8, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X4, p1_ptr, ptrOff(mod.d_W_f32, lay.offBHc(k1), 4), if (is_last != 0) @as(cu.CUdeviceptr, 0) else ptrOff(mod.d_W_f32, lay.offBHc(k1 + 1), 4), d_Xn + (k1 + 1) * td_bf16, d_rstd + (k1 + 1) * t_f32, if (is_last != 0) d_X_final else @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), T, D, is_last }, "mhc_pp1_mx");
        }

        const d_Xn_L = d_Xn + 2 * l_u * td_bf16;
        const mtp_mark = wa.mark();
        const d_scores, const d_dScores, const d_E4, const d_dE4 = .{ wa.alloc(t_u * 1024 * 4), wa.alloc(t_u * 1024 * 2), wa.alloc(1024 * d_u * 2), wa.alloc(1024 * d_u * 4) };
        cu.launch(eng.k.hamilton_e_expand_bf16, .{ (256 * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ ptrOff(mod.d_W_bf16, lay.offWHead(), 2), d_E4, D }, "ham_e_exp");
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 1024, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, d_E4, cu.CUDA_R_16BF, 0.0, d_scores, cu.CUDA_R_32F);
        const grad_beta: f32 = if (accum_grad) 1.0 else 0.0;
        if (!accum_grad) {
            cu.checkCu(cu.cuMemsetD32Async(mod.d_grad_f32, 0, 512 * d_u, eng.stream), "z dE");
            cu.checkCu(cu.cuMemsetD32Async(ptrOff(mod.d_grad_f32, lay.n_decay, 4), 0, lay.n_dense - lay.n_decay, eng.stream), "z dBG");
        }
        cu.launch(eng.k.born_cayley_ce_fwd_bwd, .{ @min((T * 4 + 3) / 4, @as(u32, 256)), 1, 1 }, 128, eng.stream, .{ d_scores, ptrOff(mod.d_W_f32, lay.offBOut(), 4), d_tgt, d_loss_out, d_dScores, ptrOff(mod.d_grad_f32, lay.offBOut(), 4), T, C, @as(u32, 4), @as(u32, 1), quat.MTP_WEIGHTS[1], quat.MTP_WEIGHTS[2], quat.MTP_WEIGHTS[3] }, "born_ce");
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 1024, D, T, 1.0, d_dScores, cu.CUDA_R_16BF, d_Xn_L, cu.CUDA_R_16BF, 0.0, d_dE4, cu.CUDA_R_32F);
        cu.launch(eng.k.hamilton_de_fold_f32, .{ (256 * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dE4, ptrOff(mod.d_grad_f32, lay.offWHead(), 4), D }, "ham_de_fold");
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 1024, 1.0, d_dScores, cu.CUDA_R_16BF, d_E4, cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
        wa.resetTo(mtp_mark);

        const d_dX4, const d_dX_bf16, const d_dXn, const d_dH0_2d = .{ wa.alloc(4 * td_bf16), wa.alloc(td_bf16), wa.alloc(td_bf16), wa.alloc(bh_u * mhdh_bytes) };
        const d_dP_bf16, const d_dY = .{ d_P_tmp, d_P_tmp + d_dp_sz };
        const d_rtrl_dh0, const d_rtrl_P, const d_rtrl_K, const d_rtrl_tmp1 = .{ allocN(wa, 2, true, bd_bytes), allocN(wa, 2, true, bd_bytes), allocN(wa, 2, true, td_bf16), wa.alloc(b_u * mh_u * d_u * 2) };
        const bwd_loop_mark = wa.mark();
        const d_dRB = wa.alloc(2 * td_f32);
        const d_dA, const d_dQ, const d_dd_2d = allocN(wa, 3, true, tmh_f32);
        const d_dV_end, const d_dV_init_BH, const d_dH_hist = .{ wa.alloc(2 * tmh_f32), wa.alloc(4 * tmh_f32), allocN(wa, 1, n_ch > 1, nch_md)[0] };
        const d_dQA, const d_dBW, const d_dM, const d_dg_2d = .{ wa.alloc(nch_mat / 2), wa.alloc(nch_mat), wa.alloc(4 * th_f32), wa.alloc(t_u * (@as(usize, H) + @as(usize, H) * mh_u) * 4) };
        const q2_mc = has_q2d and n_qch > 1;
        const d_Q2_dbr, const d_Q2_dg = allocN(wa, 2, has_q2d, q2_th * 4);
        const d_Q2_dUb, const d_Q2_dAb = .{ allocN(wa, 2, q2_mc, bh_u * mhdh_bytes), allocN(wa, 2, q2_mc, bh_u * mh_u * mh_u * 4) };
        const d_Q2_dWr, const d_Q2_dG, const d_Q2_dUp, const d_Q2_dAp = .{ allocIf(wa, has_q2d, q2_wr_b), allocIf(wa, has_q2d, q2_g_b), allocIf(wa, has_q2d, 2 * q2_up_b), allocIf(wa, has_q2d, bh_u * q2_pc * mh_u * 4) };
        const d_Q2_dAQ, const d_Q2_der, const d_Q2_dec = .{ allocIf(wa, has_q2d, 2 * q2_th * mh_u * 4), allocIf(wa, has_q2d, q2_em_b), allocIf(wa, q2_mc, bh_u * mh_u * 4) };
        var rtrl_k_busy: [2]bool, var rtrl_slot: usize, var has_2d_rtrl = .{ .{ false, false }, 0, false };
        const slot_c, const slot_a = .{ WSlot{ .e4 = self.d_buf[2], .sf = self.d_sf[2] }, WSlot{ .e4 = self.d_buf[0], .sf = self.d_sf[0] } };

        cu.launch(self.k.mhc_top_bwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_proj, d_X_final, d_rstd + 2 * l_u * t_f32, d_dX4, T, D }, "mhc_top_bwd");
        var has_pre_nxt: u32 = 0;
        const mhc_bwd_grid: u32 = @min((T + 3) / 4, @as(u32, 512));

        var l_rev: usize = l_u;
        while (l_rev > 0) {
            l_rev -= 1;
            const k0 = 2 * l_rev;
            const k1 = k0 + 1;
            const d_Xn_l, const d_Xfir_l, const d_Xn_m, const d_fgu_l = .{ d_Xn + k0 * td_bf16, d_Xfir + l_rev * td_bf16, d_Xn + k1 * td_bf16, d_ff_gu + l_rev * 2 * td_bf16 };

            cu.launch(self.k.mhc_pre_post_bwd_bf16, .{ mhc_bwd_grid, 1, 1 }, 128, eng.stream, .{ d_X4, d_proj_all + k1 * td_bf16, ptrOff(mod.d_W_f32, lay.offBHc(k1), 4), if (has_pre_nxt != 0) ptrOff(mod.d_W_f32, lay.offBHc(k1 + 1), 4) else @as(cu.CUdeviceptr, 0), if (has_pre_nxt != 0) d_dXn else @as(cu.CUdeviceptr, 0), if (has_pre_nxt != 0) d_Xn + (k1 + 1) * td_bf16 else @as(cu.CUdeviceptr, 0), if (has_pre_nxt != 0) d_rstd + (k1 + 1) * t_f32 else @as(cu.CUdeviceptr, 0), d_dX4, d_dX_bf16, ptrOff(mod.d_grad_f32, lay.offBHc(k1), 4), if (has_pre_nxt != 0) ptrOff(mod.d_grad_f32, lay.offBHc(k1 + 1), 4) else @as(cu.CUdeviceptr, 0), T, D, has_pre_nxt }, "mhc_ppb1_bf16");
            has_pre_nxt = 1;

            self.quantDual(eng, d_dX_bf16, slot_c, slot_a, T, D);
            self.linGemmPre(eng, 2, T, D, D, self.w[l_rev].down[1], d_dY, false);
            const d_dpt_sf = d_dP_bf16 + align256(2 * d_u * t_pad);
            cu.launch(self.k.qglu_bwd_mxfp8, .{ D >> 5, t_pad >> 5, 1 }, 256, eng.stream, .{ d_dY, d_fgu_l, self.d_buf[1], self.d_sf[1], self.d_buf[2], self.d_sf[2], d_dP_bf16, d_dpt_sf, T, D, t_pad }, "qglu_bwd_mx");
            self.dispatchLt(eng, D, D, t_pad, self.d_buf[0], self.d_sf[0], self.d_buf[1], self.d_sf[1], grad_beta, ptrOff(mod.d_grad_f32, lay.offWDown(l_rev), 4), false);
            self.quantMat(eng, d_Xn_m, 1, self.d_buf[1], self.d_sf[1], D, T);
            self.dispatchLt(eng, 2 * D, D, t_pad, d_dP_bf16, d_dpt_sf, self.d_buf[1], self.d_sf[1], grad_beta, ptrOff(mod.d_grad_f32, lay.offWGu(l_rev), 4), false);
            self.linGemmPre(eng, 2, T, D, 2 * D, self.w[l_rev].gu[1], d_dXn, true);
            if (lay.isSparse2d(l_rev)) {
                const si = lay.idxSparse2d(l_rev);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, d_s, D, 1.0, d_dX_bf16, cu.CUDA_R_16BF, ptrOff(mod.d_W_bf16, lay.offWSo(si), 2), cu.CUDA_R_16BF, 0.0, d_dY, cu.CUDA_R_32F);
                cu.launch(eng.k.sparse_2d_bwd_f32, .{ (T * (d_s >> 2) + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_s2d_q + si * tds_bf16, d_s2d_kv + si * s2d_blk_bytes, d_dY, d_dP_bf16, d_ff_h, d_s2d_dkv + si * s2d_blk_bytes, T, d_s }, "s2d_bwd");
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_s, D, T, 1.0, d_ff_h, cu.CUDA_R_16BF, d_dX_bf16, cu.CUDA_R_16BF, grad_beta, ptrOff(mod.d_grad_f32, lay.offWSo(si), 4), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_s, D, T, 1.0, d_dP_bf16, cu.CUDA_R_16BF, d_Xn_m, cu.CUDA_R_16BF, grad_beta, ptrOff(mod.d_grad_f32, lay.offWSq(si), 4), cu.CUDA_R_32F);
                cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, d_s, 1.0, d_dP_bf16, cu.CUDA_R_16BF, ptrOff(mod.d_W_bf16, lay.offWSq(si), 2), cu.CUDA_R_16BF, 1.0, d_dXn, cu.CUDA_R_16BF);
            }

            cu.launch(self.k.mhc_pre_post_bwd_bf16, .{ mhc_bwd_grid, 1, 1 }, 128, eng.stream, .{ d_X4, d_proj_all + k0 * td_bf16, ptrOff(mod.d_W_f32, lay.offBHc(k0), 4), ptrOff(mod.d_W_f32, lay.offBHc(k1), 4), d_dXn, d_Xn_m, d_rstd + k1 * t_f32, d_dX4, d_dX_bf16, ptrOff(mod.d_grad_f32, lay.offBHc(k0), 4), ptrOff(mod.d_grad_f32, lay.offBHc(k1), 4), T, D, @as(u32, 1) }, "mhc_ppb0_bf16");
            self.quantDual(eng, d_dX_bf16, slot_c, slot_a, T, D);
            self.dispatchLt(eng, D, D, t_pad, self.d_buf[0], self.d_sf[0], d_Yt_e4 + l_rev * yt_e4_one, d_Yt_sf + l_rev * yt_sf_one, grad_beta, ptrOff(mod.d_grad_f32, lay.offWOut(l_rev), 4), false);
            self.linGemmPre(eng, 2, T, D, D, self.w[l_rev].out[1], d_dY, false);

            if (lay.is1d(l_rev)) {
                const idx1 = lay.idx1d(l_rev);
                const d_dh0_l = d_rtrl_dh0[rtrl_slot];
                if (rtrl_k_busy[rtrl_slot]) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_k_done[rtrl_slot], 0), "wait_k_sl");
                cu.launch(self.k.quat_1d_bwd_bf16, .{ q1d_grid, B, 1 }, q1d_blk, eng.stream, .{ d_UG_1d + idx1 * t_u * 3 * d_u * 2, ptrOff(mod.d_W_f32, lay.offBG(l_rev), 4), d_H1d_f32 + idx1 * td_f32, d_h1d_init + idx1 * bd_bytes, d_dY, d_dP_bf16, ptrOff(mod.d_grad_f32, lay.offBG(l_rev), 4), d_dh0_l, d_rtrl_K[rtrl_slot], d_rtrl_P[rtrl_slot], C, D, c1d_ntc }, "q1d_bwd_bf16");
                self.quantDual(eng, d_dP_bf16, slot_c, slot_a, T, 3 * D);
                self.linGemmDwPreA(eng, 3 * D, D, T, d_Xfir_l, grad_beta, ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4));
                cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_1d_go");
                cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_1d_go");
                cu.launch(self.k.rtrl_q1d_fused_update_mxfp8, .{ (D + 63) / 64, (D + 63) / 64, B }, 256, eng.rtrl_stream, .{ d_dh0_l, d_rtrl_P[rtrl_slot], d_rtrl_K[rtrl_slot], d_Xfir_l, self.d_rtrl_z1d + idx1 * b_u * d_u * d_u, self.d_rtrl_z1d_sf + idx1 * b_u * d_u * (d_u >> 5), ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4), B, C, D }, "rtrl_1dmx");
                cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_k_done[rtrl_slot], eng.rtrl_stream), "ev_k_done");
                rtrl_k_busy[rtrl_slot] = true;
                rtrl_slot ^= 1;
                self.linGemmPre(eng, 2, T, D, 3 * D, self.w[l_rev].in[1], d_proj, true);
            } else if (lay.is2d(l_rev)) {
                const j2 = lay.idx2d(l_rev);
                const g_end_l = d_G_end + j2 * nch_u * mh_u * 4;
                cu.launch(eng.k.q2d_readout_bwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_Y2d_raw + j2 * td_bf16, d_Z_2d + j2 * td_bf16, d_dY_pad, d_dP_bf16, T_h, d_h, H, B, C, P }, "q2d_rob");
                if (has_2d_rtrl) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_2d_done, 0), "wait_2dq");
                cu.launch(eng.k.q2d_wy_bwd_fused, .{ (d_h + 63) / 64, B_h, 1 }, 128, eng.stream, .{ d_V_init + j2 * tmh_f32, d_V_end + j2 * tmh_f32, g_end_l, d_TiL + j2 * (nch_mat / 2), d_C_2d + j2 * nch_mat, d_Mp + j2 * 8 * th_f32, d_dY_pad, d_dRB, d_dB, d_dH_hist, d_dH0_2d, n_ch, m_h, d_h }, "q2d_wy_bwd");
                if (n_ch > 1) q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, d_W_eff + j2 * 2 * td_bf16, 32 * dh_u, d_dH_hist, mh_u * dh_u, d_dV_end, cu.CUDA_R_32F, 32 * mh_u, NC_h);
                q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 16, 32, d_h, d_dY_pad, 16 * dh_u, d_W_eff + j2 * 2 * td_bf16, 32 * dh_u, d_dQA, cu.CUDA_R_32F, 512, NC_h);
                q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, d_h, d_dRB + 32 * dh_u * 2, 64 * dh_u, d_W_eff + j2 * 2 * td_bf16, 32 * dh_u, d_dBW, cu.CUDA_R_32F, 1024, NC_h);
                q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 64, m_h, d_h, d_dRB, 64 * dh_u, d_Hh + j2 * nch_md, mh_u * dh_u, d_dV_init_BH, cu.CUDA_R_32F, 64 * mh_u, NC_h);
                cu.launch(eng.k.q2d_bwd_slot_decay, .{ NC_h, (m_h + 15) / 16, 1 }, 256, eng.stream, .{ d_dQA, d_dBW, d_C_2d + j2 * nch_mat, d_Mp + j2 * 8 * th_f32, d_V_init + j2 * tmh_f32, d_dV_init_BH, d_dV_end, d_A + j2 * tmh_f32, d_Q + j2 * tmh_f32, d_Hh + j2 * nch_md, d_dH_hist, d_d_2d + j2 * tmh_f32, d_dA, d_dQ, d_dd_2d, d_dM, NC_h, m_h, d_h, n_ch }, "q2d_slot");
                cu.launch(eng.k.q2d_chunk_prep_bwd, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dA, d_dQ, d_dB, d_U_2d + j2 * td_bf16, d_dM, d_Mp + j2 * 8 * th_f32, d_A + j2 * tmh_f32, d_Q + j2 * tmh_f32, d_a_rs + j2 * th_f32, d_q_rs + j2 * th_f32, d_g_2d + j2 * th_f32, d_tau_2d + j2 * th_f32, d_dd_2d, d_dP_bf16, d_dg_2d, B, C, H, d_h, m_h, P }, "q2d_cpb");
                cu.launch(eng.k.reduce_rows_add_f32, .{ (H + H * m_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dg_2d, ptrOff(mod.d_grad_f32, lay.offBG(l_rev), 4), T, H + H * m_h }, "q2d_rbg");
                self.quantDual(eng, d_dP_bf16, slot_c, slot_a, T, P);
                self.linGemmDwPreA(eng, P, D, T, d_Xfir_l, grad_beta, ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4));
                const d_z2d_l = self.d_rtrl_z2d + j2 * bh_u * mh_u * d_u * 2;
                rtrl2dGradAccum(eng, mod, d_dH0_2d, d_rtrl_tmp1, d_z2d_l, l_rev, B, H, m_h, d_h, 1, B_h * m_h * qd_h, B_h * m_h * qd_h);
                has_2d_rtrl = true;
                cu.launch(eng.k.rtrl_q2d_chunk_fused, .{ (D + 63) / 64, B_h, 1 }, 128, eng.rtrl_stream, .{ d_V_init + j2 * tmh_f32, d_V_end + j2 * tmh_f32, g_end_l, d_TiL + j2 * (nch_mat / 2), d_Mp + j2 * 8 * th_f32, d_Xfir_l, d_z2d_l, B, n_ch, m_h, D }, "rtrl_2df");
                self.linGemmPre(eng, 2, T, D, P, self.w[l_rev].in[1], d_proj, true);
            } else {
                const iq = lay.idxQ2d(l_rev);
                cu.launch(eng.k.q2d_readout_bwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_Q2_Yraw + iq * td_bf16, d_Q2_Z + iq * td_bf16, d_dB, d_dP_bf16, T_h, d_h, H, B, C, P_q2d }, "hq2d_ro_bwd");
                if (has_2d_rtrl) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_2d_done, 0), "wait q2_rtrl");
                var qc_rev: usize = n_qch;
                var b_slot: usize = 0;
                while (qc_rev > 0) {
                    qc_rev -= 1;
                    const cs: usize, const has_nxt: u32, const sv_prv: u32 = .{ iq * n_qch + qc_rev, @intFromBool(qc_rev + 1 < n_qch), @intFromBool(qc_rev > 0) };
                    const d_Ap_c, const d_Up_c, const d_G_c, const d_Wr_c = .{ d_Q2_Ap + cs * q2_ap_b, d_Q2_Up + cs * q2_up_b, d_Q2_G + cs * q2_g_b, d_Q2_Wr + cs * q2_wr_b };
                    const d_eo_c, const d_so_c, const d_wr_c, const d_bt_c = .{ d_Q2_eo + cs * q2_em_b, d_Q2_so + cs * q2_sm_b, d_Q2_wr + cs * q2_th * 2, d_Q2_beta + cs * q2_th * 4 };
                    const d_dY_c = d_dB + qc_rev * qc_u * dh_u * 2;
                    q2GemmBf16(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, Q2_PC, d_h, q_c, d_Wr_c, qc_u * q2_pc, d_dY_c, @as(usize, C) * dh_u, d_Q2_dUp, cu.CUDA_R_32F, q2_pc * dh_u, B_h);
                    q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, q_c, Q2_PC, d_h, d_dY_c, @as(usize, C) * dh_u, d_Up_c, q2_pc * dh_u, d_Q2_dWr, cu.CUDA_R_16BF, qc_u * q2_pc, B_h);
                    cu.launch(eng.k.hq2d_read_bwd, .{ (th_qch + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_Q2_dWr, d_G_c, d_eo_c, d_so_c, d_wr_c, d_bt_c, d_Q2_dG, d_Q2_der, d_Q2_dbr, th_qch, q_c, m_h }, "hq2d_read_bwd");
                    cu.launch(eng.k.hq2d_bank_sim_bwd, .{ B_h, 1, 1 }, q2_sim_blk, eng.stream, .{ d_G_c, d_Q2_e0 + cs * q2_e0_b, d_eo_c, d_so_c, d_wr_c, d_bt_c, d_Q2_g + cs * q2_th * 4, d_Q2_der, d_Q2_dbr, d_Q2_dG, d_Q2_dg, ptrOff(mod.d_grad_f32, lay.offBG(l_rev), 4), d_Q2_dec, B, q_c, m_h, has_nxt, sv_prv }, "hq2d_sim_bwd");
                    q2GemmBf16(eng, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 2 * q_c, m_h, Q2_PC, d_Q2_dG, 2 * qc_u * q2_pc, d_Ap_c, q2_qr * mh_u, d_Q2_dAQ, cu.CUDA_R_32F, 2 * qc_u * mh_u, B_h);
                    q2GemmBf16(eng, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, Q2_PC, m_h, 2 * q_c, d_Q2_dG, 2 * qc_u * q2_pc, d_Ap_c + mh_u * mh_u * 2, q2_qr * mh_u, d_Q2_dAp, cu.CUDA_R_32F, q2_pc * mh_u, B_h);
                    cu.launch(eng.k.hq2d_prep_bwd, .{ (th_qch + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_Ap_c, d_so_c, d_Q2_qrs + cs * q2_th * 4, d_Q2_ars + cs * q2_th * 4, d_Q2_dAp, d_Q2_dAQ, d_Q2_dUp, d_Q2_dg, d_Q2_dUb[b_slot], d_Q2_dUb[b_slot ^ 1], d_Q2_dAb[b_slot], d_Q2_dAb[b_slot ^ 1], d_dP_bf16, B, q_c, C, @as(u32, @intCast(qc_rev)) * q_c, H, m_h, d_h, P_q2d, has_nxt, sv_prv }, "hq2d_prep_bwd");
                    b_slot ^= 1;
                }
                self.quantDual(eng, d_dP_bf16, slot_c, slot_a, T, P_q2d);
                self.linGemmDwPreA(eng, P_q2d, D, T, d_Xfir_l, grad_beta, ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4));
                const d_xq_l = self.d_rtrl_xq2d + iq * bh_u * mh_u * d_u * 2;
                rtrl2dGradAccum(eng, mod, d_Q2_dUp, d_rtrl_tmp1, d_xq_l, l_rev, B, H, m_h, d_h, B_h, m_h * qd_h, Q2_PC * qd_h);
                has_2d_rtrl = true;
                for (0..n_qch) |qc| cu.launch(eng.k.hq2d_rtrl_update_x, .{ m_h, B_h, 1 }, 256, eng.rtrl_stream, .{ d_Q2_so + (iq * n_qch + qc) * q2_sm_b, d_Xfir_l, d_xq_l, B, q_c, C, @as(u32, @intCast(qc)) * q_c, m_h, D }, "hq2d_rtrl_upx");
                self.linGemmPre(eng, 2, T, D, P_q2d, self.w[l_rev].in[1], d_proj, true);
            }
            cu.launch(self.k.qfir_bwd_bf16, .{ (qd + 31) / 32, B, (C + 63) / 64 }, 32, eng.stream, .{ d_proj, d_Xn_l, d_fir_prev + l_rev * 3 * bd_bytes, ptrOff(mod.d_W_f32, lay.offWFir(l_rev), 4), d_dXn, ptrOff(mod.d_grad_f32, lay.offWFir(l_rev), 4), B, C, D }, "qfir_bwd_bf16");
        }

        wa.resetTo(bwd_loop_mark);
        const n_ech: u32 = (T + 127) / 128;
        const d_de_part = wa.alloc(@as(usize, n_ech) * 256 * d_u * 4);
        cu.launch(self.k.mhc_pre0_embed_bwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dXn, d_X4, ptrOff(mod.d_W_f32, lay.offBHc(0), 4), d_rstd, d_dX4, d_proj, ptrOff(mod.d_grad_f32, lay.offBHc(0), 4), T, D }, "mhc_emb_bwd");
        cu.launch(eng.k.embed_grad_tile_f32, .{ (D + 255) / 256, n_ech, 8 }, 256, eng.stream, .{ d_proj, d_seq, d_de_part, T, D, @as(u32, 128) }, "emb_bwd");
        cu.launch(eng.k.reduce_rows_add_f32, .{ (256 * D + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_de_part, ptrOff(mod.d_grad_f32, lay.offE(), 4), n_ech, 256 * D }, "red_dE");
        cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_done, eng.rtrl_stream), "ev_rtrl_done");
        cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_done, 0), "wait_rtrl_done");
    }

    fn enqueueMuonUpdateBf16(self: *const BlackwellMxfp8Runner, eng: *gpu.GpuEngine, model: *const gpu.GpuModel, opt: *const optim.MuonOptimizer, inv_toks: f32, cfg: optim.MuonConfig) void {
        const D: u32, const L: u32 = .{ @intCast(self.lay.D), @intCast(self.lay.L) };
        const inv_D: f32, const sigma0_sq: f32 = .{ 1.0 / @as(f32, @floatFromInt(D)), cfg.eps * cfg.eps };
        const n_emb: u32, const n_bias: u32 = .{ 512 * D, @intCast(self.lay.n_dense - self.lay.n_decay) };
        const lr_e: f32, const lr_b: f32, const d_m_bf16: cu.CUdeviceptr = .{ cfg.lr / @sqrt(@as(f32, @floatFromInt(D))), cfg.lr / @sqrt(@as(f32, @floatFromInt(L))), opt.d_m_f32 + @as(usize, n_emb) * 4 };

        cu.checkCu(cu.cuMemsetD32Async(opt.d_partial_sq, 0, 256, eng.stream), "z gsq");
        for (0..2) |half| {
            cu.launch(eng.k.resolvent_adam_row_stats, .{ 64, 1, 1 }, 128, eng.stream, .{ model.d_grad_f32 + half * 256 * self.lay.D * 4, inv_toks, opt.d_r_state + half * 256 * 4, @as(u32, 256), D, inv_D, cfg.beta2 }, "radam_r");
            cu.launch(eng.k.resolvent_adam_col_stats, .{ (D + 31) / 32, 1, 1 }, 256, eng.stream, .{ model.d_grad_f32 + half * 256 * self.lay.D * 4, inv_toks, opt.d_c_state + half * self.lay.D * 4, D, cfg.beta2 }, "radam_c");
            cu.launch(eng.k.resolvent_adam_col_mean, .{ 1, 1, 1 }, 256, eng.stream, .{ opt.d_c_state + half * self.lay.D * 4, opt.d_inv_mean_c + half * 16, D, inv_D, sigma0_sq }, "radam_cm");
        }
        cu.launch(eng.k.muon_radam_emb_bias, .{ (n_emb + n_bias + 255) / 256, 1, 1 }, 256, eng.stream, .{ model.d_W_f32, model.d_W_bf16, model.d_grad_f32, opt.d_m_f32, opt.d_r_state, opt.d_c_state, opt.d_inv_mean_c, opt.d_vb_state, inv_toks, opt.d_partial_sq, n_emb, @as(u64, self.lay.n_decay), n_bias, D, L, lr_e, lr_b, cfg.beta1, cfg.beta2, sigma0_sq, cfg.wd, opt.emb_lr_mult, opt.d_layer_mults }, "radam_upd");

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const target_elems: usize = @as(usize, if (D >= 2048) 16 else 64) * self.lay.D * self.lay.D;
        var max_elems: usize, var max_a_elems: usize, var max_batch: usize = .{ 1, 1, 1 };
        for (opt.groups[0..opt.n_groups]) |grp| {
            const b_cnt: usize = @min(@as(usize, grp.n), @max(@as(usize, 1), target_elems / (@as(usize, grp.R) * self.lay.D)));
            max_elems = @max(max_elems, b_cnt * @as(usize, grp.R) * self.lay.D);
            max_a_elems = @max(max_a_elems, b_cnt * @as(usize, grp.R) * @as(usize, grp.R));
            max_batch = @max(max_batch, b_cnt);
        }
        const d_scratch, const d_X0_16, const d_X1_16, const d_psq = .{ eng.work_arena.alloc(max_a_elems * 4 + 256), eng.work_arena.alloc(max_elems * 2), eng.work_arena.alloc(max_elems * 2), eng.work_arena.alloc(@max(max_batch * 32, @as(usize, 1024)) * 4) };

        for (opt.groups[0..opt.n_groups]) |grp| {
            const chunk_cap: u32 = @intCast(@max(@as(usize, 1), target_elems / (@as(usize, grp.R) * self.lay.D)));
            var gi: u32 = 0;
            while (gi < grp.n) : (gi += chunk_cap) {
                const cnt, const d_offs, const d_mults, const R = .{ @min(chunk_cap, grp.n - gi), grp.d_offs + @as(u64, gi) * 8, grp.d_mults + @as(u64, gi) * 4, grp.R };
                const mat_elems: u32, const l2_sub: u32 = .{ R * D, @max(@as(u32, 1), (8 * 1024 * 1024) / (R * D)) };
                var mi: u32 = 0;
                while (mi < cnt) : (mi += l2_sub) {
                    const sc: u32 = @min(l2_sub, cnt - mi);
                    const n_by: u32 = @min(@as(u32, 256), @max(@as(u32, 16), (512 + sc - 1) / sc));
                    cu.launch(self.k.muon_nesterov_sq_bf16, .{ sc, n_by, 1 }, 256, eng.stream, .{ model.d_grad_f32, d_m_bf16, n_emb, inv_toks, d_offs + @as(u64, mi) * 8, d_psq, opt.d_partial_sq, mat_elems, @as(f32, 0.95), n_by }, "muon_nest_bf16");
                    cu.launch(self.k.muon_norm_to_f16_bf16, .{ sc, n_by, 1 }, 256, eng.stream, .{ model.d_grad_f32, d_m_bf16, n_emb, inv_toks, d_offs + @as(u64, mi) * 8, d_psq, d_X0_16 + @as(u64, mi) * @as(u64, mat_elems) * 2, mat_elems, @as(f32, 0.95), n_by }, "muon_norm_bf16");
                }
                const d_B_16, const n_blk: u32 = .{ d_scratch + align256(@as(usize, cnt) * @as(usize, R) * @as(usize, R) * 2), (R + 127) >> 7 };
                const n_tri: u32, const n_gblks: u32 = .{ n_blk * (n_blk + 1) / 2, n_blk * ((D + 127) >> 7) };
                const lr_muon: f32 = cfg.lr * @sqrt(@as(f32, @floatFromInt(R)) / @as(f32, @floatFromInt(D))) / @sqrt(@as(f32, @floatFromInt(self.lay.L)));
                var d_cur, var d_nxt = .{ d_X0_16, d_X1_16 };
                for (optim.POLAR_EXPRESS_COEFFS, 0..) |pe, si| {
                    if (pe[2] == 0.0) {
                        cu.launch(eng.k.muon_syrk_f16, .{ n_tri, cnt, 1 }, 256, eng.stream, .{ d_cur, @as(cu.CUdeviceptr, 0), d_B_16, R, D, pe[1], @as(f32, 0.0), pe[0] }, "muon_syrk_c");
                    } else {
                        cu.launch(eng.k.muon_syrk_f16, .{ n_tri, cnt, 1 }, 256, eng.stream, .{ d_cur, @as(cu.CUdeviceptr, 0), d_scratch, R, D, @as(f32, 1.0), @as(f32, 0.0), @as(f32, 0.0) }, "muon_syrk_a");
                        cu.launch(eng.k.muon_syrk_f16, .{ n_tri, cnt, 1 }, 256, eng.stream, .{ d_scratch, d_scratch, d_B_16, R, R, pe[2], pe[1], pe[0] }, "muon_syrk_b");
                    }
                    if (si + 1 == optim.NS_STEPS) {
                        cu.launch(eng.k.muon_gemm_f16, .{ n_gblks, cnt, 1 }, 256, eng.stream, .{ d_B_16, d_cur, @as(cu.CUdeviceptr, 0), model.d_W_f32, model.d_W_bf16, d_offs, d_mults, R, D, lr_muon, lr_muon * cfg.wd }, "muon_gemm_apply");
                    } else {
                        cu.launch(eng.k.muon_gemm_f16, .{ n_gblks, cnt, 1 }, 256, eng.stream, .{ d_B_16, d_cur, d_nxt, @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), R, D, @as(f32, 0.0), @as(f32, 0.0) }, "muon_gemm");
                        std.mem.swap(cu.CUdeviceptr, &d_cur, &d_nxt);
                    }
                }
            }
        }
    }

    fn enqueueFbTiles(self: *BlackwellMxfp8Runner, eng: *gpu.GpuEngine, mod: *const gpu.GpuModel, opt: *const optim.MuonOptimizer, d_batch_state: cu.CUdeviceptr, B: u32, C: u32, K: u32) void {
        const tile_toks: usize = @as(usize, B) * @as(usize, C);
        const row_elems: usize = 2 * self.lay.d_s;
        const blk_stride: usize = tile_toks * @as(usize, K) * row_elems;
        self.quantizeWeightsOnce(eng, mod);
        for (0..K) |ki| {
            const off = ki * tile_toks;
            const kv_off = off * row_elems * 2;
            self.enqueueForwardBackwardDevice(eng, mod, opt.d_step_seq + off * 2, opt.d_step_tgt + off * 4, opt.d_step_s2d_kv + kv_off, opt.d_step_s2d_dkv + kv_off, blk_stride, d_batch_state, B, C, ki > 0, opt.d_step_loss + off * 4);
        }
    }

    fn enqueueMuonTelem(self: *const BlackwellMxfp8Runner, eng: *gpu.GpuEngine, mod: *const gpu.GpuModel, opt: *const optim.MuonOptimizer, t_u32: u32, inv_toks: f32, cfg: optim.MuonConfig) void {
        self.enqueueMuonUpdateBf16(eng, mod, opt, inv_toks, cfg);
        cu.launch(eng.k.finalize_step_telemetry, .{ 1, 1, 1 }, 256, eng.stream, .{ opt.d_partial_sq, opt.d_step_loss, opt.d_scale_norm, @as(u32, 256), t_u32, inv_toks }, "telem");
    }

    fn captureGraph(eng: *const gpu.GpuEngine, out: *cu.CUgraphExec, comptime body: anytype, args: anytype) void {
        var g: cu.CUgraph = null;
        cu.checkCu(cu.cuStreamBeginCapture_v2(eng.stream, cu.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "mx_gbeg");
        @call(.auto, body, args);
        cu.checkCu(cu.cuStreamEndCapture(eng.stream, &g), "mx_gend");
        cu.checkCu(cu.cuGraphInstantiateWithFlags(out, g, 0), "mx_ginst");
        _ = cu.cuGraphDestroy(g);
    }

    pub fn stepBatchTiles(self: *BlackwellMxfp8Runner, eng: *gpu.GpuEngine, mod: *gpu.GpuModel, opt: *optim.MuonOptimizer, seq: []const i16, tgt: []const i32, d_batch_state: cu.CUdeviceptr, B: u32, C: u32, K: u32, cfg: optim.MuonConfig, sync_telemetry: bool) optim.StepTelemetry {
        const t_u: usize = @as(usize, B) * @as(usize, C) * @as(usize, K);
        const n_s2d = self.lay.nSparse2d();
        const kv_bytes: usize = n_s2d * t_u * 2 * self.lay.d_s * 2;
        const inv_toks: f32 = 1.0 / @as(f32, @floatFromInt(t_u));

        if (n_s2d > 0) mod.engram.prepareGather(mod.gpa, self.lay, d_batch_state, seq, B, C, K, true);
        const h2d_st = if (n_s2d > 0) eng.copy_stream else eng.stream;
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(opt.d_step_seq, seq.ptr, t_u * 2, h2d_st), "up seq");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(opt.d_step_tgt, tgt.ptr, t_u * 4, h2d_st), "up tgt");
        if (n_s2d > 0) {
            cu.checkCu(cu.cuMemcpyHtoDAsync_v2(opt.d_step_s2d_kv, mod.engram.kv_stage.ptr, kv_bytes, h2d_st), "up s2d kv");
            cu.checkCu(cu.cuEventRecord(eng.ev_h2d_done, h2d_st), "ev_h2d");
            cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_h2d_done, 0), "wait_h2d");
        }

        mod.opt_step += 1;
        self.local_step += 1;
        const can_graph = (self.local_step >= 2);
        if (can_graph) {
            if (self.graph_fb == null or self.graph_B != B or self.graph_C != C or self.graph_K != K or self.graph_state != d_batch_state or !std.meta.eql(self.graph_cfg, cfg)) {
                cu.checkCu(cu.cuCtxSetCurrent(eng.ctx), "mx_gctx");
                eng.sync();
                self.destroyGraphs();
                captureGraph(eng, &self.graph_fb, enqueueFbTiles, .{ self, eng, mod, opt, d_batch_state, B, C, K });
                captureGraph(eng, &self.graph_muon, enqueueMuonTelem, .{ self, eng, mod, opt, @as(u32, @intCast(t_u)), inv_toks, cfg });
                self.graph_B, self.graph_C, self.graph_K, self.graph_state, self.graph_cfg = .{ B, C, K, d_batch_state, cfg };
            }
            cu.checkCu(cu.cuGraphLaunch(self.graph_fb, eng.stream), "mx_gfb");
        } else self.enqueueFbTiles(eng, mod, opt, d_batch_state, B, C, K);

        if (n_s2d > 0) {
            cu.checkCu(cu.cuEventRecord(eng.ev_fb_done, eng.stream), "ev_fb");
            cu.checkCu(cu.cuStreamWaitEvent(eng.copy_stream, eng.ev_fb_done, 0), "wait_fb");
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(mod.engram.dkv_stage.ptr, opt.d_step_s2d_dkv, kv_bytes, eng.copy_stream), "dl s2d dkv");
        }
        if (can_graph) cu.checkCu(cu.cuGraphLaunch(self.graph_muon, eng.stream), "mx_gmu") else self.enqueueMuonTelem(eng, mod, opt, @intCast(t_u), inv_toks, cfg);

        var s2d_g_sq: f64 = 0.0;
        if (n_s2d > 0) {
            cu.checkCu(cu.cuStreamSynchronize(eng.copy_stream), "sync s2d dkv");
            s2d_g_sq = mod.engram.applyResolvent(self.lay, t_u, inv_toks, cfg.lr, cfg.beta2, cfg.eps * cfg.eps);
        }

        if (sync_telemetry) {
            const telem: *[8]f32 = @ptrCast(@alignCast(opt.pinned_telem_raw.?));
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&telem[0], opt.d_scale_norm, 5 * 4, eng.stream), "mx telem");
            eng.sync();
            return .{ .step_bpb = telem[2], .ema_bpb = telem[3], .grad_norm = @floatCast(@sqrt(@as(f64, telem[1]) * @as(f64, telem[1]) + s2d_g_sq)) };
        }
        return .{};
    }
};
