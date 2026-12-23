//! Blackwell Native MXFP8 (`E4M3` + `UE8M0`/32) Training Backend (`src/mxfp8.zig`).
//!
//! Combines `cuBLASLt` `VEC32_UE8M0` linear projections (`W_in`, `W_out`, `E`) with
//! Blackwell MXFP8 `Z_1D` RTRL (`-3.12 GB` VRAM at `T4 B=32`), while reusing 100% of
//! canonical `qhn` `1D` Cayley, `2D` Compact WY (`BF16`), `2D` RTRL (`BF16`), and
//! `Resolvent Muon` (`FP16` SYRK) kernels unchanged.

const std = @import("std");
const qhn = @import("qhn");
const train_options = @import("train_options");

pub const enabled: bool = train_options.enable_mxfp8 and qhn.build_options.enable_cuda;

pub const Mxfp8Runner = if (enabled) BlackwellMxfp8Runner else struct {};

pub fn estimatePermBytesMxfp8(lay: qhn.ckpt.Layout, B: u32, extra_states: usize) usize {
    const b_u: usize = B;
    const state_bytes_1 = lay.stateFloats() * @sizeOf(f32);
    const param_bytes = lay.n_total * 2 * @sizeOf(f32) + lay.n_decay * @sizeOf(u16);
    const muon_bytes = lay.n_total * @sizeOf(f32) + (256 + lay.D + lay.L * lay.D + 64) * @sizeOf(f32) + b_u * 4096 * 12;
    const n1d: usize = lay.n1d();
    const n2d: usize = lay.n2d();
    const z1d_bytes = n1d * b_u * lay.D * lay.D + n1d * b_u * lay.D * (lay.D >> 5);
    const z2d_bytes = n2d * qhn.ckpt.H_2D * b_u * lay.mHead() * (4 * lay.D + (lay.D >> 3));
    const rtrl_bytes = z1d_bytes + z2d_bytes + 1024;
    return param_bytes + muon_bytes + rtrl_bytes + state_bytes_1 * (b_u + extra_states) + 48 * 1024 * 1024;
}

const BlackwellMxfp8Runner = struct {
    const cu = qhn.cuda;
    const gpu = qhn.gpu;
    const ckpt = qhn.ckpt;
    const optim = qhn.optim;
    const mxfp8_cubin = @embedFile("mxfp8_cubin");

    const cublasLtHandle_t = ?*anyopaque;
    const cublasLtMatmulDesc_t = ?*anyopaque;
    const cublasLtMatrixLayout_t = ?*anyopaque;
    const cublasLtMatmulPreference_t = ?*anyopaque;
    const cublasLtMatmulAlgo_t = extern struct { data: [8]u64 = @splat(0) };
    const cublasLtMatmulHeuristicResult_t = extern struct {
        algo: cublasLtMatmulAlgo_t = .{},
        workspaceSize: usize = 0,
        state: c_int = 0,
        wavesCount: f32 = 0,
        reserved: [4]c_int = @splat(0),
    };

    const CUDA_R_8F_E4M3: c_int = 28;
    const CUBLASLT_MATMUL_DESC_POINTER_MODE: c_int = 2;
    const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
    const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
    const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
    const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
    const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
    const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
    const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
    const CUBLASLT_POINTER_MODE_DEVICE: i32 = 1;
    const CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0: i32 = 2;

    extern "c" fn cublasLtCreate(h: *cublasLtHandle_t) cu.cublasStatus_t;
    extern "c" fn cublasLtDestroy(h: cublasLtHandle_t) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulDescCreate(d: *cublasLtMatmulDesc_t, ct: c_int, st: c_int) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulDescDestroy(d: cublasLtMatmulDesc_t) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulDescSetAttribute(d: cublasLtMatmulDesc_t, attr: c_int, buf: *const anyopaque, sz: usize) cu.cublasStatus_t;
    extern "c" fn cublasLtMatrixLayoutCreate(l: *cublasLtMatrixLayout_t, t: c_int, rows: u64, cols: u64, ld: i64) cu.cublasStatus_t;
    extern "c" fn cublasLtMatrixLayoutDestroy(l: cublasLtMatrixLayout_t) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulPreferenceCreate(p: *cublasLtMatmulPreference_t) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulPreferenceDestroy(p: cublasLtMatmulPreference_t) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulPreferenceSetAttribute(p: cublasLtMatmulPreference_t, attr: c_int, buf: *const anyopaque, sz: usize) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmulAlgoGetHeuristic(h: cublasLtHandle_t, desc: cublasLtMatmulDesc_t, A: cublasLtMatrixLayout_t, B: cublasLtMatrixLayout_t, C: cublasLtMatrixLayout_t, D: cublasLtMatrixLayout_t, pref: cublasLtMatmulPreference_t, req: c_int, res: [*]cublasLtMatmulHeuristicResult_t, ret: *c_int) cu.cublasStatus_t;
    extern "c" fn cublasLtMatmul(h: cublasLtHandle_t, desc: cublasLtMatmulDesc_t, al: *const anyopaque, A: cu.CUdeviceptr, Ad: cublasLtMatrixLayout_t, B: cu.CUdeviceptr, Bd: cublasLtMatrixLayout_t, be: *const anyopaque, C: cu.CUdeviceptr, Cd: cublasLtMatrixLayout_t, D: cu.CUdeviceptr, Dd: cublasLtMatrixLayout_t, algo: ?*const cublasLtMatmulAlgo_t, ws: cu.CUdeviceptr, ws_sz: usize, s: cu.CUstream) cu.cublasStatus_t;

    const LtCacheEntry = struct {
        used: bool = false,
        m: u32 = 0,
        n: u32 = 0,
        k_pad: u32 = 0,
        desc: cublasLtMatmulDesc_t = null,
        lA: cublasLtMatrixLayout_t = null,
        lB: cublasLtMatrixLayout_t = null,
        lC: cublasLtMatrixLayout_t = null,
        algo: cublasLtMatmulAlgo_t = .{},
    };

    const WSlot = struct { e4: cu.CUdeviceptr = 0, sf: cu.CUdeviceptr = 0 };
    const MAX_LAYERS: usize = 64;

    cmod: cu.CUmodule = null,
    k_quant: cu.CUfunction = null,
    k_quant_dual: cu.CUfunction = null,
    k_rtrl1d: cu.CUfunction = null,
    k_rtrl2d_grad: cu.CUfunction = null,
    k_rtrl2d_fused: cu.CUfunction = null,
    lt: cublasLtHandle_t = null,
    pref: cublasLtMatmulPreference_t = null,
    d_ws: cu.CUdeviceptr = 0,
    ws_sz: usize = 32 * 1024 * 1024,
    d_buf_a: cu.CUdeviceptr = 0,
    d_buf_b: cu.CUdeviceptr = 0,
    d_buf_c: cu.CUdeviceptr = 0,
    d_sf_a: cu.CUdeviceptr = 0,
    d_sf_b: cu.CUdeviceptr = 0,
    d_sf_c: cu.CUdeviceptr = 0,
    d_w_pool: cu.CUdeviceptr = 0,
    d_wsf_pool: cu.CUdeviceptr = 0,
    w_e_n: WSlot = .{},
    w_e_t: WSlot = .{},
    w_in_n: [MAX_LAYERS]WSlot = @splat(.{}),
    w_in_t: [MAX_LAYERS]WSlot = @splat(.{}),
    w_out_n: [MAX_LAYERS]WSlot = @splat(.{}),
    w_out_t: [MAX_LAYERS]WSlot = @splat(.{}),
    d_consts: cu.CUdeviceptr = 0,
    cache: [64]LtCacheEntry = @splat(.{}),

    lay: ckpt.Layout,
    rtrl_b_cap: u32 = 0,
    d_rtrl_z1d: cu.CUdeviceptr = 0,
    d_rtrl_z1d_sf: cu.CUdeviceptr = 0,
    d_rtrl_z2d: cu.CUdeviceptr = 0,
    d_rtrl_z2d_sf: cu.CUdeviceptr = 0,

    graph_exec: cu.CUgraphExec = null,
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

    pub fn init(eng: *gpu.GpuEngine, lay: ckpt.Layout, B: u32, C: u32) BlackwellMxfp8Runner {
        std.debug.assert(lay.L <= MAX_LAYERS and lay.mHead() <= 64);
        var self = BlackwellMxfp8Runner{ .lay = lay, .rtrl_b_cap = B };
        cu.checkCu(cu.cuModuleLoadData(&self.cmod, mxfp8_cubin.ptr), "cuModuleLoadData(mxfp8)");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_quant, self.cmod, "quant_mxfp8_bf16"), "quant_mxfp8_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_quant_dual, self.cmod, "quant_mxfp8_dual_bf16"), "quant_mxfp8_dual_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_rtrl1d, self.cmod, "rtrl_q1d_fused_update_mxfp8"), "rtrl_q1d_fused_update_mxfp8");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_rtrl2d_grad, self.cmod, "rtrl_q2d_grad_mxfp8"), "rtrl_q2d_grad_mxfp8");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_rtrl2d_fused, self.cmod, "rtrl_q2d_chunk_fused_mxfp8"), "rtrl_q2d_chunk_fused_mxfp8");

        cu.checkCu(cublasLtCreate(&self.lt), "cublasLtCreate");
        cu.checkCu(cublasLtMatmulPreferenceCreate(&self.pref), "cublasLtPref");
        var ws_u64: u64 = self.ws_sz;
        cu.checkCu(cublasLtMatmulPreferenceSetAttribute(self.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_u64, 8), "lt_pref_ws");

        const max_t: usize = @as(usize, B) * @as(usize, C);
        const max_p: usize = @max(lay.P, 3 * lay.D);
        const buf_sz: usize = @max(@as(usize, 32 * 1024 * 1024), max_t * ((max_p + 31) & ~@as(usize, 31)));
        const sf_sz: usize = @max(@as(usize, 2 * 1024 * 1024), (buf_sz / 16) + 65536);

        cu.checkCu(cu.cuMemAlloc_v2(&self.d_ws, self.ws_sz), "lt_ws");
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_buf_a, buf_sz), "lt_a");
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_buf_b, buf_sz), "lt_b");
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_buf_c, buf_sz), "lt_c");
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_sf_a, sf_sz), "lt_sfa");
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_sf_b, sf_sz), "lt_sfb");
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_sf_c, sf_sz), "lt_sfc");
        cu.checkCu(cu.cuMemsetD8Async(self.d_sf_a, 127, sf_sz, eng.stream), "lt_sfa_z");
        cu.checkCu(cu.cuMemsetD8Async(self.d_sf_b, 127, sf_sz, eng.stream), "lt_sfb_z");
        cu.checkCu(cu.cuMemsetD8Async(self.d_sf_c, 127, sf_sz, eng.stream), "lt_sfc_z");

        // Pre-allocate once-per-step MXFP8 weight cache (`W_N` + `W_T`, sf initialized to 127).
        var w_off: usize = 0;
        var sf_off: usize = 0;
        const plan = struct {
            fn go(wo: *usize, so: *usize, rows: usize, k: usize) WSlot {
                const kp = (k + 31) & ~@as(usize, 31);
                const r = WSlot{ .e4 = wo.*, .sf = so.* };
                wo.* += align256(rows * kp);
                so.* += sfBytes(rows, kp);
                return r;
            }
            fn addBase(s: *WSlot, wp: cu.CUdeviceptr, sp: cu.CUdeviceptr) void {
                s.e4 += wp;
                s.sf += sp;
            }
        };
        self.w_e_n = plan.go(&w_off, &sf_off, 256, lay.D);
        self.w_e_t = plan.go(&w_off, &sf_off, lay.D, 256);
        for (0..lay.L) |l| {
            const rows = lay.wInRows(l);
            self.w_in_n[l] = plan.go(&w_off, &sf_off, rows, lay.D);
            self.w_in_t[l] = plan.go(&w_off, &sf_off, lay.D, rows);
            self.w_out_n[l] = plan.go(&w_off, &sf_off, lay.D, lay.D);
            self.w_out_t[l] = plan.go(&w_off, &sf_off, lay.D, lay.D);
        }
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_w_pool, w_off), "lt_w_pool");
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_wsf_pool, sf_off), "lt_wsf_pool");
        cu.checkCu(cu.cuMemsetD8Async(self.d_wsf_pool, 127, sf_off, eng.stream), "lt_wsf_z");
        plan.addBase(&self.w_e_n, self.d_w_pool, self.d_wsf_pool);
        plan.addBase(&self.w_e_t, self.d_w_pool, self.d_wsf_pool);
        for (0..lay.L) |l| {
            for ([_]*WSlot{ &self.w_in_n[l], &self.w_in_t[l], &self.w_out_n[l], &self.w_out_t[l] }) |s| plan.addBase(s, self.d_w_pool, self.d_wsf_pool);
        }

        cu.checkCu(cu.cuMemAlloc_v2(&self.d_consts, 64), "lt_consts");
        const c_vals = [2]f32{ 1.0, 0.0 };
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_consts, &c_vals, 8, eng.stream), "lt_consts_up");

        const b_u: usize = B;
        self.d_rtrl_z1d = eng.perm_arena.alloc(lay.n1d() * b_u * lay.D * lay.D);
        self.d_rtrl_z1d_sf = eng.perm_arena.alloc(lay.n1d() * b_u * lay.D * (lay.D >> 5));
        self.d_rtrl_z2d = eng.perm_arena.alloc(lay.n2d() * ckpt.H_2D * b_u * 4 * lay.mHead() * lay.D);
        self.d_rtrl_z2d_sf = eng.perm_arena.alloc(lay.n2d() * ckpt.H_2D * b_u * lay.mHead() * (lay.D >> 3));
        self.zeroRtrlState(eng);
        eng.sync();
        return self;
    }

    pub fn deinit(self: *BlackwellMxfp8Runner) void {
        if (self.graph_exec != null) _ = cu.cuGraphExecDestroy(self.graph_exec);
        for (&self.cache) |*e| if (e.used) {
            if (e.desc != null) _ = cublasLtMatmulDescDestroy(e.desc);
            if (e.lA != null) _ = cublasLtMatrixLayoutDestroy(e.lA);
            if (e.lB != null) _ = cublasLtMatrixLayoutDestroy(e.lB);
            if (e.lC != null) _ = cublasLtMatrixLayoutDestroy(e.lC);
            e.used = false;
        };
        if (self.pref != null) _ = cublasLtMatmulPreferenceDestroy(self.pref);
        if (self.lt != null) _ = cublasLtDestroy(self.lt);
        for ([_]cu.CUdeviceptr{ self.d_ws, self.d_buf_a, self.d_buf_b, self.d_buf_c, self.d_sf_a, self.d_sf_b, self.d_sf_c, self.d_w_pool, self.d_wsf_pool, self.d_consts }) |p| {
            if (p != 0) _ = cu.cuMemFree_v2(p);
        }
    }

    pub fn zeroRtrlState(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine) void {
        const b_u: usize = self.rtrl_b_cap;
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d, 0, self.lay.n1d() * b_u * self.lay.D * self.lay.D, eng.stream), "mx z1d");
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d_sf, 0, self.lay.n1d() * b_u * self.lay.D * (self.lay.D >> 5), eng.stream), "mx z1dsf");
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d, 0, self.lay.n2d() * ckpt.H_2D * b_u * 4 * self.lay.mHead() * self.lay.D, eng.stream), "mx z2d");
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d_sf, 0, self.lay.n2d() * ckpt.H_2D * b_u * self.lay.mHead() * (self.lay.D >> 3), eng.stream), "mx z2dsf");
    }

    pub fn resetLane(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, mod: *const gpu.GpuModel, d_batch_state: cu.CUdeviceptr, B: u32, lane: u32) void {
        mod.resetLane(eng, d_batch_state, B, lane);
        const b_u: usize = B;
        const ln: usize = lane;
        const dd = self.lay.D * self.lay.D;
        const d_sf = self.lay.D * (self.lay.D >> 5);
        const z2_one = 4 * self.lay.mHead() * self.lay.D;
        const z2_sf_one = self.lay.mHead() * (self.lay.D >> 3);
        for (0..self.lay.n1d()) |i| {
            cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d + (i * b_u + ln) * dd, 0, dd, eng.stream), "mx rst z1d");
            cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d_sf + (i * b_u + ln) * d_sf, 0, d_sf, eng.stream), "mx rst z1dsf");
        }
        for (0..self.lay.n2d()) |i| {
            for (0..ckpt.H_2D) |h| {
                cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d + ((i * ckpt.H_2D + h) * b_u + ln) * z2_one, 0, z2_one, eng.stream), "mx rst z2d");
                cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d_sf + ((i * ckpt.H_2D + h) * b_u + ln) * z2_sf_one, 0, z2_sf_one, eng.stream), "mx rst z2dsf");
            }
        }
    }

    fn getOrCreate(self: *BlackwellMxfp8Runner, m: u32, n: u32, k_pad: u32) *const LtCacheEntry {
        for (&self.cache) |*e| if (e.used and e.m == m and e.n == n and e.k_pad == k_pad) return e;
        for (&self.cache) |*e| if (!e.used) {
            var desc: cublasLtMatmulDesc_t = null;
            cu.checkCu(cublasLtMatmulDescCreate(&desc, cu.CUBLAS_COMPUTE_32F, cu.CUDA_R_32F), "lt_desc");
            var pmode: i32 = CUBLASLT_POINTER_MODE_DEVICE;
            var opT: i32 = cu.CUBLAS_OP_T;
            var opN: i32 = cu.CUBLAS_OP_N;
            var smode: i32 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            var sf_ltA: cu.CUdeviceptr = self.d_sf_b;
            var sf_ltB: cu.CUdeviceptr = self.d_sf_a;
            cu.checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, 4), "lt_pmode");
            cu.checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, 4), "lt_ta");
            cu.checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, 4), "lt_tb");
            cu.checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, 4), "lt_asm");
            cu.checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, 4), "lt_bsm");
            cu.checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sf_ltA, 8), "lt_asp");
            cu.checkCu(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sf_ltB, 8), "lt_bsp");
            var lA: cublasLtMatrixLayout_t = null;
            var lB: cublasLtMatrixLayout_t = null;
            var lC: cublasLtMatrixLayout_t = null;
            cu.checkCu(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, k_pad, n, k_pad), "lt_lA");
            cu.checkCu(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, k_pad, m, k_pad), "lt_lB");
            cu.checkCu(cublasLtMatrixLayoutCreate(&lC, cu.CUDA_R_32F, n, m, n), "lt_lC");
            var heur: [4]cublasLtMatmulHeuristicResult_t = undefined;
            var n_found: c_int = 0;
            const hrc = cublasLtMatmulAlgoGetHeuristic(self.lt, desc, lA, lB, lC, lC, self.pref, 4, &heur, &n_found);
            if (hrc != 0 or n_found == 0) std.debug.panic("cuBLASLt MXFP8 no algo M={d} N={d} K_pad={d} rc={d} n={d}", .{ m, n, k_pad, hrc, n_found });
            e.* = .{ .used = true, .m = m, .n = n, .k_pad = k_pad, .desc = desc, .lA = lA, .lB = lB, .lC = lC, .algo = heur[0].algo };
            return e;
        };
        @panic("Mxfp8Runner cuBLASLt descriptor cache full");
    }

    inline fn quantMat(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, src: cu.CUdeviceptr, is_tr: u32, dst_e4: cu.CUdeviceptr, dst_sf: cu.CUdeviceptr, rows: u32, k: u32) void {
        const k_pad: u32 = (k + 31) & ~@as(u32, 31);
        cu.launch(self.k_quant, .{ k_pad >> 5, (rows + 31) / 32, 1 }, 256, eng.stream, .{ src, is_tr, dst_e4, dst_sf, rows, k, k_pad }, "q_mxfp8");
    }

    inline fn quantDual(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, src: cu.CUdeviceptr, dst_n: WSlot, dst_t: WSlot, m: u32, n: u32) void {
        const mp: u32 = (m + 31) & ~@as(u32, 31);
        const np: u32 = (n + 31) & ~@as(u32, 31);
        cu.launch(self.k_quant_dual, .{ np >> 5, mp >> 5, 1 }, 256, eng.stream, .{ src, dst_n.e4, dst_n.sf, dst_t.e4, dst_t.sf, m, n, mp, np }, "q_dual");
    }

    fn quantizeWeightsOnce(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, mod: *const gpu.GpuModel) void {
        const lay = mod.lay;
        const D: u32 = @intCast(lay.D);
        self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offE(), 2), self.w_e_n, self.w_e_t, 256, D);
        for (0..lay.L) |l| {
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWIn(l), 2), self.w_in_n[l], self.w_in_t[l], @intCast(lay.wInRows(l)), D);
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWOut(l), 2), self.w_out_n[l], self.w_out_t[l], D, D);
        }
    }

    fn dispatchLt(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k_pad: u32, d_a_e4: cu.CUdeviceptr, d_a_sf: cu.CUdeviceptr, d_b_e4: cu.CUdeviceptr, d_b_sf: cu.CUdeviceptr, beta: f32, d_C: cu.CUdeviceptr) void {
        const entry = self.getOrCreate(m, n, k_pad);
        var sf_ltA: cu.CUdeviceptr = d_b_sf;
        var sf_ltB: cu.CUdeviceptr = d_a_sf;
        cu.checkCu(cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sf_ltA, 8), "lt_asp");
        cu.checkCu(cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sf_ltB, 8), "lt_bsp");
        const d_al: cu.CUdeviceptr = self.d_consts;
        const d_be: cu.CUdeviceptr = if (beta != 0.0) self.d_consts else self.d_consts + 4;
        cu.checkCu(cublasLtMatmul(self.lt, entry.desc, @ptrFromInt(@as(usize, @intCast(d_al))), d_b_e4, entry.lA, d_a_e4, entry.lB, @ptrFromInt(@as(usize, @intCast(d_be))), d_C, entry.lC, d_C, entry.lC, &entry.algo, self.d_ws, self.ws_sz, eng.stream), "cublasLtMatmul(MXFP8)");
    }

    pub fn linGemmDwPreA(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k: u32, d_B: cu.CUdeviceptr, d_C: cu.CUdeviceptr) void {
        const k_pad: u32 = (k + 31) & ~@as(u32, 31);
        self.quantMat(eng, d_B, 1, self.d_buf_b, self.d_sf_b, n, k);
        self.dispatchLt(eng, m, n, k_pad, self.d_buf_a, self.d_sf_a, self.d_buf_b, self.d_sf_b, 1.0, d_C);
    }

    pub fn linGemmDxPreC(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k: u32, w: WSlot, d_C: cu.CUdeviceptr) void {
        self.dispatchLt(eng, m, n, (k + 31) & ~@as(u32, 31), self.d_buf_c, self.d_sf_c, w.e4, w.sf, 0.0, d_C);
    }

    pub fn linGemmCachedB(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k: u32, d_A: cu.CUdeviceptr, w: WSlot, beta: f32, d_C: cu.CUdeviceptr) void {
        const k_pad: u32 = (k + 31) & ~@as(u32, 31);
        self.quantMat(eng, d_A, 0, self.d_buf_a, self.d_sf_a, m, k);
        self.dispatchLt(eng, m, n, k_pad, self.d_buf_a, self.d_sf_a, w.e4, w.sf, beta, d_C);
    }

    inline fn launchTinvRank8(eng: *const gpu.GpuEngine, d_ti: cu.CUdeviceptr, d_x: cu.CUdeviceptr, d_y: cu.CUdeviceptr, nc: u32, n_cols: u32, is_conj_t: u32, ti_stride_ch: u32, comptime label: []const u8) void {
        cu.launch(eng.k.q2d_tinv_rank8_mma, .{ nc, (n_cols + 15) / 16, 1 }, 128, eng.stream, .{ d_ti, d_x, d_y, nc, n_cols, is_conj_t, ti_stride_ch }, label);
    }

    inline fn ptrOff(base: cu.CUdeviceptr, off: usize, comptime sz: usize) cu.CUdeviceptr {
        return base + off * sz;
    }

    pub fn enqueueForwardBackwardDevice(
        self: *BlackwellMxfp8Runner,
        eng: *gpu.GpuEngine,
        mod: *const gpu.GpuModel,
        d_seq: cu.CUdeviceptr,
        d_tgt: cu.CUdeviceptr,
        d_batch_state: cu.CUdeviceptr,
        B: u32,
        C: u32,
        d_loss_out: cu.CUdeviceptr,
    ) void {
        const lay = mod.lay;
        const D: u32 = @intCast(lay.D);
        const L: u32 = @intCast(lay.L);
        const P: u32 = @intCast(lay.P);
        const H: u32 = @intCast(ckpt.H_2D);
        const m_h: u32 = @intCast(lay.mHead());
        const d_h: u32 = @intCast(lay.dHead());
        const qd: u32 = D >> 2;
        const qd_h: u32 = d_h >> 2;
        const n_ch: u32 = C / gpu.C_CHUNK;
        const B_h: u32 = B * H;
        const NC_h: u32 = B_h * n_ch;
        const T: u32 = B * C;
        const T_h: u32 = B_h * C;
        const c1d_ntc: u32 = (C + 127) / 128;
        const d_u: usize = D;
        const l_u: usize = L;
        const p_u: usize = P;
        const mh_u: usize = m_h;
        const dh_u: usize = d_h;
        const t_u: usize = T;
        const th_u: usize = T_h;
        const b_u: usize = B;
        const bh_u: usize = B_h;
        const n_ch_u: usize = n_ch;
        const nch_u: usize = NC_h;
        const n1d: usize = lay.n1d();
        const n2d: usize = lay.n2d();
        const td_f32 = t_u * d_u * 4;
        const td_bf16 = t_u * d_u * 2;
        const tmh_f32 = th_u * mh_u * 4;
        const th4_f32 = th_u * 16;
        const t_f32 = t_u * 4;
        const th_f32 = th_u * 4;
        const mhdh_bytes = mh_u * dh_u * 4;
        const bd_bytes = b_u * d_u * 4;
        const nch_mat = nch_u * 4096;
        const nch_md = nch_u * mhdh_bytes;
        const nch_ti = nch_u * 16384;
        const st_32dh: usize = 32 * dh_u;
        const st_32mh: usize = 32 * mh_u;
        const st_mhdh: usize = mh_u * dh_u;

        const wa = &eng.work_arena;
        const mark = wa.mark();
        defer wa.resetTo(mark);

        const d_X = wa.alloc((l_u + 1) * td_f32);
        const d_Xn = wa.alloc((l_u + 1) * td_bf16);
        const d_rstd = wa.alloc((l_u + 1) * t_f32);
        const d_P_tmp = wa.alloc(t_u * p_u * 4);
        const d_Y_bf16 = wa.alloc(l_u * td_bf16);
        const d_proj = wa.alloc(td_f32);
        const d_scores = wa.alloc(t_u * 1024);

        const d_UG_1d = wa.alloc(n1d * t_u * 3 * d_u * 4);
        const d_H1d_f32 = wa.alloc(n1d * td_f32);
        const d_h1d_init = wa.alloc(n1d * bd_bytes);
        const c1d_buf_bytes = b_u * @as(usize, c1d_ntc) * d_u * 4;
        const d_cA = if (c1d_ntc > 1) wa.alloc(c1d_buf_bytes) else 0;
        const d_cB = if (c1d_ntc > 1) wa.alloc(c1d_buf_bytes) else 0;
        const d_cIn = if (c1d_ntc > 1) wa.alloc(c1d_buf_bytes) else 0;

        const d_U = wa.alloc(n2d * td_f32);
        const d_Z_2d = wa.alloc(n2d * td_f32);
        const d_Y2d_raw = wa.alloc(n2d * td_f32);
        const d_A = wa.alloc(n2d * tmh_f32);
        const d_Q = wa.alloc(n2d * tmh_f32);
        const d_A_init = wa.alloc(n2d * tmh_f32);
        const d_A_end = wa.alloc(n2d * tmh_f32);
        const d_Q_init = wa.alloc(n2d * tmh_f32);
        const d_d_2d = wa.alloc(n2d * tmh_f32);
        const d_a_rs = wa.alloc(n2d * th_f32);
        const d_q_rs = wa.alloc(n2d * th_f32);
        const d_G_end = wa.alloc(n2d * nch_u * mh_u * 4);
        const d_gw = wa.alloc(n2d * th4_f32);
        const d_bt = wa.alloc(n2d * th4_f32);
        const d_AH0_sv = wa.alloc(n2d * td_f32);
        const d_TiL = wa.alloc(n2d * nch_ti);
        const d_QA = wa.alloc(n2d * nch_mat);
        const d_AA = wa.alloc(n2d * nch_mat);
        const d_Hh = wa.alloc(n2d * nch_md);
        const d_W_eff = wa.alloc(n2d * td_f32);
        const d_U_sc = wa.alloc(td_f32);
        const d_dH0_2d = wa.alloc(bh_u * mhdh_bytes);
        const d_st_p = wa.alloc(bh_u * mhdh_bytes);

        cu.launch(eng.k.embed_rms_norm_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ ptrOff(mod.d_W_f32, lay.offE(), 4), d_seq, d_X, d_Xn, d_rstd, T, D }, "emb_rms");

        for (0..l_u) |l| {
            const d_Xn_l = d_Xn + l * td_bf16;
            const d_Yb_l = d_Y_bf16 + l * td_bf16;
            const d_st_l = d_batch_state + lay.offState(l) * b_u * 4;
            if (lay.is1d(l)) {
                const idx1 = lay.idx1d(l);
                const d_UG_l = d_UG_1d + idx1 * t_u * 3 * d_u * 4;
                const d_H1_l = d_H1d_f32 + idx1 * td_f32;
                const d_bg_l = ptrOff(mod.d_W_f32, lay.offBG(l), 4);
                cu.checkCu(cu.cuMemcpyDtoDAsync_v2(d_h1d_init + idx1 * bd_bytes, d_st_l, bd_bytes, eng.stream), "q1d_sv_hi");
                self.linGemmCachedB(eng, T, 3 * D, D, d_Xn_l, self.w_in_n[l], 0.0, d_UG_l);
                const q1d_blks: u32 = (qd + 63) / 64;
                if (c1d_ntc > 1) {
                    cu.launch(eng.k.quat_1d_fwd_pass1, .{ q1d_blks, B, c1d_ntc }, 64, eng.stream, .{ d_UG_l, d_bg_l, d_cA, d_cB, C, D, c1d_ntc }, "q1d_fp1");
                    cu.launch(eng.k.quat_1d_fwd_interchunk, .{ q1d_blks, B, 1 }, 64, eng.stream, .{ d_cA, d_cB, d_st_l, d_cIn, D, c1d_ntc }, "q1d_fic");
                }
                cu.launch(eng.k.quat_1d_fwd_emit, .{ q1d_blks, B, c1d_ntc }, 64, eng.stream, .{ d_UG_l, d_bg_l, d_cIn, d_st_l, d_H1_l, C, D, c1d_ntc }, "q1d_fem");
                cu.launch(eng.k.quat_readout_fwd, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_H1_l, d_UG_l, d_Yb_l, T, D, 3 * D, 2 * D }, "q1d_ro_fwd");
            } else {
                const j2 = lay.idx2d(l);
                const d_A_init_l = d_A_init + j2 * tmh_f32;
                const d_A_end_l = d_A_end + j2 * tmh_f32;
                const d_Q_init_l = d_Q_init + j2 * tmh_f32;
                const d_G_end_l = d_G_end + j2 * nch_u * mh_u * 4;
                const d_TiL_l = d_TiL + j2 * nch_ti;
                const d_QA_l = d_QA + j2 * nch_mat;
                const d_Hh_l = d_Hh + j2 * nch_md;
                const d_W_l = d_W_eff + j2 * td_f32;
                self.linGemmCachedB(eng, T, P, D, d_Xn_l, self.w_in_n[l], 0.0, d_P_tmp);
                cu.launch(eng.k.q2d_prep_fwd_wy, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_P_tmp, ptrOff(mod.d_W_f32, lay.offBG(l), 4), d_U + j2 * td_f32, d_Z_2d + j2 * td_f32, d_A + j2 * tmh_f32, d_Q + j2 * tmh_f32, d_a_rs + j2 * th_f32, d_q_rs + j2 * th_f32, d_gw + j2 * th4_f32, d_bt + j2 * th4_f32, d_d_2d + j2 * tmh_f32, B, C, H, d_h, m_h, P }, "q2d_prep");
                cu.launch(eng.k.q2d_build_T_inv_L_and_QA, .{ NC_h, 1, 1 }, 256, eng.stream, .{ d_A + j2 * tmh_f32, d_Q + j2 * tmh_f32, d_bt + j2 * th4_f32, d_d_2d + j2 * tmh_f32, d_TiL_l, d_QA_l, d_AA + j2 * nch_mat, d_A_init_l, d_A_end_l, d_Q_init_l, d_G_end_l, NC_h, m_h }, "q2d_tinv");
                const bhm_u32: u32 = B_h * m_h;
                cu.launch(eng.k.q2d_planar_interleave, .{ (bhm_u32 * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_st_l, d_Hh_l, @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), bhm_u32, d_h, @as(u32, 0), @as(u32, 1), m_h, n_ch }, "q2d_st2p");
                for (0..n_ch_u) |ch_i| {
                    const has_next = (ch_i + 1 < n_ch_u);
                    const out_st_ch: u32 = if (has_next) n_ch else 1;
                    const d_H_in = d_Hh_l + ch_i * mhdh_bytes;
                    const d_H_out = if (has_next) (d_Hh_l + (ch_i + 1) * mhdh_bytes) else d_st_p;
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, m_h, 1.0, d_A_init_l + ch_i * st_32mh * 4, n_ch_u * st_32mh, d_H_in, n_ch_u * st_mhdh, 0.0, d_AH0_sv + j2 * td_f32 + ch_i * st_32dh * 4, n_ch_u * st_32dh, B_h);
                    cu.launch(eng.k.q2d_elem_op, .{ (B_h * 32 * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_U + j2 * td_f32, d_AH0_sv + j2 * td_f32, d_gw + j2 * th4_f32, d_U_sc, B_h, d_h, @as(u32, 0), n_ch, @as(u32, @intCast(ch_i)) }, "q2d_Bfwd");
                    launchTinvRank8(eng, d_TiL_l + ch_i * 16384, d_U_sc + ch_i * st_32dh * 4, d_W_l + ch_i * st_32dh * 4, B_h, qd_h, 0, n_ch, "q2d_r8W");
                    cu.launch(eng.k.rtrl_q2d_scale_G, .{ (bhm_u32 * d_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_H_in, d_H_out, d_G_end_l + ch_i * mh_u * 4, B_h, m_h, d_h, n_ch, out_st_ch, n_ch }, "q2d_scG");
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m_h, d_h, 32, 1.0, d_A_end_l + ch_i * st_32mh * 4, n_ch_u * st_32mh, d_W_l + ch_i * st_32dh * 4, n_ch_u * st_32dh, 1.0, d_H_out, @as(usize, out_st_ch) * st_mhdh, B_h);
                }
                cu.launch(eng.k.q2d_planar_interleave, .{ (bhm_u32 * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_st_p, d_st_l, @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), bhm_u32, d_h, @as(u32, 2), @as(u32, 1), @as(u32, 1), @as(u32, 1) }, "q2d_st2i");
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, m_h, 1.0, d_Q_init_l, st_32mh, d_Hh_l, st_mhdh, 0.0, d_U_sc, st_32dh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, 32, 1.0, d_QA_l, 1024, d_W_l, st_32dh, 1.0, d_U_sc, st_32dh, NC_h);
                cu.launch(eng.k.q2d_planar_interleave, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_U_sc, d_Y2d_raw + j2 * td_f32, d_Z_2d + j2 * td_f32, d_Yb_l, T_h, d_h, @as(u32, 1), H, B, C }, "q2d_ro");
            }
            self.linGemmCachedB(eng, T, D, D, d_Yb_l, self.w_out_n[l], 0.0, d_proj);
            cu.launch(eng.k.residual_add_rms_norm_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X + l * td_f32, d_proj, d_X + (l + 1) * td_f32, d_Xn + (l + 1) * td_bf16, d_rstd + (l + 1) * t_f32, T, D }, "res_rms");
        }

        const d_Xn_L = d_Xn + l_u * td_bf16;
        const d_dScores = wa.alloc(t_u * 512);
        self.linGemmCachedB(eng, T, 256, D, d_Xn_L, self.w_e_n, 0.0, d_scores);
        cu.launch(eng.k.softmax_ce_fwd_bwd, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_scores, d_tgt, d_loss_out, d_dScores, T, @as(u32, 1) }, "softmax_ce");

        const d_dX = wa.alloc(td_f32);
        const d_dX_bf16 = wa.alloc(td_bf16);
        const d_dXn = wa.alloc(td_f32);
        const d_dY = wa.alloc(td_f32);
        const d_dW = wa.alloc(td_f32);
        const d_dB = wa.alloc(td_f32);
        const d_dU = wa.alloc(td_f32);
        const d_dA = wa.alloc(tmh_f32);
        const d_dA_init = wa.alloc(tmh_f32);
        const d_dQ = wa.alloc(tmh_f32);
        const d_AAW = wa.alloc(td_f32);
        const d_dH_hist = if (n_ch > 1) wa.alloc(nch_md) else 0;
        const d_dQA = wa.alloc(nch_mat);
        const d_dAA = wa.alloc(nch_mat);
        const d_dgw = wa.alloc(t_u * (4 * @as(usize, H) + @as(usize, H) * mh_u) * 4);
        const d_dd_2d = wa.alloc(tmh_f32);
        const d_dP_bf16 = wa.alloc(t_u * @max(p_u, 3 * d_u) * 2);
        const d_db_part_1d = wa.alloc(c1d_buf_bytes);
        const n_ech: u32 = (T + 127) / 128;
        const d_de_part = wa.alloc(@as(usize, n_ech) * 256 * d_u * 4);
        const d_rtrl_dh0 = wa.alloc(n1d * bd_bytes);
        const d_rtrl_P = wa.alloc(bd_bytes);
        const d_rtrl_tmp1 = wa.alloc(@max(t_u * d_u, b_u * 4 * mh_u * d_u) * 2);
        var has_2d_rtrl = false;

        const slot_c = WSlot{ .e4 = self.d_buf_c, .sf = self.d_sf_c };
        const slot_a = WSlot{ .e4 = self.d_buf_a, .sf = self.d_sf_a };
        self.quantDual(eng, d_dScores, slot_c, slot_a, T, 256);
        self.linGemmDwPreA(eng, 256, D, T, d_Xn_L, ptrOff(mod.d_grad_f32, lay.offE(), 4));
        self.linGemmDxPreC(eng, T, D, 256, self.w_e_t, d_dXn);
        cu.launch(eng.k.rms_norm_bwd_add_f32, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dXn, d_X + l_u * td_f32, d_rstd + l_u * t_f32, d_dX, d_dX_bf16, T, D, @as(u32, 0), @as(u32, 1) }, "rms_top");

        var l_rev: usize = l_u;
        while (l_rev > 0) {
            l_rev -= 1;
            const d_Xn_l = d_Xn + l_rev * td_bf16;
            const d_Yb_l = d_Y_bf16 + l_rev * td_bf16;
            self.quantDual(eng, d_dX_bf16, slot_c, slot_a, T, D);
            self.linGemmDwPreA(eng, D, D, T, d_Yb_l, ptrOff(mod.d_grad_f32, lay.offWOut(l_rev), 4));
            self.linGemmDxPreC(eng, T, D, D, self.w_out_t[l_rev], d_dY);

            if (lay.is1d(l_rev)) {
                const idx1 = lay.idx1d(l_rev);
                const d_UG_l = d_UG_1d + idx1 * t_u * 3 * d_u * 4;
                const d_H1_l = d_H1d_f32 + idx1 * td_f32;
                const d_bg_l = ptrOff(mod.d_W_f32, lay.offBG(l_rev), 4);
                const d_dh0_l = d_rtrl_dh0 + idx1 * bd_bytes;
                cu.launch(eng.k.quat_readout_bwd, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_H1_l, d_UG_l, d_dP_bf16, T, D, 3 * D, 2 * D, 3 * D, 2 * D }, "q1d_rob");
                const q1d_blks: u32 = (qd + 63) / 64;
                if (c1d_ntc > 1) {
                    cu.launch(eng.k.quat_1d_bwd_pass1, .{ q1d_blks, B, c1d_ntc }, 64, eng.stream, .{ d_UG_l, d_bg_l, d_dY, d_cA, d_cB, C, D, c1d_ntc }, "q1d_bp1");
                    cu.launch(eng.k.quat_1d_bwd_interchunk, .{ q1d_blks, B, 1 }, 64, eng.stream, .{ d_cA, d_cB, d_cIn, D, c1d_ntc }, "q1d_bic");
                }
                cu.launch(eng.k.quat_1d_bwd_emit, .{ q1d_blks, B, c1d_ntc }, 64, eng.stream, .{ d_UG_l, d_bg_l, d_H1_l, d_h1d_init + idx1 * bd_bytes, d_dY, d_cIn, d_dP_bf16, d_db_part_1d, d_dh0_l, C, D, c1d_ntc }, "q1d_bem");
                cu.launch(eng.k.reduce_rows_add_f32, .{ (D + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_db_part_1d, ptrOff(mod.d_grad_f32, lay.offBG(l_rev), 4), B * c1d_ntc, D }, "q1d_rbg");
                self.quantDual(eng, d_dP_bf16, slot_c, slot_a, T, 3 * D);
                self.linGemmDwPreA(eng, 3 * D, D, T, d_Xn_l, ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4));

                const n_bz: u32 = if (D <= 256) @min(B, 8) else if (D <= 512) @min(B, 4) else @max(@as(u32, 1), @min(B / 8, 4));
                cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_1d_go");
                cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_1d_go");
                cu.launch(eng.k.rtrl_q1d_prep_tile, .{ (B * qd + 255) / 256, 1, 1 }, 256, eng.rtrl_stream, .{ d_UG_l, d_bg_l, d_rtrl_P, d_rtrl_tmp1, B, C, D }, "rtrl_1dp");
                cu.launch(self.k_rtrl1d, .{ (D + 127) / 128, (D + 63) / 64, n_bz }, 512, eng.rtrl_stream, .{ d_dh0_l, d_rtrl_P, d_rtrl_tmp1, d_Xn_l, self.d_rtrl_z1d + idx1 * b_u * d_u * d_u, self.d_rtrl_z1d_sf + idx1 * b_u * d_u * (d_u >> 5), ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4), B, C, D }, "rtrl_1dmx");
                self.linGemmDxPreC(eng, T, D, 3 * D, self.w_in_t[l_rev], d_dXn);
            } else {
                const j2 = lay.idx2d(l_rev);
                const d_A_init_l = d_A_init + j2 * tmh_f32;
                const d_A_end_l = d_A_end + j2 * tmh_f32;
                const d_Q_init_l = d_Q_init + j2 * tmh_f32;
                const d_G_end_l = d_G_end + j2 * nch_u * mh_u * 4;
                const d_TiL_l = d_TiL + j2 * nch_ti;
                const d_Hh_l = d_Hh + j2 * nch_md;
                const d_W_l = d_W_eff + j2 * td_f32;

                cu.launch(eng.k.q2d_readout_bwd_to_planar, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_Y2d_raw + j2 * td_f32, d_Z_2d + j2 * td_f32, d_U_sc, d_dP_bf16, T_h, d_h, H, B, C, P }, "q2d_rob");
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 32, d_h, 32, 1.0, d_QA + j2 * nch_mat, 1024, d_U_sc, st_32dh, 0.0, d_dW, st_32dh, NC_h);
                if (n_ch > 1) cu.checkCu(cu.cuMemsetD8Async(d_dH_hist, 0, nch_md, eng.stream), "q2d_zdHh");
                var ch_b: usize = n_ch_u;
                while (ch_b > 0) {
                    ch_b -= 1;
                    const has_next = (ch_b + 1 < n_ch_u);
                    const d_dH_next = d_dH_hist + ch_b * mhdh_bytes;
                    if (has_next) cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, m_h, 1.0, d_A_end_l + ch_b * st_32mh * 4, n_ch_u * st_32mh, d_dH_next, n_ch_u * st_mhdh, 1.0, d_dW + ch_b * st_32dh * 4, n_ch_u * st_32dh, B_h);
                    launchTinvRank8(eng, d_TiL_l + ch_b * 16384, d_dW + ch_b * st_32dh * 4, d_dB + ch_b * st_32dh * 4, B_h, qd_h, 1, n_ch, "q2d_r8dB");
                    cu.launch(eng.k.q2d_elem_op, .{ (B_h * 32 * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dB, d_dB, d_bt + j2 * th4_f32, d_dU, B_h, d_h, @as(u32, 1), n_ch, @as(u32, @intCast(ch_b)) }, "q2d_dU");
                    const prev_st_ch: u32 = if (ch_b > 0) n_ch else 1;
                    const d_dH_prev = if (ch_b > 0) (d_dH_hist + (ch_b - 1) * mhdh_bytes) else d_dH0_2d;
                    if (ch_b == 0 and has_2d_rtrl) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_2d_done, 0), "wait_2dq");
                    if (has_next) cu.launch(eng.k.rtrl_q2d_scale_G, .{ (B_h * m_h * d_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dH_next, d_dH_prev, d_G_end_l + ch_b * mh_u * 4, B_h, m_h, d_h, n_ch, prev_st_ch, n_ch }, "q2d_dhG");
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m_h, d_h, 32, 1.0, d_Q_init_l + ch_b * st_32mh * 4, n_ch_u * st_32mh, d_U_sc + ch_b * st_32dh * 4, n_ch_u * st_32dh, if (has_next) @as(f32, 1.0) else @as(f32, 0.0), d_dH_prev, @as(usize, prev_st_ch) * st_mhdh, B_h);
                    cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, m_h, d_h, 32, -1.0, d_A_init_l + ch_b * st_32mh * 4, n_ch_u * st_32mh, d_dU + ch_b * st_32dh * 4, n_ch_u * st_32dh, 1.0, d_dH_prev, @as(usize, prev_st_ch) * st_mhdh, B_h);
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, d_h, 1.0, d_U_sc, st_32dh, d_W_l, st_32dh, 0.0, d_dQA, 1024, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, 32, d_h, -1.0, d_dU, st_32dh, d_W_l, st_32dh, 0.0, d_dAA, 1024, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, 1.0, d_U_sc, st_32dh, d_Hh_l, st_mhdh, 0.0, d_dQ, st_32mh, NC_h);
                if (n_ch > 1) cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, 1.0, d_W_l, st_32dh, d_dH_hist, st_mhdh, 0.0, d_dA, st_32mh, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, -1.0, d_dU, st_32dh, d_Hh_l, st_mhdh, 0.0, d_dA_init, st_32mh, NC_h);
                cu.launch(eng.k.q2d_bwd_slot_decay, .{ NC_h, 1, 1 }, 256, eng.stream, .{ d_dQA, d_dAA, d_dQ, d_dA, d_dA_init, d_A + j2 * tmh_f32, d_Q + j2 * tmh_f32, d_Hh_l, d_dH_hist, d_d_2d + j2 * tmh_f32, d_dd_2d, NC_h, m_h, d_h }, "q2d_slot");
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, 32, d_h, 32, 1.0, d_AA + j2 * nch_mat, 1024, d_W_l, st_32dh, 0.0, d_AAW, st_32dh, NC_h);
                cu.launch(eng.k.q2d_chunk_prep_bwd, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dA, d_dQ, d_dB, d_U + j2 * td_f32, d_AH0_sv + j2 * td_f32, d_AAW, d_A + j2 * tmh_f32, d_Q + j2 * tmh_f32, d_a_rs + j2 * th_f32, d_q_rs + j2 * th_f32, d_gw + j2 * th4_f32, d_dd_2d, d_dP_bf16, d_dgw, B, C, H, d_h, m_h, P }, "q2d_cpb");
                const bg_cols_2d: u32 = 4 * H + H * m_h;
                cu.launch(eng.k.reduce_rows_add_f32, .{ (bg_cols_2d + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dgw, ptrOff(mod.d_grad_f32, lay.offBG(l_rev), 4), T, bg_cols_2d }, "q2d_rbg");
                self.quantDual(eng, d_dP_bf16, slot_c, slot_a, T, P);
                self.linGemmDwPreA(eng, P, D, T, d_Xn_l, ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4));

                const st_z2d: usize = 4 * mh_u * d_u;
                const d_z2d_l = self.d_rtrl_z2d + j2 * bh_u * st_z2d;
                const d_z2d_sf_l = self.d_rtrl_z2d_sf + j2 * bh_u * mh_u * (d_u >> 3);
                cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_2d_go");
                cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_2d_go");
                cu.launch(eng.k.rtrl_q2d_pack_dH0, .{ (B_h * m_h * qd_h + 255) / 256, 1, 1 }, 256, eng.rtrl_stream, .{ d_dH0_2d, d_rtrl_tmp1, B_h, @as(u32, 1), m_h, d_h }, "rtrl_2dp");
                cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_2d_done, eng.rtrl_stream), "ev_2d_q");
                has_2d_rtrl = true;
                cu.launch(self.k_rtrl2d_grad, .{ (D + 127) / 128, (d_h + 63) / 64, H }, 512, eng.rtrl_stream, .{ d_rtrl_tmp1, d_z2d_l, d_z2d_sf_l, ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4), 4 * B * m_h, d_h, D }, "rtrl_2dg");
                cu.launch(self.k_rtrl2d_fused, .{ D / 32, B_h, 1 }, 128, eng.rtrl_stream, .{ d_A_init_l, d_A_end_l, d_TiL_l, d_G_end_l, d_Xn_l, d_gw + j2 * th4_f32, d_z2d_l, d_z2d_sf_l, B, C, n_ch, m_h, D }, "rtrl_2df");
                self.linGemmDxPreC(eng, T, D, P, self.w_in_t[l_rev], d_dXn);
            }
            cu.launch(eng.k.rms_norm_bwd_add_f32, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dXn, d_X + l_rev * td_f32, d_rstd + l_rev * t_f32, d_dX, if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0), T, D, @as(u32, 1), @as(u32, if (l_rev > 0) 1 else 0) }, "rms_bwd");
        }

        cu.launch(eng.k.embed_grad_tile_f32, .{ (D + 255) / 256, n_ech, 8 }, 256, eng.stream, .{ d_dX, d_seq, d_de_part, T, D, @as(u32, 128) }, "emb_bwd");
        cu.launch(eng.k.reduce_rows_add_f32, .{ (256 * D + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_de_part, ptrOff(mod.d_grad_f32, lay.offE(), 4), n_ech, 256 * D }, "red_dE");
        cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_done, eng.rtrl_stream), "ev_rtrl_done");
        cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_done, 0), "wait_rtrl_done");
    }

    fn enqueueBody(self: *BlackwellMxfp8Runner, eng: *gpu.GpuEngine, mod: *const gpu.GpuModel, opt: *const optim.MuonOptimizer, d_batch_state: cu.CUdeviceptr, B: u32, C: u32, K: u32, cfg: optim.MuonConfig) void {
        const tile_toks: usize = @as(usize, B) * @as(usize, C);
        const t_u32: u32 = B * C * K;
        const inv_toks: f32 = 1.0 / @as(f32, @floatFromInt(t_u32));
        const n_tot: u32 = @intCast(self.lay.n_total);
        const n_blk: u32 = @min(@as(u32, 256), (n_tot + 255) / 256);

        mod.zeroGrad(eng);
        self.quantizeWeightsOnce(eng, mod);
        for (0..K) |ki| {
            const off = ki * tile_toks;
            self.enqueueForwardBackwardDevice(eng, mod, opt.d_step_seq + off * @sizeOf(i16), opt.d_step_tgt + off * @sizeOf(i32), d_batch_state, B, C, opt.d_step_loss + off * @sizeOf(f32));
        }
        cu.launch(eng.k.grad_norm_partial_sq, .{ n_blk, 1, 1 }, 256, eng.stream, .{ mod.d_grad_f32, opt.d_partial_sq, n_tot, inv_toks }, "gnorm");
        cu.launch(eng.k.finalize_step_telemetry, .{ 1, 1, 1 }, 256, eng.stream, .{ opt.d_partial_sq, opt.d_step_loss, opt.d_scale_norm, n_blk, t_u32, inv_toks }, "telem");
        opt.enqueueMuonUpdate(eng, mod, cfg);
    }

    /// Runs `K` streaming `C`-byte MXFP8 tiles + exact RTRL + Resolvent Muon in 1 CUDA Graph.
    pub fn stepBatchTiles(self: *BlackwellMxfp8Runner, eng: *gpu.GpuEngine, mod: *gpu.GpuModel, opt: *optim.MuonOptimizer, seq: []const i16, tgt: []const i32, d_batch_state: cu.CUdeviceptr, B: u32, C: u32, K: u32, cfg: optim.MuonConfig, sync_telemetry: bool) optim.StepTelemetry {
        const t_u: usize = @as(usize, B) * @as(usize, C) * @as(usize, K);
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(opt.d_step_seq, seq.ptr, t_u * @sizeOf(i16), eng.stream), "up seq");
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(opt.d_step_tgt, tgt.ptr, t_u * @sizeOf(i32), eng.stream), "up tgt");

        mod.opt_step += 1;
        if (mod.opt_step >= 2) {
            const cfg_match = (self.graph_cfg.lr == cfg.lr and self.graph_cfg.wd == cfg.wd and self.graph_cfg.beta1 == cfg.beta1 and self.graph_cfg.beta2 == cfg.beta2 and self.graph_cfg.eps == cfg.eps);
            if (self.graph_exec == null or self.graph_B != B or self.graph_C != C or self.graph_K != K or self.graph_state != d_batch_state or !cfg_match) {
                cu.checkCu(cu.cuCtxSetCurrent(eng.ctx), "mx_gctx");
                if (self.graph_exec != null) _ = cu.cuGraphExecDestroy(self.graph_exec);
                cu.checkCu(cu.cuStreamBeginCapture_v2(eng.stream, cu.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "mx_gbeg");
                self.enqueueBody(eng, mod, opt, d_batch_state, B, C, K, cfg);
                var g: cu.CUgraph = null;
                cu.checkCu(cu.cuStreamEndCapture(eng.stream, &g), "mx_gend");
                cu.checkCu(cu.cuGraphInstantiateWithFlags(&self.graph_exec, g, 0), "mx_ginst");
                _ = cu.cuGraphDestroy(g);
                self.graph_B = B;
                self.graph_C = C;
                self.graph_K = K;
                self.graph_state = d_batch_state;
                self.graph_cfg = cfg;
            }
            cu.checkCu(cu.cuGraphLaunch(self.graph_exec, eng.stream), "mx_glaun");
        } else {
            self.enqueueBody(eng, mod, opt, d_batch_state, B, C, K, cfg);
        }

        if (sync_telemetry) {
            const telem: *[8]f32 = @ptrCast(@alignCast(opt.pinned_telem_raw.?));
            cu.checkCu(cu.cuMemcpyDtoHAsync_v2(&telem[0], opt.d_scale_norm, 5 * @sizeOf(f32), eng.stream), "mx telem");
            eng.sync();
            return .{ .step_bpb = telem[2], .ema_bpb = telem[3], .grad_norm = telem[1] };
        }
        return .{};
    }
};
