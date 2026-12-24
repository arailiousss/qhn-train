//! Blackwell Native MXFP8 (`E4M3` + `UE8M0`/32) Training Backend (`src/mxfp8.zig`).
//!
//! Combines `cuBLASLt` `VEC32_UE8M0` linear projections (`W_in`, `W_out`, `W_gu`, `W_down`, `E4`)
//! with Blackwell MXFP8 `Z_1D` RTRL (`-1.45 GiB` at `T1 B=16`), while reusing 100% of canonical
//! `qhn v0.2.0` `1D` Cayley (`H72`), Real `2D` Compact WY (`H68`) + SRAM `Z_2D` RTRL (`H71`),
//! `0D` Q-GLU, `Hamilton-4` MTP, and fused `Resolvent Muon` (`H66`/`H69`) kernels unchanged.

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
    const z2d_bytes = n2d * lay.nHeads() * b_u * lay.mHead() * lay.D * @sizeOf(u16);
    const rtrl_bytes = z1d_bytes + z2d_bytes + 1024;
    return param_bytes + muon_bytes + rtrl_bytes + state_bytes_1 * (b_u + extra_states) + 48 * 1024 * 1024;
}

const BlackwellMxfp8Runner = struct {
    const cu = qhn.cuda;
    const gpu = qhn.gpu;
    const ckpt = qhn.ckpt;
    const optim = qhn.optim;
    const quat = qhn.quat;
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
        out_bf16: bool = false,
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
    k_muon_nest_bf16: cu.CUfunction = null,
    k_muon_norm_bf16: cu.CUfunction = null,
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
    w_in_n: [MAX_LAYERS]WSlot = @splat(.{}),
    w_in_t: [MAX_LAYERS]WSlot = @splat(.{}),
    w_out_n: [MAX_LAYERS]WSlot = @splat(.{}),
    w_out_t: [MAX_LAYERS]WSlot = @splat(.{}),
    w_gu_n: [MAX_LAYERS]WSlot = @splat(.{}),
    w_gu_t: [MAX_LAYERS]WSlot = @splat(.{}),
    w_down_n: [MAX_LAYERS]WSlot = @splat(.{}),
    w_down_t: [MAX_LAYERS]WSlot = @splat(.{}),
    d_consts: cu.CUdeviceptr = 0,
    cache: [64]LtCacheEntry = @splat(.{}),

    lay: ckpt.Layout,
    rtrl_b_cap: u32 = 0,
    d_rtrl_z1d: cu.CUdeviceptr = 0,
    d_rtrl_z1d_sf: cu.CUdeviceptr = 0,
    d_rtrl_z2d: cu.CUdeviceptr = 0,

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
        std.debug.assert(lay.L <= MAX_LAYERS and lay.mHead() <= 128);
        var self = BlackwellMxfp8Runner{ .lay = lay, .rtrl_b_cap = B };
        cu.checkCu(cu.cuModuleLoadData(&self.cmod, mxfp8_cubin.ptr), "cuModuleLoadData(mxfp8)");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_quant, self.cmod, "quant_mxfp8_bf16"), "quant_mxfp8_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_quant_dual, self.cmod, "quant_mxfp8_dual_bf16"), "quant_mxfp8_dual_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_rtrl1d, self.cmod, "rtrl_q1d_fused_update_mxfp8"), "rtrl_q1d_fused_update_mxfp8");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_muon_nest_bf16, self.cmod, "muon_nesterov_sq_bf16"), "muon_nesterov_sq_bf16");
        cu.checkCu(cu.cuModuleGetFunction(&self.k_muon_norm_bf16, self.cmod, "muon_norm_to_f16_bf16"), "muon_norm_to_f16_bf16");

        cu.checkCu(cublasLtCreate(&self.lt), "cublasLtCreate");
        cu.checkCu(cublasLtMatmulPreferenceCreate(&self.pref), "cublasLtPref");
        var ws_u64: u64 = self.ws_sz;
        cu.checkCu(cublasLtMatmulPreferenceSetAttribute(self.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_u64, 8), "lt_pref_ws");

        const max_t: usize = @as(usize, B) * @as(usize, C);
        const max_p: usize = @max(@max(lay.P, 3 * lay.D), 1024);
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

        // Pre-allocate once-per-step MXFP8 weight cache (`E4` runs in BF16).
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
        for (0..lay.L) |l| {
            const rows = lay.wInRows(l);
            self.w_in_n[l] = plan.go(&w_off, &sf_off, rows, lay.D);
            self.w_in_t[l] = plan.go(&w_off, &sf_off, lay.D, rows);
            self.w_out_n[l] = plan.go(&w_off, &sf_off, lay.D, lay.D);
            self.w_out_t[l] = plan.go(&w_off, &sf_off, lay.D, lay.D);
            self.w_gu_n[l] = plan.go(&w_off, &sf_off, 2 * lay.D, lay.D);
            self.w_gu_t[l] = plan.go(&w_off, &sf_off, lay.D, 2 * lay.D);
            self.w_down_n[l] = plan.go(&w_off, &sf_off, lay.D, lay.D);
            self.w_down_t[l] = plan.go(&w_off, &sf_off, lay.D, lay.D);
        }
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_w_pool, w_off), "lt_w_pool");
        cu.checkCu(cu.cuMemAlloc_v2(&self.d_wsf_pool, sf_off), "lt_wsf_pool");
        cu.checkCu(cu.cuMemsetD8Async(self.d_wsf_pool, 127, sf_off, eng.stream), "lt_wsf_z");
        for (0..lay.L) |l| {
            for ([_]*WSlot{
                &self.w_in_n[l],
                &self.w_in_t[l],
                &self.w_out_n[l],
                &self.w_out_t[l],
                &self.w_gu_n[l],
                &self.w_gu_t[l],
                &self.w_down_n[l],
                &self.w_down_t[l],
            }) |s| plan.addBase(s, self.d_w_pool, self.d_wsf_pool);
        }

        cu.checkCu(cu.cuMemAlloc_v2(&self.d_consts, 64), "lt_consts");
        const c_vals = [2]f32{ 1.0, 0.0 };
        cu.checkCu(cu.cuMemcpyHtoDAsync_v2(self.d_consts, &c_vals, 8, eng.stream), "lt_consts_up");

        const b_u: usize = B;
        self.d_rtrl_z1d = eng.perm_arena.alloc(lay.n1d() * b_u * lay.D * lay.D);
        self.d_rtrl_z1d_sf = eng.perm_arena.alloc(lay.n1d() * b_u * lay.D * (lay.D >> 5));
        self.d_rtrl_z2d = eng.perm_arena.alloc(lay.n2d() * lay.nHeads() * b_u * lay.mHead() * lay.D * @sizeOf(u16));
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
        cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d, 0, self.lay.n2d() * self.lay.nHeads() * b_u * self.lay.mHead() * self.lay.D * @sizeOf(u16), eng.stream), "mx z2d");
    }

    pub fn resetLane(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, mod: *const gpu.GpuModel, d_batch_state: cu.CUdeviceptr, B: u32, lane: u32) void {
        mod.resetLane(eng, d_batch_state, B, lane);
        const b_u: usize = B;
        const ln: usize = lane;
        const dd = self.lay.D * self.lay.D;
        const d_sf = self.lay.D * (self.lay.D >> 5);
        const h_u: usize = self.lay.nHeads();
        const z2_one = self.lay.mHead() * self.lay.D * @sizeOf(u16);
        for (0..self.lay.n1d()) |i| {
            cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d + (i * b_u + ln) * dd, 0, dd, eng.stream), "mx rst z1d");
            cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z1d_sf + (i * b_u + ln) * d_sf, 0, d_sf, eng.stream), "mx rst z1dsf");
        }
        for (0..self.lay.n2d()) |i| {
            for (0..h_u) |h| {
                cu.checkCu(cu.cuMemsetD8Async(self.d_rtrl_z2d + ((i * h_u + h) * b_u + ln) * z2_one, 0, z2_one, eng.stream), "mx rst z2d");
            }
        }
    }

    fn getOrCreate(self: *BlackwellMxfp8Runner, m: u32, n: u32, k_pad: u32, out_bf16: bool) *const LtCacheEntry {
        for (&self.cache) |*e| if (e.used and e.m == m and e.n == n and e.k_pad == k_pad and e.out_bf16 == out_bf16) return e;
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
            const c_dt: c_int = if (out_bf16) cu.CUDA_R_16BF else cu.CUDA_R_32F;
            cu.checkCu(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, k_pad, n, k_pad), "lt_lA");
            cu.checkCu(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, k_pad, m, k_pad), "lt_lB");
            cu.checkCu(cublasLtMatrixLayoutCreate(&lC, c_dt, n, m, n), "lt_lC");
            var heur: [4]cublasLtMatmulHeuristicResult_t = undefined;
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
        cu.launch(self.k_quant, .{ k_pad >> 5, (rows + 31) / 32, 1 }, 256, eng.stream, .{ src, is_tr, dst_e4, dst_sf, rows, k, k_pad }, "q_mxfp8");
    }

    inline fn quantDual(self: *const BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, src: cu.CUdeviceptr, dst_n: WSlot, dst_t: WSlot, m: u32, n: u32) void {
        const mp: u32 = (m + 31) & ~@as(u32, 31);
        const np: u32 = (n + 31) & ~@as(u32, 31);
        cu.launch(self.k_quant_dual, .{ np >> 5, mp >> 5, 1 }, 256, eng.stream, .{ src, dst_n.e4, dst_n.sf, dst_t.e4, dst_t.sf, m, n, mp, np }, "q_dual");
    }

    fn quantizeWeightsOnce(self: *const BlackwellMxfp8Runner, eng: *gpu.GpuEngine, mod: *const gpu.GpuModel) void {
        const lay = mod.lay;
        const D: u32 = @intCast(lay.D);
        for (0..lay.L) |l| {
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWIn(l), 2), self.w_in_n[l], self.w_in_t[l], @intCast(lay.wInRows(l)), D);
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWOut(l), 2), self.w_out_n[l], self.w_out_t[l], D, D);
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWGu(l), 2), self.w_gu_n[l], self.w_gu_t[l], 2 * D, D);
            self.quantDual(eng, ptrOff(mod.d_W_bf16, lay.offWDown(l), 2), self.w_down_n[l], self.w_down_t[l], D, D);
        }
    }

    fn dispatchLt(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k_pad: u32, d_a_e4: cu.CUdeviceptr, d_a_sf: cu.CUdeviceptr, d_b_e4: cu.CUdeviceptr, d_b_sf: cu.CUdeviceptr, beta: f32, d_C: cu.CUdeviceptr, out_bf16: bool) void {
        const entry = self.getOrCreate(m, n, k_pad, out_bf16);
        var sf_ltA: cu.CUdeviceptr = d_b_sf;
        var sf_ltB: cu.CUdeviceptr = d_a_sf;
        cu.checkCu(cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sf_ltA, 8), "lt_asp");
        cu.checkCu(cublasLtMatmulDescSetAttribute(entry.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sf_ltB, 8), "lt_bsp");
        const d_al: cu.CUdeviceptr = self.d_consts;
        const d_be: cu.CUdeviceptr = if (beta != 0.0) self.d_consts else self.d_consts + 4;
        cu.checkCu(cublasLtMatmul(self.lt, entry.desc, @ptrFromInt(@as(usize, @intCast(d_al))), d_b_e4, entry.lA, d_a_e4, entry.lB, @ptrFromInt(@as(usize, @intCast(d_be))), d_C, entry.lC, d_C, entry.lC, &entry.algo, self.d_ws, self.ws_sz, eng.stream), "cublasLtMatmul(MXFP8)");
    }

    pub fn linGemmDwPreA(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k: u32, d_B: cu.CUdeviceptr, beta: f32, d_C: cu.CUdeviceptr) void {
        const k_pad: u32 = (k + 31) & ~@as(u32, 31);
        self.quantMat(eng, d_B, 1, self.d_buf_b, self.d_sf_b, n, k);
        self.dispatchLt(eng, m, n, k_pad, self.d_buf_a, self.d_sf_a, self.d_buf_b, self.d_sf_b, beta, d_C, false);
    }

    pub fn linGemmDxPreC(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k: u32, w: WSlot, d_C: cu.CUdeviceptr) void {
        self.dispatchLt(eng, m, n, (k + 31) & ~@as(u32, 31), self.d_buf_c, self.d_sf_c, w.e4, w.sf, 0.0, d_C, false);
    }

    pub fn linGemmCachedB(self: *BlackwellMxfp8Runner, eng: *const gpu.GpuEngine, m: u32, n: u32, k: u32, d_A: cu.CUdeviceptr, w: WSlot, beta: f32, d_C: cu.CUdeviceptr, out_bf16: bool) void {
        const k_pad: u32 = (k + 31) & ~@as(u32, 31);
        self.quantMat(eng, d_A, 0, self.d_buf_a, self.d_sf_a, m, k);
        self.dispatchLt(eng, m, n, k_pad, self.d_buf_a, self.d_sf_a, w.e4, w.sf, beta, d_C, out_bf16);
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
        accum_grad: bool,
        d_loss_out: cu.CUdeviceptr,
    ) void {
        const lay = mod.lay;
        const D: u32 = @intCast(lay.D);
        const L: u32 = @intCast(lay.L);
        const P: u32 = @intCast(lay.P);
        const H: u32 = @intCast(lay.nHeads());
        const m_h: u32 = @intCast(lay.mHead());
        const d_h: u32 = @intCast(lay.dHead());
        const qd: u32 = D >> 2;
        const qd_h: u32 = d_h >> 2;
        const n_ch: u32 = C / gpu.C_CHUNK;
        const B_h: u32 = B * H;
        const NC_h: u32 = B_h * n_ch;
        const T: u32 = B * C;
        const T_h: u32 = B_h * C;
        const c1d_ntc: u32 = (C + 31) / 32;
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
        const t_f32 = t_u * 4;
        const th_f32 = th_u * 4;
        const mhdh_bytes = mh_u * dh_u * 4;
        const bd_bytes = b_u * d_u * 4;
        const nch_mat = nch_u * 4096;
        const nch_md = nch_u * mhdh_bytes;
        const g_end_l_bytes = nch_u * mh_u * 4;
        const st_32dh: usize = 32 * dh_u;
        const st_64dh: usize = 64 * dh_u;
        const st_32mh: usize = 32 * mh_u;
        const st_64mh: usize = 64 * mh_u;
        const st_mhdh: usize = mh_u * dh_u;
        const st_6432: usize = 2048;

        const wa = &eng.work_arena;
        const mark = wa.mark();
        defer wa.resetTo(mark);

        const d_X = wa.alloc((l_u + 1) * td_f32);
        const d_Xn = wa.alloc((l_u + 1) * td_bf16);
        const d_rstd = wa.alloc((l_u + 1) * t_f32);
        const d_X_mid = wa.alloc(l_u * td_f32);
        const d_Xn_mid = wa.alloc(l_u * td_bf16);
        const d_rstd_mid = wa.alloc(l_u * t_f32);
        const d_ff_gu = wa.alloc(l_u * 2 * td_bf16);
        const d_ff_h = wa.alloc(td_bf16);
        const d_P_tmp = wa.alloc(t_u * p_u * 4);
        const d_Y_bf16 = wa.alloc(l_u * td_bf16);
        const d_proj = wa.alloc(td_f32);

        const d_UG_1d = wa.alloc(n1d * t_u * 3 * d_u * 4);
        const d_H1d_f32 = wa.alloc(n1d * td_f32);
        const d_h1d_init = wa.alloc(n1d * bd_bytes);
        const c1d_buf_bytes = b_u * @as(usize, c1d_ntc) * d_u * 4;
        const d_cA = if (c1d_ntc > 1) wa.alloc(c1d_buf_bytes) else 0;
        const d_cB = if (c1d_ntc > 1) wa.alloc(c1d_buf_bytes) else 0;
        const d_cIn = if (c1d_ntc > 1) wa.alloc(c1d_buf_bytes) else 0;

        const d_Z_2d = wa.alloc(n2d * td_f32);
        const d_Y2d_raw = wa.alloc(n2d * td_f32);
        const d_A = wa.alloc(n2d * tmh_f32);
        const d_Q = wa.alloc(n2d * tmh_f32);
        const d_QA_init = wa.alloc(n2d * 2 * tmh_f32);
        const d_A_end = wa.alloc(n2d * tmh_f32);
        const d_a_rs = wa.alloc(n2d * th_f32);
        const d_q_rs = wa.alloc(n2d * th_f32);
        const d_d_2d = wa.alloc(n2d * tmh_f32);
        const d_G_end = wa.alloc(n2d * g_end_l_bytes);
        const d_g_2d = wa.alloc(n2d * th_f32);
        const d_bt = wa.alloc(n2d * th_f32);
        const d_TiL = wa.alloc(n2d * nch_mat);
        const d_QA = wa.alloc(n2d * nch_mat);
        const d_Hh = wa.alloc(n2d * nch_md);
        const d_W_eff = wa.alloc(n2d * td_f32);
        const d_DU_pair = wa.alloc(2 * td_f32);
        const d_dB = wa.alloc(td_f32);
        const d_dH0_2d = wa.alloc(bh_u * mhdh_bytes);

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
                self.linGemmCachedB(eng, T, 3 * D, D, d_Xn_l, self.w_in_n[l], 0.0, d_UG_l, false);
                const q1d_blks: u32 = (qd + 63) / 64;
                if (c1d_ntc > 1) {
                    cu.launch(eng.k.quat_1d_fwd_pass1, .{ q1d_blks, B, c1d_ntc }, 64, eng.stream, .{ d_UG_l, d_bg_l, d_cA, d_cB, C, D, c1d_ntc }, "q1d_fp1");
                    cu.launch(eng.k.quat_1d_fwd_interchunk, .{ q1d_blks, B, 1 }, 64, eng.stream, .{ d_cA, d_cB, d_st_l, d_cIn, D, c1d_ntc }, "q1d_fic");
                }
                cu.launch(eng.k.quat_1d_fwd_emit, .{ q1d_blks, B, c1d_ntc }, 64, eng.stream, .{ d_UG_l, d_bg_l, d_cIn, d_st_l, d_H1_l, d_Yb_l, C, D, c1d_ntc }, "q1d_fem");
            } else {
                const j2 = lay.idx2d(l);
                const d_A_l = d_A + j2 * tmh_f32;
                const d_Q_l = d_Q + j2 * tmh_f32;
                const d_QAi_l = d_QA_init + j2 * 2 * tmh_f32;
                const d_A_end_l = d_A_end + j2 * tmh_f32;
                const d_G_end_l = d_G_end + j2 * g_end_l_bytes;
                const d_bt_l = d_bt + j2 * th_f32;
                const d_TiL_l = d_TiL + j2 * nch_mat;
                const d_QA_l = d_QA + j2 * nch_mat;
                self.linGemmCachedB(eng, T, P, D, d_Xn_l, self.w_in_n[l], 0.0, d_P_tmp, false);
                cu.launch(eng.k.q2d_prep_fwd_wy, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_P_tmp, ptrOff(mod.d_W_f32, lay.offBG(l), 4), d_DU_pair, d_Z_2d + j2 * td_f32, d_A_l, d_Q_l, d_a_rs + j2 * th_f32, d_q_rs + j2 * th_f32, d_g_2d + j2 * th_f32, d_bt_l, d_d_2d + j2 * tmh_f32, B, C, H, d_h, m_h, P }, "q2d_prep");
                cu.launch(eng.k.q2d_build_T_inv_L_and_QA, .{ NC_h, 1, 1 }, 256, eng.stream, .{ d_A_l, d_Q_l, d_bt_l, d_d_2d + j2 * tmh_f32, d_TiL_l, d_QA_l, d_QAi_l, d_A_end_l, d_G_end_l, NC_h, m_h }, "q2d_tinv");
                cu.launch(eng.k.q2d_wy_fwd_fused, .{ (d_h + 63) / 64, B_h, 1 }, 128, eng.stream, .{ d_DU_pair, d_QAi_l, d_A_end_l, d_G_end_l, d_TiL_l, d_QA_l, d_bt_l, d_st_l, d_Hh + j2 * nch_md, d_W_eff + j2 * td_f32, d_dB, n_ch, m_h, d_h }, "q2d_wy_fwd");
                cu.launch(eng.k.q2d_readout_fwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dB, d_Z_2d + j2 * td_f32, d_Y2d_raw + j2 * td_f32, d_Yb_l, T_h, d_h, H, B, C }, "q2d_ro_fwd");
            }
            const d_X_m = d_X_mid + l * td_f32;
            const d_Xn_m = d_Xn_mid + l * td_bf16;
            const d_rstd_m = d_rstd_mid + l * t_f32;
            const d_fgu_l = d_ff_gu + l * 2 * td_bf16;
            self.linGemmCachedB(eng, T, D, D, d_Yb_l, self.w_out_n[l], 0.0, d_proj, false);
            cu.launch(eng.k.residual_add_rms_norm_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X + l * td_f32, d_proj, d_X_m, d_Xn_m, d_rstd_m, T, D }, "res_rms_mid");
            self.linGemmCachedB(eng, T, 2 * D, D, d_Xn_m, self.w_gu_n[l], 0.0, d_fgu_l, true);
            cu.launch(eng.k.qglu_fwd_bf16, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_fgu_l, d_ff_h, T, D }, "qglu_fwd");
            self.linGemmCachedB(eng, T, D, D, d_ff_h, self.w_down_n[l], 0.0, d_proj, false);
            cu.launch(eng.k.residual_add_rms_norm_fwd_bf16, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_X_m, d_proj, d_X + (l + 1) * td_f32, d_Xn + (l + 1) * td_bf16, d_rstd + (l + 1) * t_f32, T, D }, "res_rms");
        }

        const d_Xn_L = d_Xn + l_u * td_bf16;
        const mtp_mark = wa.mark();
        const d_scores = wa.alloc(t_u * 1024 * 4);
        const d_dScores = wa.alloc(t_u * 1024 * 2);
        const d_E4 = wa.alloc(1024 * d_u * 2);
        const d_dE4 = wa.alloc(1024 * d_u * 4);
        cu.launch(eng.k.hamilton_e_expand_bf16, .{ (256 * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ ptrOff(mod.d_W_bf16, lay.offE(), 2), d_E4, D }, "ham_e_exp");
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, T, 1024, D, 1.0, d_Xn_L, cu.CUDA_R_16BF, d_E4, cu.CUDA_R_16BF, 0.0, d_scores, cu.CUDA_R_32F);
        cu.launch(eng.k.softmax_ce_fwd_bwd, .{ (T * 4 + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_scores, d_tgt, d_loss_out, d_dScores, T, C, @as(u32, 4), @as(u32, 1), quat.MTP_WEIGHTS[1], quat.MTP_WEIGHTS[2], quat.MTP_WEIGHTS[3] }, "softmax_ce");

        const grad_beta: f32 = if (accum_grad) 1.0 else 0.0;
        if (!accum_grad) {
            cu.checkCu(cu.cuMemsetD32Async(mod.d_grad_f32, 0, 256 * d_u, eng.stream), "z dE");
            cu.checkCu(cu.cuMemsetD32Async(ptrOff(mod.d_grad_f32, lay.n_decay, 4), 0, l_u * d_u, eng.stream), "z dBG");
        }
        const slot_c = WSlot{ .e4 = self.d_buf_c, .sf = self.d_sf_c };
        const slot_a = WSlot{ .e4 = self.d_buf_a, .sf = self.d_sf_a };
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, 1024, D, T, 1.0, d_dScores, cu.CUDA_R_16BF, d_Xn_L, cu.CUDA_R_16BF, 0.0, d_dE4, cu.CUDA_R_32F);
        cu.launch(eng.k.hamilton_de_fold_f32, .{ (256 * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dE4, ptrOff(mod.d_grad_f32, lay.offE(), 4), D }, "ham_de_fold");
        cu.gemmRowMajor(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_N, T, D, 1024, 1.0, d_dScores, cu.CUDA_R_16BF, d_E4, cu.CUDA_R_16BF, 0.0, d_proj, cu.CUDA_R_32F);
        wa.resetTo(mtp_mark);

        const d_dX = wa.alloc(td_f32);
        const d_dX_bf16 = wa.alloc(td_bf16);
        const d_dXn = wa.alloc(td_f32);
        const d_dY = wa.alloc(td_f32);
        const d_dA = wa.alloc(tmh_f32);
        const d_dQA_i = wa.alloc(2 * tmh_f32);
        const d_dH_hist = if (n_ch > 1) wa.alloc(nch_md) else 0;
        const d_dQAA = wa.alloc(2 * nch_mat);
        const d_dg_2d = wa.alloc(t_u * (@as(usize, H) + @as(usize, H) * mh_u) * 4);
        const d_dd_2d = wa.alloc(tmh_f32);
        const d_dP_bf16 = wa.alloc(t_u * @max(p_u, 3 * d_u) * 2);
        const d_db_part_1d = wa.alloc(c1d_buf_bytes);
        const n_ech: u32 = (T + 127) / 128;
        const d_de_part = wa.alloc(@as(usize, n_ech) * 256 * d_u * 4);
        const d_rtrl_dh0 = wa.alloc(n1d * bd_bytes);
        const d_rtrl_P: [2]cu.CUdeviceptr = .{ wa.alloc(bd_bytes), wa.alloc(bd_bytes) };
        const d_rtrl_K: [2]cu.CUdeviceptr = .{ wa.alloc(td_bf16), wa.alloc(td_bf16) };
        const d_rtrl_tmp1 = wa.alloc(b_u * mh_u * d_u * 2);
        var rtrl_k_busy: [2]bool = .{ false, false };
        var rtrl_slot: usize = 0;
        var has_2d_rtrl = false;

        cu.launch(eng.k.rms_norm_bwd_add_f32, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_proj, d_X + l_u * td_f32, d_rstd + l_u * t_f32, d_dX, d_dX_bf16, T, D, @as(u32, 0), @as(u32, 1) }, "rms_top");

        var l_rev: usize = l_u;
        while (l_rev > 0) {
            l_rev -= 1;
            const d_Xn_l = d_Xn + l_rev * td_bf16;
            const d_X_m = d_X_mid + l_rev * td_f32;
            const d_Xn_m = d_Xn_mid + l_rev * td_bf16;
            const d_rstd_m = d_rstd_mid + l_rev * t_f32;
            const d_fgu_l = d_ff_gu + l_rev * 2 * td_bf16;
            const d_Yb_l = d_Y_bf16 + l_rev * td_bf16;

            // 0D Q-GLU backward
            self.quantDual(eng, d_dX_bf16, slot_c, slot_a, T, D);
            self.linGemmDxPreC(eng, T, D, D, self.w_down_t[l_rev], d_dY);
            cu.launch(eng.k.qglu_bwd_bf16, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_fgu_l, d_dP_bf16, d_ff_h, T, D }, "qglu_bwd");
            self.linGemmDwPreA(eng, D, D, T, d_ff_h, grad_beta, ptrOff(mod.d_grad_f32, lay.offWDown(l_rev), 4));
            self.quantDual(eng, d_dP_bf16, slot_c, slot_a, T, 2 * D);
            self.linGemmDwPreA(eng, 2 * D, D, T, d_Xn_m, grad_beta, ptrOff(mod.d_grad_f32, lay.offWGu(l_rev), 4));
            self.linGemmDxPreC(eng, T, D, 2 * D, self.w_gu_t[l_rev], d_dXn);
            cu.launch(eng.k.rms_norm_bwd_add_f32, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dXn, d_X_m, d_rstd_m, d_dX, d_dX_bf16, T, D, @as(u32, 1), @as(u32, 1) }, "rms_mid");

            self.quantDual(eng, d_dX_bf16, slot_c, slot_a, T, D);
            self.linGemmDwPreA(eng, D, D, T, d_Yb_l, grad_beta, ptrOff(mod.d_grad_f32, lay.offWOut(l_rev), 4));
            self.linGemmDxPreC(eng, T, D, D, self.w_out_t[l_rev], d_dY);

            if (lay.is1d(l_rev)) {
                const idx1 = lay.idx1d(l_rev);
                const d_UG_l = d_UG_1d + idx1 * t_u * 3 * d_u * 4;
                const d_H1_l = d_H1d_f32 + idx1 * td_f32;
                const d_bg_l = ptrOff(mod.d_W_f32, lay.offBG(l_rev), 4);
                const d_dh0_l = d_rtrl_dh0 + idx1 * bd_bytes;
                const d_p_sl = d_rtrl_P[rtrl_slot];
                const d_k_sl = d_rtrl_K[rtrl_slot];
                cu.launch(eng.k.quat_readout_bwd, .{ (T * qd + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_H1_l, d_UG_l, d_dP_bf16, T, D, 3 * D, 2 * D, 3 * D, 2 * D }, "q1d_rob");
                const q1d_blks: u32 = (qd + 63) / 64;
                if (rtrl_k_busy[rtrl_slot]) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_k_done[rtrl_slot], 0), "wait_k_sl");
                if (c1d_ntc > 1) {
                    cu.launch(eng.k.quat_1d_bwd_pass1, .{ q1d_blks, B, c1d_ntc }, 64, eng.stream, .{ d_UG_l, d_bg_l, d_dY, d_cA, d_cB, C, D, c1d_ntc }, "q1d_bp1");
                    cu.launch(eng.k.quat_1d_bwd_interchunk, .{ q1d_blks, B, 1 }, 64, eng.stream, .{ d_cA, d_cB, d_cIn, d_p_sl, D, c1d_ntc }, "q1d_bic");
                }
                cu.launch(eng.k.quat_1d_bwd_emit, .{ q1d_blks, B, c1d_ntc }, 64, eng.stream, .{ d_UG_l, d_bg_l, d_H1_l, d_h1d_init + idx1 * bd_bytes, d_dY, d_cIn, d_cA, d_dP_bf16, d_db_part_1d, d_dh0_l, d_k_sl, d_p_sl, C, D, c1d_ntc }, "q1d_bem");
                cu.launch(eng.k.reduce_rows_add_f32, .{ (D + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_db_part_1d, ptrOff(mod.d_grad_f32, lay.offBG(l_rev), 4), B * c1d_ntc, D }, "q1d_rbg");
                self.quantDual(eng, d_dP_bf16, slot_c, slot_a, T, 3 * D);
                self.linGemmDwPreA(eng, 3 * D, D, T, d_Xn_l, grad_beta, ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4));

                const n_bz: u32 = if (D <= 256) @min(B, 8) else if (D <= 512) @min(B, 4) else @max(@as(u32, 1), @min(B / 8, 4));
                cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_1d_go");
                cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_1d_go");
                cu.launch(self.k_rtrl1d, .{ (D + 127) / 128, (D + 63) / 64, n_bz }, 512, eng.rtrl_stream, .{ d_dh0_l, d_p_sl, d_k_sl, d_Xn_l, self.d_rtrl_z1d + idx1 * b_u * d_u * d_u, self.d_rtrl_z1d_sf + idx1 * b_u * d_u * (d_u >> 5), ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4), B, C, D }, "rtrl_1dmx");
                cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_k_done[rtrl_slot], eng.rtrl_stream), "ev_k_done");
                rtrl_k_busy[rtrl_slot] = true;
                rtrl_slot ^= 1;
                self.linGemmDxPreC(eng, T, D, 3 * D, self.w_in_t[l_rev], d_dXn);
            } else {
                const j2 = lay.idx2d(l_rev);
                const d_A_l = d_A + j2 * tmh_f32;
                const d_Q_l = d_Q + j2 * tmh_f32;
                const d_QAi_l = d_QA_init + j2 * 2 * tmh_f32;
                const d_A_end_l = d_A_end + j2 * tmh_f32;
                const d_G_end_l = d_G_end + j2 * g_end_l_bytes;
                const d_bt_l = d_bt + j2 * th_f32;
                const d_TiL_l = d_TiL + j2 * nch_mat;
                const d_Hh_l = d_Hh + j2 * nch_md;
                const d_W_l = d_W_eff + j2 * td_f32;

                cu.launch(eng.k.q2d_readout_bwd, .{ (T_h * qd_h + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dY, d_Y2d_raw + j2 * td_f32, d_Z_2d + j2 * td_f32, d_DU_pair, d_dP_bf16, T_h, d_h, H, B, C, P }, "q2d_rob");
                if (has_2d_rtrl) cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_2d_done, 0), "wait_2dq");
                cu.launch(eng.k.q2d_wy_bwd_fused, .{ (d_h + 63) / 64, B_h, 1 }, 128, eng.stream, .{ d_QAi_l, d_A_end_l, d_G_end_l, d_TiL_l, d_QA + j2 * nch_mat, d_bt_l, d_DU_pair, d_dB, d_dH_hist, d_dH0_2d, n_ch, m_h, d_h }, "q2d_wy_bwd");
                if (n_ch > 1) {
                    for (0..n_ch_u - 1) |ch_a| {
                        cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 32, m_h, d_h, 1.0, d_W_l + ch_a * st_32dh * 4, n_ch_u * st_32dh, d_dH_hist + ch_a * mhdh_bytes, n_ch_u * st_mhdh, 0.0, d_dA + ch_a * st_32mh * 4, n_ch_u * st_32mh, B_h);
                    }
                }
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 64, 32, d_h, 1.0, d_DU_pair, st_64dh, d_W_l, st_32dh, 0.0, d_dQAA, st_6432, NC_h);
                cu.gemmStridedBatchedRowMajorBF16Fast(eng.blas, cu.CUBLAS_OP_N, cu.CUBLAS_OP_T, 64, m_h, d_h, 1.0, d_DU_pair, st_64dh, d_Hh_l, st_mhdh, 0.0, d_dQA_i, st_64mh, NC_h);
                cu.launch(eng.k.q2d_bwd_slot_decay, .{ NC_h, (m_h + 15) / 16, 1 }, 256, eng.stream, .{ d_dQAA, d_dQA_i, d_dA, d_A_l, d_Q_l, d_Hh_l, d_dH_hist, d_d_2d + j2 * tmh_f32, d_dd_2d, NC_h, m_h, d_h, n_ch }, "q2d_slot");
                cu.launch(eng.k.q2d_chunk_prep_bwd, .{ (T_h + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dA, d_dQA_i, d_dB, d_W_l, d_A_l, d_Q_l, d_a_rs + j2 * th_f32, d_q_rs + j2 * th_f32, d_g_2d + j2 * th_f32, d_dd_2d, d_dP_bf16, d_dg_2d, B, C, H, d_h, m_h, P }, "q2d_cpb");
                const bg_cols_2d: u32 = H + H * m_h;
                cu.launch(eng.k.reduce_rows_add_f32, .{ (bg_cols_2d + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_dg_2d, ptrOff(mod.d_grad_f32, lay.offBG(l_rev), 4), T, bg_cols_2d }, "q2d_rbg");
                self.quantDual(eng, d_dP_bf16, slot_c, slot_a, T, P);
                self.linGemmDwPreA(eng, P, D, T, d_Xn_l, grad_beta, ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4));

                const st_z2d: usize = mh_u * d_u;
                const d_z2d_l = self.d_rtrl_z2d + j2 * bh_u * st_z2d * @sizeOf(u16);
                const n_dh0: u32 = B_h * m_h * d_h;
                cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_go, eng.stream), "ev_2d_go");
                cu.checkCu(cu.cuStreamWaitEvent(eng.rtrl_stream, eng.ev_rtrl_go, 0), "wait_2d_go");
                cu.launch(eng.k.f32_to_bf16, .{ (n_dh0 + 255) / 256, 1, 1 }, 256, eng.rtrl_stream, .{ d_dH0_2d, d_rtrl_tmp1, n_dh0 }, "rtrl_2dp");
                cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_2d_done, eng.rtrl_stream), "ev_2d_q");
                has_2d_rtrl = true;
                cu.gemmStridedBatchedRowMajor(eng.rtrl_blas, cu.CUBLAS_OP_T, cu.CUBLAS_OP_N, d_h, D, B * m_h, 1.0, d_rtrl_tmp1, cu.CUDA_R_16BF, b_u * mh_u * dh_u, d_z2d_l, cu.CUDA_R_16BF, b_u * mh_u * d_u, 1.0, ptrOff(mod.d_grad_f32, lay.offWIn(l_rev), 4), cu.CUDA_R_32F, dh_u * d_u, H);
                cu.launch(eng.k.rtrl_q2d_chunk_fused, .{ (D + 63) / 64, B_h, 1 }, 128, eng.rtrl_stream, .{ d_QAi_l, d_A_end_l, d_G_end_l, d_TiL_l, d_bt_l, d_Xn_l, d_z2d_l, B, n_ch, m_h, D }, "rtrl_2df");
                self.linGemmDxPreC(eng, T, D, P, self.w_in_t[l_rev], d_dXn);
            }
            cu.launch(eng.k.rms_norm_bwd_add_f32, .{ (T + 3) / 4, 1, 1 }, 128, eng.stream, .{ d_dXn, d_X + l_rev * td_f32, d_rstd + l_rev * t_f32, d_dX, if (l_rev > 0) d_dX_bf16 else @as(cu.CUdeviceptr, 0), T, D, @as(u32, 1), @as(u32, if (l_rev > 0) 1 else 0) }, "rms_bwd");
        }

        cu.launch(eng.k.embed_grad_tile_f32, .{ (D + 255) / 256, n_ech, 8 }, 256, eng.stream, .{ d_dX, d_seq, d_de_part, T, D, @as(u32, 128) }, "emb_bwd");
        cu.launch(eng.k.reduce_rows_add_f32, .{ (256 * D + 255) / 256, 1, 1 }, 256, eng.stream, .{ d_de_part, ptrOff(mod.d_grad_f32, lay.offE(), 4), n_ech, 256 * D }, "red_dE");
        cu.checkCu(cu.cuEventRecord(eng.ev_rtrl_done, eng.rtrl_stream), "ev_rtrl_done");
        cu.checkCu(cu.cuStreamWaitEvent(eng.stream, eng.ev_rtrl_done, 0), "wait_rtrl_done");
    }

    /// Runs Resolvent Muon with in-place BF16 matrix momentum (`-50%` nest/norm DRAM bandwidth)
    /// while keeping `E`/`b_g` Factored Resolvent Adam in FP32 and `PE-3+1` in FP16.
    fn enqueueMuonUpdateBf16(self: *const BlackwellMxfp8Runner, eng: *gpu.GpuEngine, model: *const gpu.GpuModel, opt: *const optim.MuonOptimizer, inv_toks: f32, cfg: optim.MuonConfig) void {
        const D: u32 = @intCast(self.lay.D);
        const L: u32 = @intCast(self.lay.L);
        const inv_D: f32 = 1.0 / @as(f32, @floatFromInt(D));
        const sigma0_sq: f32 = cfg.eps * cfg.eps;
        const n_emb: u32 = 256 * D;
        const n_dec: u32 = @intCast(self.lay.n_decay);
        const n_bias: u32 = @intCast(self.lay.n_total - self.lay.n_decay);
        const lr_e: f32 = cfg.lr / @sqrt(@as(f32, @floatFromInt(D)));
        const lr_b: f32 = cfg.lr / @sqrt(@as(f32, @floatFromInt(L)));
        const d_m_bf16: cu.CUdeviceptr = opt.d_m_f32 + @as(usize, n_emb) * @sizeOf(f32);

        cu.checkCu(cu.cuMemsetD32Async(opt.d_partial_sq, 0, 256, eng.stream), "z gsq");
        cu.launch(eng.k.resolvent_adam_row_stats, .{ 64, 1, 1 }, 128, eng.stream, .{ model.d_grad_f32, inv_toks, opt.d_r_state, @as(u32, 256), D, inv_D, cfg.beta2 }, "radam_r");
        cu.launch(eng.k.resolvent_adam_col_stats, .{ (D + 31) / 32, 1, 1 }, 256, eng.stream, .{ model.d_grad_f32, inv_toks, opt.d_c_state, D, cfg.beta2 }, "radam_c");
        cu.launch(eng.k.resolvent_adam_col_mean, .{ 1, 1, 1 }, 256, eng.stream, .{ opt.d_c_state, opt.d_inv_mean_c, D, inv_D, sigma0_sq }, "radam_cm");
        cu.launch(eng.k.muon_radam_emb_bias, .{ (n_emb + n_bias + 255) / 256, 1, 1 }, 256, eng.stream, .{ model.d_W_f32, model.d_W_bf16, model.d_grad_f32, opt.d_m_f32, opt.d_r_state, opt.d_c_state, opt.d_inv_mean_c, opt.d_vb_state, inv_toks, opt.d_partial_sq, n_emb, n_dec, n_bias, D, lr_e, lr_b, cfg.beta1, cfg.beta2, sigma0_sq, cfg.wd, opt.emb_lr_mult, opt.d_layer_mults }, "radam_upd");

        const mark = eng.work_arena.mark();
        defer eng.work_arena.resetTo(mark);
        const target_elems: usize = @as(usize, if (D >= 2048) 16 else 64) * self.lay.D * self.lay.D;
        var max_elems: usize = 1;
        var max_a_elems: usize = 1;
        var max_batch: usize = 1;
        for (opt.groups[0..opt.n_groups]) |grp| {
            const r_u: usize = grp.R;
            const chunk_cap: usize = @max(@as(usize, 1), target_elems / (r_u * self.lay.D));
            const b_cnt: usize = @min(@as(usize, grp.n), chunk_cap);
            max_elems = @max(max_elems, b_cnt * r_u * self.lay.D);
            max_a_elems = @max(max_a_elems, b_cnt * r_u * r_u);
            max_batch = @max(max_batch, b_cnt);
        }
        const d_scratch = eng.work_arena.alloc(max_a_elems * 2 * @sizeOf(u16) + 256);
        const d_X0_16 = eng.work_arena.alloc(max_elems * @sizeOf(u16));
        const d_X1_16 = eng.work_arena.alloc(max_elems * @sizeOf(u16));
        const d_psq = eng.work_arena.alloc(@max(max_batch * 32, @as(usize, 1024)) * @sizeOf(f32));

        const mu_beta: f32 = 0.95;
        for (opt.groups[0..opt.n_groups]) |grp| {
            const chunk_cap: u32 = @intCast(@max(@as(usize, 1), target_elems / (@as(usize, grp.R) * self.lay.D)));
            var gi: u32 = 0;
            while (gi < grp.n) : (gi += chunk_cap) {
                const cnt = @min(chunk_cap, grp.n - gi);
                const d_offs = grp.d_offs + @as(u64, gi) * @sizeOf(u64);
                const d_mults = grp.d_mults + @as(u64, gi) * @sizeOf(f32);
                const R = grp.R;
                const mat_elems: u32 = R * D;
                const l2_sub: u32 = @max(@as(u32, 1), (8 * 1024 * 1024) / mat_elems);
                var mi: u32 = 0;
                while (mi < cnt) : (mi += l2_sub) {
                    const sc: u32 = @min(l2_sub, cnt - mi);
                    const n_by: u32 = @min(@as(u32, 256), @max(@as(u32, 16), (512 + sc - 1) / sc));
                    const sub_offs = d_offs + @as(u64, mi) * @sizeOf(u64);
                    cu.launch(self.k_muon_nest_bf16, .{ sc, n_by, 1 }, 256, eng.stream, .{ model.d_grad_f32, d_m_bf16, n_emb, inv_toks, sub_offs, d_psq, opt.d_partial_sq, mat_elems, mu_beta, n_by }, "muon_nest_bf16");
                    cu.launch(self.k_muon_norm_bf16, .{ sc, n_by, 1 }, 256, eng.stream, .{ model.d_grad_f32, d_m_bf16, n_emb, inv_toks, sub_offs, d_psq, d_X0_16 + @as(u64, mi) * @as(u64, mat_elems) * @sizeOf(u16), mat_elems, mu_beta, n_by }, "muon_norm_bf16");
                }
                const st_a: usize = @as(usize, R) * @as(usize, R);
                const tot_a: usize = @as(usize, cnt) * st_a;
                const d_A_16 = d_scratch;
                const d_B_16 = d_scratch + ((tot_a * @sizeOf(u16) + 255) & ~@as(usize, 255));
                const n_blk: u32 = (R + 127) >> 7;
                const n_tri: u32 = n_blk * (n_blk + 1) / 2;
                const n_gblks: u32 = n_blk * ((D + 127) >> 7);
                const lr_muon: f32 = cfg.lr * @sqrt(@as(f32, @floatFromInt(R)) / @as(f32, @floatFromInt(D))) / @sqrt(@as(f32, @floatFromInt(self.lay.L)));
                const lr_wd: f32 = lr_muon * cfg.wd;
                var d_cur = d_X0_16;
                var d_nxt = d_X1_16;
                for (optim.POLAR_EXPRESS_COEFFS, 0..) |pe, si| {
                    if (pe[2] == 0.0) {
                        cu.launch(eng.k.muon_syrk_f16, .{ n_tri, cnt, 1 }, 256, eng.stream, .{ d_cur, @as(cu.CUdeviceptr, 0), d_B_16, R, D, pe[1], @as(f32, 0.0), pe[0] }, "muon_syrk_c");
                    } else {
                        cu.launch(eng.k.muon_syrk_f16, .{ n_tri, cnt, 1 }, 256, eng.stream, .{ d_cur, @as(cu.CUdeviceptr, 0), d_A_16, R, D, @as(f32, 1.0), @as(f32, 0.0), @as(f32, 0.0) }, "muon_syrk_a");
                        cu.launch(eng.k.muon_syrk_f16, .{ n_tri, cnt, 1 }, 256, eng.stream, .{ d_A_16, d_A_16, d_B_16, R, R, pe[2], pe[1], pe[0] }, "muon_syrk_b");
                    }
                    if (si + 1 == optim.NS_STEPS) {
                        cu.launch(eng.k.muon_gemm_f16, .{ n_gblks, cnt, 1 }, 256, eng.stream, .{ d_B_16, d_cur, @as(cu.CUdeviceptr, 0), model.d_W_f32, model.d_W_bf16, d_offs, d_mults, R, D, lr_muon, lr_wd }, "muon_gemm_apply");
                    } else {
                        cu.launch(eng.k.muon_gemm_f16, .{ n_gblks, cnt, 1 }, 256, eng.stream, .{ d_B_16, d_cur, d_nxt, @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), @as(cu.CUdeviceptr, 0), R, D, @as(f32, 0.0), @as(f32, 0.0) }, "muon_gemm");
                        std.mem.swap(cu.CUdeviceptr, &d_cur, &d_nxt);
                    }
                }
            }
        }
    }

    fn enqueueBody(self: *BlackwellMxfp8Runner, eng: *gpu.GpuEngine, mod: *const gpu.GpuModel, opt: *const optim.MuonOptimizer, d_batch_state: cu.CUdeviceptr, B: u32, C: u32, K: u32, cfg: optim.MuonConfig) void {
        const tile_toks: usize = @as(usize, B) * @as(usize, C);
        const t_u32: u32 = B * C * K;
        const inv_toks: f32 = 1.0 / @as(f32, @floatFromInt(t_u32));

        self.quantizeWeightsOnce(eng, mod);
        for (0..K) |ki| {
            const off = ki * tile_toks;
            self.enqueueForwardBackwardDevice(eng, mod, opt.d_step_seq + off * @sizeOf(i16), opt.d_step_tgt + off * @sizeOf(i32), d_batch_state, B, C, ki > 0, opt.d_step_loss + off * @sizeOf(f32));
        }
        self.enqueueMuonUpdateBf16(eng, mod, opt, inv_toks, cfg);
        cu.launch(eng.k.finalize_step_telemetry, .{ 1, 1, 1 }, 256, eng.stream, .{ opt.d_partial_sq, opt.d_step_loss, opt.d_scale_norm, @as(u32, 256), t_u32, inv_toks }, "telem");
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
