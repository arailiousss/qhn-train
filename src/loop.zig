//! Production continual pretraining loop (`src/loop.zig`).
//!
//! Features:
//! - Multi-domain weighted streaming (`CorpusBlender`, zero full-file RAM load)
//! - Exact document-boundary lane resets (`mod.resetLane`) or continuous packing
//! - Periodic atomic `.safetensors` + `.qstate` checkpoints (`--save-every`, `--keep-last`)
//! - Zero-contamination multi-domain `--val-every` + automatic `best.safetensors`
//! - Graceful `SIGINT`/`SIGTERM` atomic flush before exit (zero libc on Linux)

const std = @import("std");
const builtin = @import("builtin");
const qhn = @import("qhn");
const corpus = @import("corpus.zig");
const state = @import("state.zig");
const eval = @import("eval.zig");
const mxfp8 = @import("mxfp8.zig");

const cuEventSync = if (qhn.build_options.enable_cuda) struct {
    extern "c" fn cuEventSynchronize(hEvent: qhn.cuda.CUevent) qhn.cuda.CUresult;
}.cuEventSynchronize else struct {
    fn stub(_: anytype) c_int {
        return 0;
    }
}.stub;

pub const Precision = enum { bf16, mxfp8 };

var stop_requested = std.atomic.Value(bool).init(false);

fn handleStopSignal(_: std.os.linux.SIG) callconv(.c) void {
    stop_requested.store(true, .release);
}

fn installSignalHandlers() void {
    if (builtin.os.tag != .linux) return;
    stop_requested.store(false, .release);
    var act: std.os.linux.Sigaction = .{
        .handler = .{ .handler = handleStopSignal },
        .mask = std.os.linux.sigemptyset(),
        .flags = 0,
    };
    _ = std.os.linux.sigaction(.INT, &act, null);
    _ = std.os.linux.sigaction(.TERM, &act, null);
}

pub const TrainConfig = struct {
    ckpt_path: []const u8,
    data_spec: []const u8,
    val_spec: ?[]const u8 = null,
    out_dir: []const u8,
    steps: u64 = 0, // 0 = unlimited unless max_bytes > 0
    max_bytes: u64 = 0,
    B: u32 = 16,
    C: u32 = 128,
    K: u32 = 1,
    lr: f32 = qhn.optim.CANONICAL_LR,
    wd: f32 = qhn.optim.CANONICAL_WD,
    seed: u64 = 2026,
    log_every: u64 = 50,
    save_every: u64 = 1000,
    val_every: u64 = 500,
    val_bytes: usize = 131072,
    keep_last: usize = 3,
    reset_on_doc: bool = true,
    resume_latest: bool = false,
    new_corpus: bool = false,
    fresh_state: bool = false,
    precision: Precision = .bf16,
};

fn appendMetricsLine(io: std.Io, path: []const u8, line: []const u8) void {
    const file = std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false }) catch return;
    defer file.close(io);
    const end = (file.stat(io) catch return).size;
    file.writePositionalAll(io, line, end) catch {};
}

fn fileExists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

pub fn runTrain(gpa: std.mem.Allocator, io: std.Io, cfg: TrainConfig) !void {
    if (!qhn.build_options.enable_cuda) {
        std.debug.print("qhn-train train requires a CUDA build (omit -Dcuda=false).\n", .{});
        return error.CudaDisabled;
    }
    if (cfg.B == 0) return error.InvalidBatch;
    if (cfg.C < qhn.gpu.C_CHUNK or (cfg.C % qhn.gpu.C_CHUNK) != 0) return error.InvalidTile;
    if (cfg.K == 0) return error.InvalidAccum;

    try std.Io.Dir.cwd().createDirPath(io, cfg.out_dir);
    const latest_ckpt = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{cfg.out_dir});
    defer gpa.free(latest_ckpt);
    const latest_qs = try std.fmt.allocPrint(gpa, "{s}/latest.qstate", .{cfg.out_dir});
    defer gpa.free(latest_qs);
    const best_ckpt = try std.fmt.allocPrint(gpa, "{s}/best.safetensors", .{cfg.out_dir});
    defer gpa.free(best_ckpt);
    const metrics_path = try std.fmt.allocPrint(gpa, "{s}/metrics.jsonl", .{cfg.out_dir});
    defer gpa.free(metrics_path);

    const load_path = if (cfg.resume_latest)
        try state.resolveResumeCkpt(gpa, io, cfg.out_dir, cfg.ckpt_path, !cfg.fresh_state)
    else
        try gpa.dupe(u8, cfg.ckpt_path);
    defer gpa.free(load_path);
    const load_qs = try state.qstatePathAlloc(gpa, load_path);
    defer gpa.free(load_qs);

    var m = try qhn.cpu.CpuModel.loadCkpt(gpa, io, load_path, true);
    defer m.deinit(gpa);

    const data_specs = try corpus.parseDomainSpecs(gpa, cfg.data_spec);
    defer gpa.free(data_specs);
    const val_specs = if (cfg.val_spec) |vs| try corpus.parseDomainSpecs(gpa, vs) else null;
    defer if (val_specs) |vs| gpa.free(vs);

    const KC: usize = @as(usize, cfg.K) * @as(usize, cfg.C);
    var blender = try corpus.CorpusBlender.init(gpa, io, data_specs, cfg.B, cfg.seed, KC, cfg.reset_on_doc);
    defer blender.deinit();

    if (cfg.precision == .mxfp8 and !mxfp8.enabled) {
        std.debug.print("qhn-train --precision mxfp8 requires a Blackwell build (-Dgpu-arch=sm_120a or sm_100a with libcublasLt).\n", .{});
        return error.Mxfp8NotEnabled;
    }
    const use_mxfp8 = (cfg.precision == .mxfp8);

    const tile_T: usize = @as(usize, cfg.B) * @as(usize, cfg.C);
    const T: usize = tile_T * @as(usize, cfg.K);
    const s2d_kv_tok: usize = m.lay.nSparse2d() * 2 * m.lay.d_s * @sizeOf(u16);
    const extra_perm: usize = if (KC > 4096) (T - @as(usize, cfg.B) * 4096) * (12 + 2 * s2d_kv_tok) else 0;
    const perm_base = if (use_mxfp8) mxfp8.estimatePermBytesMxfp8(m.lay, cfg.B, 4) else qhn.gpu.estimatePermBytes(m.lay, cfg.B, 4);
    const work_bytes = if (use_mxfp8) mxfp8.estimateWorkBytesMxfp8(m.lay, cfg.B, cfg.C) else qhn.gpu.estimateWorkBytes(m.lay, cfg.B, cfg.C, true);
    var eng = qhn.gpu.GpuEngine.init(perm_base + extra_perm, work_bytes);
    defer eng.deinit();

    var mod = try qhn.gpu.GpuModel.initFromCpu(gpa, &eng, &m);
    defer mod.deinit();
    var opt = try qhn.optim.MuonOptimizer.init(gpa, &eng, m.lay, T);
    defer opt.deinit();

    var mx_opt: ?mxfp8.Mxfp8Runner = null;
    defer if (comptime mxfp8.enabled) {
        if (mx_opt) |*r| r.deinit();
    };
    if (use_mxfp8) {
        if (comptime mxfp8.enabled) mx_opt = mxfp8.Mxfp8Runner.init(&eng, m.lay, cfg.B, cfg.C, opt.d_m_f32);
    } else {
        mod.enableRtrl(&eng, cfg.B);
    }
    _ = eng.pinPersistentInL2();

    const d_bst = mod.allocBatchState(&eng, cfg.B);
    var total_bytes: u64 = 0;
    var best_val_bpb: f64 = 1.0e9;
    const mx_ptr: ?*mxfp8.Mxfp8Runner = if (mx_opt != null) &mx_opt.? else null;

    if (!cfg.fresh_state and fileExists(io, load_qs)) {
        const meta = try state.loadContinualState(gpa, io, load_qs, &eng, &mod, &opt, mx_ptr, d_bst, cfg.B, &blender, cfg.new_corpus);
        total_bytes = meta.total_bytes;
        best_val_bpb = meta.best_val_bpb;
        if (meta.restored) {
            std.debug.print("[qhn-train] resumed {s} from {s} (opt_step={d}, bytes={d}, best_val={d:.4})\n", .{
                if (cfg.new_corpus) "Muon moments onto new corpus wave" else "exact continual state", load_qs, mod.opt_step, total_bytes, best_val_bpb,
            });
        }
    }

    const seq_pbs: [2]state.PinnedBuf = .{ try state.PinnedBuf.alloc(gpa, T * @sizeOf(i16)), try state.PinnedBuf.alloc(gpa, T * @sizeOf(i16)) };
    defer for (seq_pbs) |pb| pb.free(gpa);
    const tgt_pbs: [2]state.PinnedBuf = .{ try state.PinnedBuf.alloc(gpa, T * @sizeOf(i32)), try state.PinnedBuf.alloc(gpa, T * @sizeOf(i32)) };
    defer for (tgt_pbs) |pb| pb.free(gpa);
    var slot_ev: [2]qhn.cuda.CUevent = .{ null, null };
    for (&slot_ev) |*ev| qhn.cuda.checkCu(qhn.cuda.cuEventCreate(ev, qhn.cuda.CU_EVENT_DISABLE_TIMING), "ev_slot");
    defer for (slot_ev) |ev| if (ev != null) {
        _ = qhn.cuda.cuEventDestroy_v2(ev);
    };
    var slot_busy: [2]bool = .{ false, false };

    const resets = try gpa.alloc(bool, cfg.B);
    defer gpa.free(resets);
    const probe_buf = try gpa.alloc(f32, eval.probeScratchFloats(m.lay, T));
    defer gpa.free(probe_buf);
    const val_res = if (val_specs) |vs| try gpa.alloc(eval.EvalResult, vs.len) else null;
    defer if (val_res) |vr| gpa.free(vr);

    var ring = state.CheckpointRing.init(gpa, cfg.keep_last);
    defer ring.deinit();
    try ring.seedFromDir(io, cfg.out_dir);

    installSignalHandlers();

    const mcfg = qhn.optim.MuonConfig{ .lr = cfg.lr, .wd = cfg.wd };
    const t_start = std.Io.Clock.awake.now(io).nanoseconds;
    var t_prev = t_start;
    var bytes_since_log: u64 = 0;
    var steps_done: u64 = 0;
    var last_saved_step: u64 = mod.opt_step;

    std.debug.print("[qhn-train] start {s} ({d}xL{d}xM{d}, {d} params, {s}) | B={d} C={d} K={d} | lr={e:.2} wd={d:.3} | domains={d} | out={s}\n", .{
        load_path, m.lay.D, m.lay.L, m.lay.M, m.lay.n_total, @tagName(cfg.precision), cfg.B, cfg.C, cfg.K, cfg.lr, cfg.wd, blender.domains.len, cfg.out_dir,
    });
    if (std.fmt.allocPrint(gpa, "{{\"event\":\"start\",\"D\":{d},\"L\":{d},\"M\":{d},\"params\":{d},\"precision\":\"{s}\",\"B\":{d},\"C\":{d},\"K\":{d},\"lr\":{e:.4},\"wd\":{d:.4},\"opt_step\":{d},\"bytes\":{d},\"domains\":{d}}}\n", .{
        m.lay.D, m.lay.L, m.lay.M, m.lay.n_total, @tagName(cfg.precision), cfg.B, cfg.C, cfg.K, cfg.lr, cfg.wd, mod.opt_step, total_bytes, blender.domains.len,
    })) |sline| {
        defer gpa.free(sline);
        appendMetricsLine(io, metrics_path, sline);
    } else |_| {}

    const savePair = struct {
        fn go(a: std.mem.Allocator, io_h: std.Io, out_dir: []const u8, lat_c: []const u8, lat_q: []const u8, e: *const qhn.gpu.GpuEngine, gm: *const qhn.gpu.GpuModel, cm: *qhn.cpu.CpuModel, o: *const qhn.optim.MuonOptimizer, mxp: ?*const mxfp8.Mxfp8Runner, bst: qhn.cuda.CUdeviceptr, B_u: u32, bl: *const corpus.CorpusBlender, rg: *state.CheckpointRing, tb: u64, bv: f64) ![]u8 {
            e.sync();
            gm.downloadWeights(e, cm.W);
            const step_ckpt = try std.fmt.allocPrint(a, "{s}/step_{d:0>8}.safetensors", .{ out_dir, gm.opt_step });
            errdefer a.free(step_ckpt);
            const step_qs = try std.fmt.allocPrint(a, "{s}/step_{d:0>8}.qstate", .{ out_dir, gm.opt_step });
            defer a.free(step_qs);
            try state.atomicSaveWeights(a, io_h, step_ckpt, cm.lay, gm.opt_step, cm.W);
            try state.saveContinualState(a, io_h, step_qs, e, gm, o, mxp, bst, B_u, bl, tb, bv);
            try state.atomicHardLink(a, io_h, step_ckpt, lat_c);
            try state.atomicHardLink(a, io_h, step_qs, lat_q);
            try rg.recordAndPrune(io_h, step_ckpt);
            return step_ckpt;
        }
    }.go;

    while (true) {
        if (stop_requested.load(.acquire)) {
            std.debug.print("\n[qhn-train] signal received; flushing atomic checkpoint...\n", .{});
            break;
        }
        if (cfg.steps > 0 and steps_done >= cfg.steps) break;
        if (cfg.max_bytes > 0 and total_bytes >= cfg.max_bytes) break;

        const slot: usize = @intCast(steps_done & 1);
        if (slot_busy[slot]) qhn.cuda.checkCu(cuEventSync(slot_ev[slot]), "ev_slot_sync");
        const seq: []i16 = @as([*]i16, @ptrCast(@alignCast(seq_pbs[slot].slice.ptr)))[0..T];
        const tgt: []i32 = @as([*]i32, @ptrCast(@alignCast(tgt_pbs[slot].slice.ptr)))[0..T];

        const step_bytes = try blender.fillStepTiles(cfg.B, cfg.C, cfg.K, seq, tgt, resets);
        for (resets, 0..) |do_rst, bi| {
            if (do_rst) {
                if (use_mxfp8) {
                    if (comptime mxfp8.enabled) mx_opt.?.resetLane(&eng, &mod, d_bst, cfg.B, @intCast(bi));
                } else {
                    mod.resetLane(&eng, d_bst, cfg.B, @intCast(bi));
                }
            }
        }

        steps_done += 1;
        total_bytes += step_bytes;
        bytes_since_log += step_bytes;

        const is_last = (cfg.steps > 0 and steps_done >= cfg.steps) or (cfg.max_bytes > 0 and total_bytes >= cfg.max_bytes);
        const want_log = (steps_done == 1) or (cfg.log_every > 0 and steps_done % cfg.log_every == 0) or is_last;
        const want_val = (val_specs != null) and ((cfg.val_every > 0 and steps_done % cfg.val_every == 0) or is_last);
        const want_save = (cfg.save_every > 0 and steps_done % cfg.save_every == 0);

        const tel = if (use_mxfp8) blk: {
            if (comptime mxfp8.enabled) break :blk mx_opt.?.stepBatchTiles(&eng, &mod, &opt, seq, tgt, d_bst, cfg.B, cfg.C, cfg.K, mcfg, want_log);
            unreachable;
        } else opt.stepBatchTiles(&eng, &mod, seq, tgt, d_bst, cfg.B, cfg.C, cfg.K, mcfg, want_log);
        qhn.cuda.checkCu(qhn.cuda.cuEventRecord(slot_ev[slot], eng.stream), "ev_slot_rec");
        slot_busy[slot] = true;

        if (want_log) {
            const now = std.Io.Clock.awake.now(io).nanoseconds;
            const dt_win = @max(1.0e-6, @as(f64, @floatFromInt(now - t_prev)) / 1.0e9);
            const dt_all = @as(f64, @floatFromInt(now - t_start)) / 1.0e9;
            const kbps = (@as(f64, @floatFromInt(bytes_since_log)) / 1024.0) / dt_win;
            t_prev = now;
            bytes_since_log = 0;

            const pr = eval.probeLive(&eng, &mod, &opt, d_bst, cfg.B, cfg.C, cfg.K, tel.grad_norm, probe_buf);
            std.debug.print("step {d} (opt={d}) | bytes={d} | bpb={d:.4} ema={d:.4} gnorm={d:.4} | {d:.1} kB/s | t={d:.1}s\n", .{
                steps_done, mod.opt_step, total_bytes, tel.step_bpb, tel.ema_bpb, tel.grad_norm, kbps, dt_all,
            });
            var jb: std.ArrayListUnmanaged(u8) = .empty;
            defer jb.deinit(gpa);
            try jb.print(gpa, "{{\"event\":\"train\",\"step\":{d},\"opt_step\":{d},\"bytes\":{d},\"bpb\":{d:.6},\"ema_bpb\":{d:.6},\"gnorm\":{d:.6},\"gnorm_d\":{d:.4},\"gnorm_e\":{d:.4},\"kbps\":{d:.2},\"elapsed_s\":{d:.2},\"eng_uniq\":{d},\"eng_fill\":{d:.5},\"eng_v_rms\":{d:.5},\"ep_hit\":[{d:.4},{d:.4},{d:.4},{d:.4}],\"ep_fill\":{d:.5},\"ep_v_rms\":{d:.5},\"fir_c\":[{d:.4},{d:.4},{d:.4},{d:.4}],\"fir_im\":{d:.4}", .{
                steps_done, mod.opt_step, total_bytes, tel.step_bpb, tel.ema_bpb, tel.grad_norm, pr.gnorm[0], pr.gnorm[1], kbps, dt_all, pr.eng_uniq, pr.eng_fill, pr.eng_v_rms, pr.ep_hit[0], pr.ep_hit[1], pr.ep_hit[2], pr.ep_hit[3], pr.ep_fill, pr.ep_v_rms, pr.fir_c[0], pr.fir_c[1], pr.fir_c[2], pr.fir_c[3], pr.fir_im,
            });
            try jb.print(gpa, ",\"so4_deg\":{d:.3},\"hpost\":{d:.4},\"hpre_ent\":{d:.4},\"mu_1d\":{d:.4},\"q1d_im\":{d:.4},\"al_2d\":{d:.4},\"q2_beta\":{d:.4},\"bout_std\":{d:.4},\"eh_cos\":{d:.5},\"e_rms\":{d:.4},\"wh_rms\":{d:.4},\"st1d_rms\":{d:.4},\"st1d_im\":{d:.4},\"st2d_rms\":{d:.4},\"stq2_rms\":{d:.4},\"q2_eta_rms\":{d:.4},\"q2_fill\":{d:.4},\"bpb_p50\":{d:.4},\"bpb_p90\":{d:.4},\"bpb_p99\":{d:.4},\"bpb_max\":{d:.4},\"tile_gain\":{d:.4}}}\n", .{
                pr.hc[0], pr.hc[1], pr.hc[2], pr.bg[0], pr.bg[1], pr.bg[2], pr.bg[3], pr.bout_std, pr.eh[0], pr.eh[1], pr.eh[2], pr.st[0], pr.st[1], pr.st[2], pr.st[3], pr.st[4], pr.st[5], pr.pct[0], pr.pct[1], pr.pct[2], pr.pct[3], pr.tile_gain,
            });
            appendMetricsLine(io, metrics_path, jb.items);
        }

        if (want_val) {
            eng.sync();
            const mean_val = try eval.evalDomainsGpu(gpa, io, &eng, &mod, val_specs.?, cfg.val_bytes, val_res.?);
            std.debug.print("[val step={d}] mean={d:.4} BPB", .{ mod.opt_step, mean_val });
            for (val_res.?) |vr| std.debug.print(" | {s}={d:.4}", .{ vr.name, vr.bpb });
            if (mean_val < best_val_bpb) {
                best_val_bpb = mean_val;
                mod.downloadWeights(&eng, m.W);
                try state.atomicSaveWeights(gpa, io, best_ckpt, m.lay, mod.opt_step, m.W);
                std.debug.print(" [NEW BEST]", .{});
            }
            std.debug.print("\n", .{});
            var vbuf: std.ArrayListUnmanaged(u8) = .empty;
            defer vbuf.deinit(gpa);
            try vbuf.print(gpa, "{{\"event\":\"val\",\"opt_step\":{d},\"bytes\":{d},\"mean_val_bpb\":{d:.6},\"best_val_bpb\":{d:.6},\"domains\":{{", .{
                mod.opt_step, total_bytes, mean_val, best_val_bpb,
            });
            for (val_res.?, 0..) |vr, vi| {
                if (vi > 0) try vbuf.append(gpa, ',');
                try vbuf.print(gpa, "\"{s}\":{d:.6}", .{ vr.name, vr.bpb });
            }
            try vbuf.appendSlice(gpa, "}}\n");
            appendMetricsLine(io, metrics_path, vbuf.items);
        }

        if (want_save) {
            const step_ckpt = try savePair(gpa, io, cfg.out_dir, latest_ckpt, latest_qs, &eng, &mod, &m, &opt, mx_ptr, d_bst, cfg.B, &blender, &ring, total_bytes, best_val_bpb);
            defer gpa.free(step_ckpt);
            last_saved_step = mod.opt_step;
            std.debug.print("[save] -> {s} (+ .qstate, hardlinked latest)\n", .{step_ckpt});
        }
    }

    // Final durable step-first flush -> atomic hardlink `latest.{safetensors,qstate}` (crash-safe at every instruction).
    eng.sync();
    if (mod.opt_step != last_saved_step) {
        const step_ckpt = try savePair(gpa, io, cfg.out_dir, latest_ckpt, latest_qs, &eng, &mod, &m, &opt, mx_ptr, d_bst, cfg.B, &blender, &ring, total_bytes, best_val_bpb);
        defer gpa.free(step_ckpt);
    }
    std.debug.print("[qhn-train] saved final -> {s} (opt_step={d}, total_bytes={d})\n", .{ latest_ckpt, mod.opt_step, total_bytes });
}
