//! `qhn-train` CLI — production continual pretraining & corpus pipeline for QHN.

const std = @import("std");
const qhn = @import("qhn");
const qt = @import("qhn_train");

fn printUsage() void {
    std.debug.print(
        \\Usage: qhn-train <command> [args]
        \\  pack   <out_prefix> <input...> [--column text] [--min-bytes 64] [--max-bytes 0] [--no-dedup] [--chunk-bytes 0]
        \\  train  <ckpt.safetensors> --data <spec> --out-dir <dir> [--val <spec>] [--steps N] [--max-bytes N]
        \\         [--batch B] [--tile C] [--accum K] [--lr F] [--wd F] [--seed U] [--log-every N]
        \\         [--save-every N] [--val-every N] [--val-bytes N] [--keep-last N] [--precision bf16|mxfp8] [--pack-docs] [--resume] [--fresh-state]
        \\  eval   <ckpt.safetensors> --val <spec> [--val-bytes 131072] [--cpu]
        \\  expand <lo_a> <lo_b> <hi_a> <hi_b> <out.safetensors>
        \\  merge  <out.safetensors> <ckpt0> <ckpt1> [...] [--weights w0,w1,...] [--slerp t]
        \\  info   <path.safetensors | path.qstate | path.idx>
        \\
    , .{});
}

pub fn parseByteSize(s: []const u8) !u64 {
    if (s.len == 0) return error.InvalidSize;
    const last = s[s.len - 1];
    const mult: u64 = switch (last) {
        'K', 'k' => 1024,
        'M', 'm' => 1024 * 1024,
        'G', 'g' => 1024 * 1024 * 1024,
        'T', 't' => 1024 * 1024 * 1024 * 1024,
        else => 1,
    };
    const num_s = if (mult > 1) s[0 .. s.len - 1] else s;
    const n = try std.fmt.parseInt(u64, num_s, 10);
    return n * mult;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.next();
    const cmd = args.next() orelse {
        printUsage();
        return;
    };

    if (std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "--help")) {
        printUsage();
        return;
    } else if (std.mem.eql(u8, cmd, "pack")) {
        const out_prefix = args.next() orelse return error.MissingArgument;
        var inputs: std.ArrayListUnmanaged([]const u8) = .empty;
        defer inputs.deinit(gpa);
        var opts = qt.pack.PackOptions{};
        while (args.next()) |arg| {
            if (std.mem.eql(u8, arg, "--column")) {
                opts.column = args.next() orelse return error.MissingArgument;
            } else if (std.mem.eql(u8, arg, "--min-bytes")) {
                opts.min_bytes = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, arg, "--max-bytes")) {
                opts.max_bytes = try parseByteSize(args.next() orelse return error.MissingArgument);
            } else if (std.mem.eql(u8, arg, "--no-dedup")) {
                opts.dedup = false;
            } else if (std.mem.eql(u8, arg, "--chunk-bytes")) {
                opts.chunk_text_bytes = @intCast(try parseByteSize(args.next() orelse return error.MissingArgument));
            } else if (std.mem.startsWith(u8, arg, "--")) {
                return error.UnknownFlag;
            } else {
                try inputs.append(gpa, arg);
            }
        }
        if (inputs.items.len == 0) return error.MissingArgument;
        var sw = try qt.pack.ShardWriter.init(gpa, io, out_prefix, opts);
        defer sw.deinit();
        for (inputs.items) |inp| {
            if (sw.reached_limit) break;
            std.debug.print("[pack] reading {s}...\n", .{inp});
            try qt.pack.packFile(&sw, inp);
        }
        try sw.flush();
        std.debug.print("[pack] done -> {s}.bin + {s}.idx | docs={d} bytes={d} skipped(short={d}, utf8={d}, dup={d})\n", .{
            out_prefix, out_prefix, sw.stats.docs_written, sw.stats.bytes_written,
            sw.stats.docs_skipped_short, sw.stats.docs_skipped_utf8, sw.stats.docs_skipped_dup,
        });
    } else if (std.mem.eql(u8, cmd, "train")) {
        const ckpt_path = args.next() orelse return error.MissingArgument;
        var data_spec: ?[]const u8 = null;
        var out_dir: ?[]const u8 = null;
        var cfg = qt.loop.TrainConfig{ .ckpt_path = ckpt_path, .data_spec = "", .out_dir = "" };
        while (args.next()) |flag| {
            if (std.mem.eql(u8, flag, "--data")) {
                data_spec = args.next() orelse return error.MissingArgument;
            } else if (std.mem.eql(u8, flag, "--val")) {
                cfg.val_spec = args.next() orelse return error.MissingArgument;
            } else if (std.mem.eql(u8, flag, "--out-dir")) {
                out_dir = args.next() orelse return error.MissingArgument;
            } else if (std.mem.eql(u8, flag, "--steps")) {
                cfg.steps = try std.fmt.parseInt(u64, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--max-bytes")) {
                cfg.max_bytes = try parseByteSize(args.next() orelse return error.MissingArgument);
            } else if (std.mem.eql(u8, flag, "--batch")) {
                cfg.B = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--tile")) {
                cfg.C = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--accum")) {
                cfg.K = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--lr")) {
                cfg.lr = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgument);
            } else if (std.mem.eql(u8, flag, "--wd")) {
                cfg.wd = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArgument);
            } else if (std.mem.eql(u8, flag, "--seed")) {
                cfg.seed = try std.fmt.parseInt(u64, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--log-every")) {
                cfg.log_every = try std.fmt.parseInt(u64, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--save-every")) {
                cfg.save_every = try std.fmt.parseInt(u64, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--val-every")) {
                cfg.val_every = try std.fmt.parseInt(u64, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--val-bytes")) {
                cfg.val_bytes = @intCast(try parseByteSize(args.next() orelse return error.MissingArgument));
            } else if (std.mem.eql(u8, flag, "--keep-last")) {
                cfg.keep_last = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArgument, 10);
            } else if (std.mem.eql(u8, flag, "--precision")) {
                const p_s = args.next() orelse return error.MissingArgument;
                if (std.mem.eql(u8, p_s, "bf16")) {
                    cfg.precision = .bf16;
                } else if (std.mem.eql(u8, p_s, "mxfp8")) {
                    cfg.precision = .mxfp8;
                } else return error.InvalidPrecision;
            } else if (std.mem.eql(u8, flag, "--pack-docs")) {
                cfg.reset_on_doc = false;
            } else if (std.mem.eql(u8, flag, "--resume")) {
                cfg.resume_latest = true;
            } else if (std.mem.eql(u8, flag, "--fresh-state")) {
                cfg.fresh_state = true;
            } else return error.UnknownFlag;
        }
        cfg.data_spec = data_spec orelse return error.MissingDataSpec;
        cfg.out_dir = out_dir orelse return error.MissingOutDir;
        try qt.loop.runTrain(gpa, io, cfg);
    } else if (std.mem.eql(u8, cmd, "eval")) {
        const ckpt_path = args.next() orelse return error.MissingArgument;
        var val_spec: ?[]const u8 = null;
        var val_bytes: usize = 131072;
        var force_cpu = !qhn.build_options.enable_cuda;
        while (args.next()) |flag| {
            if (std.mem.eql(u8, flag, "--val")) {
                val_spec = args.next() orelse return error.MissingArgument;
            } else if (std.mem.eql(u8, flag, "--val-bytes")) {
                val_bytes = @intCast(try parseByteSize(args.next() orelse return error.MissingArgument));
            } else if (std.mem.eql(u8, flag, "--cpu")) {
                force_cpu = true;
            } else return error.UnknownFlag;
        }
        const specs = try qt.corpus.parseDomainSpecs(gpa, val_spec orelse return error.MissingValSpec);
        defer gpa.free(specs);
        const results = try gpa.alloc(qt.eval.EvalResult, specs.len);
        defer gpa.free(results);

        var m = try qhn.cpu.CpuModel.loadCkpt(gpa, io, ckpt_path, true);
        defer m.deinit(gpa);
        const mean = if (force_cpu)
            try qt.eval.evalDomainsCpu(gpa, io, &m, specs, val_bytes, results)
        else blk: {
            if (!qhn.build_options.enable_cuda) return error.CudaDisabled;
            var eng = qhn.gpu.GpuEngine.init(
                qhn.gpu.estimatePermBytes(m.lay, 1, 2),
                qhn.gpu.estimateWorkBytes(m.lay, 1, qhn.gpu.C_CHUNK, false),
            );
            defer eng.deinit();
            const gmod = qhn.gpu.GpuModel.initFromCpu(&eng, &m);
            break :blk try qt.eval.evalDomainsGpu(gpa, io, &eng, &gmod, specs, val_bytes, results);
        };
        std.debug.print("eval {s} ({s}) | mean={d:.6} BPB\n", .{ ckpt_path, if (force_cpu) "cpu" else "gpu", mean });
        for (results) |r| std.debug.print("  {s}: {d:.6} BPB ({d} B)\n", .{ r.name, r.bpb, r.bytes });
    } else if (std.mem.eql(u8, cmd, "expand")) {
        const p_la = args.next() orelse return error.MissingArgument;
        const p_lb = args.next() orelse return error.MissingArgument;
        const p_ha = args.next() orelse return error.MissingArgument;
        const p_hb = args.next() orelse return error.MissingArgument;
        const out_path = args.next() orelse return error.MissingArgument;
        var la = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_la, true);
        defer la.deinit(gpa);
        var lb = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_lb, true);
        defer lb.deinit(gpa);
        var ha = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_ha, true);
        defer ha.deinit(gpa);
        var hb = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_hb, true);
        defer hb.deinit(gpa);
        var dst = try qhn.expand.expandBlockDiagVH(gpa, &la, &lb, &ha, &hb);
        defer dst.deinit(gpa);
        try qt.state.atomicSaveWeights(gpa, io, out_path, dst.lay, dst.opt_step, dst.W);
        std.debug.print("expand 4:1 -> {s} ({d}xL{d}xM{d}, {d} params)\n", .{ out_path, dst.lay.D, dst.lay.L, dst.lay.M, dst.lay.n_total });
    } else if (std.mem.eql(u8, cmd, "merge")) {
        const out_path = args.next() orelse return error.MissingArgument;
        var paths: std.ArrayListUnmanaged([]const u8) = .empty;
        defer paths.deinit(gpa);
        var w_str: ?[]const u8 = null;
        var slerp_t: ?f64 = null;
        while (args.next()) |arg| {
            if (std.mem.eql(u8, arg, "--weights")) {
                w_str = args.next() orelse return error.MissingArgument;
            } else if (std.mem.eql(u8, arg, "--slerp")) {
                slerp_t = try std.fmt.parseFloat(f64, args.next() orelse return error.MissingArgument);
            } else if (std.mem.startsWith(u8, arg, "--")) {
                return error.UnknownFlag;
            } else {
                try paths.append(gpa, arg);
            }
        }
        if (paths.items.len < 2) return error.NeedAtLeastTwoCheckpoints;
        const models = try gpa.alloc(qhn.cpu.CpuModel, paths.items.len);
        var loaded: usize = 0;
        defer {
            for (models[0..loaded]) |*m| m.deinit(gpa);
            gpa.free(models);
        }
        for (paths.items, 0..) |p, i| {
            models[i] = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p, true);
            loaded += 1;
        }
        var dst = try qhn.cpu.CpuModel.initRandom(gpa, models[0].lay.D, models[0].lay.L, models[0].lay.M, 0);
        defer dst.deinit(gpa);
        if (slerp_t) |t| {
            if (models.len != 2) return error.SlerpRequiresTwoCheckpoints;
            try qt.eval.mergeSlerp(&models[0], &models[1], t, &dst);
            std.debug.print("merge slerp(t={d:.3}) -> {s} (opt_step={d})\n", .{ t, out_path, dst.opt_step });
        } else {
            const ws = try gpa.alloc(f64, models.len);
            defer gpa.free(ws);
            @memset(ws, 1.0);
            if (w_str) |s| {
                var it = std.mem.splitScalar(u8, s, ',');
                var wi: usize = 0;
                while (it.next()) |tok| : (wi += 1) {
                    if (wi >= ws.len) return error.WeightCountMismatch;
                    ws[wi] = try std.fmt.parseFloat(f64, tok);
                }
                if (wi != ws.len) return error.WeightCountMismatch;
            }
            try qt.eval.mergeLinear(models, ws, &dst);
            std.debug.print("merge linear({d} ckpts) -> {s} (opt_step={d})\n", .{ models.len, out_path, dst.opt_step });
        }
        try qt.state.atomicSaveWeights(gpa, io, out_path, dst.lay, dst.opt_step, dst.W);
    } else if (std.mem.eql(u8, cmd, "info")) {
        const path = args.next() orelse return error.MissingArgument;
        if (std.mem.endsWith(u8, path, ".qstate")) {
            const hdr = try qt.state.readQStateHeader(io, path);
            std.debug.print("qstate={s} v={d} {d}xL{d}xM{d} B={d} lanes={d} rtrl={d} opt_step={d} bytes={d} best_val={d:.4}\n", .{
                path, hdr.version, hdr.D, hdr.L, hdr.M, hdr.B, hdr.n_lanes, hdr.has_rtrl, hdr.opt_step, hdr.total_bytes, hdr.best_val_bpb,
            });
        } else if (std.mem.endsWith(u8, path, ".idx")) {
            const f = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer f.close(io);
            const sz = (try f.stat(io)).size;
            var magic: [8]u8 = undefined;
            _ = try f.readPositionalAll(io, &magic, 0);
            if (!std.mem.eql(u8, &magic, &qt.pack.IDX_MAGIC) or sz < 16) return error.InvalidIndex;
            const n_docs = (sz - 8) / 8 - 1;
            var last_b: [8]u8 = undefined;
            _ = try f.readPositionalAll(io, &last_b, sz - 8);
            const total_b = std.mem.readInt(u64, &last_b, .little);
            std.debug.print("idx={s} docs={d} total_bytes={d}\n", .{ path, n_docs, total_b });
        } else {
            const hdr = try qhn.ckpt.readHeader(gpa, io, path);
            const lay = try qhn.ckpt.Layout.fromHeader(hdr);
            std.debug.print("ckpt={s} {d}xL{d}xM{d} params={d} opt_step={d}\n", .{ path, lay.D, lay.L, lay.M, lay.n_total, hdr.opt_step });
        }
    } else {
        printUsage();
        return error.UnknownCommand;
    }
}
