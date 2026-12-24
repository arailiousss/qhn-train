//! `qhn-train` — Production Continual Pretraining & Corpus Pipeline for QHN.

const std = @import("std");
pub const qhn = @import("qhn");
pub const pack = @import("pack.zig");
pub const corpus = @import("corpus.zig");
pub const state = @import("state.zig");
pub const eval = @import("eval.zig");
pub const mxfp8 = @import("mxfp8.zig");
pub const loop = @import("loop.zig");

test "Snappy block decompression (literals + overlapping back-copy)" {
    const gpa = std.testing.allocator;
    // Uncompressed len = 10 ("abcabcabca"): lit 3 "abc" (tag = 2<<2 = 8), copy len 7 off 3 (tag = (3<<2)|1 = 13, off=3)
    const snappy = [_]u8{ 10, 8, 'a', 'b', 'c', 13, 3 };
    const out = try pack.decompressSnappy(gpa, &snappy);
    defer gpa.free(out);
    try std.testing.expectEqualStrings("abcabcabca", out);
}

test "Pure-Zig JSONL packer + UTF-8 filter + Wyhash dedup + multi-domain CorpusBlender" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    const jsonl_path = try std.fmt.allocPrint(gpa, "{s}/sample.jsonl", .{dir_path});
    defer gpa.free(jsonl_path);
    {
        const f = try std.Io.Dir.cwd().createFile(io, jsonl_path, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\{"meta": {"url": "https://example.com", "tags": [1, 2, 3]}, "text": "short"}
            \\{"id": 1, "nested": {"k": "v"}, "text": "Quaternion Householder networks operate natively over the non-commutative division ring H with exact Cayley contraction."}
            \\{"text": "Quaternion Householder networks operate natively over the non-commutative division ring H with exact Cayley contraction.", "score": 0.99}
            \\{"text": "Second unique clean document with escaped\nnewlines and math: (1 - g^2)/(1 + g^2) <= 1 for all real g."}
            \\
        );
    }

    const prefix = try std.fmt.allocPrint(gpa, "{s}/shard0", .{dir_path});
    defer gpa.free(prefix);
    {
        var sw = try pack.ShardWriter.init(gpa, io, prefix, .{ .min_bytes = 20, .dedup = true });
        defer sw.deinit();
        try pack.packFile(&sw, jsonl_path);
        try sw.flush();
        try std.testing.expectEqual(@as(u64, 2), sw.stats.docs_written);
        try std.testing.expectEqual(@as(u64, 1), sw.stats.docs_skipped_short);
        try std.testing.expectEqual(@as(u64, 1), sw.stats.docs_skipped_dup);
    }

    const bin_path = try std.fmt.allocPrint(gpa, "{s}.bin", .{prefix});
    defer gpa.free(bin_path);
    const spec_str = try std.fmt.allocPrint(gpa, "web:0.7:{s},math:0.3:{s}", .{ bin_path, bin_path });
    defer gpa.free(spec_str);
    const specs = try corpus.parseDomainSpecs(gpa, spec_str);
    defer gpa.free(specs);
    try std.testing.expectEqual(@as(usize, 2), specs.len);

    var blender = try corpus.CorpusBlender.init(gpa, io, specs, 2, 42, 32, true);
    defer blender.deinit();
    var seq: [64]i16 = undefined;
    var tgt: [64]i32 = undefined;
    var rst: [2]bool = undefined;
    const active = try blender.fillStepTiles(2, 32, 1, &seq, &tgt, &rst);
    try std.testing.expect(active > 0 and active <= 64);
    try std.testing.expect(seq[0] >= 0 and tgt[0] >= 0);
}

test "Pure-Zig synthetic Apache Parquet reader (Thrift Compact + PLAIN + Snappy)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    const pq_path = try std.fmt.allocPrint(gpa, "{s}/mini.parquet", .{dir_path});
    defer gpa.free(pq_path);

    // Synthesize a valid minimal Apache Parquet file with 2 PLAIN BYTE_ARRAY strings (REQUIRED, UNCOMPRESSED).
    const doc1 = "Clean Nemotron synthetic parquet document one for testing pure Zig decoding.";
    const doc2 = "Clean Nemotron synthetic parquet document two verifying exact UTF-8 extraction.";
    var page_payload: std.ArrayListUnmanaged(u8) = .empty;
    defer page_payload.deinit(gpa);
    for ([_][]const u8{ doc1, doc2 }) |d| {
        var lb: [4]u8 = undefined;
        std.mem.writeInt(u32, &lb, @intCast(d.len), .little);
        try page_payload.appendSlice(gpa, &lb);
        try page_payload.appendSlice(gpa, d);
    }

    const W = struct {
        fn u(b: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, v_in: u64) !void {
            var v = v_in;
            while (true) {
                var c: u8 = @intCast(v & 0x7f);
                v >>= 7;
                if (v != 0) c |= 0x80;
                try b.append(a, c);
                if (v == 0) break;
            }
        }
        fn zi(b: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, tag: u8, v: i64) !void {
            try b.append(a, tag);
            try u(b, a, @bitCast((v << 1) ^ (v >> 63)));
        }
        fn str(b: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, tag: u8, s: []const u8) !void {
            try b.append(a, tag);
            try u(b, a, s.len);
            try b.appendSlice(a, s);
        }
    };

    var file_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer file_buf.deinit(gpa);
    try file_buf.appendSlice(gpa, "PAR1");

    const page_off: i64 = @intCast(file_buf.items.len);
    const plen: i64 = @intCast(page_payload.items.len);
    try W.zi(&file_buf, gpa, 0x15, 0);
    try W.zi(&file_buf, gpa, 0x15, plen);
    try W.zi(&file_buf, gpa, 0x15, plen);
    try file_buf.append(gpa, 0x2c); // DataPageHeader
    try W.zi(&file_buf, gpa, 0x15, 2);
    try W.zi(&file_buf, gpa, 0x15, 0);
    try file_buf.appendSlice(gpa, &.{ 0x00, 0x00 });
    try file_buf.appendSlice(gpa, page_payload.items);
    const total_chunk_sz: i64 = @as(i64, @intCast(file_buf.items.len)) - page_off;

    const foot_start = file_buf.items.len;
    try file_buf.appendSlice(gpa, &.{ 0x29, 0x2c }); // field 2: schema[2]
    try W.str(&file_buf, gpa, 0x48, "root");
    try W.zi(&file_buf, gpa, 0x15, 1);
    try file_buf.append(gpa, 0x00);
    try W.zi(&file_buf, gpa, 0x35, 0);
    try W.str(&file_buf, gpa, 0x18, "text");
    try file_buf.append(gpa, 0x00);
    try file_buf.appendSlice(gpa, &.{ 0x29, 0x1c, 0x19, 0x1c, 0x3c }); // row_groups[1].columns[1].meta_data
    try W.zi(&file_buf, gpa, 0x15, 6); // BYTE_ARRAY
    try file_buf.append(gpa, 0x29);
    try W.str(&file_buf, gpa, 0x18, "text");
    try W.zi(&file_buf, gpa, 0x15, 0);
    try W.zi(&file_buf, gpa, 0x16, 2);
    try W.zi(&file_buf, gpa, 0x26, total_chunk_sz);
    try W.zi(&file_buf, gpa, 0x26, page_off);
    try file_buf.appendSlice(gpa, &.{ 0x00, 0x00, 0x00, 0x00 });

    var flb: [4]u8 = undefined;
    std.mem.writeInt(u32, &flb, @intCast(file_buf.items.len - foot_start), .little);
    try file_buf.appendSlice(gpa, &flb);
    try file_buf.appendSlice(gpa, "PAR1");

    {
        const f = try std.Io.Dir.cwd().createFile(io, pq_path, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io, file_buf.items);
    }

    const prefix = try std.fmt.allocPrint(gpa, "{s}/pq_out", .{dir_path});
    defer gpa.free(prefix);
    var sw = try pack.ShardWriter.init(gpa, io, prefix, .{ .min_bytes = 10 });
    defer sw.deinit();
    try pack.packFile(&sw, pq_path);
    try sw.flush();
    try std.testing.expectEqual(@as(u64, 2), sw.stats.docs_written);
    try std.testing.expectEqual(@as(u64, doc1.len + doc2.len), sw.stats.bytes_written);
}

test "Atomic checkpoint save, Linear merge, and SLERP merge" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    var a = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 8, 1);
    defer a.deinit(gpa);
    var b = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 8, 2);
    defer b.deinit(gpa);
    var dst = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 8, 0);
    defer dst.deinit(gpa);

    try eval.mergeLinear(&.{ a, b }, &.{ 0.25, 0.75 }, &dst);
    try std.testing.expectApproxEqAbs(0.25 * a.W[0] + 0.75 * b.W[0], dst.W[0], 1.0e-5);

    try eval.mergeSlerp(&a, &b, 0.5, &dst);
    try std.testing.expect(std.math.isFinite(dst.W[0]));

    const ckpt_p = try std.fmt.allocPrint(gpa, "{s}/step_00000042.safetensors", .{dir_path});
    defer gpa.free(ckpt_p);
    const link_p = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{dir_path});
    defer gpa.free(link_p);
    try state.atomicSaveWeights(gpa, io, ckpt_p, dst.lay, 42, dst.W);
    try state.atomicHardLink(gpa, io, ckpt_p, link_p);
    var ring = state.CheckpointRing.init(gpa, 1);
    defer ring.deinit();
    try ring.seedFromDir(io, dir_path);
    try std.testing.expectEqual(@as(usize, 1), ring.paths.items.len);
    std.Io.Dir.cwd().deleteFile(io, ckpt_p) catch {};
    var loaded = try qhn.cpu.CpuModel.loadCkpt(gpa, io, link_p, true);
    defer loaded.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 42), loaded.opt_step);
    try std.testing.expectEqualSlices(f32, dst.W, loaded.W);
}

test "GPU continual .qstate exact save/resume parity" {
    if (!qhn.build_options.enable_cuda) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    const unit = "Quaternion Householder Network continual learning resume invariance test corpus! ";
    var txt_buf: [unit.len * 16]u8 = undefined;
    for (0..16) |i| @memcpy(txt_buf[i * unit.len ..][0..unit.len], unit);
    const txt = &txt_buf;
    const data_p = try std.fmt.allocPrint(gpa, "{s}/tiny.txt", .{dir_path});
    defer gpa.free(data_p);
    {
        const f = try std.Io.Dir.cwd().createFile(io, data_p, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io, txt);
    }

    var base = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 8, 77);
    defer base.deinit(gpa);
    const ckpt_p = try std.fmt.allocPrint(gpa, "{s}/base.safetensors", .{dir_path});
    defer gpa.free(ckpt_p);
    try state.atomicSaveWeights(gpa, io, ckpt_p, base.lay, 0, base.W);

    const dir_cont = try std.fmt.allocPrint(gpa, "{s}/cont", .{dir_path});
    defer gpa.free(dir_cont);
    const dir_split = try std.fmt.allocPrint(gpa, "{s}/split", .{dir_path});
    defer gpa.free(dir_split);
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_cont, .steps = 4, .B = 2, .C = 32, .K = 1, .seed = 99, .log_every = 100, .save_every = 100 });
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_split, .steps = 2, .B = 2, .C = 32, .K = 1, .seed = 99, .log_every = 100, .save_every = 100 });
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_split, .steps = 2, .B = 2, .C = 32, .K = 1, .seed = 99, .log_every = 100, .save_every = 100, .resume_latest = true });

    const p_cont = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{dir_cont});
    defer gpa.free(p_cont);
    const p_split = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{dir_split});
    defer gpa.free(p_split);
    var m_cont = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_cont, true);
    defer m_cont.deinit(gpa);
    var m_split = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_split, true);
    defer m_split.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 4), m_cont.opt_step);
    try std.testing.expectEqual(@as(u64, 4), m_split.opt_step);
    var max_diff: f32 = 0.0;
    for (m_cont.W, m_split.W) |a, b| max_diff = @max(max_diff, @abs(a - b));
    try std.testing.expect(max_diff < 1.0e-5);
}

test "GPU Blackwell MXFP8 exact .qstate resume parity and BF16 step equivalence" {
    if (!mxfp8.enabled) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    const unit = "Blackwell MXFP8 E4M3 UE8M0 Quaternion Householder continual resume parity test! ";
    var txt_buf: [unit.len * 16]u8 = undefined;
    for (0..16) |i| @memcpy(txt_buf[i * unit.len ..][0..unit.len], unit);
    const data_p = try std.fmt.allocPrint(gpa, "{s}/mx.txt", .{dir_path});
    defer gpa.free(data_p);
    {
        const f = try std.Io.Dir.cwd().createFile(io, data_p, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io, &txt_buf);
    }

    var base = try qhn.cpu.CpuModel.initRandom(gpa, 512, 4, 256, 123);
    defer base.deinit(gpa);
    const ckpt_p = try std.fmt.allocPrint(gpa, "{s}/base.safetensors", .{dir_path});
    defer gpa.free(ckpt_p);
    try state.atomicSaveWeights(gpa, io, ckpt_p, base.lay, 0, base.W);

    const dir_bf16 = try std.fmt.allocPrint(gpa, "{s}/bf16", .{dir_path});
    defer gpa.free(dir_bf16);
    const dir_mx_c = try std.fmt.allocPrint(gpa, "{s}/mx_cont", .{dir_path});
    defer gpa.free(dir_mx_c);
    const dir_mx_s = try std.fmt.allocPrint(gpa, "{s}/mx_split", .{dir_path});
    defer gpa.free(dir_mx_s);
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_bf16, .steps = 4, .B = 2, .C = 64, .K = 1, .seed = 55, .log_every = 100, .save_every = 100, .precision = .bf16 });
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_mx_c, .steps = 4, .B = 2, .C = 64, .K = 1, .seed = 55, .log_every = 100, .save_every = 100, .precision = .mxfp8 });
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_mx_s, .steps = 2, .B = 2, .C = 64, .K = 1, .seed = 55, .log_every = 100, .save_every = 100, .precision = .mxfp8 });
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_mx_s, .steps = 2, .B = 2, .C = 64, .K = 1, .seed = 55, .log_every = 100, .save_every = 100, .precision = .mxfp8, .resume_latest = true });

    const p_bf = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{dir_bf16});
    defer gpa.free(p_bf);
    const p_mc = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{dir_mx_c});
    defer gpa.free(p_mc);
    const p_ms = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{dir_mx_s});
    defer gpa.free(p_ms);
    var m_bf = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_bf, true);
    defer m_bf.deinit(gpa);
    var m_mc = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_mc, true);
    defer m_mc.deinit(gpa);
    var m_ms = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_ms, true);
    defer m_ms.deinit(gpa);

    var max_resume_diff: f32 = 0.0;
    for (m_mc.W, m_ms.W) |a, b| max_resume_diff = @max(max_resume_diff, @abs(a - b));
    try std.testing.expect(max_resume_diff < 1.0e-5);
    var dot: f64 = 0.0;
    var n1: f64 = 0.0;
    var n2: f64 = 0.0;
    for (base.W, m_bf.W, m_mc.W) |w0, wb, wm| {
        const db: f64 = wb - w0;
        const dm: f64 = wm - w0;
        dot += db * dm;
        n1 += db * db;
        n2 += dm * dm;
    }
    const cos_upd = dot / (@sqrt(n1) * @sqrt(n2) + 1.0e-12);
    std.debug.print("[mxfp8 test] resume_max_diff={e:.2} 4step_update_cos={d:.5}\n", .{ max_resume_diff, cos_upd });
    try std.testing.expect(cos_upd > 0.90);
}

test "GPU crash-safe resume recovers from split-brain latest and rejects mismatched corpus or batch" {
    if (!qhn.build_options.enable_cuda) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    const unit = "Crash-safe power-loss split-brain recovery and corpus fingerprint verification! ";
    var txt_buf: [unit.len * 16]u8 = undefined;
    for (0..16) |i| @memcpy(txt_buf[i * unit.len ..][0..unit.len], unit);
    const data_a = try std.fmt.allocPrint(gpa, "{s}/a.txt", .{dir_path});
    defer gpa.free(data_a);
    const data_b = try std.fmt.allocPrint(gpa, "{s}/b.txt", .{dir_path});
    defer gpa.free(data_b);
    for ([_][]const u8{ data_a, data_b }, [_]usize{ txt_buf.len, txt_buf.len - 17 }) |p, n| {
        const f = try std.Io.Dir.cwd().createFile(io, p, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io, txt_buf[0..n]);
    }

    var base = try qhn.cpu.CpuModel.initRandom(gpa, 32, 4, 8, 88);
    defer base.deinit(gpa);
    const ckpt_p = try std.fmt.allocPrint(gpa, "{s}/base.safetensors", .{dir_path});
    defer gpa.free(ckpt_p);
    try state.atomicSaveWeights(gpa, io, ckpt_p, base.lay, 0, base.W);

    const dir_ref = try std.fmt.allocPrint(gpa, "{s}/ref", .{dir_path});
    defer gpa.free(dir_ref);
    const dir_crash = try std.fmt.allocPrint(gpa, "{s}/crash", .{dir_path});
    defer gpa.free(dir_crash);

    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_a, .out_dir = dir_ref, .steps = 4, .B = 2, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 2 });
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_a, .out_dir = dir_crash, .steps = 2, .B = 2, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 1 });

    // Simulate power loss mid-hardlink: `latest.safetensors` points to step 2 while `latest.qstate` is still at step 1 (split-brain!).
    const step1_qs = try std.fmt.allocPrint(gpa, "{s}/step_00000001.qstate", .{dir_crash});
    defer gpa.free(step1_qs);
    const lat_qs = try std.fmt.allocPrint(gpa, "{s}/latest.qstate", .{dir_crash});
    defer gpa.free(lat_qs);
    try state.atomicHardLink(gpa, io, step1_qs, lat_qs);

    // 1. Mismatched corpus or batch must fail loudly instead of silently resetting state.
    try std.testing.expectError(error.QStateCorpusMismatch, loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_b, .out_dir = dir_crash, .steps = 2, .B = 2, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 2, .resume_latest = true }));
    try std.testing.expectError(error.QStateMismatch, loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_a, .out_dir = dir_crash, .steps = 2, .B = 4, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 2, .resume_latest = true }));

    // 2. Resuming with matching corpus auto-recovers intact `step_00000002` pair and finishes bit-identically to uninterrupted 4-step ref!
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_a, .out_dir = dir_crash, .steps = 2, .B = 2, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 2, .resume_latest = true });

    const p_ref = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{dir_ref});
    defer gpa.free(p_ref);
    const p_cr = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{dir_crash});
    defer gpa.free(p_cr);
    var m_ref = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_ref, true);
    defer m_ref.deinit(gpa);
    var m_cr = try qhn.cpu.CpuModel.loadCkpt(gpa, io, p_cr, true);
    defer m_cr.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 4), m_cr.opt_step);
    var max_diff: f32 = 0.0;
    for (m_ref.W, m_cr.W) |a, b| max_diff = @max(max_diff, @abs(a - b));
    try std.testing.expectEqual(@as(f32, 0.0), max_diff);

    // 3. Wave transition (`--new-corpus`): swaps to `data_b` while preserving opt_step, total_bytes, and Muon moments!
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_b, .out_dir = dir_crash, .steps = 2, .B = 4, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 2, .resume_latest = true, .new_corpus = true });
    const qs_wave = try state.qstatePathAlloc(gpa, p_cr);
    defer gpa.free(qs_wave);
    const wh = try state.readQStateHeader(io, qs_wave);
    try std.testing.expectEqual(@as(u64, 6), wh.opt_step);
    try std.testing.expectEqual(@as(u32, 4), wh.B);
    try std.testing.expectEqual(@as(u64, 256 + 2 * 4 * 32), wh.total_bytes);
}
