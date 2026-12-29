//! `qhn-train` — Production Continual Pretraining & Corpus Pipeline for QHN.

const std = @import("std");
pub const qhn = @import("qhn");
pub const pack = @import("pack.zig");
pub const corpus = @import("corpus.zig");
pub const state = @import("state.zig");
pub const eval = @import("eval.zig");
pub const mxfp8 = @import("mxfp8.zig");
pub const loop = @import("loop.zig");

fn writeFileAll(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, bytes);
}

fn writeRepeatText(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, unit: []const u8, trim: usize) ![]u8 {
    const p = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, name });
    errdefer gpa.free(p);
    const buf = try gpa.alloc(u8, unit.len * 16);
    defer gpa.free(buf);
    for (0..16) |i| @memcpy(buf[i * unit.len ..][0..unit.len], unit);
    try writeFileAll(io, p, buf[0 .. buf.len - trim]);
    return p;
}

fn loadLatest(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !qhn.cpu.CpuModel {
    const p = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{dir});
    defer gpa.free(p);
    return qhn.cpu.CpuModel.loadCkpt(gpa, io, p, true);
}

fn maxWeightDiff(a: []const f32, b: []const f32) f32 {
    var d: f32 = 0.0;
    for (a, b) |x, y| d = @max(d, @abs(x - y));
    return d;
}

test "Snappy block decompression (literals + overlapping back-copy)" {
    const out = try pack.decompressSnappy(std.testing.allocator, &[_]u8{ 10, 8, 'a', 'b', 'c', 13, 3 });
    defer std.testing.allocator.free(out);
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
    try writeFileAll(io, jsonl_path,
        \\{"meta": {"url": "https://example.com", "tags": [1, 2, 3]}, "text": "short"}
        \\{"id": 1, "nested": {"k": "v"}, "text": "Quaternion Householder networks operate natively over the non-commutative division ring H with exact Cayley contraction."}
        \\{"text": "Quaternion Householder networks operate natively over the non-commutative division ring H with exact Cayley contraction.", "score": 0.99}
        \\{"text": "Second unique clean document with escaped\nnewlines and math: (1 - g^2)/(1 + g^2) <= 1 for all real g."}
        \\
    );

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

    const spec_str = try std.fmt.allocPrint(gpa, "web:0.7:{s}.bin,math:0.3:{s}.bin", .{ prefix, prefix });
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
    try std.testing.expect(active > 0 and active <= 64 and seq[0] >= 0 and tgt[0] >= 0);
}

test "Pure-Zig synthetic Apache Parquet reader (Thrift Compact + PLAIN + Snappy)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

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
    try file_buf.append(gpa, 0x2c);
    try W.zi(&file_buf, gpa, 0x15, 2);
    try W.zi(&file_buf, gpa, 0x15, 0);
    try file_buf.appendSlice(gpa, &.{ 0x00, 0x00 });
    try file_buf.appendSlice(gpa, page_payload.items);
    const total_chunk_sz: i64 = @as(i64, @intCast(file_buf.items.len)) - page_off;

    const foot_start = file_buf.items.len;
    try file_buf.appendSlice(gpa, &.{ 0x29, 0x2c });
    try W.str(&file_buf, gpa, 0x48, "root");
    try W.zi(&file_buf, gpa, 0x15, 1);
    try file_buf.append(gpa, 0x00);
    try W.zi(&file_buf, gpa, 0x35, 0);
    try W.str(&file_buf, gpa, 0x18, "text");
    try file_buf.append(gpa, 0x00);
    try file_buf.appendSlice(gpa, &.{ 0x29, 0x1c, 0x19, 0x1c, 0x3c });
    try W.zi(&file_buf, gpa, 0x15, 6);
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

    const pq_path = try std.fmt.allocPrint(gpa, "{s}/mini.parquet", .{dir_path});
    defer gpa.free(pq_path);
    try writeFileAll(io, pq_path, file_buf.items);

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

    const data_p = try writeRepeatText(gpa, io, dir_path, "tiny.txt", "Quaternion Householder Network continual learning resume invariance test corpus! ", 0);
    defer gpa.free(data_p);
    var base = try qhn.cpu.CpuModel.initRandom(gpa, 64, 4, 16, 77);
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

    var m_cont = try loadLatest(gpa, io, dir_cont);
    defer m_cont.deinit(gpa);
    var m_split = try loadLatest(gpa, io, dir_split);
    defer m_split.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 4), m_cont.opt_step);
    try std.testing.expectEqual(@as(u64, 4), m_split.opt_step);
    try std.testing.expect(maxWeightDiff(m_cont.W, m_split.W) < 1.0e-5);
}

test "GPU Blackwell MXFP8 exact .qstate resume parity and BF16 step equivalence" {
    if (!mxfp8.enabled) return;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    const data_p = try writeRepeatText(gpa, io, dir_path, "mx.txt", "Blackwell MXFP8 E4M3 UE8M0 Quaternion Householder continual resume parity test! ", 0);
    defer gpa.free(data_p);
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
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_bf16, .steps = 4, .B = 2, .C = 64, .K = 2, .seed = 55, .log_every = 100, .save_every = 100, .precision = .bf16 });
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_mx_c, .steps = 4, .B = 2, .C = 64, .K = 2, .seed = 55, .log_every = 100, .save_every = 100, .precision = .mxfp8 });
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_mx_s, .steps = 2, .B = 2, .C = 64, .K = 2, .seed = 55, .log_every = 100, .save_every = 100, .precision = .mxfp8 });
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_p, .out_dir = dir_mx_s, .steps = 2, .B = 2, .C = 64, .K = 2, .seed = 55, .log_every = 100, .save_every = 100, .precision = .mxfp8, .resume_latest = true });

    var m_bf = try loadLatest(gpa, io, dir_bf16);
    defer m_bf.deinit(gpa);
    var m_mc = try loadLatest(gpa, io, dir_mx_c);
    defer m_mc.deinit(gpa);
    var m_ms = try loadLatest(gpa, io, dir_mx_s);
    defer m_ms.deinit(gpa);

    const max_resume_diff = maxWeightDiff(m_mc.W, m_ms.W);
    var acc: [6]f64 = .{ 0, 0, 0, 0, 0, 0 };
    for (base.W, m_bf.W, m_mc.W, m_ms.W) |w0, wb, wm, ws| {
        const db: f64 = wb - w0;
        const dm: f64 = wm - w0;
        const ds: f64 = ws - w0;
        acc[0] += db * dm;
        acc[1] += db * db;
        acc[2] += dm * dm;
        acc[3] += dm * ds;
        acc[4] += ds * ds;
    }
    const cos_upd = acc[0] / (@sqrt(acc[1] * acc[2]) + 1.0e-12);
    const cos_res = acc[3] / (@sqrt(acc[2] * acc[4]) + 1.0e-12);
    std.debug.print("[mxfp8 test] resume_max_diff={e:.2} resume_cos={d:.5} 4step_update_cos={d:.5}\n", .{ max_resume_diff, cos_res, cos_upd });
    try std.testing.expect(max_resume_diff < 5.0e-3 and cos_res > 0.995 and cos_upd > 0.90);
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
    const data_a = try writeRepeatText(gpa, io, dir_path, "a.txt", unit, 0);
    defer gpa.free(data_a);
    const data_b = try writeRepeatText(gpa, io, dir_path, "b.txt", unit, 17);
    defer gpa.free(data_b);
    var base = try qhn.cpu.CpuModel.initRandom(gpa, 64, 4, 16, 88);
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

    const step1_qs = try std.fmt.allocPrint(gpa, "{s}/step_00000001.qstate", .{dir_crash});
    defer gpa.free(step1_qs);
    const lat_qs = try std.fmt.allocPrint(gpa, "{s}/latest.qstate", .{dir_crash});
    defer gpa.free(lat_qs);
    try state.atomicHardLink(gpa, io, step1_qs, lat_qs);

    try std.testing.expectError(error.QStateCorpusMismatch, loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_b, .out_dir = dir_crash, .steps = 2, .B = 2, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 2, .resume_latest = true }));
    try std.testing.expectError(error.QStateMismatch, loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_a, .out_dir = dir_crash, .steps = 2, .B = 4, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 2, .resume_latest = true }));
    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_a, .out_dir = dir_crash, .steps = 2, .B = 2, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 2, .resume_latest = true });

    var m_ref = try loadLatest(gpa, io, dir_ref);
    defer m_ref.deinit(gpa);
    var m_cr = try loadLatest(gpa, io, dir_crash);
    defer m_cr.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 4), m_cr.opt_step);
    try std.testing.expect(maxWeightDiff(m_ref.W, m_cr.W) < 1.0e-5);

    try loop.runTrain(gpa, io, .{ .ckpt_path = ckpt_p, .data_spec = data_b, .out_dir = dir_crash, .steps = 2, .B = 4, .C = 32, .K = 1, .seed = 7, .log_every = 100, .save_every = 2, .resume_latest = true, .new_corpus = true });
    const wh = try state.readQStateHeader(io, lat_qs);
    try std.testing.expectEqual(@as(u64, 6), wh.opt_step);
    try std.testing.expectEqual(@as(u32, 4), wh.B);
    try std.testing.expectEqual(@as(u64, 256 + 2 * 4 * 32), wh.total_bytes);
}
