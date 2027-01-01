//! Atomic `.safetensors` + `.qstate` v5 continual-learning state manager (`src/state.zig`; `16 MB` host staging).

const std = @import("std");
const builtin = @import("builtin");
const qhn = @import("qhn");
const corpus = @import("corpus.zig");
const mxfp8 = @import("mxfp8.zig");

pub const QSTATE_MAGIC: [8]u8 = "QHNST001".*;
pub const QSTATE_VERSION: u32 = 5;
const STAGE_BYTES: usize = 16 * 1024 * 1024;

pub const QStateHeader = extern struct {
    magic: [8]u8 = QSTATE_MAGIC,
    version: u32 = QSTATE_VERSION,
    D: u32 = 0,
    L: u32 = 0,
    M: u32 = 0,
    B: u32 = 0,
    n_lanes: u32 = 0,
    has_rtrl: u32 = 0,
    has_muon: u32 = 0,
    opt_step: u64 = 0,
    total_bytes: u64 = 0,
    rng_state: u64 = 0,
    corpus_hash: u64 = 0,
    best_val_bpb: f64 = 1.0e9,
};

fn syncParentDir(io: std.Io, path: []const u8) void {
    if (builtin.os.tag != .linux) return;
    const parent = std.fs.path.dirname(path) orelse ".";
    var dir = std.Io.Dir.cwd().openDir(io, parent, .{}) catch return;
    defer dir.close(io);
    _ = std.os.linux.fsync(dir.handle);
}

pub fn atomicSaveWeights(gpa: std.mem.Allocator, io: std.Io, path: []const u8, lay: qhn.ckpt.Layout, opt_step: u64, W: []const f32) !void {
    const tmp = try std.fmt.allocPrint(gpa, "{s}.tmp", .{path});
    defer gpa.free(tmp);
    try qhn.ckpt.saveWeights(gpa, io, tmp, lay, opt_step, W, null);
    {
        const f = try std.Io.Dir.cwd().openFile(io, tmp, .{});
        defer f.close(io);
        try f.sync(io);
    }
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), path, io);
    syncParentDir(io, path);
}

/// Atomically updates `dst_path` as a hardlink to `src_path` (`0` bytes copied; survives `src_path` pruning).
pub fn atomicHardLink(gpa: std.mem.Allocator, io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    const tmp = try std.fmt.allocPrint(gpa, "{s}.lnk", .{dst_path});
    defer gpa.free(tmp);
    std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
    try std.Io.Dir.cwd().hardLink(src_path, std.Io.Dir.cwd(), tmp, io, .{});
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), dst_path, io);
    syncParentDir(io, dst_path);
}

pub fn expectedQStateBytes(lay: qhn.ckpt.Layout, B: u32, n_lanes: u32, rtrl_mode: u32, has_muon: u32) u64 {
    const b_u: u64 = B;
    const n_s2d: u64 = lay.nSparse2d();
    var sz: u64 = @sizeOf(QStateHeader) + @as(u64, n_lanes) * @sizeOf(corpus.LaneCursor);
    sz += @as(u64, lay.stateFloats()) * b_u * @sizeOf(f32);
    if (n_s2d > 0) sz += b_u * (@sizeOf(u64) + @sizeOf(u8) + @sizeOf(u16) + @as(u64, qhn.quat.EP_SLOTS_TOTAL) * @sizeOf(u64));
    if (rtrl_mode == 3) {
        sz += @as(u64, lay.n1d()) * b_u * @as(u64, lay.D) * @as(u64, lay.D);
        sz += @as(u64, lay.n1d()) * b_u * @as(u64, lay.D) * @as(u64, lay.D >> 5);
        sz += @as(u64, lay.n2d() + lay.nQ2d()) * @as(u64, lay.nHeads()) * b_u * @as(u64, lay.mHead()) * @as(u64, lay.D) * @sizeOf(u16);
    } else if (rtrl_mode == 1) {
        sz += @as(u64, lay.n1d()) * b_u * @as(u64, lay.D) * @as(u64, lay.D) * @sizeOf(u16);
        sz += @as(u64, lay.n2d() + lay.nQ2d()) * @as(u64, lay.nHeads()) * b_u * @as(u64, lay.mHead()) * @as(u64, lay.D) * @sizeOf(u16);
    }
    if (has_muon != 0) {
        const n_emb: u64 = 512 * @as(u64, lay.D);
        const n_bias: u64 = @as(u64, lay.n_dense - lay.n_decay);
        const m_bytes: u64 = if (rtrl_mode == 3)
            (n_emb + n_bias) * @sizeOf(f32) + @as(u64, lay.n_decay - n_emb) * @sizeOf(u16)
        else
            @as(u64, lay.n_dense) * @sizeOf(f32);
        sz += m_bytes + (512 + 2 * @as(u64, lay.D) + 8 + n_bias + 8) * @sizeOf(f32);
        if (n_s2d > 0) sz += n_s2d * @as(u64, lay.sTotalRows()) * @sizeOf(f32);
    }
    return sz;
}

/// Returns `true` iff `ckpt_path` and its companion `.qstate` both exist, parse cleanly, match `(D, L, M, opt_step)`,
/// and `.qstate` has its exact expected byte length (protecting against power-loss truncation or split-brain `latest`).
pub fn isCompleteCheckpointPair(gpa: std.mem.Allocator, io: std.Io, ckpt_path: []const u8) bool {
    const ck = qhn.ckpt.readHeader(gpa, io, ckpt_path) catch return false;
    const lay = qhn.ckpt.Layout.fromHeader(ck) catch return false;
    const qs_path = qstatePathAlloc(gpa, ckpt_path) catch return false;
    defer gpa.free(qs_path);
    const f = std.Io.Dir.cwd().openFile(io, qs_path, .{}) catch return false;
    defer f.close(io);
    const fsz = (f.stat(io) catch return false).size;
    var hdr: QStateHeader = undefined;
    const raw = std.mem.asBytes(&hdr);
    if ((f.readPositionalAll(io, raw, 0) catch return false) != raw.len) return false;
    if (!std.mem.eql(u8, &hdr.magic, &QSTATE_MAGIC) or hdr.version != QSTATE_VERSION) return false;
    if (hdr.D != ck.D or hdr.L != ck.L or hdr.M != ck.M or hdr.opt_step != ck.opt_step) return false;
    return fsz == expectedQStateBytes(lay, hdr.B, hdr.n_lanes, hdr.has_rtrl, hdr.has_muon);
}

/// Resolves the highest intact checkpoint to resume from: prefers `latest.safetensors` when complete,
/// otherwise scans `out_dir/step_*.safetensors` descending to recover automatically from a split-brain crash.
pub fn resolveResumeCkpt(gpa: std.mem.Allocator, io: std.Io, out_dir: []const u8, fallback_ckpt: []const u8, require_qstate: bool) ![]u8 {
    const latest = try std.fmt.allocPrint(gpa, "{s}/latest.safetensors", .{out_dir});
    const latest_ok = if (require_qstate)
        isCompleteCheckpointPair(gpa, io, latest)
    else
        (qhn.ckpt.readHeader(gpa, io, latest) catch null) != null;
    if (latest_ok) return latest;
    gpa.free(latest);

    var ring = CheckpointRing.init(gpa, 1);
    defer ring.deinit();
    try ring.seedFromDir(io, out_dir);
    var i: usize = ring.paths.items.len;
    while (i > 0) {
        i -= 1;
        const cand = ring.paths.items[i];
        const ok = if (require_qstate)
            isCompleteCheckpointPair(gpa, io, cand)
        else
            (qhn.ckpt.readHeader(gpa, io, cand) catch null) != null;
        if (ok) {
            std.debug.print("[qhn-train] recovered intact checkpoint pair -> {s}\n", .{cand});
            return gpa.dupe(u8, cand);
        }
    }
    return gpa.dupe(u8, fallback_ckpt);
}

pub const PinnedBuf = struct {
    slice: []u8,
    pinned: bool,

    pub fn alloc(gpa: std.mem.Allocator, len: usize) !PinnedBuf {
        if (comptime qhn.build_options.enable_cuda) {
            var raw: ?*anyopaque = null;
            if (qhn.cuda.cuMemAllocHost_v2(&raw, len) == 0 and raw != null) {
                return .{ .slice = @as([*]u8, @ptrCast(raw.?))[0..len], .pinned = true };
            }
        }
        return .{ .slice = try gpa.alloc(u8, len), .pinned = false };
    }

    pub fn free(self: PinnedBuf, gpa: std.mem.Allocator) void {
        if (self.pinned) {
            if (comptime qhn.build_options.enable_cuda) _ = qhn.cuda.cuMemFreeHost(self.slice.ptr);
        } else {
            gpa.free(self.slice);
        }
    }
};

pub fn readQStateHeader(io: std.Io, path: []const u8) !QStateHeader {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var hdr: QStateHeader = undefined;
    const raw = std.mem.asBytes(&hdr);
    if ((try file.readPositionalAll(io, raw, 0)) != raw.len) return error.InvalidQState;
    if (!std.mem.eql(u8, &hdr.magic, &QSTATE_MAGIC) or hdr.version != QSTATE_VERSION) return error.InvalidQState;
    return hdr;
}

pub fn qstatePathAlloc(gpa: std.mem.Allocator, ckpt_path: []const u8) ![]u8 {
    const base = if (std.mem.endsWith(u8, ckpt_path, ".safetensors"))
        ckpt_path[0 .. ckpt_path.len - ".safetensors".len]
    else
        ckpt_path;
    return std.fmt.allocPrint(gpa, "{s}.qstate", .{base});
}

fn xferDevRegion(comptime is_save: bool, io: std.Io, file: std.Io.File, file_off: *u64, eng: *const qhn.gpu.GpuEngine, d_ptr: qhn.cuda.CUdeviceptr, total_bytes: usize, stage: []u8) !void {
    if (!qhn.build_options.enable_cuda) return error.CudaDisabled;
    var off: usize = 0;
    while (off < total_bytes) {
        const chunk = @min(stage.len, total_bytes - off);
        if (is_save) {
            qhn.cuda.checkCu(qhn.cuda.cuMemcpyDtoHAsync_v2(stage.ptr, d_ptr + off, chunk, eng.stream), "qstate DtoH");
            eng.sync();
            try file.writeStreamingAll(io, stage[0..chunk]);
        } else {
            if ((try file.readPositionalAll(io, stage[0..chunk], file_off.*)) != chunk) return error.TruncatedQState;
            file_off.* += chunk;
            qhn.cuda.checkCu(qhn.cuda.cuMemcpyHtoDAsync_v2(d_ptr + off, stage.ptr, chunk, eng.stream), "qstate HtoD");
            eng.sync();
        }
        off += chunk;
    }
}

fn xferHostBytes(comptime is_save: bool, io: std.Io, file: std.Io.File, file_off: *u64, bytes: []u8) !void {
    if (is_save) {
        try file.writeStreamingAll(io, bytes);
    } else {
        if ((try file.readPositionalAll(io, bytes, file_off.*)) != bytes.len) return error.TruncatedQState;
        file_off.* += bytes.len;
    }
}

fn xferRtrlAndBatch(comptime is_save: bool, io: std.Io, file: std.Io.File, file_off: *u64, eng: *const qhn.gpu.GpuEngine, mod: *const qhn.gpu.GpuModel, mx: ?*const mxfp8.Mxfp8Runner, d_batch_state: qhn.cuda.CUdeviceptr, B: u32, rtrl_mode: u32, stage: []u8) !void {
    const lay = mod.lay;
    const b_u: usize = B;
    try xferDevRegion(is_save, io, file, file_off, eng, d_batch_state, lay.stateFloats() * b_u * 4, stage);
    if (lay.nSparse2d() > 0) {
        var found = false;
        for (mod.engram.win_slots) |ws| if (ws.ptr == d_batch_state and ws.wins.len == B) {
            try xferHostBytes(is_save, io, file, file_off, std.mem.sliceAsBytes(ws.wins));
            try xferHostBytes(is_save, io, file, file_off, ws.wlens);
            for (ws.eps) |*ep| {
                try xferHostBytes(is_save, io, file, file_off, std.mem.asBytes(&ep.epoch));
                try xferHostBytes(is_save, io, file, file_off, std.mem.sliceAsBytes(ep.slots));
            }
            found = true;
            break;
        };
        if (!found) return error.InvalidQState;
    }
    const z2_one = lay.nHeads() * b_u * lay.mHead() * lay.D * 2;
    if (rtrl_mode == 3) {
        if (comptime mxfp8.enabled) {
            const r = mx.?;
            try xferDevRegion(is_save, io, file, file_off, eng, r.d_rtrl_z1d, lay.n1d() * b_u * lay.D * lay.D, stage);
            try xferDevRegion(is_save, io, file, file_off, eng, r.d_rtrl_z1d_sf, lay.n1d() * b_u * lay.D * (lay.D >> 5), stage);
            if (lay.n2d() > 0) try xferDevRegion(is_save, io, file, file_off, eng, r.d_rtrl_z2d, lay.n2d() * z2_one, stage);
            if (lay.nQ2d() > 0) try xferDevRegion(is_save, io, file, file_off, eng, r.d_rtrl_xq2d, lay.nQ2d() * z2_one, stage);
        }
    } else if (rtrl_mode == 1) {
        try xferDevRegion(is_save, io, file, file_off, eng, mod.d_rtrl_z1d, lay.n1d() * b_u * lay.D * lay.D * 2, stage);
        if (lay.n2d() > 0) try xferDevRegion(is_save, io, file, file_off, eng, mod.d_rtrl_z2d, lay.n2d() * z2_one, stage);
        if (lay.nQ2d() > 0) try xferDevRegion(is_save, io, file, file_off, eng, mod.d_rtrl_xq2d, lay.nQ2d() * z2_one, stage);
    }
}

fn xferMuonAndEngram(comptime is_save: bool, io: std.Io, file: std.Io.File, file_off: *u64, eng: *const qhn.gpu.GpuEngine, mod: *const qhn.gpu.GpuModel, opt: *const qhn.optim.MuonOptimizer, rtrl_mode: u32, stage: []u8) !void {
    const lay = mod.lay;
    const n_emb: usize = 512 * lay.D;
    const n_bias: usize = lay.n_dense - lay.n_decay;
    if (rtrl_mode == 3) {
        try xferDevRegion(is_save, io, file, file_off, eng, opt.d_m_f32, n_emb * 4, stage);
        try xferDevRegion(is_save, io, file, file_off, eng, opt.d_m_f32 + n_emb * 4, (lay.n_decay - n_emb) * 2, stage);
        try xferDevRegion(is_save, io, file, file_off, eng, opt.d_m_f32 + lay.n_decay * 4, n_bias * 4, stage);
    } else try xferDevRegion(is_save, io, file, file_off, eng, opt.d_m_f32, lay.n_dense * 4, stage);
    try xferDevRegion(is_save, io, file, file_off, eng, opt.d_r_state, 512 * 4, stage);
    try xferDevRegion(is_save, io, file, file_off, eng, opt.d_c_state, 2 * lay.D * 4, stage);
    try xferDevRegion(is_save, io, file, file_off, eng, opt.d_inv_mean_c, 8 * 4, stage);
    try xferDevRegion(is_save, io, file, file_off, eng, opt.d_vb_state, n_bias * 4, stage);
    try xferDevRegion(is_save, io, file, file_off, eng, opt.d_scale_norm, 8 * 4, stage);
    if (lay.nSparse2d() > 0) try xferHostBytes(is_save, io, file, file_off, std.mem.sliceAsBytes(mod.engram.vs_f32));
}

pub fn saveContinualState(gpa: std.mem.Allocator, io: std.Io, qstate_path: []const u8, eng: *const qhn.gpu.GpuEngine, mod: *const qhn.gpu.GpuModel, opt: *const qhn.optim.MuonOptimizer, mx: ?*const mxfp8.Mxfp8Runner, d_batch_state: qhn.cuda.CUdeviceptr, B: u32, blender: *const corpus.CorpusBlender, total_bytes: u64, best_val_bpb: f64) !void {
    if (!qhn.build_options.enable_cuda) return error.CudaDisabled;
    eng.sync();
    const tmp = try std.fmt.allocPrint(gpa, "{s}.tmp", .{qstate_path});
    defer gpa.free(tmp);
    const file = try std.Io.Dir.cwd().createFile(io, tmp, .{ .truncate = true });
    errdefer {
        file.close(io);
        std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
    }

    const lay = mod.lay;
    const rtrl_mode: u32 = if (mxfp8.enabled and mx != null) 3 else if (mod.use_rtrl) 1 else 0;
    const hdr = QStateHeader{
        .D = @intCast(lay.D),
        .L = @intCast(lay.L),
        .M = @intCast(lay.M),
        .B = B,
        .n_lanes = @intCast(blender.lanes.len),
        .has_rtrl = rtrl_mode,
        .has_muon = 1,
        .opt_step = mod.opt_step,
        .total_bytes = total_bytes,
        .rng_state = blender.rng_state,
        .corpus_hash = blender.fingerprint(),
        .best_val_bpb = best_val_bpb,
    };
    try file.writeStreamingAll(io, std.mem.asBytes(&hdr));
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(blender.lanes));

    const pbuf = try PinnedBuf.alloc(gpa, STAGE_BYTES);
    defer pbuf.free(gpa);
    var dummy_off: u64 = 0;
    try xferRtrlAndBatch(true, io, file, &dummy_off, eng, mod, mx, d_batch_state, B, rtrl_mode, pbuf.slice);
    try xferMuonAndEngram(true, io, file, &dummy_off, eng, mod, opt, rtrl_mode, pbuf.slice);

    try file.sync(io);
    file.close(io);
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), qstate_path, io);
    syncParentDir(io, qstate_path);
}

pub const RestoredMeta = struct {
    restored: bool = false,
    total_bytes: u64 = 0,
    best_val_bpb: f64 = 1.0e9,
};

pub fn loadContinualState(gpa: std.mem.Allocator, io: std.Io, qstate_path: []const u8, eng: *const qhn.gpu.GpuEngine, mod: *qhn.gpu.GpuModel, opt: *qhn.optim.MuonOptimizer, mx: ?*mxfp8.Mxfp8Runner, d_batch_state: qhn.cuda.CUdeviceptr, B: u32, blender: *corpus.CorpusBlender, new_corpus: bool) !RestoredMeta {
    if (!qhn.build_options.enable_cuda) return error.CudaDisabled;
    const file = std.Io.Dir.cwd().openFile(io, qstate_path, .{}) catch return .{};
    defer file.close(io);

    var hdr: QStateHeader = undefined;
    var off: u64 = 0;
    const hraw = std.mem.asBytes(&hdr);
    if ((try file.readPositionalAll(io, hraw, off)) != hraw.len) return error.InvalidQState;
    off += hraw.len;
    if (!std.mem.eql(u8, &hdr.magic, &QSTATE_MAGIC) or hdr.version != QSTATE_VERSION) return error.InvalidQState;

    const lay = mod.lay;
    const expect_rtrl: u32 = if (mxfp8.enabled and mx != null) 3 else if (mod.use_rtrl) 1 else 0;
    if ((try file.stat(io)).size != expectedQStateBytes(lay, hdr.B, hdr.n_lanes, hdr.has_rtrl, hdr.has_muon)) return error.TruncatedQState;
    if (hdr.opt_step != mod.opt_step) {
        std.debug.print("[qhn-train] ERROR: qstate opt_step={d} != ckpt opt_step={d} (split-brain pair); pass --fresh-state to reset state\n", .{ hdr.opt_step, mod.opt_step });
        return error.QStateOptStepMismatch;
    }
    if (hdr.D != lay.D or hdr.L != lay.L or hdr.M != lay.M or hdr.has_rtrl != expect_rtrl or (!new_corpus and (hdr.B != B or hdr.n_lanes != blender.lanes.len))) {
        std.debug.print("[qhn-train] ERROR: qstate shape/precision mismatch (saved {d}xL{d}xM{d} B={d} rtrl={d}, active {d}xL{d}xM{d} B={d} rtrl={d}); pass --fresh-state to reset H_t/Z/Muon\n", .{
            hdr.D, hdr.L, hdr.M, hdr.B, hdr.has_rtrl, lay.D, lay.L, lay.M, B, expect_rtrl,
        });
        return error.QStateMismatch;
    }
    const cur_hash = blender.fingerprint();
    if (!new_corpus and hdr.corpus_hash != cur_hash) {
        std.debug.print("[qhn-train] ERROR: qstate corpus fingerprint mismatch (saved 0x{x} != active 0x{x}); check --data shard order/sizes or pass --new-corpus\n", .{ hdr.corpus_hash, cur_hash });
        return error.QStateCorpusMismatch;
    }

    const pbuf = try PinnedBuf.alloc(gpa, STAGE_BYTES);
    defer pbuf.free(gpa);
    if (new_corpus) {
        off = expectedQStateBytes(lay, hdr.B, hdr.n_lanes, hdr.has_rtrl, 0);
    } else {
        try xferHostBytes(false, io, file, &off, std.mem.sliceAsBytes(blender.lanes));
        for (blender.lanes) |lc| if (lc.domain_idx >= blender.domains.len) return error.InvalidQState;
        blender.rng_state = hdr.rng_state;
        try xferRtrlAndBatch(false, io, file, &off, eng, mod, mx, d_batch_state, B, expect_rtrl, pbuf.slice);
    }
    if (hdr.has_muon != 0) try xferMuonAndEngram(false, io, file, &off, eng, mod, opt, expect_rtrl, pbuf.slice);
    return .{ .restored = true, .total_bytes = hdr.total_bytes, .best_val_bpb = hdr.best_val_bpb };
}

pub const CheckpointRing = struct {
    gpa: std.mem.Allocator,
    keep_last: usize,
    paths: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn init(gpa: std.mem.Allocator, keep_last: usize) CheckpointRing {
        return .{ .gpa = gpa, .keep_last = keep_last };
    }

    pub fn deinit(self: *CheckpointRing) void {
        for (self.paths.items) |p| self.gpa.free(p);
        self.paths.deinit(self.gpa);
    }

    pub fn seedFromDir(self: *CheckpointRing, io: std.Io, out_dir: []const u8) !void {
        if (self.keep_last == 0) return;
        var dir = std.Io.Dir.cwd().openDir(io, out_dir, .{ .iterate = true }) catch return;
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |ent| {
            if (ent.kind == .file and std.mem.startsWith(u8, ent.name, "step_") and std.mem.endsWith(u8, ent.name, ".safetensors")) {
                try self.paths.append(self.gpa, try std.fmt.allocPrint(self.gpa, "{s}/{s}", .{ out_dir, ent.name }));
            }
        }
        std.mem.sort([]u8, self.paths.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
    }

    pub fn recordAndPrune(self: *CheckpointRing, io: std.Io, ckpt_path: []const u8) !void {
        if (self.keep_last == 0) return;
        try self.paths.append(self.gpa, try self.gpa.dupe(u8, ckpt_path));
        while (self.paths.items.len > self.keep_last) {
            const old = self.paths.orderedRemove(0);
            defer self.gpa.free(old);
            std.Io.Dir.cwd().deleteFile(io, old) catch {};
            if (qstatePathAlloc(self.gpa, old)) |old_qs| {
                defer self.gpa.free(old_qs);
                std.Io.Dir.cwd().deleteFile(io, old_qs) catch {};
            } else |_| {}
        }
    }
};
