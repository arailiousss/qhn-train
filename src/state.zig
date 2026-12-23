//! Atomic `.safetensors` + `.qstate` continual-learning state manager (`src/state.zig`).
//!
//! Streams GPU device tensors (`H_t`, `Z_1D`, `Z_2D`, and full `Resolvent Muon`
//! moments) through a bounded `16 MB` host staging buffer so saving or resuming
//! even `T4` (`~9 GB` continual state) stays below `50 MB` host RAM overhead.

const std = @import("std");
const qhn = @import("qhn");
const corpus = @import("corpus.zig");
const mxfp8 = @import("mxfp8.zig");

pub const QSTATE_MAGIC: [8]u8 = "QHNST001".*;
pub const QSTATE_VERSION: u32 = 1;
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
    best_val_bpb: f64 = 1.0e9,
};

pub fn atomicSaveWeights(gpa: std.mem.Allocator, io: std.Io, path: []const u8, lay: qhn.ckpt.Layout, opt_step: u64, W: []const f32) !void {
    const tmp = try std.fmt.allocPrint(gpa, "{s}.tmp", .{path});
    defer gpa.free(tmp);
    try qhn.ckpt.saveWeights(gpa, io, tmp, lay, opt_step, W, null);
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), path, io);
}

/// Atomically updates `dst_path` as a hardlink to `src_path` (`0` bytes copied; survives `src_path` pruning).
pub fn atomicHardLink(gpa: std.mem.Allocator, io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    const tmp = try std.fmt.allocPrint(gpa, "{s}.lnk", .{dst_path});
    defer gpa.free(tmp);
    std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
    try std.Io.Dir.cwd().hardLink(src_path, std.Io.Dir.cwd(), tmp, io, .{});
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), dst_path, io);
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

fn dumpDevRegion(io: std.Io, file: std.Io.File, eng: *const qhn.gpu.GpuEngine, d_ptr: qhn.cuda.CUdeviceptr, total_bytes: usize, stage: []u8) !void {
    if (!qhn.build_options.enable_cuda) return error.CudaDisabled;
    var off: usize = 0;
    while (off < total_bytes) {
        const chunk = @min(stage.len, total_bytes - off);
        qhn.cuda.checkCu(qhn.cuda.cuMemcpyDtoHAsync_v2(stage.ptr, d_ptr + off, chunk, eng.stream), "qstate DtoH");
        eng.sync();
        try file.writeStreamingAll(io, stage[0..chunk]);
        off += chunk;
    }
}

fn loadDevRegion(io: std.Io, file: std.Io.File, file_off: *u64, eng: *const qhn.gpu.GpuEngine, d_ptr: qhn.cuda.CUdeviceptr, total_bytes: usize, stage: []u8) !void {
    if (!qhn.build_options.enable_cuda) return error.CudaDisabled;
    var off: usize = 0;
    while (off < total_bytes) {
        const chunk = @min(stage.len, total_bytes - off);
        if ((try file.readPositionalAll(io, stage[0..chunk], file_off.*)) != chunk) return error.TruncatedQState;
        file_off.* += chunk;
        qhn.cuda.checkCu(qhn.cuda.cuMemcpyHtoDAsync_v2(d_ptr + off, stage.ptr, chunk, eng.stream), "qstate HtoD");
        eng.sync();
        off += chunk;
    }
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
        .best_val_bpb = best_val_bpb,
    };
    try file.writeStreamingAll(io, std.mem.asBytes(&hdr));
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(blender.lanes));

    const pbuf = try PinnedBuf.alloc(gpa, STAGE_BYTES);
    defer pbuf.free(gpa);
    const stage = pbuf.slice;

    const b_u: usize = B;
    try dumpDevRegion(io, file, eng, d_batch_state, lay.stateFloats() * b_u * @sizeOf(f32), stage);
    if (rtrl_mode == 3) {
        if (comptime mxfp8.enabled) {
            const r = mx.?;
            try dumpDevRegion(io, file, eng, r.d_rtrl_z1d, lay.n1d() * b_u * lay.D * lay.D, stage);
            try dumpDevRegion(io, file, eng, r.d_rtrl_z1d_sf, lay.n1d() * b_u * lay.D * (lay.D >> 5), stage);
            try dumpDevRegion(io, file, eng, r.d_rtrl_z2d, lay.n2d() * qhn.ckpt.H_2D * b_u * 4 * lay.mHead() * lay.D, stage);
            try dumpDevRegion(io, file, eng, r.d_rtrl_z2d_sf, lay.n2d() * qhn.ckpt.H_2D * b_u * lay.mHead() * (lay.D >> 3), stage);
        }
    } else if (rtrl_mode == 1) {
        const z1_bytes = lay.n1d() * b_u * lay.D * lay.D * @sizeOf(u16);
        const z2_bytes = lay.n2d() * qhn.ckpt.H_2D * b_u * 4 * lay.mHead() * lay.D * @sizeOf(u16);
        try dumpDevRegion(io, file, eng, mod.d_rtrl_z1d, z1_bytes, stage);
        try dumpDevRegion(io, file, eng, mod.d_rtrl_z2d, z2_bytes, stage);
    }
    try dumpDevRegion(io, file, eng, opt.d_m_f32, lay.n_total * @sizeOf(f32), stage);
    try dumpDevRegion(io, file, eng, opt.d_r_state, 256 * @sizeOf(f32), stage);
    try dumpDevRegion(io, file, eng, opt.d_c_state, lay.D * @sizeOf(f32), stage);
    try dumpDevRegion(io, file, eng, opt.d_inv_mean_c, 4 * @sizeOf(f32), stage);
    try dumpDevRegion(io, file, eng, opt.d_vb_state, lay.L * lay.D * @sizeOf(f32), stage);
    try dumpDevRegion(io, file, eng, opt.d_scale_norm, 8 * @sizeOf(f32), stage);

    file.close(io);
    try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), qstate_path, io);
}

pub const RestoredMeta = struct {
    restored: bool = false,
    total_bytes: u64 = 0,
    best_val_bpb: f64 = 1.0e9,
};

pub fn loadContinualState(gpa: std.mem.Allocator, io: std.Io, qstate_path: []const u8, eng: *const qhn.gpu.GpuEngine, mod: *qhn.gpu.GpuModel, opt: *qhn.optim.MuonOptimizer, mx: ?*mxfp8.Mxfp8Runner, d_batch_state: qhn.cuda.CUdeviceptr, B: u32, blender: *corpus.CorpusBlender) !RestoredMeta {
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
    if (hdr.D != lay.D or hdr.L != lay.L or hdr.M != lay.M or hdr.B != B or hdr.n_lanes != blender.lanes.len or hdr.has_rtrl != expect_rtrl) {
        std.debug.print("[qhn-train] qstate shape/precision mismatch (saved {d}xL{d}xM{d} B={d} rtrl={d}, active {d}xL{d}xM{d} B={d} rtrl={d}); starting fresh H_t/Z/Muon\n", .{
            hdr.D, hdr.L, hdr.M, hdr.B, hdr.has_rtrl, lay.D, lay.L, lay.M, B, expect_rtrl,
        });
        return .{ .restored = false, .total_bytes = hdr.total_bytes, .best_val_bpb = hdr.best_val_bpb };
    }

    const lane_bytes = std.mem.sliceAsBytes(blender.lanes);
    if ((try file.readPositionalAll(io, lane_bytes, off)) != lane_bytes.len) return error.TruncatedQState;
    off += lane_bytes.len;
    blender.rng_state = hdr.rng_state;
    mod.opt_step = hdr.opt_step;

    const pbuf = try PinnedBuf.alloc(gpa, STAGE_BYTES);
    defer pbuf.free(gpa);
    const stage = pbuf.slice;

    const b_u: usize = B;
    try loadDevRegion(io, file, &off, eng, d_batch_state, lay.stateFloats() * b_u * @sizeOf(f32), stage);
    if (expect_rtrl == 3) {
        if (comptime mxfp8.enabled) {
            const r = mx.?;
            try loadDevRegion(io, file, &off, eng, r.d_rtrl_z1d, lay.n1d() * b_u * lay.D * lay.D, stage);
            try loadDevRegion(io, file, &off, eng, r.d_rtrl_z1d_sf, lay.n1d() * b_u * lay.D * (lay.D >> 5), stage);
            try loadDevRegion(io, file, &off, eng, r.d_rtrl_z2d, lay.n2d() * qhn.ckpt.H_2D * b_u * 4 * lay.mHead() * lay.D, stage);
            try loadDevRegion(io, file, &off, eng, r.d_rtrl_z2d_sf, lay.n2d() * qhn.ckpt.H_2D * b_u * lay.mHead() * (lay.D >> 3), stage);
        }
    } else if (expect_rtrl == 1) {
        const z1_bytes = lay.n1d() * b_u * lay.D * lay.D * @sizeOf(u16);
        const z2_bytes = lay.n2d() * qhn.ckpt.H_2D * b_u * 4 * lay.mHead() * lay.D * @sizeOf(u16);
        try loadDevRegion(io, file, &off, eng, mod.d_rtrl_z1d, z1_bytes, stage);
        try loadDevRegion(io, file, &off, eng, mod.d_rtrl_z2d, z2_bytes, stage);
    }
    if (hdr.has_muon != 0) {
        try loadDevRegion(io, file, &off, eng, opt.d_m_f32, lay.n_total * @sizeOf(f32), stage);
        try loadDevRegion(io, file, &off, eng, opt.d_r_state, 256 * @sizeOf(f32), stage);
        try loadDevRegion(io, file, &off, eng, opt.d_c_state, lay.D * @sizeOf(f32), stage);
        try loadDevRegion(io, file, &off, eng, opt.d_inv_mean_c, 4 * @sizeOf(f32), stage);
        try loadDevRegion(io, file, &off, eng, opt.d_vb_state, lay.L * lay.D * @sizeOf(f32), stage);
        try loadDevRegion(io, file, &off, eng, opt.d_scale_norm, 8 * @sizeOf(f32), stage);
    }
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
