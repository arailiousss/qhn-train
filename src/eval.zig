//! Multi-domain validation & checkpoint weight merging (`src/eval.zig`).

const std = @import("std");
const qhn = @import("qhn");
const corpus = @import("corpus.zig");

pub const EvalResult = struct {
    name: []const u8,
    bytes: usize,
    bpb: f64,
};

fn readPrefix(gpa: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const fsz: usize = @intCast((try file.stat(io)).size);
    const n = if (max_bytes > 0) @min(fsz, max_bytes) else fsz;
    const buf = try gpa.alloc(u8, n);
    errdefer gpa.free(buf);
    _ = try file.readPositionalAll(io, buf, 0);
    return buf;
}

pub fn evalDomainsCpu(
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const qhn.cpu.CpuModel,
    specs: []const corpus.DomainSpec,
    max_bytes: usize,
    out_results: []EvalResult,
) !f64 {
    std.debug.assert(out_results.len == specs.len);
    var sum_bpb: f64 = 0.0;
    var logits: [256]f32 = undefined;
    for (specs, 0..) |sp, i| {
        const data = try readPrefix(gpa, io, sp.bin_path, max_bytes);
        defer gpa.free(data);
        const bpb = try model.evalBytesBpb(gpa, data, &logits);
        out_results[i] = .{ .name = sp.name, .bytes = data.len, .bpb = bpb };
        sum_bpb += bpb;
    }
    return if (specs.len > 0) sum_bpb / @as(f64, @floatFromInt(specs.len)) else 0.0;
}

pub fn evalDomainsGpu(
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *qhn.gpu.GpuEngine,
    mod: *const qhn.gpu.GpuModel,
    specs: []const corpus.DomainSpec,
    max_bytes: usize,
    out_results: []EvalResult,
) !f64 {
    if (!qhn.build_options.enable_cuda) return error.CudaDisabled;
    std.debug.assert(out_results.len == specs.len);
    var sum_bpb: f64 = 0.0;
    for (specs, 0..) |sp, i| {
        const data = try readPrefix(gpa, io, sp.bin_path, max_bytes);
        defer gpa.free(data);
        const bpb = mod.evalBytesBpb(eng, data);
        out_results[i] = .{ .name = sp.name, .bytes = data.len, .bpb = bpb };
        sum_bpb += bpb;
    }
    return if (specs.len > 0) sum_bpb / @as(f64, @floatFromInt(specs.len)) else 0.0;
}

/// Linearly merges N checkpoints (`sum_i w_i * W_i`, normalized weights) into `dst`.
pub fn mergeLinear(models: []const qhn.cpu.CpuModel, weights: []const f64, dst: *qhn.cpu.CpuModel) !void {
    if (models.len == 0 or models.len != weights.len) return error.InvalidMergeInput;
    var w_sum: f64 = 0.0;
    for (weights) |w| w_sum += w;
    if (w_sum <= 0.0) return error.InvalidMergeWeights;
    const n = dst.lay.n_total;
    for (models) |m| {
        if (m.lay.D != dst.lay.D or m.lay.L != dst.lay.L or m.lay.M != dst.lay.M) return error.ShapeMismatch;
    }
    @memset(dst.W, 0.0);
    var max_step: u64 = 0;
    for (models, weights) |m, w| {
        const scale: f64 = w / w_sum;
        for (0..n) |i| dst.W[i] += @floatCast(@as(f64, m.W[i]) * scale);
        max_step = @max(max_step, m.opt_step);
    }
    dst.opt_step = max_step;
}

/// Spherical linear interpolation (`SLERP(a, b, t)`) per parameter tensor for 2 checkpoints.
pub fn mergeSlerp(a: *const qhn.cpu.CpuModel, b: *const qhn.cpu.CpuModel, t: f64, dst: *qhn.cpu.CpuModel) !void {
    if (a.lay.D != b.lay.D or a.lay.L != b.lay.L or a.lay.M != b.lay.M) return error.ShapeMismatch;
    if (dst.lay.D != a.lay.D or dst.lay.L != a.lay.L or dst.lay.M != a.lay.M) return error.ShapeMismatch;
    const n = dst.lay.n_total;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..n) |i| {
        const va: f64 = a.W[i];
        const vb: f64 = b.W[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const denom = @sqrt(na * nb);
    const cos_th = if (denom > 1.0e-12) std.math.clamp(dot / denom, -1.0, 1.0) else 1.0;
    const theta = std.math.acos(cos_th);
    if (theta < 1.0e-4) {
        for (0..n) |i| dst.W[i] = @floatCast((1.0 - t) * @as(f64, a.W[i]) + t * @as(f64, b.W[i]));
    } else {
        const inv_sin = 1.0 / @sin(theta);
        const sa = @sin((1.0 - t) * theta) * inv_sin;
        const sb = @sin(t * theta) * inv_sin;
        for (0..n) |i| dst.W[i] = @floatCast(sa * @as(f64, a.W[i]) + sb * @as(f64, b.W[i]));
    }
    dst.opt_step = @max(a.opt_step, b.opt_step);
}
