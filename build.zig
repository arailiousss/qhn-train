const std = @import("std");

fn pathExists(io: std.Io, p: []const u8) bool {
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const io = b.graph.io;

    const enable_cuda_opt = b.option(bool, "cuda", "Enable CUDA GPU engine (forwarded to qhn)");
    const gpu_arch = b.option([]const u8, "gpu-arch", "NVIDIA SM architecture (default: sm_120a; use sm_86 for RTX 3060)") orelse "sm_120a";
    const cuda_dir_user = b.option([]const u8, "cuda-dir", "CUDA directory containing ptxas / libcublas");
    const ptxas_user = b.option([]const u8, "ptxas", "Explicit path to ptxas binary");
    const cublas_dir_user = b.option([]const u8, "cublas-dir", "Explicit directory containing libcublas");
    const cublas_so_user = b.option([]const u8, "cublas-so", "Explicit libcublas filename");

    var cuda_dir: ?[]const u8 = cuda_dir_user;
    if (cuda_dir == null) {
        const local_vendor = b.root.joinString(b.allocator, "vendor/cuda") catch @panic("OOM");
        if (pathExists(io, local_vendor)) {
            cuda_dir = std.Io.Dir.cwd().realPathFileAlloc(io, local_vendor, b.allocator) catch local_vendor;
        }
    }

    const qhn_dep = b.dependency("qhn", .{
        .target = target,
        .optimize = optimize,
        .cuda = enable_cuda_opt,
        .@"gpu-arch" = gpu_arch,
        .@"cuda-dir" = cuda_dir,
        .ptxas = ptxas_user,
        .@"cublas-dir" = cublas_dir_user,
        .@"cublas-so" = cublas_so_user,
    });
    const qhn_mod = qhn_dep.module("qhn");

    const lib_mod = b.addModule("qhn_train", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qhn", .module = qhn_mod }},
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qhn", .module = qhn_mod },
            .{ .name = "qhn_train", .module = lib_mod },
        },
    });
    const exe = b.addExecutable(.{
        .name = "qhn-train",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const tests = b.addTest(.{ .root_module = lib_mod });
    const run_tests = b.addRunArtifact(tests);
    b.getInstallStep().dependOn(&tests.step);
    b.step("test", "Run qhn-train unit tests").dependOn(&run_tests.step);
}
