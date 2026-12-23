const std = @import("std");

fn pathExists(io: std.Io, p: []const u8) bool {
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

fn firstExisting(b: *std.Build, io: std.Io, dirs: []const ?[]const u8, suffixes: []const []const u8) ?struct { dir: []const u8, name: []const u8 } {
    for (dirs) |d_opt| {
        const dir = d_opt orelse continue;
        for (suffixes) |suf| {
            const p = b.fmt("{s}/{s}", .{ dir, suf });
            if (pathExists(io, p)) {
                const real = std.Io.Dir.cwd().realPathFileAlloc(io, dir, b.allocator) catch dir;
                return .{ .dir = real, .name = suf };
            }
        }
    }
    return null;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const io = b.graph.io;

    const enable_cuda_opt = b.option(bool, "cuda", "Enable CUDA GPU engine (forwarded to qhn)");
    const gpu_arch = b.option([]const u8, "gpu-arch", "NVIDIA SM architecture (default: sm_120a; use sm_86 for RTX 3060)") orelse "sm_120a";
    const cuda_dir_env = b.option([]const u8, "cuda-dir", "CUDA directory containing ptxas / libcublas / libcublasLt") orelse
        b.graph.environ_map.get("CUDA_HOME") orelse
        b.graph.environ_map.get("CUDA_PATH");
    const ptxas_user = b.option([]const u8, "ptxas", "Explicit path to ptxas binary");
    const cublas_dir_user = b.option([]const u8, "cublas-dir", "Explicit directory containing libcublas / libcublasLt");
    const cublas_so_user = b.option([]const u8, "cublas-so", "Explicit libcublas filename");

    const local_vendor = b.root.joinString(b.allocator, "vendor/cuda") catch @panic("OOM");
    const cuda_dir: ?[]const u8 = cuda_dir_env orelse if (pathExists(io, local_vendor))
        (std.Io.Dir.cwd().realPathFileAlloc(io, local_vendor, b.allocator) catch local_vendor)
    else
        null;

    const ptxas_dirs = [_]?[]const u8{
        if (cuda_dir) |cd| b.fmt("{s}/bin", .{cd}) else null,
        cuda_dir,
        "/usr/local/cuda/bin",
        "/opt/cuda/bin",
        "/usr/bin",
    };
    const found_ptxas: ?[]const u8 = ptxas_user orelse if (firstExisting(b, io, &ptxas_dirs, &.{"ptxas"})) |hit|
        b.fmt("{s}/{s}", .{ hit.dir, hit.name })
    else
        null;

    const lt_dirs = [_]?[]const u8{
        cublas_dir_user,
        if (cuda_dir) |cd| b.fmt("{s}/lib64", .{cd}) else null,
        if (cuda_dir) |cd| b.fmt("{s}/lib/x86_64-linux-gnu", .{cd}) else null,
        if (cuda_dir) |cd| b.fmt("{s}/lib", .{cd}) else null,
        cuda_dir,
        "/usr/local/cuda/lib64",
        "/opt/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
    };
    const found_lt = firstExisting(b, io, &lt_dirs, &.{ "libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so" });

    const cuda_enabled = enable_cuda_opt orelse (found_ptxas != null and found_lt != null);
    const is_blackwell = std.mem.startsWith(u8, gpu_arch, "sm_120") or std.mem.startsWith(u8, gpu_arch, "sm_100");
    const enable_mxfp8 = b.option(bool, "mxfp8", "Enable Blackwell native MXFP8 training backend (sm_120a / sm_100a)") orelse (cuda_enabled and is_blackwell and found_lt != null);

    const qhn_mod = b.dependency("qhn", .{
        .target = target,
        .optimize = optimize,
        .cuda = enable_cuda_opt,
        .@"gpu-arch" = gpu_arch,
        .@"cuda-dir" = cuda_dir,
        .ptxas = ptxas_user,
        .@"cublas-dir" = cublas_dir_user,
        .@"cublas-so" = cublas_so_user,
    }).module("qhn");

    const train_opts = b.addOptions();
    train_opts.addOption(bool, "enable_mxfp8", enable_mxfp8);

    const lib_mod = b.addModule("qhn_train", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = enable_mxfp8,
        .imports = &.{.{ .name = "qhn", .module = qhn_mod }},
    });
    lib_mod.addOptions("train_options", train_opts);

    if (enable_mxfp8) {
        const ptxas_path = found_ptxas orelse @panic("MXFP8 enabled but ptxas not found; pass -Dptxas=... or -Dmxfp8=false");
        const lt_hit = found_lt orelse @panic("MXFP8 enabled but libcublasLt not found; pass -Dcublas-dir=... or -Dmxfp8=false");

        const emit_ptx = b.addSystemCommand(&.{ b.graph.zig_exe, "build-obj", "-target", "nvptx64-cuda", "-mcpu", gpu_arch, "-O", "ReleaseFast", "-fno-emit-bin" });
        emit_ptx.addFileArg(b.path("src/mxfp8_kernels.zig"));
        emit_ptx.addFileInput(b.path("src/ptx.zig"));
        const ptx_file = emit_ptx.addPrefixedOutputFileArg("-femit-asm=", "mxfp8.ptx");

        const run_ptxas = b.addSystemCommand(&.{ ptxas_path, b.fmt("-arch={s}", .{gpu_arch}), "-O3" });
        run_ptxas.addFileArg(ptx_file);
        run_ptxas.addArg("-o");
        lib_mod.addAnonymousImport("mxfp8_cubin", .{ .root_source_file = run_ptxas.addOutputFileArg("mxfp8.cubin") });
        lib_mod.addLibraryPath(.{ .cwd_relative = lt_hit.dir });
        lib_mod.addRPath(.{ .cwd_relative = lt_hit.dir });
        if (std.mem.eql(u8, lt_hit.name, "libcublasLt.so")) {
            lib_mod.linkSystemLibrary("cublasLt", .{});
        } else {
            lib_mod.addObjectFile(.{ .cwd_relative = b.fmt("{s}/{s}", .{ lt_hit.dir, lt_hit.name }) });
        }
    }

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = enable_mxfp8,
        .imports = &.{ .{ .name = "qhn", .module = qhn_mod }, .{ .name = "qhn_train", .module = lib_mod } },
    });
    exe_mod.addOptions("train_options", train_opts);
    b.installArtifact(b.addExecutable(.{ .name = "qhn-train", .root_module = exe_mod }));

    const tests = b.addTest(.{ .root_module = lib_mod });
    b.getInstallStep().dependOn(&tests.step);
    b.step("test", "Run qhn-train unit tests").dependOn(&b.addRunArtifact(tests).step);
}
