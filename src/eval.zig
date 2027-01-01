//! Multi-domain validation, checkpoint merging, & zero-overhead live telemetry probes (`src/eval.zig`).

const std = @import("std");
const qhn = @import("qhn");
const corpus = @import("corpus.zig");

pub const EvalResult = struct { name: []const u8, bytes: usize, bpb: f64 };

pub const LiveProbe = struct {
    gnorm: [2]f32 = .{ 0, 0 }, // dense, engram
    eng_uniq: usize = 0,
    eng_fill: f32 = 0,
    eng_v_rms: f32 = 0,
    ep_hit: [4]f32 = .{ 0, 0, 0, 0 }, // Tier 2 (H100) per-bank hit rate: 3B, 4B, 6B, 8B
    ep_fill: f32 = 0, // Tier 2 row coverage (8 x 1,024)
    ep_v_rms: f32 = 0, // Tier 2 learned V-bank RMS
    fir_c: [4]f32 = .{ 1, 0, 0, 0 },
    fir_im: f32 = 0,
    hc: [3]f32 = .{ 0, 0, 2 }, // so4_deg, hpost, hpre_ent
    bg: [4]f32 = .{ 0, 0, 1, 0 }, // mu_1d, q1d_im, al_2d, q2_beta
    bout_std: f32 = 0,
    eh: [3]f32 = .{ 1, 0, 0 }, // cos, e_rms, wh_rms
    st: [6]f32 = .{ 0, 0, 0, 0, 0, 0 }, // st1d_rms, st1d_im, st2d_rms, stq2_rms, q2_eta_rms, q2_fill
    pct: [4]f32 = .{ 0, 0, 0, 0 }, // p50, p90, p99, max
    tile_gain: f32 = 0,
};

fn evalDomainsImpl(gpa: std.mem.Allocator, io: std.Io, ctx: anytype, specs: []const corpus.DomainSpec, max_bytes: usize, out_results: []EvalResult) !f64 {
    std.debug.assert(out_results.len == specs.len);
    var sum_bpb: f64 = 0.0;
    for (specs, 0..) |sp, i| {
        const file = try std.Io.Dir.cwd().openFile(io, sp.bin_path, .{});
        defer file.close(io);
        const fsz: usize = @intCast((try file.stat(io)).size);
        const data = try gpa.alloc(u8, if (max_bytes > 0) @min(fsz, max_bytes) else fsz);
        defer gpa.free(data);
        _ = try file.readPositionalAll(io, data, 0);
        const bpb = try ctx.evalOne(gpa, data);
        out_results[i] = .{ .name = sp.name, .bytes = data.len, .bpb = bpb };
        sum_bpb += bpb;
    }
    return if (specs.len > 0) sum_bpb / @as(f64, @floatFromInt(specs.len)) else 0.0;
}

pub fn evalDomainsCpu(gpa: std.mem.Allocator, io: std.Io, model: *const qhn.cpu.CpuModel, specs: []const corpus.DomainSpec, max_bytes: usize, out_results: []EvalResult) !f64 {
    const Ctx = struct {
        m: *const qhn.cpu.CpuModel,
        fn evalOne(self: @This(), a: std.mem.Allocator, d: []const u8) !f64 {
            var logits: [256]f32 = undefined;
            return self.m.evalBytesBpb(a, d, &logits);
        }
    };
    return evalDomainsImpl(gpa, io, Ctx{ .m = model }, specs, max_bytes, out_results);
}

pub fn evalDomainsGpu(gpa: std.mem.Allocator, io: std.Io, eng: *qhn.gpu.GpuEngine, mod: *qhn.gpu.GpuModel, specs: []const corpus.DomainSpec, max_bytes: usize, out_results: []EvalResult) !f64 {
    if (!qhn.build_options.enable_cuda) return error.CudaDisabled;
    const Ctx = struct {
        e: *qhn.gpu.GpuEngine,
        m: *qhn.gpu.GpuModel,
        fn evalOne(self: @This(), _: std.mem.Allocator, d: []const u8) !f64 {
            return self.m.evalBytesBpb(self.e, d);
        }
    };
    return evalDomainsImpl(gpa, io, Ctx{ .e = eng, .m = mod }, specs, max_bytes, out_results);
}

pub fn probeScratchFloats(lay: qhn.ckpt.Layout, T: usize) usize {
    return @max(512 * lay.D, @max(lay.n_dense - lay.n_decay, @max(T, @max(lay.mHead() * lay.dHead(), lay.q2dStateFloats()))));
}

fn dlF32(eng: *const qhn.gpu.GpuEngine, d_src: qhn.cuda.CUdeviceptr, dst: []f32, comptime lbl: []const u8) void {
    qhn.cuda.checkCu(qhn.cuda.cuMemcpyDtoHAsync_v2(dst.ptr, d_src, dst.len * 4, eng.stream), lbl);
    eng.sync();
}

/// Piggybacks on `want_log`'s already-synced GPU state (`< 2 ms` once per `--log-every`, `0` kernels, `0` allocs).
pub fn probeLive(eng: *const qhn.gpu.GpuEngine, mod: *const qhn.gpu.GpuModel, opt: *const qhn.optim.MuonOptimizer, d_bst: qhn.cuda.CUdeviceptr, B: u32, C: u32, K: u32, grad_norm: f32, scratch: []f32) LiveProbe {
    var p = LiveProbe{};
    if (!qhn.build_options.enable_cuda) return p;
    const lay = mod.lay;
    const D = lay.D;
    const qd = D >> 2;
    const T: usize = @as(usize, B) * @as(usize, C) * @as(usize, K);

    const telem: *const [8]f32 = @ptrCast(@alignCast(opt.pinned_telem_raw.?));
    p.gnorm = .{ telem[1], @floatCast(@sqrt(@max(@as(f64, 0), @as(f64, grad_norm) * grad_norm - @as(f64, telem[1]) * telem[1]))) };

    if (lay.nSparse2d() > 0) {
        const n_s2d = lay.nSparse2d();
        const stot = lay.sTotalRows();
        const s1 = lay.s_rows;
        const s2 = stot - s1;
        const re = 2 * lay.d_s;
        p.eng_uniq = mod.engram.n_uniq;
        var f1: usize = 0;
        var f2: usize = 0;
        for (0..n_s2d) |si| {
            const vb = mod.engram.vs_f32[si * stot ..][0..stot];
            for (vb[0..s1]) |v| f1 += @intFromBool(v > 0.0);
            for (vb[s1..stot]) |v| f2 += @intFromBool(v > 0.0);
        }
        p.eng_fill = @floatCast(@as(f64, @floatFromInt(f1)) / @as(f64, @floatFromInt(@max(n_s2d * s1, 1))));
        p.ep_fill = @floatCast(@as(f64, @floatFromInt(f2)) / @as(f64, @floatFromInt(@max(n_s2d * s2, 1))));
        if (T > 0 and mod.engram.scratch_u32.len >= T * 8) {
            var hc_ep: [4]usize = .{ 0, 0, 0, 0 };
            for (0..T) |t| inline for (0..4) |bk| {
                hc_ep[bk] += @intFromBool(mod.engram.scratch_u32[t * 8 + 4 + bk] != 0xFFFF_FFFF);
            };
            const inv_t = 1.0 / @as(f64, @floatFromInt(T));
            inline for (0..4) |bk| p.ep_hit[bk] = @floatCast(@as(f64, @floatFromInt(hc_ep[bk])) * inv_t);
        }
        const n_u = @min(mod.engram.n_uniq, 2048);
        if (n_u > 0 and mod.engram.scratch_u32.len >= mod.engram.tok_cap * 8 + n_u) {
            const ur = mod.engram.scratch_u32[mod.engram.tok_cap * 8 ..][0..n_u];
            var vsq: f64 = 0;
            for (0..n_s2d) |si| {
                const blk = mod.engram.ms_f32[si * stot * re ..];
                for (ur) |row| for (blk[@as(usize, row) * re + lay.d_s ..][0..lay.d_s]) |v| {
                    vsq += @as(f64, v) * v;
                };
            }
            p.eng_v_rms = @floatCast(@sqrt(vsq / @as(f64, @floatFromInt(n_s2d * n_u * lay.d_s))));
        }
        if (s2 > 0) {
            var esq: f64 = 0;
            for (0..n_s2d) |si| {
                const blk = mod.engram.ms_f32[si * stot * re ..];
                for (s1..stot) |r| for (blk[r * re + lay.d_s ..][0..lay.d_s]) |v| {
                    esq += @as(f64, v) * v;
                };
            }
            p.ep_v_rms = @floatCast(@sqrt(esq / @as(f64, @floatFromInt(n_s2d * s2 * lay.d_s))));
        }
    }

    const n_eh = 256 * D;
    dlF32(eng, mod.d_W_f32, scratch[0 .. 2 * n_eh], "pr_eh");
    var eh: [3]f64 = .{ 0, 0, 0 };
    for (scratch[0..n_eh], scratch[n_eh .. 2 * n_eh]) |a, b| {
        eh[0] += @as(f64, a) * b;
        eh[1] += @as(f64, a) * a;
        eh[2] += @as(f64, b) * b;
    }
    p.eh = .{ @floatCast(eh[0] / (@sqrt(eh[1] * eh[2]) + 1.0e-12)), @floatCast(@sqrt(eh[1] / @as(f64, @floatFromInt(n_eh)))), @floatCast(@sqrt(eh[2] / @as(f64, @floatFromInt(n_eh)))) };

    const n_tail = lay.n_dense - lay.n_decay;
    dlF32(eng, mod.d_W_f32 + lay.n_decay * 4, scratch[0..n_tail], "pr_tail");
    const tail = scratch[0..n_tail];
    var bg_acc: [7]f64 = .{ 0, 0, 0, 0, 0, 0, 0 }; // mu, qim, n1, al, n2, q2b, nq
    var fir_sq: [5]f64 = .{ 0, 0, 0, 0, 0 }; // c0..c3, im
    for (0..lay.L) |l| {
        const bg = tail[lay.offBG(l) - lay.n_decay ..][0..D];
        if (lay.is1d(l)) {
            for (0..qd) |k| {
                const gt = qhn.quat.cayley(bg[k], bg[qd + k], bg[2 * qd + k], bg[3 * qd + k]).mu;
                const nm = @sqrt(@as(f64, gt.normSq()));
                bg_acc[0] += nm;
                bg_acc[1] += @sqrt(@as(f64, gt.x * gt.x + gt.y * gt.y + gt.z * gt.z)) / (nm + 1.0e-12);
                bg_acc[2] += 1;
            }
        } else if (lay.is2d(l)) {
            for (bg[lay.nHeads() .. lay.nHeads() + lay.nHeads() * lay.mHead()]) |dv| {
                bg_acc[3] += 1.0 / (1.0 + @as(f64, dv) * dv);
                bg_acc[4] += 1;
            }
        } else for (bg[0..lay.nHeads()]) |gv| {
            bg_acc[5] += qhn.quat.realBeta(gv);
            bg_acc[6] += 1;
        }
        const wf = tail[lay.offWFir(l) - lay.n_decay ..][0 .. 4 * D];
        for (0..4) |tau| for (0..qd) |k| {
            const q = wf[tau * D + 4 * k ..][0..4];
            const im: f64 = @as(f64, q[1]) * q[1] + @as(f64, q[2]) * q[2] + @as(f64, q[3]) * q[3];
            fir_sq[tau] += @as(f64, q[0]) * q[0] + im;
            fir_sq[4] += im;
        };
    }
    p.bg = .{ @floatCast(bg_acc[0] / @max(bg_acc[2], 1)), @floatCast(bg_acc[1] / @max(bg_acc[2], 1)), @floatCast(bg_acc[3] / @max(bg_acc[4], 1)), @floatCast(bg_acc[5] / @max(bg_acc[6], 1)) };
    for (0..4) |tau| p.fir_c[tau] = @floatCast(@sqrt(fir_sq[tau] / @as(f64, @floatFromInt(lay.L * qd))));
    p.fir_im = @floatCast(@sqrt(fir_sq[4] / (fir_sq[0] + fir_sq[1] + fir_sq[2] + fir_sq[3] + 1.0e-12)));

    var hc: [3]f64 = .{ 0, 0, 0 }; // deg, hpost, ent
    for (0..2 * lay.L) |k| {
        const bh = tail[lay.offBHc(k) - lay.n_decay ..][0..14];
        var pre: [4]f64 = undefined;
        var sp: [2]f64 = .{ 0, 0 };
        for (0..4) |s| {
            pre[s] = 0.5 * qhn.quat.sigAlg(bh[s]);
            sp[0] += pre[s];
            const po: f64 = 2.0 * qhn.quat.sigAlg(bh[4 + s]);
            sp[1] += po * po;
        }
        hc[1] += @sqrt(sp[1]);
        for (pre) |v| {
            const pr = v / (sp[0] + 1.0e-12);
            if (pr > 1.0e-12) hc[2] -= pr * @log2(pr);
        }
        const pu = std.math.clamp(@as(f64, qhn.quat.unitQuat1(bh[8], bh[9], bh[10]).q.r), -1, 1);
        const qu = std.math.clamp(@as(f64, qhn.quat.unitQuat1(bh[11], bh[12], bh[13]).q.r), -1, 1);
        hc[0] += (std.math.acos(pu) + std.math.acos(qu)) * (180.0 / std.math.pi);
    }
    const n_sub: f64 = @floatFromInt(2 * lay.L);
    p.hc = .{ @floatCast(hc[0] / n_sub), @floatCast(hc[1] / n_sub), @floatCast(hc[2] / n_sub) };

    const bo = tail[lay.offBOut() - lay.n_decay ..][0..256];
    var bstat: [2]f64 = .{ 0, 0 };
    for (bo) |v| {
        bstat[0] += v;
        bstat[1] += @as(f64, v) * v;
    }
    p.bout_std = @floatCast(@sqrt(@max(@as(f64, 0), bstat[1] / 256.0 - (bstat[0] / 256.0) * (bstat[0] / 256.0))));

    var st: [6]f64 = .{ 0, 0, 0, 0, 0, 0 }; // 1d, 1d_im, 2d, q2_u, q2_eta, q2_fill
    const H, const m_h, const mhdh, const q2_hf, const q2_sf = .{ lay.nHeads(), lay.mHead(), lay.mHead() * lay.dHead(), lay.q2dHeadFloats(), lay.q2dStateFloats() };
    for (0..lay.L) |l| {
        const base = lay.offState(l) * @as(usize, B);
        if (lay.is1d(l)) {
            dlF32(eng, d_bst + base * 4, scratch[0..D], "pr_s1");
            for (0..qd) |k| {
                const q = scratch[4 * k ..][0..4];
                const im: f64 = @as(f64, q[1]) * q[1] + @as(f64, q[2]) * q[2] + @as(f64, q[3]) * q[3];
                st[0] += @as(f64, q[0]) * q[0] + im;
                st[1] += im;
            }
        } else if (lay.is2d(l)) {
            for (0..H) |h| {
                dlF32(eng, d_bst + (base + h * @as(usize, B) * mhdh) * 4, scratch[0..mhdh], "pr_s2");
                for (scratch[0..mhdh]) |v| st[2] += @as(f64, v) * v;
            }
        } else {
            dlF32(eng, d_bst + base * 4, scratch[0..q2_sf], "pr_sq2");
            for (0..H) |h| {
                const hs = scratch[h * q2_hf ..][0..q2_hf];
                for (hs[m_h * m_h ..][0..mhdh]) |v| st[3] += @as(f64, v) * v;
                for (hs[m_h * m_h + mhdh ..][0..m_h]) |ev| {
                    st[4] += @as(f64, ev) * ev;
                    st[5] += @floatFromInt(@intFromBool(ev != 0.0));
                }
            }
        }
    }
    const n2_e: f64 = @floatFromInt(@max(lay.n2d() * H * mhdh, 1));
    const nq_u: f64 = @floatFromInt(@max(lay.nQ2d() * H * mhdh, 1));
    const nq_s: f64 = @floatFromInt(@max(lay.nQ2d() * H * m_h, 1));
    p.st = .{ @floatCast(@sqrt(st[0] / @as(f64, @floatFromInt(lay.n1d() * D)))), @floatCast(@sqrt(st[1] / (st[0] + 1.0e-12))), @floatCast(@sqrt(st[2] / n2_e)), @floatCast(@sqrt(st[3] / nq_u)), @floatCast(@sqrt(st[4] / nq_s)), @floatCast(st[5] / nq_s) };

    if (T > 0) {
        dlF32(eng, opt.d_step_loss, scratch[0..T], "pr_loss");
        const ls = scratch[0..T];
        if (K > 1) {
            const tt: usize = @as(usize, B) * @as(usize, C);
            var tg: [4]f64 = .{ 0, 0, 0, 0 };
            for (ls[0..tt], ls[T - tt .. T]) |a, b| {
                if (a > 0) {
                    tg[0] += a;
                    tg[1] += 1;
                }
                if (b > 0) {
                    tg[2] += b;
                    tg[3] += 1;
                }
            }
            if (tg[1] > 0 and tg[3] > 0) p.tile_gain = @floatCast((tg[0] / tg[1] - tg[2] / tg[3]) * std.math.log2e);
        }
        std.mem.sort(f32, ls, {}, std.sort.asc(f32));
        p.pct = .{ @floatCast(@as(f64, ls[(T * 50) / 100]) * std.math.log2e), @floatCast(@as(f64, ls[(T * 90) / 100]) * std.math.log2e), @floatCast(@as(f64, ls[(T * 99) / 100]) * std.math.log2e), @floatCast(@as(f64, ls[T - 1]) * std.math.log2e) };
    }
    return p;
}

/// Linearly merges N checkpoints (`sum_i w_i * W_i`, normalized weights) into `dst`.
pub fn mergeLinear(models: []const qhn.cpu.CpuModel, weights: []const f64, dst: *qhn.cpu.CpuModel) !void {
    if (models.len == 0 or models.len != weights.len) return error.InvalidMergeInput;
    var w_sum: f64 = 0.0;
    for (weights) |w| w_sum += w;
    if (w_sum <= 0.0) return error.InvalidMergeWeights;
    for (models) |m| if (m.lay.D != dst.lay.D or m.lay.L != dst.lay.L or m.lay.M != dst.lay.M) return error.ShapeMismatch;
    @memset(dst.W, 0.0);
    var max_step: u64 = 0;
    for (models, weights) |m, w| {
        const scale: f64 = w / w_sum;
        for (0..dst.lay.n_total) |i| dst.W[i] += @floatCast(@as(f64, m.W[i]) * scale);
        max_step = @max(max_step, m.opt_step);
    }
    dst.opt_step = max_step;
}

/// Spherical linear interpolation (`SLERP(a, b, t)`) per parameter tensor for 2 checkpoints.
pub fn mergeSlerp(a: *const qhn.cpu.CpuModel, b: *const qhn.cpu.CpuModel, t: f64, dst: *qhn.cpu.CpuModel) !void {
    if (a.lay.D != b.lay.D or a.lay.L != b.lay.L or a.lay.M != b.lay.M or dst.lay.D != a.lay.D or dst.lay.L != a.lay.L or dst.lay.M != a.lay.M) return error.ShapeMismatch;
    var s: [3]f64 = .{ 0, 0, 0 };
    for (a.W, b.W) |va, vb| {
        s[0] += @as(f64, va) * vb;
        s[1] += @as(f64, va) * va;
        s[2] += @as(f64, vb) * vb;
    }
    const den = @sqrt(s[1] * s[2]);
    const theta = std.math.acos(if (den > 1.0e-12) std.math.clamp(s[0] / den, -1.0, 1.0) else 1.0);
    const sa = if (theta < 1.0e-4) 1.0 - t else @sin((1.0 - t) * theta) / @sin(theta);
    const sb = if (theta < 1.0e-4) t else @sin(t * theta) / @sin(theta);
    for (a.W, b.W, dst.W) |va, vb, *vo| vo.* = @floatCast(sa * va + sb * vb);
    dst.opt_step = @max(a.opt_step, b.opt_step);
}
