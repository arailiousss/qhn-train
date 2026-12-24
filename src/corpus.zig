//! Multi-domain weighted `bin+idx` positional corpus blender (`src/corpus.zig`).
//!
//! Streams arbitrarily large (`10 GB`–`100+ GB`) byte corpora via positional
//! `pread` (`readPositionalAll`) with `< 4 MB` RAM footprint, deterministic
//! SplitMix64 sampling, and exact per-lane cursors persisted in `.qstate`.

const std = @import("std");
const pack = @import("pack.zig");

pub const MAX_DOMAINS: usize = 16;

pub const LaneCursor = extern struct {
    domain_idx: u32 = 0,
    _pad: u32 = 0,
    doc_idx: u64 = 0,
    byte_off: u64 = 0,
    doc_len: u64 = 0,
};

pub const DomainSpec = struct {
    name: []const u8,
    weight: f64,
    bin_path: []const u8,
};

pub const DomainShard = struct {
    name: []u8,
    weight: f64,
    cum_weight: f64,
    bin_file: std.Io.File,
    bin_size: u64,
    idx_file: ?std.Io.File = null,
    n_docs: u64 = 1,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, spec: DomainSpec) !DomainShard {
        const bin_file = try std.Io.Dir.cwd().openFile(io, spec.bin_path, .{});
        errdefer bin_file.close(io);
        const bin_size: u64 = (try bin_file.stat(io)).size;
        if (bin_size < 2) return error.CorpusTooSmall;

        // Auto-detect companion `.idx` if `spec.bin_path` ends with `.bin`.
        var idx_file: ?std.Io.File = null;
        var n_docs: u64 = 1;
        if (std.mem.endsWith(u8, spec.bin_path, ".bin")) {
            const idx_path = try std.fmt.allocPrint(gpa, "{s}.idx", .{spec.bin_path[0 .. spec.bin_path.len - 4]});
            defer gpa.free(idx_path);
            if (std.Io.Dir.cwd().openFile(io, idx_path, .{})) |f| {
                const isz = (try f.stat(io)).size;
                var magic: [8]u8 = undefined;
                if (isz >= 24 and (try f.readPositionalAll(io, &magic, 0)) == 8 and std.mem.eql(u8, &magic, &pack.IDX_MAGIC)) {
                    idx_file = f;
                    n_docs = (isz - 8) / 8 - 1;
                    if (n_docs == 0) return error.EmptyIndex;
                } else {
                    f.close(io);
                }
            } else |_| {}
        }

        return .{ .name = try gpa.dupe(u8, spec.name), .weight = spec.weight, .cum_weight = 0.0, .bin_file = bin_file, .bin_size = bin_size, .idx_file = idx_file, .n_docs = n_docs };
    }

    pub fn close(self: *DomainShard, gpa: std.mem.Allocator, io: std.Io) void {
        self.bin_file.close(io);
        if (self.idx_file) |f| f.close(io);
        gpa.free(self.name);
    }

    pub fn docSpan(self: *const DomainShard, io: std.Io, doc_idx: u64) !struct { start: u64, len: u64 } {
        if (self.idx_file) |f| {
            const di = doc_idx % self.n_docs;
            var raw: [16]u8 = undefined;
            const off: u64 = 8 + di * 8;
            if ((try f.readPositionalAll(io, &raw, off)) != 16) return error.CorruptIndex;
            const s = std.mem.readInt(u64, raw[0..8], .little);
            const e = std.mem.readInt(u64, raw[8..16], .little);
            if (e < s or e > self.bin_size) return error.CorruptIndex;
            return .{ .start = s, .len = e - s };
        }
        return .{ .start = 0, .len = self.bin_size };
    }
};

/// Parses either a plain path (`data/enwik8`) or weighted multi-domain specs
/// (`web:0.45:data/web.bin,code:0.25:data/code.bin,math:0.20:data/math.bin`).
pub fn parseDomainSpecs(gpa: std.mem.Allocator, raw: []const u8) ![]DomainSpec {
    var list: std.ArrayListUnmanaged(DomainSpec) = .empty;
    errdefer list.deinit(gpa);
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |item| {
        const entry = std.mem.trim(u8, item, " \t");
        if (entry.len == 0) continue;
        const c1 = std.mem.indexOfScalar(u8, entry, ':');
        if (c1) |idx1| {
            const rest = entry[idx1 + 1 ..];
            if (std.mem.indexOfScalar(u8, rest, ':')) |idx2| {
                const name = entry[0..idx1];
                const w = try std.fmt.parseFloat(f64, rest[0..idx2]);
                const path = rest[idx2 + 1 ..];
                if (w <= 0.0 or path.len == 0) return error.InvalidDataSpec;
                try list.append(gpa, .{ .name = name, .weight = w, .bin_path = path });
            } else {
                try list.append(gpa, .{ .name = entry[0..idx1], .weight = 1.0, .bin_path = rest });
            }
        } else {
            try list.append(gpa, .{ .name = "default", .weight = 1.0, .bin_path = entry });
        }
    }
    if (list.items.len == 0 or list.items.len > MAX_DOMAINS) return error.InvalidDataSpec;
    return list.toOwnedSlice(gpa);
}

fn splitMix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn randUnit(state: *u64) f64 {
    return @as(f64, @floatFromInt(splitMix64(state) >> 11)) * (1.0 / 9007199254740992.0);
}

const READ_AHEAD: usize = 16384;

const LaneCache = struct {
    domain_idx: u32 = std.math.maxInt(u32),
    base_off: u64 = 0,
    len: usize = 0,
    buf: [READ_AHEAD]u8 = undefined,
};

pub const CorpusBlender = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    domains: []DomainShard,
    lanes: []LaneCursor,
    caches: []LaneCache,
    rng_state: u64,
    scratch: []u8,
    reset_on_doc: bool = true,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, specs: []const DomainSpec, B: u32, seed: u64, max_kc: usize, reset_on_doc: bool) !CorpusBlender {
        const domains = try gpa.alloc(DomainShard, specs.len);
        var opened: usize = 0;
        errdefer {
            for (domains[0..opened]) |*d| d.close(gpa, io);
            gpa.free(domains);
        }
        var total_w: f64 = 0.0;
        for (specs, 0..) |sp, i| {
            domains[i] = try DomainShard.open(gpa, io, sp);
            opened += 1;
            total_w += sp.weight;
        }
        var acc: f64 = 0.0;
        for (domains) |*d| {
            d.weight /= total_w;
            acc += d.weight;
            d.cum_weight = acc;
        }
        domains[domains.len - 1].cum_weight = 1.0;

        const lanes = try gpa.alloc(LaneCursor, B);
        errdefer gpa.free(lanes);
        const caches = try gpa.alloc(LaneCache, B);
        errdefer gpa.free(caches);
        for (caches) |*c| c.* = .{};
        const scratch = try gpa.alloc(u8, max_kc + 2);
        errdefer gpa.free(scratch);
        var self = CorpusBlender{
            .gpa = gpa,
            .io = io,
            .domains = domains,
            .lanes = lanes,
            .caches = caches,
            .rng_state = if (seed == 0) 0x20260727 else seed,
            .scratch = scratch,
            .reset_on_doc = reset_on_doc,
        };
        for (0..B) |bi| try self.assignFreshDoc(bi, true);
        return self;
    }

    pub fn deinit(self: *CorpusBlender) void {
        for (self.domains) |*d| d.close(self.gpa, self.io);
        self.gpa.free(self.domains);
        self.gpa.free(self.lanes);
        self.gpa.free(self.caches);
        self.gpa.free(self.scratch);
    }

    /// Deterministic 64-bit fingerprint of domain count, order, byte sizes, and doc counts for `--resume` safety.
    pub fn fingerprint(self: *const CorpusBlender) u64 {
        var h = std.hash.Wyhash.init(0x51484e5f434f5250);
        const n: u64 = self.domains.len;
        h.update(std.mem.asBytes(&n));
        for (self.domains) |d| {
            h.update(std.mem.asBytes(&d.bin_size));
            h.update(std.mem.asBytes(&d.n_docs));
        }
        return h.final();
    }

    fn readCached(self: *CorpusBlender, lane_i: usize, dom_i: u32, file_off: u64, dst: []u8) !usize {
        const dom = &self.domains[dom_i];
        if (dst.len >= READ_AHEAD) return dom.bin_file.readPositionalAll(self.io, dst, file_off);
        var lc = &self.caches[lane_i];
        if (lc.domain_idx != dom_i or file_off < lc.base_off or file_off + dst.len > lc.base_off + lc.len) {
            lc.domain_idx = dom_i;
            lc.base_off = file_off;
            lc.len = try dom.bin_file.readPositionalAll(self.io, &lc.buf, file_off);
        }
        const rel: usize = @intCast(file_off - lc.base_off);
        const avail = if (rel < lc.len) @min(dst.len, lc.len - rel) else 0;
        if (avail > 0) @memcpy(dst[0..avail], lc.buf[rel..][0..avail]);
        return avail;
    }

    fn pickDomain(self: *CorpusBlender) u32 {
        if (self.domains.len == 1) return 0;
        const u = randUnit(&self.rng_state);
        for (self.domains, 0..) |d, i| {
            if (u <= d.cum_weight) return @intCast(i);
        }
        return @intCast(self.domains.len - 1);
    }

    fn assignFreshDoc(self: *CorpusBlender, lane_i: usize, stagger_single_doc: bool) !void {
        const di = self.pickDomain();
        const dom = &self.domains[di];
        if (dom.idx_file == null) {
            const stride = dom.bin_size / @max(@as(usize, 1), self.lanes.len);
            self.lanes[lane_i] = .{ .domain_idx = di, .doc_idx = 0, .byte_off = if (stagger_single_doc) @as(u64, lane_i) * stride else 0, .doc_len = dom.bin_size };
            return;
        }
        var attempt: usize = 0;
        while (attempt < 16) : (attempt += 1) {
            const doc_idx = splitMix64(&self.rng_state) % dom.n_docs;
            const span = try dom.docSpan(self.io, doc_idx);
            if (span.len >= 2) {
                self.lanes[lane_i] = .{ .domain_idx = di, .doc_idx = doc_idx, .byte_off = 0, .doc_len = span.len };
                return;
            }
        }
        const span = try dom.docSpan(self.io, 0);
        self.lanes[lane_i] = .{ .domain_idx = di, .doc_idx = 0, .byte_off = 0, .doc_len = span.len };
    }

    /// Fills `[K, B, C]` `(seq, tgt)` tiles and sets `lane_resets[bi] = true` whenever a lane
    /// begins a new document (caller invokes `mod.resetLane` before stepping GPU).
    pub fn fillStepTiles(self: *CorpusBlender, B: u32, C: u32, K: u32, seq: []i16, tgt: []i32, lane_resets: []bool) !u64 {
        const tile_T: usize = @as(usize, B) * @as(usize, C);
        const KC: usize = @as(usize, K) * @as(usize, C);
        std.debug.assert(seq.len == tile_T * @as(usize, K) and tgt.len == seq.len and lane_resets.len == B);
        var active_bytes: u64 = 0;

        for (0..B) |bi| {
            lane_resets[bi] = false;
            var lc = &self.lanes[bi];
            if (lc.byte_off + 1 >= lc.doc_len) {
                try self.assignFreshDoc(bi, false);
                lane_resets[bi] = self.reset_on_doc;
            }

            if (self.reset_on_doc) {
                const dom_i: u32 = lc.domain_idx % @as(u32, @intCast(self.domains.len));
                const span = try self.domains[dom_i].docSpan(self.io, lc.doc_idx);
                const avail: usize = @intCast(@min(@as(u64, KC), span.len - 1 - lc.byte_off));
                const got = try self.readCached(bi, dom_i, span.start + lc.byte_off, self.scratch[0 .. avail + 1]);
                const valid = if (got > 1) got - 1 else 0;
                for (0..K) |ki| {
                    const dst = ki * tile_T + bi * C;
                    for (0..C) |ci| {
                        const p = ki * C + ci;
                        if (p < valid) {
                            seq[dst + ci] = self.scratch[p];
                            tgt[dst + ci] = self.scratch[p + 1];
                        } else {
                            seq[dst + ci] = 0;
                            tgt[dst + ci] = -1;
                        }
                    }
                }
                lc.byte_off += valid;
                active_bytes += valid;
            } else {
                // Continuous packed stream (`\n` separator between documents, 100% tile utilization).
                var filled: usize = 0;
                while (filled < KC + 1) {
                    if (lc.byte_off >= lc.doc_len) {
                        self.scratch[filled] = '\n';
                        filled += 1;
                        try self.assignFreshDoc(bi, false);
                        continue;
                    }
                    const dom_i: u32 = lc.domain_idx % @as(u32, @intCast(self.domains.len));
                    const span = try self.domains[dom_i].docSpan(self.io, lc.doc_idx);
                    const need = (KC + 1) - filled;
                    const take: usize = @intCast(@min(@as(u64, need), span.len - lc.byte_off));
                    const got = try self.readCached(bi, dom_i, span.start + lc.byte_off, self.scratch[filled..][0..take]);
                    if (got == 0) {
                        lc.byte_off = lc.doc_len;
                        continue;
                    }
                    filled += got;
                    lc.byte_off += got;
                }
                for (0..K) |ki| {
                    const dst = ki * tile_T + bi * C;
                    for (0..C) |ci| {
                        const p = ki * C + ci;
                        seq[dst + ci] = self.scratch[p];
                        tgt[dst + ci] = self.scratch[p + 1];
                    }
                }
                // Back up 1 byte so the final `tgt` becomes next step's first `seq`.
                if (lc.byte_off > 0) lc.byte_off -= 1;
                active_bytes += KC;
            }
        }
        return active_bytes;
    }
};
