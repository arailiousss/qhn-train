//! Pure-Zig streaming corpus packer (`src/pack.zig`).
//!
//! Converts raw UTF-8 text, JSONL (plain / `.gz` / `.zst`), and Apache Parquet
//! (`UNCOMPRESSED` / `SNAPPY` / `GZIP` / `ZSTD`, `DATA_PAGE` v1/v2, `PLAIN` /
//! `RLE_DICTIONARY` / `DELTA_LENGTH_BYTE_ARRAY`) directly into contiguous
//! `<prefix>.bin` + `<prefix>.idx` (`"QHNIDX01"` + `(n_docs + 1) * u64` offsets)
//! shards with UTF-8 validation and optional Wyhash exact deduplication.

const std = @import("std");

pub const IDX_MAGIC: [8]u8 = "QHNIDX01".*;

pub const PackOptions = struct {
    column: []const u8 = "text",
    min_bytes: usize = 64,
    max_bytes: u64 = 0, // 0 = unlimited
    dedup: bool = true,
    chunk_text_bytes: usize = 0, // >0 splits plain text into fixed-size docs
};

pub const PackStats = struct {
    docs_written: u64 = 0,
    bytes_written: u64 = 0,
    docs_skipped_short: u64 = 0,
    docs_skipped_utf8: u64 = 0,
    docs_skipped_dup: u64 = 0,
};

pub const ShardWriter = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    bin_file: std.Io.File,
    idx_file: std.Io.File,
    bin_buf: []u8,
    bin_pos: usize = 0,
    idx_buf: []u8,
    idx_pos: usize = 0,
    opts: PackOptions,
    stats: PackStats = .{},
    seen: std.AutoHashMapUnmanaged(u64, void) = .{},
    reached_limit: bool = false,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, out_prefix: []const u8, opts: PackOptions) !ShardWriter {
        const bin_path = try std.fmt.allocPrint(gpa, "{s}.bin", .{out_prefix});
        defer gpa.free(bin_path);
        const idx_path = try std.fmt.allocPrint(gpa, "{s}.idx", .{out_prefix});
        defer gpa.free(idx_path);

        const bin_file = try std.Io.Dir.cwd().createFile(io, bin_path, .{ .truncate = true });
        errdefer bin_file.close(io);
        const idx_file = try std.Io.Dir.cwd().createFile(io, idx_path, .{ .truncate = true });
        errdefer idx_file.close(io);

        const bin_buf = try gpa.alloc(u8, 1024 * 1024);
        errdefer gpa.free(bin_buf);
        const idx_buf = try gpa.alloc(u8, 64 * 1024);
        errdefer gpa.free(idx_buf);

        var self = ShardWriter{
            .gpa = gpa,
            .io = io,
            .bin_file = bin_file,
            .idx_file = idx_file,
            .bin_buf = bin_buf,
            .idx_buf = idx_buf,
            .opts = opts,
        };
        try self.writeIdxBytes(&IDX_MAGIC);
        try self.writeIdxU64(0);
        return self;
    }

    pub fn deinit(self: *ShardWriter) void {
        self.flush() catch {};
        self.bin_file.close(self.io);
        self.idx_file.close(self.io);
        self.gpa.free(self.bin_buf);
        self.gpa.free(self.idx_buf);
        self.seen.deinit(self.gpa);
    }

    pub fn flush(self: *ShardWriter) !void {
        if (self.bin_pos > 0) {
            try self.bin_file.writeStreamingAll(self.io, self.bin_buf[0..self.bin_pos]);
            self.bin_pos = 0;
        }
        if (self.idx_pos > 0) {
            try self.idx_file.writeStreamingAll(self.io, self.idx_buf[0..self.idx_pos]);
            self.idx_pos = 0;
        }
    }

    fn writeBinBytes(self: *ShardWriter, data: []const u8) !void {
        if (data.len >= self.bin_buf.len) {
            if (self.bin_pos > 0) {
                try self.bin_file.writeStreamingAll(self.io, self.bin_buf[0..self.bin_pos]);
                self.bin_pos = 0;
            }
            try self.bin_file.writeStreamingAll(self.io, data);
            return;
        }
        if (self.bin_pos + data.len > self.bin_buf.len) {
            try self.bin_file.writeStreamingAll(self.io, self.bin_buf[0..self.bin_pos]);
            self.bin_pos = 0;
        }
        @memcpy(self.bin_buf[self.bin_pos..][0..data.len], data);
        self.bin_pos += data.len;
    }

    fn writeIdxBytes(self: *ShardWriter, data: []const u8) !void {
        if (self.idx_pos + data.len > self.idx_buf.len) {
            try self.idx_file.writeStreamingAll(self.io, self.idx_buf[0..self.idx_pos]);
            self.idx_pos = 0;
        }
        @memcpy(self.idx_buf[self.idx_pos..][0..data.len], data);
        self.idx_pos += data.len;
    }

    fn writeIdxU64(self: *ShardWriter, v: u64) !void {
        var b: [8]u8 = undefined;
        std.mem.writeInt(u64, &b, v, .little);
        try self.writeIdxBytes(&b);
    }

    pub fn pushDoc(self: *ShardWriter, raw: []const u8) !void {
        if (self.reached_limit) return;
        const doc = std.mem.trim(u8, raw, " \t\r\n");
        if (doc.len < self.opts.min_bytes) {
            self.stats.docs_skipped_short += 1;
            return;
        }
        if (!std.unicode.utf8ValidateSlice(doc)) {
            self.stats.docs_skipped_utf8 += 1;
            return;
        }
        if (self.opts.dedup) {
            const h = std.hash.Wyhash.hash(0x9e3779b97f4a7c15, doc);
            const gop = try self.seen.getOrPut(self.gpa, h);
            if (gop.found_existing) {
                self.stats.docs_skipped_dup += 1;
                return;
            }
        }
        if (self.opts.max_bytes > 0 and self.stats.bytes_written + doc.len > self.opts.max_bytes) {
            self.reached_limit = true;
            return;
        }
        try self.writeBinBytes(doc);
        self.stats.bytes_written += doc.len;
        self.stats.docs_written += 1;
        try self.writeIdxU64(self.stats.bytes_written);
        if (self.opts.max_bytes > 0 and self.stats.bytes_written >= self.opts.max_bytes) {
            self.reached_limit = true;
        }
    }
};

// ============================================================================
// Codec Decompression (Snappy + Gzip + Zstd, 100% pure Zig)
// ============================================================================

pub fn decompressSnappy(gpa: std.mem.Allocator, src: []const u8) ![]u8 {
    var pos: usize = 0;
    var ulen: u64 = 0;
    var shift: u6 = 0;
    while (pos < src.len) {
        const b = src[pos];
        pos += 1;
        ulen |= @as(u64, b & 0x7f) << shift;
        if ((b & 0x80) == 0) break;
        if (shift >= 56) return error.InvalidSnappy;
        shift += 7;
    }
    const out = try gpa.alloc(u8, @intCast(ulen));
    errdefer gpa.free(out);
    var dst: usize = 0;
    while (pos < src.len) {
        const tag = src[pos];
        pos += 1;
        const kind = tag & 0x03;
        if (kind == 0) {
            var lit_len: usize = @as(usize, tag >> 2) + 1;
            if (lit_len > 60) {
                const extra = lit_len - 60;
                if (pos + extra > src.len) return error.InvalidSnappy;
                lit_len = 0;
                for (0..extra) |i| lit_len |= @as(usize, src[pos + i]) << @intCast(8 * i);
                pos += extra;
                lit_len += 1;
            }
            if (pos + lit_len > src.len or dst + lit_len > out.len) return error.InvalidSnappy;
            @memcpy(out[dst..][0..lit_len], src[pos..][0..lit_len]);
            pos += lit_len;
            dst += lit_len;
        } else {
            var copy_len: usize = 0;
            var offset: usize = 0;
            if (kind == 1) {
                if (pos >= src.len) return error.InvalidSnappy;
                copy_len = ((@as(usize, tag) >> 2) & 0x07) + 4;
                offset = ((@as(usize, tag) & 0xe0) << 3) | @as(usize, src[pos]);
                pos += 1;
            } else if (kind == 2) {
                if (pos + 2 > src.len) return error.InvalidSnappy;
                copy_len = (@as(usize, tag) >> 2) + 1;
                offset = std.mem.readInt(u16, src[pos..][0..2], .little);
                pos += 2;
            } else {
                if (pos + 4 > src.len) return error.InvalidSnappy;
                copy_len = (@as(usize, tag) >> 2) + 1;
                offset = std.mem.readInt(u32, src[pos..][0..4], .little);
                pos += 4;
            }
            if (offset == 0 or offset > dst or dst + copy_len > out.len) return error.InvalidSnappy;
            for (0..copy_len) |_| {
                out[dst] = out[dst - offset];
                dst += 1;
            }
        }
    }
    if (dst != out.len) return error.InvalidSnappy;
    return out;
}

fn decompressCodec(gpa: std.mem.Allocator, codec: i32, src: []const u8, expected_len: usize) ![]u8 {
    switch (codec) {
        0 => { // UNCOMPRESSED
            const out = try gpa.alloc(u8, src.len);
            @memcpy(out, src);
            return out;
        },
        1 => return decompressSnappy(gpa, src),
        2 => { // GZIP
            var out: std.Io.Writer.Allocating = .init(gpa);
            errdefer out.deinit();
            try out.ensureTotalCapacity(expected_len);
            var in: std.Io.Reader = .fixed(src);
            var dec: std.compress.flate.Decompress = .init(&in, .gzip, &.{});
            _ = try dec.reader.streamRemaining(&out.writer);
            return out.toOwnedSlice();
        },
        6 => { // ZSTD
            var out: std.Io.Writer.Allocating = .init(gpa);
            errdefer out.deinit();
            try out.ensureTotalCapacity(expected_len);
            var in: std.Io.Reader = .fixed(src);
            var dec: std.compress.zstd.Decompress = .init(&in, &.{}, .{});
            _ = try dec.reader.streamRemaining(&out.writer);
            return out.toOwnedSlice();
        },
        else => return error.UnsupportedParquetCodec,
    }
}

// ============================================================================
// Thrift Compact Protocol & Parquet Reader (Columnar String Extraction)
// ============================================================================

const CompactReader = struct {
    data: []const u8,
    pos: usize = 0,

    fn readByte(self: *CompactReader) !u8 {
        if (self.pos >= self.data.len) return error.UnexpectedEof;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    fn readVarU64(self: *CompactReader) !u64 {
        var res: u64 = 0;
        var shift: u6 = 0;
        while (true) {
            const b = try self.readByte();
            res |= @as(u64, b & 0x7f) << shift;
            if ((b & 0x80) == 0) return res;
            if (shift >= 63) return error.InvalidThrift;
            shift += 7;
        }
    }

    fn readVarI64(self: *CompactReader) !i64 {
        const u = try self.readVarU64();
        return @bitCast((u >> 1) ^ (~(u & 1) +% 1));
    }

    fn readVarI32(self: *CompactReader) !i32 {
        return @intCast(try self.readVarI64());
    }

    fn readBinary(self: *CompactReader) ![]const u8 {
        const len: usize = @intCast(try self.readVarU64());
        if (self.pos + len > self.data.len) return error.UnexpectedEof;
        const s = self.data[self.pos..][0..len];
        self.pos += len;
        return s;
    }

    const FieldHeader = struct { id: i16, kind: u4 };

    fn readFieldHeader(self: *CompactReader, last_id: *i16) !?FieldHeader {
        const b = try self.readByte();
        if (b == 0) return null;
        const delta: i16 = @intCast(b >> 4);
        const kind: u4 = @intCast(b & 0x0f);
        const id: i16 = if (delta == 0) @intCast(try self.readVarI64()) else last_id.* + delta;
        last_id.* = id;
        return .{ .id = id, .kind = kind };
    }

    const ListHeader = struct { elem_kind: u4, len: usize };

    fn readListHeader(self: *CompactReader) !ListHeader {
        const b = try self.readByte();
        const sz_nibble: usize = b >> 4;
        const elem_kind: u4 = @intCast(b & 0x0f);
        const len: usize = if (sz_nibble == 15) @intCast(try self.readVarU64()) else sz_nibble;
        return .{ .elem_kind = elem_kind, .len = len };
    }

    fn skip(self: *CompactReader, kind: u4) anyerror!void {
        switch (kind) {
            1, 2 => {},
            3 => _ = try self.readByte(),
            4, 5, 6 => _ = try self.readVarU64(),
            7 => {
                if (self.pos + 8 > self.data.len) return error.UnexpectedEof;
                self.pos += 8;
            },
            8 => _ = try self.readBinary(),
            9, 10 => {
                const lh = try self.readListHeader();
                for (0..lh.len) |_| try self.skip(lh.elem_kind);
            },
            11 => {
                const len: usize = @intCast(try self.readVarU64());
                if (len > 0) {
                    const kv = try self.readByte();
                    const kk: u4 = @intCast(kv >> 4);
                    const vk: u4 = @intCast(kv & 0x0f);
                    for (0..len) |_| {
                        try self.skip(kk);
                        try self.skip(vk);
                    }
                }
            },
            12 => {
                var lid: i16 = 0;
                while (try self.readFieldHeader(&lid)) |fh| try self.skip(fh.kind);
            },
            else => return error.InvalidThrift,
        }
    }
};

const ColChunkMeta = struct {
    codec: i32 = 0,
    num_values: i64 = 0,
    total_compressed_size: i64 = 0,
    data_page_offset: i64 = 0,
    dict_page_offset: i64 = -1,
    phys_type: i32 = -1,
    matches_col: bool = false,
};

const PageHeader = struct {
    page_type: i32 = -1,
    uncompressed_size: usize = 0,
    compressed_size: usize = 0,
    num_values: usize = 0,
    num_nulls: usize = 0,
    encoding: i32 = 0,
    def_byte_len: usize = 0,
    rep_byte_len: usize = 0,
    is_compressed: bool = true,
};

fn parsePageHeader(r: *CompactReader) !PageHeader {
    var ph = PageHeader{};
    var lid: i16 = 0;
    while (try r.readFieldHeader(&lid)) |fh| {
        switch (fh.id) {
            1 => ph.page_type = try r.readVarI32(),
            2 => ph.uncompressed_size = @intCast(try r.readVarI32()),
            3 => ph.compressed_size = @intCast(try r.readVarI32()),
            5 => { // DataPageHeader (v1)
                var sl: i16 = 0;
                while (try r.readFieldHeader(&sl)) |sf| switch (sf.id) {
                    1 => ph.num_values = @intCast(try r.readVarI32()),
                    2 => ph.encoding = try r.readVarI32(),
                    else => try r.skip(sf.kind),
                };
            },
            7 => { // DictionaryPageHeader
                var sl: i16 = 0;
                while (try r.readFieldHeader(&sl)) |sf| switch (sf.id) {
                    1 => ph.num_values = @intCast(try r.readVarI32()),
                    2 => ph.encoding = try r.readVarI32(),
                    else => try r.skip(sf.kind),
                };
            },
            8 => { // DataPageHeaderV2
                var sl: i16 = 0;
                while (try r.readFieldHeader(&sl)) |sf| switch (sf.id) {
                    1 => ph.num_values = @intCast(try r.readVarI32()),
                    2 => ph.num_nulls = @intCast(try r.readVarI32()),
                    4 => ph.encoding = try r.readVarI32(),
                    5 => ph.def_byte_len = @intCast(try r.readVarI32()),
                    6 => ph.rep_byte_len = @intCast(try r.readVarI32()),
                    7 => ph.is_compressed = (sf.kind == 1),
                    else => try r.skip(sf.kind),
                };
            },
            else => try r.skip(fh.kind),
        }
    }
    return ph;
}

fn decodeRleBitPacked(gpa: std.mem.Allocator, data: []const u8, bit_width: u6, count: usize) ![]u32 {
    const out = try gpa.alloc(u32, count);
    errdefer gpa.free(out);
    if (bit_width == 0) {
        @memset(out, 0);
        return out;
    }
    var pos: usize = 0;
    var di: usize = 0;
    const bw: usize = bit_width;
    const mask: u64 = (@as(u64, 1) << bit_width) - 1;
    while (di < count and pos < data.len) {
        var hdr: u64 = 0;
        var sh: u6 = 0;
        while (pos < data.len) {
            const b = data[pos];
            pos += 1;
            hdr |= @as(u64, b & 0x7f) << sh;
            if ((b & 0x80) == 0) break;
            sh += 7;
        }
        if ((hdr & 1) == 0) {
            const run_len: usize = @intCast(hdr >> 1);
            const nbytes = (bw + 7) / 8;
            if (pos + nbytes > data.len) return error.InvalidParquetRle;
            var val: u32 = 0;
            for (0..nbytes) |k| val |= @as(u32, data[pos + k]) << @intCast(8 * k);
            pos += nbytes;
            const take = @min(run_len, count - di);
            @memset(out[di..][0..take], val);
            di += take;
        } else {
            const n_groups: usize = @intCast(hdr >> 1);
            const n_vals = n_groups * 8;
            const nbytes = n_groups * bw;
            if (pos + nbytes > data.len) return error.InvalidParquetRle;
            var bit_pos: usize = 0;
            for (0..n_vals) |_| {
                var acc: u64 = 0;
                const byte_i = pos + (bit_pos >> 3);
                const avail = @min(@as(usize, 8), data.len - byte_i);
                for (0..avail) |k| acc |= @as(u64, data[byte_i + k]) << @intCast(8 * k);
                const v: u32 = @intCast((acc >> @intCast(bit_pos & 7)) & mask);
                bit_pos += bw;
                if (di < count) {
                    out[di] = v;
                    di += 1;
                }
            }
            pos += nbytes;
        }
    }
    return out;
}

fn readPlainByteArrays(buf: []const u8, count: usize, out: *std.ArrayListUnmanaged([]const u8), gpa: std.mem.Allocator) !void {
    var pos: usize = 0;
    for (0..count) |_| {
        if (pos + 4 > buf.len) return error.InvalidParquetPage;
        const slen = std.mem.readInt(u32, buf[pos..][0..4], .little);
        pos += 4;
        if (pos + slen > buf.len) return error.InvalidParquetPage;
        try out.append(gpa, buf[pos..][0..slen]);
        pos += slen;
    }
}

fn readDeltaByteArrays(buf: []const u8, count: usize, sw: *ShardWriter) !void {
    var r = CompactReader{ .data = buf };
    const block_size: usize = @intCast(try r.readVarU64());
    const n_mini: usize = @intCast(try r.readVarU64());
    const total_vals: usize = @intCast(try r.readVarU64());
    const first_val: i64 = try r.readVarI64();
    const n_use = @min(count, total_vals);

    const lens = try sw.gpa.alloc(usize, n_use);
    defer sw.gpa.free(lens);
    if (n_use > 0) lens[0] = @intCast(first_val);
    var cur: i64 = first_val;
    var vi: usize = 1;
    const per_mini = block_size / @max(@as(usize, 1), n_mini);
    while (vi < n_use) {
        const min_delta = try r.readVarI64();
        if (r.pos + n_mini > buf.len) return error.InvalidParquetPage;
        const widths = buf[r.pos..][0..n_mini];
        r.pos += n_mini;
        for (widths) |w_u8| {
            const bw: usize = w_u8;
            const nbytes = (per_mini * bw + 7) / 8;
            if (r.pos + nbytes > buf.len) return error.InvalidParquetPage;
            const mask: u64 = if (bw >= 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(bw)) - 1;
            var bp: usize = 0;
            for (0..per_mini) |_| {
                if (vi < n_use) {
                    var acc: u64 = 0;
                    if (bw > 0) {
                        const bi = r.pos + (bp >> 3);
                        const av = @min(@as(usize, 8), buf.len - bi);
                        for (0..av) |k| acc |= @as(u64, buf[bi + k]) << @intCast(8 * k);
                        acc = (acc >> @intCast(bp & 7)) & mask;
                    }
                    cur += min_delta + @as(i64, @intCast(acc));
                    lens[vi] = @intCast(cur);
                    vi += 1;
                }
                bp += bw;
            }
            r.pos += nbytes;
        }
    }
    var pos = r.pos;
    for (lens) |slen| {
        if (pos + slen > buf.len) return error.InvalidParquetPage;
        try sw.pushDoc(buf[pos..][0..slen]);
        if (sw.reached_limit) return;
        pos += slen;
    }
}

pub fn packParquet(sw: *ShardWriter, path: []const u8) !void {
    const file = try std.Io.Dir.cwd().openFile(sw.io, path, .{});
    defer file.close(sw.io);
    const fsz: u64 = (try file.stat(sw.io)).size;
    if (fsz < 12) return error.InvalidParquetFile;

    var tail: [8]u8 = undefined;
    _ = try file.readPositionalAll(sw.io, &tail, fsz - 8);
    if (!std.mem.eql(u8, tail[4..8], "PAR1")) return error.InvalidParquetFile;
    const foot_len: usize = std.mem.readInt(u32, tail[0..4], .little);
    if (foot_len + 12 > fsz) return error.InvalidParquetFile;

    const foot_buf = try sw.gpa.alloc(u8, foot_len);
    defer sw.gpa.free(foot_buf);
    _ = try file.readPositionalAll(sw.io, foot_buf, fsz - 8 - foot_len);

    var fr = CompactReader{ .data = foot_buf };
    var max_def_level: u32 = 1;
    var chunks: std.ArrayListUnmanaged(ColChunkMeta) = .empty;
    defer chunks.deinit(sw.gpa);

    var lid: i16 = 0;
    while (try fr.readFieldHeader(&lid)) |fh| {
        switch (fh.id) {
            2 => { // schema
                const lh = try fr.readListHeader();
                for (0..lh.len) |_| {
                    var sl: i16 = 0;
                    var name: []const u8 = "";
                    var rep: i32 = 1;
                    while (try fr.readFieldHeader(&sl)) |sf| switch (sf.id) {
                        3 => rep = try fr.readVarI32(),
                        4 => name = try fr.readBinary(),
                        else => try fr.skip(sf.kind),
                    };
                    if (std.mem.eql(u8, name, sw.opts.column)) {
                        max_def_level = if (rep == 0) 0 else 1;
                    }
                }
            },
            4 => { // row_groups
                const rgl = try fr.readListHeader();
                for (0..rgl.len) |_| {
                    var rglid: i16 = 0;
                    while (try fr.readFieldHeader(&rglid)) |rgf| {
                        if (rgf.id == 1) {
                            const cl = try fr.readListHeader();
                            for (0..cl.len) |_| {
                                var clid: i16 = 0;
                                while (try fr.readFieldHeader(&clid)) |cf| {
                                    if (cf.id == 3) {
                                        var cm = ColChunkMeta{};
                                        var mlid: i16 = 0;
                                        while (try fr.readFieldHeader(&mlid)) |mf| switch (mf.id) {
                                            1 => cm.phys_type = try fr.readVarI32(),
                                            3 => {
                                                const pl = try fr.readListHeader();
                                                for (0..pl.len) |pi| {
                                                    const seg = try fr.readBinary();
                                                    if (pi == pl.len - 1 and std.mem.eql(u8, seg, sw.opts.column)) {
                                                        cm.matches_col = true;
                                                    }
                                                }
                                            },
                                            4 => cm.codec = try fr.readVarI32(),
                                            5 => cm.num_values = try fr.readVarI64(),
                                            7 => cm.total_compressed_size = try fr.readVarI64(),
                                            9 => cm.data_page_offset = try fr.readVarI64(),
                                            11 => cm.dict_page_offset = try fr.readVarI64(),
                                            else => try fr.skip(mf.kind),
                                        };
                                        if (cm.matches_col) try chunks.append(sw.gpa, cm);
                                    } else try fr.skip(cf.kind);
                                }
                            }
                        } else try fr.skip(rgf.kind);
                    }
                }
            },
            else => try fr.skip(fh.kind),
        }
    }
    if (chunks.items.len == 0) return error.ColumnNotFound;

    for (chunks.items) |cm| {
        if (sw.reached_limit) break;
        if (cm.phys_type != 6) return error.ColumnNotByteArray;
        const start_off: u64 = @intCast(if (cm.dict_page_offset >= 0 and cm.dict_page_offset < cm.data_page_offset) cm.dict_page_offset else cm.data_page_offset);
        const total_sz: usize = @intCast(cm.total_compressed_size);
        const chunk_buf = try sw.gpa.alloc(u8, total_sz);
        defer sw.gpa.free(chunk_buf);
        _ = try file.readPositionalAll(sw.io, chunk_buf, start_off);

        var dict_raw: ?[]u8 = null;
        defer if (dict_raw) |d| sw.gpa.free(d);
        var dict_vals: std.ArrayListUnmanaged([]const u8) = .empty;
        defer dict_vals.deinit(sw.gpa);

        var cpos: usize = 0;
        var seen_vals: i64 = 0;
        while (cpos < chunk_buf.len and seen_vals < cm.num_values and !sw.reached_limit) {
            var pr = CompactReader{ .data = chunk_buf[cpos..] };
            const ph = try parsePageHeader(&pr);
            cpos += pr.pos;
            if (cpos + ph.compressed_size > chunk_buf.len) return error.InvalidParquetPage;
            const page_bytes = chunk_buf[cpos..][0..ph.compressed_size];
            cpos += ph.compressed_size;

            if (ph.page_type == 2) { // DICTIONARY_PAGE
                if (dict_raw) |d| sw.gpa.free(d);
                dict_vals.clearRetainingCapacity();
                dict_raw = try decompressCodec(sw.gpa, cm.codec, page_bytes, ph.uncompressed_size);
                try readPlainByteArrays(dict_raw.?, ph.num_values, &dict_vals, sw.gpa);
            } else if (ph.page_type == 0 or ph.page_type == 3) {
                seen_vals += @intCast(ph.num_values);
                var n_present: usize = ph.num_values;
                var val_owned: ?[]u8 = null;
                defer if (val_owned) |vo| sw.gpa.free(vo);
                var val_slice: []const u8 = undefined;

                if (ph.page_type == 0) { // DATA_PAGE v1
                    val_owned = try decompressCodec(sw.gpa, cm.codec, page_bytes, ph.uncompressed_size);
                    var vp: usize = 0;
                    if (max_def_level > 0) {
                        if (vp + 4 > val_owned.?.len) return error.InvalidParquetPage;
                        const dlen = std.mem.readInt(u32, val_owned.?[vp..][0..4], .little);
                        vp += 4;
                        if (vp + dlen > val_owned.?.len) return error.InvalidParquetPage;
                        const defs = try decodeRleBitPacked(sw.gpa, val_owned.?[vp..][0..dlen], 1, ph.num_values);
                        defer sw.gpa.free(defs);
                        n_present = 0;
                        for (defs) |dv| if (dv == max_def_level) {
                            n_present += 1;
                        };
                        vp += dlen;
                    }
                    val_slice = val_owned.?[vp..];
                } else { // DATA_PAGE_V2
                    n_present = ph.num_values - ph.num_nulls;
                    const hdr_skip = ph.rep_byte_len + ph.def_byte_len;
                    if (hdr_skip > page_bytes.len) return error.InvalidParquetPage;
                    const payload = page_bytes[hdr_skip..];
                    if (ph.is_compressed and cm.codec != 0) {
                        val_owned = try decompressCodec(sw.gpa, cm.codec, payload, ph.uncompressed_size -| hdr_skip);
                        val_slice = val_owned.?;
                    } else {
                        val_slice = payload;
                    }
                }

                if (ph.encoding == 0) { // PLAIN
                    var vp: usize = 0;
                    for (0..n_present) |_| {
                        if (vp + 4 > val_slice.len) return error.InvalidParquetPage;
                        const slen = std.mem.readInt(u32, val_slice[vp..][0..4], .little);
                        vp += 4;
                        if (vp + slen > val_slice.len) return error.InvalidParquetPage;
                        try sw.pushDoc(val_slice[vp..][0..slen]);
                        if (sw.reached_limit) break;
                        vp += slen;
                    }
                } else if (ph.encoding == 2 or ph.encoding == 8) { // PLAIN_DICTIONARY / RLE_DICTIONARY
                    if (val_slice.len == 0) continue;
                    const bw: u6 = @intCast(val_slice[0]);
                    const idxs = try decodeRleBitPacked(sw.gpa, val_slice[1..], bw, n_present);
                    defer sw.gpa.free(idxs);
                    for (idxs) |di| {
                        if (di >= dict_vals.items.len) return error.InvalidParquetPage;
                        try sw.pushDoc(dict_vals.items[di]);
                        if (sw.reached_limit) break;
                    }
                } else if (ph.encoding == 6) { // DELTA_LENGTH_BYTE_ARRAY
                    try readDeltaByteArrays(val_slice, n_present, sw);
                } else return error.UnsupportedParquetEncoding;
            }
        }
    }
}

// ============================================================================
// JSONL (Plain / .gz / .zst) & Raw Text Streaming Packer
// ============================================================================

fn extractJsonField(gpa: std.mem.Allocator, line: []const u8, field: []const u8) !?[]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, line, .{}) catch return null;
    defer parsed.deinit();
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return null,
    };
    const val = obj.get(field) orelse return null;
    const s = switch (val) {
        .string => |str| str,
        else => return null,
    };
    return try gpa.dupe(u8, s);
}

fn packJsonlReader(sw: *ShardWriter, reader: *std.Io.Reader) !void {
    var line_buf: std.Io.Writer.Allocating = .init(sw.gpa);
    defer line_buf.deinit();
    while (!sw.reached_limit) {
        line_buf.clearRetainingCapacity();
        _ = reader.streamDelimiter(&line_buf.writer, '\n') catch |err| switch (err) {
            error.EndOfStream => {
                if (line_buf.written().len > 0) {
                    if (try extractJsonField(sw.gpa, line_buf.written(), sw.opts.column)) |txt| {
                        defer sw.gpa.free(txt);
                        try sw.pushDoc(txt);
                    }
                }
                break;
            },
            else => return err,
        };
        _ = reader.takeByte() catch {}; // consume '\n'
        const line = line_buf.written();
        if (line.len == 0) continue;
        if (try extractJsonField(sw.gpa, line, sw.opts.column)) |txt| {
            defer sw.gpa.free(txt);
            try sw.pushDoc(txt);
        }
    }
}

pub fn packFile(sw: *ShardWriter, path: []const u8) !void {
    if (sw.reached_limit) return;
    const file = try std.Io.Dir.cwd().openFile(sw.io, path, .{});
    var magic: [4]u8 = .{ 0, 0, 0, 0 };
    const got = try file.readPositionalAll(sw.io, &magic, 0);
    file.close(sw.io);

    if (got >= 4 and std.mem.eql(u8, &magic, "PAR1")) {
        try packParquet(sw, path);
        return;
    }

    const is_zst = (got >= 4 and magic[0] == 0x28 and magic[1] == 0xb5 and magic[2] == 0x2f and magic[3] == 0xfd);
    const is_gz = (got >= 2 and magic[0] == 0x1f and magic[1] == 0x8b);
    const is_jsonl = is_zst or is_gz or std.mem.endsWith(u8, path, ".jsonl") or std.mem.endsWith(u8, path, ".json");

    const f = try std.Io.Dir.cwd().openFile(sw.io, path, .{});
    defer f.close(sw.io);
    const rbuf = try sw.gpa.alloc(u8, 128 * 1024);
    defer sw.gpa.free(rbuf);
    var fr = f.reader(sw.io, rbuf);

    if (is_zst) {
        const wbuf = try sw.gpa.alloc(u8, std.compress.zstd.default_window_len + std.compress.zstd.block_size_max);
        defer sw.gpa.free(wbuf);
        var zdec: std.compress.zstd.Decompress = .init(&fr.interface, wbuf, .{});
        try packJsonlReader(sw, &zdec.reader);
    } else if (is_gz) {
        const wbuf = try sw.gpa.alloc(u8, std.compress.flate.max_window_len);
        defer sw.gpa.free(wbuf);
        var gdec: std.compress.flate.Decompress = .init(&fr.interface, .gzip, wbuf);
        try packJsonlReader(sw, &gdec.reader);
    } else if (is_jsonl) {
        try packJsonlReader(sw, &fr.interface);
    } else {
        const fsz: usize = @intCast((try f.stat(sw.io)).size);
        const all = try sw.gpa.alloc(u8, fsz);
        defer sw.gpa.free(all);
        _ = try f.readPositionalAll(sw.io, all, 0);
        if (sw.opts.chunk_text_bytes > 0) {
            var pos: usize = 0;
            while (pos < all.len and !sw.reached_limit) {
                const end = @min(all.len, pos + sw.opts.chunk_text_bytes);
                try sw.pushDoc(all[pos..end]);
                pos = end;
            }
        } else {
            var it = std.mem.splitSequence(u8, all, "\n\n");
            while (it.next()) |chunk| {
                try sw.pushDoc(chunk);
                if (sw.reached_limit) break;
            }
        }
    }
}
