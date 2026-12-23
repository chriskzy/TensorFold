//! Live Metal Q4_K: kernels against the host oracle at 0 ULP, and a Q4_K model's decode equal to its verify pass.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

const t = std.testing;

const Gpu = struct {
    dev: mtl.Device,
    q: mtl.Queue,
    lib: mtl.Library,
    fn init() !Gpu {
        if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
        const dev = mtl.Device.init() catch return error.SkipZigTest;
        errdefer dev.deinit();
        const q = dev.queue4() catch try dev.queue();
        errdefer q.deinit();
        return .{ .dev = dev, .q = q, .lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes) };
    }
    fn deinit(g: Gpu) void {
        g.lib.deinit();
        g.q.deinit();
        g.dev.deinit();
    }
};

test "Q4_K Metal: every kernel variant, row count and stride equals the host oracle at 0 ULP" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var k = try mg.q4k_kernels.Kernels.init(g.dev, g.lib);
    defer k.deinit();
    const rep = try mg.q4k_parity.run(t.allocator, g.dev, g.q, &k);
    if (rep.first) |m| std.debug.print("first Q4_K mismatch: {any}\n", .{m});
    try t.expectEqual(@as(u64, 0), rep.mismatches);
    try t.expectEqual(@as(u64, 0), rep.strays);
    try t.expectEqual(@as(u32, 50), rep.cases);
}

test "Q4_K Metal: a Q4_K model's token-by-token decode equals its five-row verify pass bit for bit" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var base = try mg.kernels.Kernels.init(g.dev, g.lib);
    defer base.deinit();
    var k = try mg.q4k_kernels.Kernels.init(g.dev, g.lib);
    defer k.deinit();
    const r = try mg.q4k_parity.decodeVerify(t.allocator, g.dev, g.q, &base, &k);
    try t.expectEqual(@as(u32, 0), r.nonfinite);
    try t.expectEqual(@as(u32, 0), r.mismatches);
    try t.expectEqual(@as(u32, 5 * 64), r.logits);
}

test "Q4_K FP32 logits: every GPU variant equals host FP32 oracle bit for bit" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var k = try mg.q4k_kernels.Kernels.init(g.dev, g.lib);
    defer k.deinit();
    const rep = try mg.q4k_parity.runF32(t.allocator, g.dev, g.q, &k);
    std.debug.print("FP32 Q4_K parity: {any}\n", .{rep});
    try t.expectEqual(@as(u32, 50), rep.cases);
    try t.expectEqual(@as(u64, 0), rep.mismatches);
    try t.expectEqual(@as(u64, 0), rep.strays);
}

fn orderedBf(x: u16) i32 {
    return if (x & 0x8000 != 0) -@as(i32, x & 0x7fff) else @as(i32, x);
}
test "Q4_K embedding GPU: exact row reuse, guarded invalid token and FP64 RMS reference" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var k = try mg.q4k_kernels.Kernels.init(g.dev, g.lib);
    defer k.deinit();
    const opts = mtl.ResourceOptions.shared;
    var prng = std.Random.DefaultPrng.init(0x931a);
    var total: usize = 0;
    var max_ulp: u32 = 0;
    const fixture = mg.q4k_parity.fixture;
    for ([_]u32{ 256, 6656, 7424 }) |D| {
        const V = 5;
        const rows = 4;
        const stride = D + 4;
        const bytes = @as(usize, V) * @as(usize, D / 256) * 144;
        const wb = try g.dev.buffer(bytes, opts);
        defer wb.deinit();
        const ib = try g.dev.buffer(rows * 4, opts);
        defer ib.deinit();
        const yb = try g.dev.buffer(rows * stride * 2, opts);
        defer yb.deinit();
        const w = wb.contents()[0..bytes];
        fixture.fillBlocks(prng.random(), w);
        const ids = ib.slice(u32, rows);
        @memcpy(ids, &[_]u32{ 1, 3, 1, V });
        const y = yb.slice(u16, rows * stride);
        @memset(y, 0x7fbf);
        const want = try t.allocator.alloc(u16, 3 * stride);
        defer t.allocator.free(want);
        @memset(want, 0x7fbf);
        const args: mg.q4k.EmbedArgs = .{ .D = D, .rows = rows, .vocab = V, .y_stride = stride, .eps = 1e-6 };
        var oracle_args = args;
        oracle_args.rows = 3;
        try mg.q4k.embedOracle(w, ids[0..3], want, oracle_args);
        const cb = g.q.commandBuffer();
        const e = cb.compute(.serial);
        k.embed(e, .{ .buf = ib }, mg.q4k_parity.weight(&k, wb), .{ .buf = yb }, args);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        try t.expectEqualSlices(u16, y[0..D], y[2 * stride ..][0..D]);
        for (0..3) |r| {
            for (0..D) |i| {
                const got = y[r * stride + i];
                const exp = want[r * stride + i];
                const ulp = @abs(orderedBf(got) - orderedBf(exp));
                max_ulp = @max(max_ulp, ulp);
                try t.expect(ulp <= 1);
                total += 1;
            }
            for (y[r * stride + D ..][0..4]) |v| try t.expectEqual(@as(u16, 0x7fbf), v);
        }
        for (y[3 * stride ..]) |v| try t.expectEqual(@as(u16, 0x7fbf), v);
    }
    std.debug.print("Q4_K embedding tested {d} values; worst BF16 ULP {d}\n", .{ total, max_ulp });
}

test "Q4_K quantized globals and layers: full two-layer decode equals multirow verify" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var base = try mg.kernels.Kernels.init(g.dev, g.lib);
    defer base.deinit();
    var k = try mg.q4k_kernels.Kernels.init(g.dev, g.lib);
    defer k.deinit();
    const result = try mg.q4k_parity.decodeVerifyWithGlobals(t.allocator, g.dev, g.q, &base, &k, true);
    std.debug.print("Q4_K quantized globals decode/verify: {any}\n", .{result});
    try t.expectEqual(@as(u32, 320), result.logits);
    try t.expectEqual(@as(u32, 0), result.nonfinite);
    try t.expectEqual(@as(u32, 0), result.mismatches);
}

test "Official GGUF shifted norms are numerically identical to unshifted HF Gemma parameters" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var base = try mg.kernels.Kernels.init(g.dev, g.lib);
    defer base.deinit();
    const opts = mtl.ResourceOptions.shared;
    const D = 256;
    const x = try g.dev.buffer(D * 2, opts);
    defer x.deinit();
    const raw = try g.dev.buffer(D * 2, opts);
    defer raw.deinit();
    const shifted = try g.dev.buffer(D * 2, opts);
    defer shifted.deinit();
    const y1 = try g.dev.buffer(D * 2, opts);
    defer y1.deinit();
    const y2 = try g.dev.buffer(D * 2, opts);
    defer y2.deinit();
    const r1 = try g.dev.buffer(D * 2, opts);
    defer r1.deinit();
    const r2 = try g.dev.buffer(D * 2, opts);
    defer r2.deinit();
    var prng = std.Random.DefaultPrng.init(0xabc1);
    mg.q4k_parity.fixture.fillActs(prng.random(), x.slice(u16, D));
    @memcpy(r1.slice(u16, D), x.slice(u16, D));
    @memcpy(r2.slice(u16, D), x.slice(u16, D));
    for (raw.slice(u16, D), shifted.slice(u16, D), 0..) |*a, *b, i| {
        const v = [_]f32{ -0.5, -0.25, 0.25, 0.5 };
        a.* = mg.q4k.f32ToBf16(v[i % v.len]);
        b.* = mg.q4k.f32ToBf16(1 + v[i % v.len]);
    }
    const args: mg.kernels.NormArgs = .{ .D = D, .rows = 1, .x_stride = D, .y_stride = D, .eps = 1e-6 };
    var off = args;
    off.post_weight_offset = 0;
    const cb = g.q.commandBuffer();
    const e = cb.compute(.serial);
    base.rmsNormGemma(e, .{ .buf = x }, .{ .buf = raw }, .{ .buf = y1 }, args);
    base.rmsNormPlain(e, .{ .buf = x }, .{ .buf = shifted }, .{ .buf = y2 }, args);
    base.postNormAdd(e, .{ .buf = r1 }, .{ .buf = x }, .{ .buf = raw }, args);
    base.postNormAdd(e, .{ .buf = r2 }, .{ .buf = x }, .{ .buf = shifted }, off);
    e.end();
    cb.commit();
    cb.wait();
    try t.expect(cb.failure() == null);
    try t.expectEqualSlices(u16, y1.slice(u16, D), y2.slice(u16, D));
    try t.expectEqualSlices(u16, r1.slice(u16, D), r2.slice(u16, D));
    @memcpy(r1.slice(u16, D), x.slice(u16, D));
    @memcpy(r2.slice(u16, D), x.slice(u16, D));
    const f: mg.kernels.FusedNormArgs = .{ .D = D, .rows = 1, .x_stride = D, .y_stride = D, .post_eps = 1e-8, .pre_eps = 1e-5, .ntaps = 0, .tap_idx = 0xffffffff, .pre_is_gemma = 1 };
    var f2 = f;
    f2.pre_is_gemma = 0;
    f2.post_weight_offset = 0;
    const cb2 = g.q.commandBuffer();
    const e2 = cb2.compute(.serial);
    base.postNormAddPreNorm(e2, .{ .buf = r1 }, .{ .buf = x }, .{ .buf = raw }, .{ .buf = raw }, .{ .buf = y1 }, .{ .buf = x }, f);
    base.postNormAddPreNorm(e2, .{ .buf = r2 }, .{ .buf = x }, .{ .buf = shifted }, .{ .buf = shifted }, .{ .buf = y2 }, .{ .buf = x }, f2);
    e2.end();
    cb2.commit();
    cb2.wait();
    try t.expect(cb2.failure() == null);
    try t.expectEqualSlices(u16, y1.slice(u16, D), y2.slice(u16, D));
    try t.expectEqualSlices(u16, r1.slice(u16, D), r2.slice(u16, D));
}

test "Official GGUF interleaved QK rotary pairs match HF split-half coordinates" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var base = try mg.kernels.Kernels.init(g.dev, g.lib);
    defer base.deinit();
    const opts = mtl.ResourceOptions.shared;
    const D = 128;
    var b: [5]mtl.Buffer = undefined;
    var made: usize = 0;
    defer for (b[0..made]) |v| v.deinit();
    for (&b) |*v| {
        v.* = try g.dev.buffer(D * 2, opts);
        made += 1;
    }
    var prng = std.Random.DefaultPrng.init(0xabc2);
    const fixture = mg.q4k_parity.fixture;
    const rows = try g.dev.buffer(@sizeOf(mg.kernels.RowMeta), opts);
    defer rows.deinit();
    rows.slice(mg.kernels.RowMeta, 1)[0] = .{ .slot = 0, .pos = 73 };
    for ([_]f32{ 0, 500000 }) |theta| {
        fixture.fillActs(prng.random(), b[0].slice(u16, D));
        fixture.fillActs(prng.random(), b[2].slice(u16, D));
        fixture.fillActs(prng.random(), b[4].slice(u16, D));
        for (0..D / 2) |i| {
            b[1].slice(u16, D)[2 * i] = b[0].slice(u16, D)[i];
            b[1].slice(u16, D)[2 * i + 1] = b[0].slice(u16, D)[i + D / 2];
            b[3].slice(u16, D)[2 * i] = b[2].slice(u16, D)[i];
            b[3].slice(u16, D)[2 * i + 1] = b[2].slice(u16, D)[i + D / 2];
        }
        const a: mg.kernels.QkRopeArgs = .{ .rows = 1, .n_heads = 1, .n_kv = 1, .head_dim = D, .kv_stride_slot = 74, .ring_mask = 0, .eps = 1e-5, .qk_scale = 3.87, .theta = theta };
        // cache offset is bounded by the chosen position; use position 73 for RoPE
        // with a ring mask 0 and cache buffers sized for 74 positions.
        const k1 = try g.dev.buffer(74 * D * 2, opts);
        defer k1.deinit();
        const k2 = try g.dev.buffer(74 * D * 2, opts);
        defer k2.deinit();
        const v1 = try g.dev.buffer(74 * D * 2, opts);
        defer v1.deinit();
        const v2 = try g.dev.buffer(74 * D * 2, opts);
        defer v2.deinit();
        var inter = a;
        inter.interleaved = 1;
        const cb = g.q.commandBuffer();
        const e = cb.compute(.serial);
        base.qkNormRopeKv(e, .{ .buf = b[0] }, .{ .buf = b[2] }, .{ .buf = b[4] }, .{ .buf = k1 }, .{ .buf = v1 }, .{ .buf = rows }, a);
        base.qkNormRopeKv(e, .{ .buf = b[1] }, .{ .buf = b[3] }, .{ .buf = b[4] }, .{ .buf = k2 }, .{ .buf = v2 }, .{ .buf = rows }, inter);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        for (0..D / 2) |i| {
            try t.expectEqual(b[0].slice(u16, D)[i], b[1].slice(u16, D)[2 * i]);
            try t.expectEqual(b[0].slice(u16, D)[i + D / 2], b[1].slice(u16, D)[2 * i + 1]);
            try t.expectEqual(k1.slice(u16, 74 * D)[73 * D + i], k2.slice(u16, 74 * D)[73 * D + 2 * i]);
            try t.expectEqual(k1.slice(u16, 74 * D)[73 * D + i + D / 2], k2.slice(u16, 74 * D)[73 * D + 2 * i + 1]);
        }
        try t.expectEqualSlices(u16, v1.slice(u16, 74 * D)[73 * D ..], v2.slice(u16, 74 * D)[73 * D ..]);
    }
}

test "Official GGUF integrated two-layer layout matches HF ordering and rejects independent representation faults" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const g = try Gpu.init();
    defer g.deinit();
    var base = try mg.kernels.Kernels.init(g.dev, g.lib);
    defer base.deinit();
    var k = try mg.q4k_kernels.Kernels.init(g.dev, g.lib);
    defer k.deinit();
    const report = try mg.q4k_parity.officialLayout(t.allocator, g.dev, g.q, &base, &k);
    std.debug.print("Official GGUF integrated layout: {any}\n", .{report});
    for ([_]mg.q4k_parity.Verify{ report.legacy, report.official, report.cross_layout }) |r| {
        try t.expectEqual(@as(u32, 320), r.logits);
        try t.expectEqual(@as(u32, 0), r.nonfinite);
        try t.expectEqual(@as(u32, 0), r.mismatches);
    }
    for ([_]mg.q4k_parity.Verify{ report.wrong_norm, report.wrong_rope }) |r| {
        try t.expectEqual(@as(u32, 320), r.logits);
        try t.expectEqual(@as(u32, 0), r.nonfinite);
        try t.expect(r.mismatches > 0);
    }
}
