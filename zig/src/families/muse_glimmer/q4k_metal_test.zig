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
