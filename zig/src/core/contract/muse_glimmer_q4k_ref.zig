//! Independent, compact Q4_K fixtures for Glimmer's single-row BF16 decode contract.
//! Reference dequantization is the GGUF block formula in binary64; canonical FP32
//! order is checked separately by the unmodified R1 shader on the same bytes.
const std = @import("std");
const c = @import("contract.zig");
const rows = @import("rows.zig");

pub const block_values = 256;
pub const block_bytes = 144;
pub const input_pad = 7;
pub const order_witness_shape: c.Shape = .{ .rows = 1, .n = 19, .k = 256 };

pub fn rowBytes(k: usize) usize {
    return k / block_values * block_bytes;
}

/// The longest lane sums traverse eight values per block, followed by five XOR
/// reductions. The weight's multiply/subtract and product are bounded as four
/// preceding roundings, not four additional roundings per lane accumulation.
pub fn depth(shape: c.Shape) usize {
    return shape.k / 32 + 5 + 4;
}

fn half(block: []const u8, at: usize) f64 {
    const bits = std.mem.readInt(u16, block[at..][0..2], .little);
    return @as(f16, @bitCast(bits));
}

/// Independent unpacking: the high two bits of the first eight metadata
/// bytes are used in the upper four six-bit scale/min values.
pub fn weight(block: []const u8, at: usize) f64 {
    const group = at / 32;
    const lane = at % 32;
    const byte = block[16 + 32 * (group / 2) + lane];
    const nibble = if (group % 2 == 0) byte & 15 else byte >> 4;
    const sc: u8 = if (group < 4) block[4 + group] & 63 else (block[8 + group] & 15) | ((block[group] >> 6) << 4);
    const mn: u8 = if (group < 4) block[8 + group] & 63 else (block[8 + group] >> 4) | ((block[4 + group] >> 6) << 4);
    return half(block, 0) * @as(f64, @floatFromInt(sc)) * @as(f64, @floatFromInt(nibble)) -
        half(block, 2) * @as(f64, @floatFromInt(mn));
}

fn halfBits(block: []u8, at: usize, value: f16) void {
    std.mem.writeInt(u16, block[at..][0..2], @bitCast(value), .little);
}

fn step(state: *u32) u32 {
    state.* = state.* *% 1664525 +% 1013904223;
    return state.*;
}

/// Deterministic positive and negative integer weights, exact in every
/// source rounding. Every block uses scale=min=1, d=1, dmin=8.
fn stressBlock(block: []u8, block_index: usize, k: usize) void {
    @memset(block, 0);
    halfBits(block, 0, 1);
    halfBits(block, 2, 8);
    @memset(block[4..12], 1);
    @memset(block[12..16], 0x11);
    for (0..4) |j| for (0..32) |l| {
        const even = stressCode(block_index * 256 + 64 * j + l, k);
        const odd = stressCode(block_index * 256 + 64 * j + 32 + l, k);
        block[16 + 32 * j + l] = even | (odd << 4);
    };
}

fn stressCode(i: usize, k: usize) u8 {
    const magnitude: u8 = @intCast(1 + ((i % (k / 2)) * 7) % 6);
    return if (i < k / 2) 8 + magnitude else 8 - magnitude;
}

/// The fixture is at most one packed Q4_K tensor plus BF16 input rows.
/// In the stress case each weight row is deliberately identical, so the
/// simulator need not repeat the same exact integer sum N times.
pub const Fixture = struct {
    a: std.mem.Allocator,
    shape: c.Shape,
    mode: rows.Fill,
    x: []u16,
    w: []u8,

    pub fn init(a: std.mem.Allocator, shape: c.Shape, mode: rows.Fill, seed: u64) !Fixture {
        if (shape.rows == 0 or shape.n == 0 or shape.k < block_values or shape.k % block_values != 0)
            return error.InvalidShape;
        const pitch = try std.math.add(usize, shape.k, input_pad);
        const x = try a.alloc(u16, try std.math.mul(usize, shape.rows, pitch));
        errdefer a.free(x);
        const w = try a.alloc(u8, try std.math.mul(usize, shape.n, rowBytes(shape.k)));
        errdefer a.free(w);
        var f: Fixture = .{ .a = a, .shape = shape, .mode = mode, .x = x, .w = w };
        f.fill(seed);
        return f;
    }

    pub fn deinit(f: Fixture) void {
        f.a.free(f.w);
        f.a.free(f.x);
    }

    pub fn stride(f: Fixture) usize {
        return f.shape.k + input_pad;
    }

    pub fn outputs(f: Fixture) usize {
        return f.shape.rows * f.shape.n;
    }

    fn fill(f: *Fixture, seed: u64) void {
        const k = f.shape.k;
        var rng: u32 = @truncate(seed ^ (seed >> 32));
        @memset(f.x, 0x7fc1); // poison unused stride, no crossing row padding
        for (0..f.shape.rows) |r| {
            const x = f.x[r * f.stride() ..][0..k];
            if (f.mode == .stress) {
                // Fixed stress witness; unsigned integer BF16 inputs, magnitudes
                // sum to <2^24 at both target K=6656 and K=19968.
                var sr: u32 = 1;
                const scale: u32 = if (k <= 6656) 32 else 8;
                for (0..k / 2) |i| {
                    const v: f32 = @floatFromInt(scale * (1 + ((step(&sr) >> 16) & 31)));
                    x[i] = c.toBf16(v);
                    x[k / 2 + i] = c.toBf16(v + if (i < 8) @as(f32, @floatFromInt(scale)) else 0);
                }
            } else {
                for (x) |*v| {
                    const n: f32 = @floatFromInt(step(&rng) >> 24);
                    v.* = c.toBf16(n / 64 - 2);
                }
            }
        }
        if (f.mode == .nonfinite) {
            // A logical batch of independent rows, not a multi-row candidate
            // kernel: one row each for NaN, +Inf, -Inf, mixed Inf, finite.
            if (f.shape.rows > 0) f.x[k / 3] = 0x7fc1;
            if (f.shape.rows > 1) f.x[f.stride() + k / 2] = 0x7f80;
            if (f.shape.rows > 2) f.x[2 * f.stride() + k - 1] = 0xff80;
            if (f.shape.rows > 3) {
                f.x[3 * f.stride()] = 0x7f80;
                f.x[3 * f.stride() + k - 1] = 0xff80;
            }
        }
        const rb = rowBytes(k);
        if (f.mode == .stress) {
            for (0..k / block_values) |b| stressBlock(f.w[b * block_bytes ..][0..block_bytes], b, k);
            for (1..f.shape.n) |j| @memcpy(f.w[j * rb ..][0..rb], f.w[0..rb]);
            return;
        }
        // Random non-power-of-two scales and minimum, with every metadata
        // byte and nibble randomized; all half coefficients remain finite.
        // The slight dyadic scales make independent f64 references exact.
        const coeffs = [_]f16{ 0.015625, 0.03125, 0.046875, 0.0625, 0.078125, 0.09375 };
        for (0..f.w.len / block_bytes) |b| {
            const block = f.w[b * block_bytes ..][0..block_bytes];
            halfBits(block, 0, coeffs[step(&rng) % coeffs.len]);
            halfBits(block, 2, coeffs[step(&rng) % coeffs.len]);
            for (block[4..]) |*byte| byte.* = @truncate(step(&rng) >> 16);
        }
        if (f.mode == .random and std.meta.eql(f.shape, order_witness_shape)) {
            // Each even output uses logical lanes 0,8,1 (P2); each odd output
            // 0,4,1 (P4). Canonical descending XOR cancels the two large
            // terms before adding 1, while ascending XOR loses the 1.
            @memset(f.x[0..k], 0);
            f.x[0] = c.toBf16(0x1p24);
            f.x[1] = c.toBf16(1);
            f.x[4] = c.toBf16(-0x1p24);
            f.x[8] = c.toBf16(-0x1p24);
            for (0..f.shape.n) |n| {
                const block = f.w[n * rb ..][0..block_bytes];
                @memset(block, 0);
                halfBits(block, 0, 1);
                halfBits(block, 2, 8);
                @memset(block[4..12], 1);
                @memset(block[12..16], 0x11);
                @memset(block[16..], 0x88);
                block[16] = 0x89;
                block[17] = 0x89;
                block[16 + if (n % 2 == 0) @as(usize, 8) else 4] = 0x89;
            }
        }
        if (f.mode == .nonfinite) {
            // Explicit positive/negative weight rows make all four classes
            // deterministic; other encoded rows keep randomized metadata.
            for (0..@min(f.shape.n, 2)) |n| for (0..k / block_values) |b| {
                const block = f.w[n * rb + b * block_bytes ..][0..block_bytes];
                @memset(block, 0);
                halfBits(block, 0, 1);
                halfBits(block, 2, 8);
                @memset(block[4..12], 1);
                @memset(block[12..16], 0x11);
                @memset(block[16..], if (n == 0) 0x99 else 0x77);
            };
        }
    }

    fn terms(f: Fixture, r: usize, n: usize, out: []f64) void {
        const k = f.shape.k;
        const w = f.w[n * rowBytes(k) ..][0..rowBytes(k)];
        const x = f.x[r * f.stride() ..][0..k];
        for (out, 0..) |*v, i| {
            v.* = @as(f64, c.fromBf16(x[i])) * weight(w[(i / block_values) * block_bytes ..][0..block_bytes], i % block_values);
        }
    }

    pub fn reference(f: Fixture, want: []f64, mag: []f64) !void {
        const t = try f.a.alloc(f64, f.shape.k);
        defer f.a.free(t);
        for (0..f.shape.rows) |r| {
            const distinct = if (f.mode == .stress) 1 else f.shape.n;
            for (0..distinct) |n| {
                f.terms(r, n, t);
                var sum: f64 = 0;
                var absolute: f64 = 0;
                for (t) |value| {
                    sum += value;
                    absolute += @abs(value);
                }
                want[r * f.shape.n + n] = sum;
                mag[r * f.shape.n + n] = absolute;
            }
            if (f.mode == .stress) {
                @memset(want[r * f.shape.n ..][0..f.shape.n], want[r * f.shape.n]);
                @memset(mag[r * f.shape.n ..][0..f.shape.n], mag[r * f.shape.n]);
            }
        }
    }

    pub fn simulate(f: Fixture, acc: c.Accum, order: rows.Order, out: []f64) !void {
        const t = try f.a.alloc(f64, f.shape.k);
        defer f.a.free(t);
        for (0..f.shape.rows) |r| {
            const distinct = if (f.mode == .stress) 1 else f.shape.n;
            for (0..distinct) |n| {
                f.terms(r, n, t);
                out[r * f.shape.n + n] = rows.sumIn(acc, order, t);
            }
            if (f.mode == .stress)
                @memset(out[r * f.shape.n ..][0..f.shape.n], out[r * f.shape.n]);
        }
    }
};

test "Glimmer Q4_K integer stress defeats FP16/BF16 in every simulated order" {
    for ([_]usize{ 6656, 19968 }) |k| {
        const f = try Fixture.init(std.testing.allocator, .{ .rows = 1, .n = 3, .k = k }, .stress, 0);
        defer f.deinit();
        var want: [3]f64 = undefined;
        var mag: [3]f64 = undefined;
        var got: [3]f64 = undefined;
        try f.reference(&want, &mag);
        try std.testing.expectEqual(@as(f64, if (k <= 6656) -768 else -192), want[0]);
        try std.testing.expect(mag[0] < 0x1p24);
        for ([_]rows.Order{ .sequential, .pairwise, .strided }) |order| {
            try f.simulate(.f32, order, &got);
            try std.testing.expectEqualSlices(f64, &want, &got);
            for ([_]c.Accum{ .f16, .bf16 }) |acc| {
                try f.simulate(acc, order, &got);
                const miss = @abs(got[0] - want[0]) / (@abs(want[0]) * 0x1p-8);
                if (std.math.isFinite(got[0]) and miss < 100) std.debug.print("stress K={d} {t} {t}: got {d}, want {d}, margin {d}\n", .{ k, order, acc, got[0], want[0], miss });
                try std.testing.expect(!std.math.isFinite(got[0]) or miss >= 100);
            }
        }
    }
}

test "Glimmer Q4_K weight fixture exercises sign, nibble, high scale bits and padding" {
    var block: [block_bytes]u8 = @splat(0);
    halfBits(&block, 0, 1);
    halfBits(&block, 2, 1);
    block[4] = 0x82; // low scale of group0, high scale of group4
    block[8] = 0x41; // low min of group0, high min of group4
    block[12] = 0x53; // low scale and low min of group4
    block[16] = 0x21;
    block[80] = 0x03;
    try std.testing.expectEqual(@as(f64, 1), weight(&block, 0));
    try std.testing.expectEqual(@as(f64, 84), weight(&block, 128)); // (35*3) - 21
    const f = try Fixture.init(std.testing.allocator, .{ .rows = 5, .n = 17, .k = 256 }, .nonfinite, 3);
    defer f.deinit();
    var want: [85]f64 = undefined;
    var mag: [85]f64 = undefined;
    try f.reference(&want, &mag);
    for (want[0..17]) |v| try std.testing.expect(std.math.isNan(v));
    for (want[68..85]) |v| try std.testing.expect(std.math.isFinite(v));
    try std.testing.expectEqual(c.Class.pos_inf, c.classOf(want[17]));
    try std.testing.expectEqual(c.Class.neg_inf, c.classOf(want[18]));
    try std.testing.expectEqual(c.Class.neg_inf, c.classOf(want[34]));
    try std.testing.expectEqual(c.Class.pos_inf, c.classOf(want[35]));
    try std.testing.expectEqual(c.Class.nan, c.classOf(want[51]));
    try std.testing.expectEqual(c.Class.nan, c.classOf(want[52]));
    for (0..5) |r| for (f.x[r * f.stride() + 256 ..][0..input_pad]) |v|
        try std.testing.expectEqual(@as(u16, 0x7fc1), v);
}

fn xorWitness(f: Fixture, n: usize, parts: usize, reverse: bool) f32 {
    @setFloatMode(.strict);
    const block = f.w[n * block_bytes ..][0..block_bytes];
    var lanes: [32]f32 = @splat(0);
    for (&lanes, 0..) |*v, i| v.* = @floatCast(weight(block, i) * @as(f64, c.fromBf16(f.x[i])));
    const width = 32 / parts;
    var step_size: usize = 16;
    // The higher original distances are local register combinations.
    while (step_size >= width) : (step_size /= 2) {
        const old = lanes;
        for (&lanes, 0..) |*v, i| v.* = old[i] + old[i ^ step_size];
    }
    if (reverse) step_size = 1;
    while (step_size > 0 and step_size < width) {
        const old = lanes;
        for (&lanes, 0..) |*v, i| v.* = old[i] + old[i ^ step_size];
        step_size = if (reverse) step_size * 2 else step_size / 2;
    }
    return lanes[0];
}

test "Glimmer Q4_K exact XOR witness exposes ascending reduction for P2 and P4" {
    const f = try Fixture.init(std.testing.allocator, order_witness_shape, .random, 0);
    defer f.deinit();
    try std.testing.expectEqual(@as(f32, 1), xorWitness(f, 0, 2, false));
    try std.testing.expectEqual(@as(f32, 0), xorWitness(f, 0, 2, true));
    try std.testing.expectEqual(@as(f32, 1), xorWitness(f, 1, 4, false));
    try std.testing.expectEqual(@as(f32, 0), xorWitness(f, 1, 4, true));
}
