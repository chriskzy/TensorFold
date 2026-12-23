//! Kernel contract for the two Glimmer packed single-row decode replacements.
//! The only accepted replacement baseline is the unmodified R1 shader, with
//! strict floating point and identical weights, X bytes, and per-row launch.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const controls = @import("metal_muse_glimmer_q4k_controls.zig");
const ref = contract.muse_glimmer_q4k_ref;
const c = contract.spec;
const g = contract.gates;

const base = "muse_glimmer q4k ";
const options = mtl.CompileOptions{ .language = mtl.types.languageVersion(3, 2), .math_functions = .precise };
const Args = extern struct { K: u32, N: u32, rows: u32, x_stride: u32, y_stride: u32 };
const threads = 128;
const baseline = "mg_q4k_gemv_bf16_r1";
const Shape = c.Shape;
const diagnostic: Shape = .{ .rows = 1, .n = 17, .k = 256 };
const p2_shapes = [_]Shape{
    diagnostic, // small nonfinite, repeat and odd-output tail diagnostic
    ref.order_witness_shape,
    .{ .rows = 1, .n = 4096, .k = 6656 },
};
const p4_shapes = [_]Shape{
    diagnostic,
    ref.order_witness_shape,
    .{ .rows = 1, .n = 19968, .k = 6656 },
    .{ .rows = 1, .n = 6656, .k = 19968 },
    .{ .rows = 1, .n = 202048, .k = 6656 },
};
const p2_stress = [_]Shape{.{ .rows = 1, .n = 3, .k = 6656 }};
const p4_stress = [_]Shape{.{ .rows = 1, .n = 3, .k = 19968 }};

pub const Variant = struct {
    parts: u32,
    ctl: controls.Control = .none,

    fn name(v: Variant) []const u8 {
        return if (v.parts == 2) "mg_q4k_decode_bf16_p2" else "mg_q4k_decode_bf16_p4";
    }

    fn gate(v: Variant) ?g.Gate {
        return switch (v.ctl) {
            .none => null,
            .nonfinite => .nonfinite,
            .overflow_tail => .repeat,
            .shape_tail, .order => .shapes,
            .fp16_sum => .sums,
        };
    }
};

fn spec(v: Variant, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = ref.depth,
        .out = .bf16,
        .in_place = false,
        // The shape-tail control is tested against R1, same as positive kernels.
        .replaces = baseline,
        .tiles = .{ .{}, .{ .size = 4 * @as(usize, v.parts) }, .{ .size = ref.block_values, .step = ref.block_values, .min = ref.block_values } },
        .served = if (v.ctl == .fp16_sum)
            if (v.parts == 2) &p2_stress else &p4_stress
        else if (v.ctl == .order)
            &.{ref.order_witness_shape}
        else if (v.ctl != .none)
            &.{diagnostic}
        else if (v.parts == 2)
            &p2_shapes
        else
            &p4_shapes,
    };
}

const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipe: mtl.Pipeline,
    r1: mtl.Pipeline,
    f: ?ref.Fixture = null,
    x: rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    yb: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Probe {
        const source = try controls.plant(a, sources.muse_glimmer_q4k, v.ctl);
        defer a.free(source);
        const pipe = try rig_.pipelineWith(device, source, v.name(), options);
        errdefer pipe.deinit();
        // This must never come from the mutated source, even for a control.
        const r1 = try rig_.pipelineWith(device, sources.muse_glimmer_q4k, baseline, options);
        errdefer r1.deinit();
        for ([_]mtl.Pipeline{ pipe, r1 }) |p| {
            if (p.maxThreads() < threads or p.simdWidth() != 32 or rig_.tgMemory(p) != 0)
                return error.InvalidLaunch;
        }
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipe = pipe, .r1 = r1 };
    }

    fn drop(p: *Probe) void {
        if (p.f) |f| f.deinit();
        p.f = null;
        p.rig.reset();
    }

    fn deinit(p: *Probe) void {
        p.drop();
        p.pipe.deinit();
        p.r1.deinit();
        p.rig.deinit();
    }

    const vt = blk: {
        var hooks = g.hooks(Probe);
        hooks.release = release;
        break :blk hooks;
    };

    fn release(ctx: *anyopaque) void {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        p.drop();
    }

    fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = p.v.gate(), .input_group = base };
    }

    pub fn prepare(p: *Probe, shape: Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        // Gate 1 requires several independent synthetic nonfinite rows. We
        // execute every row as its own single-row candidate launch, never
        // pass rows>1 to P2/P4. Other gates use actual decode rows=1.
        if (shape.rows == 0 or shape.n == 0 or shape.k < ref.block_values or
            shape.k % ref.block_values != 0 or (shape.rows != 1 and fill != .nonfinite))
            return false;
        if (shape.k > std.math.maxInt(u32) - ref.input_pad or shape.n > std.math.maxInt(u32))
            return false;
        const f = try ref.Fixture.init(p.a, shape, fill, seed);
        p.f = f;
        errdefer p.drop();
        p.x = try p.rig.input(std.mem.sliceAsBytes(f.x));
        p.w = try p.rig.input(f.w);
        const bytes = try std.math.mul(usize, f.outputs(), 2);
        p.y = try p.rig.output(bytes);
        p.yb = try p.rig.scratch(bytes);
        return true;
    }

    fn encode(p: *Probe, target: rig_.Ref, pipe: mtl.Pipeline, parts: u32) !void {
        const f = p.f orelse return error.NotPrepared;
        const call: Args = .{
            .K = @intCast(f.shape.k),
            .N = @intCast(f.shape.n),
            .rows = 1,
            .x_stride = @intCast(f.stride()),
            .y_stride = @intCast(f.shape.n),
        };
        const groups = 1 + (call.N - 1) / (4 * parts);
        const pass = p.rig.begin();
        pass.e.setPipeline(pipe);
        pass.e.setBuffer(p.w.buf, p.w.off, 1);
        pass.e.setValue(call, 3);
        for (0..f.shape.rows) |r| {
            pass.e.setBuffer(p.x.buf, p.x.off + 2 * r * f.stride(), 0);
            pass.e.setBuffer(target.buf, target.off + 2 * r * f.shape.n, 2);
            pass.e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(threads, 1, 1));
        }
        try p.rig.finish(pass);
    }

    pub fn run(p: *Probe) !void {
        try p.encode(p.y, p.pipe, p.v.parts);
    }

    pub fn count(p: *Probe) usize {
        return p.f.?.outputs();
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.f.?.reference(want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.f.?.simulate(acc, order, out);
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        try p.encode(p.yb, p.r1, 1);
        return p.rig.bytes(p.yb, p.count() * 2);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        const list = [_]struct { ctl: controls.Control, suffix: []const u8 }{
            .{ .ctl = .none, .suffix = "" },
            .{ .ctl = .nonfinite, .suffix = " control: flush nonfinite" },
            .{ .ctl = .overflow_tail, .suffix = " control: write past output" },
            .{ .ctl = .shape_tail, .suffix = " control: drop partial column" },
            .{ .ctl = .order, .suffix = " control: ascending XOR" },
            .{ .ctl = .fp16_sum, .suffix = " control: half accumulators" },
        };
        for ([_]u32{ 2, 4 }) |parts| for (list) |entry| {
            const v: Variant = .{ .parts = parts, .ctl = entry.ctl };
            const name = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ base, v.name(), entry.suffix });
            if (only) |text| if (std.mem.indexOf(u8, name, text) == null) {
                a.free(name);
                continue;
            };
            errdefer a.free(name);
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, v, name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, &kernels, p, p.kernel());
        };
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            s.a.free(p.name);
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
