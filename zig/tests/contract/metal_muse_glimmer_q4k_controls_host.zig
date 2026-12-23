//! Host gate: each fault is planted exactly once in the actual Q4_K source.
const std = @import("std");
const control = @import("metal_muse_glimmer_q4k_controls.zig");
const sources = @import("kernel_sources");

test "Glimmer Q4_K controls mutate only the production partition implementation" {
    const a = std.testing.allocator;
    const source = sources.muse_glimmer_q4k;
    const pivot = std.mem.indexOf(u8, source, "void mg_q4k_decode_partition(").?;
    for ([_]control.Control{ .nonfinite, .overflow_tail, .shape_tail, .order, .fp16_sum }) |ctl| {
        const planted = try control.plant(a, source, ctl);
        defer a.free(planted);
        try std.testing.expect(!std.mem.eql(u8, source, planted));
        try std.testing.expectEqualSlices(u8, source[0..pivot], planted[0..pivot]);
        const same = try control.plant(a, source, .none);
        defer a.free(same);
        try std.testing.expectEqualSlices(u8, source, same);
        try std.testing.expectError(error.ControlNotPlantedExactlyOnce, control.plant(a, "other source", ctl));
    }
}

test "Glimmer Q4_K controls reject duplicated fault needles" {
    const a = std.testing.allocator;
    const duplicate = "acc[p]=acc[p]+w*float(X[col]);acc[p]=acc[p]+w*float(X[col]);";
    try std.testing.expectError(error.ControlNotPlantedExactlyOnce, control.plant(a, duplicate, .fp16_sum));
}
