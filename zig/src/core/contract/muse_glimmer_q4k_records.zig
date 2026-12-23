//! Exact single-row Q4_K P2/P4 and the canonical R1 replacement baseline.
//! Each source entry has max_total_threads_per_threadgroup(128), no static
//! or dynamic threadgroup storage. Offline and live compiler limits remain
//! separate from these declared records.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    .{ .name = "muse_glimmer q4k mg_q4k_gemv_bf16_r1", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = true },
    .{ .name = "muse_glimmer q4k mg_q4k_decode_bf16_p2", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = true },
    .{ .name = "muse_glimmer q4k mg_q4k_decode_bf16_p4", .threads = 128, .tg_memory = 0, .reserved = 128, .offline = true },
};

test "Glimmer Q4_K declared launches fit Apple families; oversized planted launch is rejected" {
    const registry = @import("registry.zig");
    try std.testing.expectEqual(@as(usize, 0), try registry.checkMetal(std.testing.allocator, &records, true));
    var planted = records[1];
    planted.threads = 256;
    try std.testing.expect(try registry.checkMetal(std.testing.allocator, &.{planted}, true) > 0);
}
