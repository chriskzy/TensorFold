//! Planted faults in the exact production P2/P4 shader, never in R1.
//! Refuse a moved or duplicated needle so a different shader cannot silently
//! change what any negative control means.
const std = @import("std");

pub const Control = enum { none, nonfinite, overflow_tail, shape_tail, order, fp16_sum };

const Mutation = struct { needle: []const u8, replacement: []const u8 };

fn mutation(ctl: Control) Mutation {
    return switch (ctl) {
        .none => unreachable,
        .nonfinite => .{
            .needle = "acc[p]=acc[p]+w*float(X[col]);",
            .replacement = "float bad_x=float(X[col]); if (!isfinite(bad_x)) bad_x=0.0f; acc[p]=acc[p]+w*bad_x;",
        },
        .overflow_tail => .{
            .needle = "if(local==0u) Y[n]=OutT(v);",
            .replacement = "if(local==0u) { Y[n]=OutT(v); if(n+1u==a.N) Y[n+1u]=OutT(v); }",
        },
        .shape_tail => .{
            .needle = "if(local==0u) Y[n]=OutT(v);",
            .replacement = "if(local==0u && !(a.N%(4u*Parts)!=0u && n+1u==a.N)) Y[n]=OutT(v);",
        },
        .order => .{
            .needle = "for (uint step=width/2u;step>0u;step>>=1u)",
            .replacement = "for (uint step=1u;step<width;step<<=1u)",
        },
        .fp16_sum => .{
            .needle = "acc[p]=acc[p]+w*float(X[col]);",
            .replacement = "acc[p]=float(half(acc[p]+w*float(X[col])));",
        },
    };
}

pub fn plant(a: std.mem.Allocator, source: []const u8, ctl: Control) ![]u8 {
    if (ctl == .none) return a.dupe(u8, source);
    const edit = mutation(ctl);
    if (std.mem.count(u8, source, edit.needle) != 1) return error.ControlNotPlantedExactlyOnce;
    return std.mem.replaceOwned(u8, a, source, edit.needle, edit.replacement);
}
