// Copyright 2026 Antfly, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! One reader per worker. Inputs live in wasm_alloc buffers and may be
//! released immediately after the call. Reload in a new worker to reclaim
//! the linear memory high-water mark when switching to a smaller reader.
const std = @import("std");
const reader = @import("../pipelines/gemmarilla.zig");
const WasmCompute = @import("../ops/wasm_compute.zig").WasmCompute;
const a = std.heap.wasm_allocator;

const Sink = struct {
    compute: *WasmCompute,
    pub fn put(self: Sink, name: []const u8, dims: []const i64, values: []f32) !void {
        try self.compute.registerShapedWeight(name, dims, std.mem.sliceAsBytes(values), .F32);
        a.free(values);
    }
};

var compute: WasmCompute = undefined;
var active: ?reader.Reader = null;

export fn memory_reader_unload() void {
    if (active != null) {
        var cb = compute.computeBackend();
        cb.deinit();
        active = null;
    }
}

export fn memory_reader_load(data: [*]const u8, size: usize) u32 {
    memory_reader_unload();
    compute = WasmCompute.init(a);
    compute.use_gpu = false;
    active = reader.load(a, data[0..size], Sink{ .compute = &compute }) catch {
        var cb = compute.computeBackend();
        cb.deinit();
        return 0;
    };
    return @intCast(active.?.config().embedding_dim);
}

/// Input rows are the question followed by one or more document vectors.
/// Return the number of output floats, or zero on failure.
export fn memory_reader_forward(input: [*]const f32, count: usize, out: [*]f32, capacity: usize) u32 {
    const variant = active orelse return 0;
    const cfg = variant.config();
    const d = cfg.embedding_dim;
    if (count < 2 * d or capacity < cfg.num_memories * cfg.output_dim) return 0;
    const cb = compute.computeBackend();
    const result = variant.read(&cb, a, input[d..count], input[0..d]) catch return 0;
    defer a.free(result);
    @memcpy(out[0..result.len], result);
    return @intCast(result.len);
}
