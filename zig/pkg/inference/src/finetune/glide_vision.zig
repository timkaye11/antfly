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

//! Vision LoRA through the frozen hybrid decoder. A row is unpadded. Only
//! block boundaries are required to survive the forward pass. An optional
//! cache retains exact FP32 inputs to avoid replaying frozen projections.
const std = @import("std");
const platform = @import("antfly_platform");
const roundBf16 = @import("antfly_tile").fexpr.roundBf16Value;
const graph = @import("ml").graph.training;
const train = @import("glide_training.zig");
const decider = @import("decider_training.zig");
const ops = @import("../ops/ops.zig");
const parallel = @import("../ops/cuda/data_parallel.zig");
const kernels = @import("../ops/cuda/bidirectional_delta_training.zig");
const cuda = @import("../ops/cuda/cuda_compute.zig");
const Frame = kernels.Frame;
const CT = ops.CT;
const A = std.mem.Allocator;
const projector = @import("../architectures/qwen3vl_projector.zig");
const decoder = @import("../architectures/glide_decoder.zig");
const gpt = @import("../architectures/gpt.zig");
const plan = @import("../architectures/qwen3vl_plan.zig");
const factory = @import("../architectures/session_factory.zig");
const glide = @import("../models/glide.zig");
const prompt = @import("../pipelines/glide_prompt.zig");
const Model = @import("../models/gpt.zig").Config;
const Session = @import("../backends/session.zig").Session;
const Tokenizer = @import("inference_tokenizer").Tokenizer;
const controller = @import("seeded_gradient_trainer.zig");
const checkpoint = @import("safetensors_checkpoint.zig");
const Staging = @import("checkpoint_publication.zig").OwnedStagingDir;
const modules = [_][]const u8{ "attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2", "merger.linear_fc1", "merger.linear_fc2" };

pub fn validateModules(names: []const []const u8) !void {
    for (names, 0..) |name, i| {
        if (!contains(&modules, name) or contains(names[0..i], name)) return error.InvalidGlideVisionModule;
    }
}
fn contains(names: []const []const u8, name: []const u8) bool {
    for (names) |s| if (std.mem.eql(u8, s, name)) return true;
    return false;
}
fn upload(f: *Frame, x: []const f32, r: usize, c: usize) !CT {
    return f.own(try f.d.cb.fromFloat32Shape(x, &.{ @intCast(r), @intCast(c) }));
}
fn positions(f: *Frame, x: []const u32) !CT {
    return upload(f, @ptrCast(x), 1, x.len);
}
fn sliced(f: *Frame, x: CT, start: usize, end: usize) !CT {
    return f.own(try f.d.cb.sliceLastDim(x, start, end));
}
fn concat(f: *Frame, x: CT, y: CT, r: usize, a: usize, b: usize) !CT {
    return f.own(try f.d.cb.concat(x, y, r, a, b));
}

const DecoderLayer = struct {
    f: *Frame,
    config: Model,
    layer: usize,
    n: usize,
    pos: CT,
    saved: ?*Saved = null,

    const Saved = struct {
        block: Frame.BlockState,
        inputs: [4]CT = undefined,
    };

    fn recurrentWidths(c: Model) [4]usize {
        const kh: usize = c.qwen35_linear_num_key_heads;
        const vh: usize = c.qwen35_linear_num_value_heads;
        return .{ (2 * kh + vh) * 128, vh * 128, vh, vh };
    }

    fn savedBytes(c: Model, layer: usize, n: usize) !usize {
        var width: usize = c.hidden_size;
        width += 2 * @as(usize, c.intermediate_size);
        if (c.layerUsesQwen35LinearAttention(layer)) {
            for (recurrentWidths(c)) |w| width += w;
        } else {
            width += 2 * (@as(usize, c.num_attention_heads) + c.effectiveKVHeads()) * c.headDim();
        }
        return std.math.mul(usize, n, width * @sizeOf(f32));
    }

    // These raw projections are read-only in both mixers. The saved frame
    // owns them through the corresponding input adjoint, including failures.
    fn mixerInput(l: DecoderLayer, index: usize, x: CT, w: CT, width: usize, backward: bool) !CT {
        if (backward) if (l.saved) |s| return s.inputs[index];
        const value = try l.f.project(x, w, null, l.n, l.config.hidden_size, width);
        if (l.saved) |s| s.inputs[index] = try s.block.owner.own(l.f.take(value));
        return value;
    }

    // The publisher visits the independent projections in reverse creation
    // order during backward. Each addition to the shared input gradient
    // rounds to BF16. Keep this diagnostic opt-in until the independent
    // vision gradient trajectories also agree with the publisher.
    fn mixerInputGrad(f: *Frame, rows: usize, hidden: usize, comptime count: usize, grads: [count]CT, weights: [count]CT, widths: [count]usize) !CT {
        var dx: ?CT = null;
        for (0..count) |step| {
            const i = if (f.d.decoder_autograd_order) count - 1 - step else step;
            const part = try f.inputGrad(grads[i], weights[i], rows, hidden, widths[i]);
            if (dx) |prev| {
                dx = try f.add(prev, part);
                f.release(prev);
                f.release(part);
            } else dx = part;
        }
        return dx.?;
    }

    fn weight(l: DecoderLayer, comptime suffix: []const u8) !CT {
        var buf: [192]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "model.layers.{d}." ++ suffix, .{l.layer});
        return l.f.own(try gpt.getModelWeight(l.f.d.cb, l.config, key));
    }
    fn rms(l: DecoderLayer, x: CT, w: CT, dy: ?CT, dim: usize) !CT {
        return l.f.norm(x, w, null, dy, dim, l.config.norm_eps, l.config.norm_weight_offset);
    }
    fn recurrent(l: DecoderLayer, x: CT, dy: ?CT) !CT {
        const f = l.f;
        const c = l.config;
        const kh: usize = c.qwen35_linear_num_key_heads;
        const vh: usize = c.qwen35_linear_num_value_heads;
        const h = c.hidden_size;
        const widths = recurrentWidths(c);
        const names = .{ "qkv", "z", "b", "a" };
        var weights: [4]CT = undefined;
        var v: [4]CT = undefined;
        inline for (names, 0..) |name, i| {
            weights[i] = try l.weight("linear_attn.in_proj_" ++ name ++ ".weight");
            v[i] = try l.mixerInput(i, x, weights[i], widths[i], dy != null);
        }
        const out = try l.weight("linear_attn.out_proj.weight");
        const result = try f.delta(.{ .n = l.n, .kh = kh, .vh = vh, .mixed = v[0], .z = v[1], .b = v[2], .a = v[3], .conv = try l.weight("linear_attn.conv1d.weight"), .log_a = try l.weight("linear_attn.A_log"), .bias = try l.weight("linear_attn.dt_bias"), .w = try l.weight("linear_attn.norm.weight"), .eps = c.norm_eps }, if (dy) |g| try f.inputGrad(g, out, l.n, vh * 128, h) else null);
        if (dy == null) return f.project(result.output, out, null, l.n, vh * 128, h);
        return mixerInputGrad(f, l.n, h, 4, result.grad, weights, widths);
    }
    fn full(l: DecoderLayer, x: CT, dy: ?CT) !CT {
        const f = l.f;
        const c = l.config;
        const n = l.n;
        const heads: usize = c.num_attention_heads;
        const kv: usize = c.effectiveKVHeads();
        const d: usize = c.headDim();
        const h = c.hidden_size;
        const qd = heads * d;
        const kd = kv * d;
        const qw = try l.weight("self_attn.q_proj.weight");
        const kw = try l.weight("self_attn.k_proj.weight");
        const vw = try l.weight("self_attn.v_proj.weight");
        const ow = try l.weight("self_attn.o_proj.weight");
        const qnw = try l.weight("self_attn.q_norm.weight");
        const knw = try l.weight("self_attn.k_norm.weight");
        const qg = try f.reshape(try l.mixerInput(0, x, qw, 2 * qd, dy != null), n * heads, 2 * d);
        const q = try sliced(f, qg, 0, d);
        const gate = try f.reshape(try sliced(f, qg, d, 2 * d), n, qd);
        const k = try l.mixerInput(1, x, kw, kd, dy != null);
        const v = try l.mixerInput(2, x, vw, kd, dy != null);
        const s = c.mrope_section;
        const p = Frame.Attention{ .n = n, .heads = heads, .kv = kv, .dim = d, .rotary = 2 * (s[0] + s[1] + s[2]), .theta = c.rope_theta, .height = @intCast(s[1]), .width = @intCast(s[2]), .pos = l.pos };
        const attention = try f.selfAttention(p, try l.rms(q, qnw, null, d), try l.rms(k, knw, null, d), v, dy != null);
        const mix = attention.output;
        const dg, const dm = try f.activate(.sigmoid, gate, mix, if (dy) |g| try f.inputGrad(g, ow, n, qd, h) else null);
        if (dy == null) return f.project(dg, ow, null, n, qd, h);
        const dq, const dk, const dv = try f.selfAttentionGrad(p, attention.tape.?, dm.?);
        const joined = try concat(f, try l.rms(q, qnw, dq, d), try f.reshape(dg, n * heads, d), n * heads, d, d);
        return mixerInputGrad(f, n, h, 3, .{
            try f.reshape(joined, n, 2 * qd),
            try f.reshape(try l.rms(k, knw, dk, d), n, kd),
            dv,
        }, .{ qw, kw, vw }, .{ 2 * qd, kd, kd });
    }
    pub fn applyMixer(l: DecoderLayer, x: CT, dy: ?CT) !CT {
        // Reclaim the attention workspace before the MLP or the adjoint.
        var scope = Frame{ .d = l.f.d };
        defer scope.deinit();
        var sub = l;
        sub.f = &scope;
        const result = if (l.config.layerUsesQwen35LinearAttention(l.layer)) try sub.recurrent(x, dy) else try sub.full(x, dy);
        return l.f.own(scope.take(result));
    }
    fn apply(l: DecoderLayer, x: CT, dy: ?CT) !CT {
        return l.f.gatedBlock(.{
            .input_norm = try l.weight("input_layernorm.weight"),
            .post_norm = try l.weight("post_attention_layernorm.weight"),
            .gate = try l.weight("mlp.gate_proj.weight"),
            .up = try l.weight("mlp.up_proj.weight"),
            .down = try l.weight("mlp.down_proj.weight"),
            .rows = l.n,
            .hidden = l.config.hidden_size,
            .intermediate = l.config.intermediate_size,
            .eps = l.config.norm_eps,
            .offset = l.config.norm_weight_offset,
        }, l, x, dy, if (l.saved) |s| &s.block else null);
    }
};

const Adapter = struct {
    name: []const u8,
    input: usize,
    output: usize,
    rank: usize,
    scale: f32,
    left: CT = undefined,
    right: CT = undefined,
    dense: ?CT = null,
    request_dw: ?CT = null,

    fn factors(a: Adapter) Frame.Factors {
        return .{ .left = a.left, .right = a.right, .inputs = a.input, .outputs = a.output, .rank = a.rank, .scale = a.scale };
    }
    fn effective(a: Adapter, f: *Frame, base: CT) !CT {
        return f.materialize(a.factors(), base);
    }
    fn accumulate(a: *Adapter, f: *Frame, x: CT, dy: CT, n: usize) !void {
        const product = (graph.Linear{ .rows = n, .outputs = a.output, .inputs = a.input }).weightGradient();
        const dw = try f.dot(dy, x, product.m, product.k, product.n, product.transpose_left, false);
        // The publisher projects all images of a state together. Reduce
        // their partial weight adjoints in F32 before a single BF16 cast.
        const dst = if (f.d.projection_math == .bf16) &a.request_dw else &a.dense;
        if (dst.*) |old| {
            const sum = try f.own(try f.d.cb.add(old, dw));
            f.d.cb.free(old);
            dst.* = f.take(sum);
        } else dst.* = f.take(dw);
    }
    fn finishRequest(a: *Adapter, f: *Frame) !void {
        const dw = a.request_dw orelse return error.DisconnectedVisionAdapter;
        a.request_dw = null;
        const rounded = try f.publish(try f.own(dw));
        if (a.dense) |old| {
            const sum = try f.add(old, rounded);
            f.d.cb.free(old);
            a.dense = f.take(sum);
        } else a.dense = f.take(rounded);
    }
    fn clear(a: *Adapter, cb: *ops.ComputeBackend) void {
        if (a.request_dw) |v| cb.free(v);
        a.request_dw = null;
        if (a.dense) |v| cb.free(v);
        a.dense = null;
    }
};

const Projection = struct {
    weight: CT,
    bias: CT,
    adapter: ?*Adapter,
    rows: usize,
    input: usize,
    output: usize,

    fn forward(p: Projection, f: *Frame, x: CT) !CT {
        return f.project(x, p.weight, p.bias, p.rows, p.input, p.output);
    }
    fn backward(p: Projection, f: *Frame, x: CT, dy: CT) !CT {
        if (p.adapter) |a| try a.accumulate(f, x, dy, p.rows);
        return f.inputGrad(dy, p.weight, p.rows, p.input, p.output);
    }
};

const DenseBlock = struct {
    frame: *Frame,
    expand: Projection,
    project: Projection,
    op: Frame.Activation,

    pub fn linear(b: DenseBlock, comptime layer: graph.FeedForward.Layer, x: CT) !CT {
        return @field(b, @tagName(layer)).forward(b.frame, x);
    }
    pub fn linearVjp(b: DenseBlock, comptime layer: graph.FeedForward.Layer, x: CT, dy: CT) !CT {
        return @field(b, @tagName(layer)).backward(b.frame, x, dy);
    }
    pub fn activation(b: DenseBlock, x: CT) !CT {
        return (try b.frame.activate(b.op, x, null, null))[0];
    }
    pub fn activationVjp(b: DenseBlock, x: CT, dy: CT) !CT {
        return (try b.frame.activate(b.op, x, null, dy))[0];
    }
};

const VisionLayer = struct {
    f: *Frame,
    adapters: []Adapter,
    c: Model,
    prefix: []const u8,
    n: usize,
    pos: ?CT,

    fn weight(l: VisionLayer, comptime suffix: []const u8) !CT {
        var buf: [192]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}." ++ suffix, .{l.prefix});
        return l.f.own(try l.f.d.cb.getWeight(name));
    }
    fn projection(l: VisionLayer, comptime module: []const u8, rows: usize, input: usize, output: usize) !Projection {
        var buf: [192]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}." ++ module ++ ".weight", .{l.prefix});
        const w = try l.weight(module ++ ".weight");
        const a: ?*Adapter = for (l.adapters) |*item| {
            if (std.mem.eql(u8, name, item.name)) break item;
        } else null;
        return .{ .weight = if (a) |item| try item.effective(l.f, w) else w, .bias = try l.weight(module ++ ".bias"), .adapter = a, .rows = rows, .input = input, .output = output };
    }
    fn norm(l: VisionLayer, x: CT, comptime name: []const u8, dy: ?CT) !CT {
        return l.f.norm(x, try l.weight(name ++ ".weight"), try l.weight(name ++ ".bias"), dy, l.c.vision_hidden_size, 1e-6, 0);
    }
    fn run(l: VisionLayer, x: CT, dy: ?CT, comptime merge: bool) !CT {
        const f = l.f;
        const area: usize = l.c.vision_spatial_merge_size * l.c.vision_spatial_merge_size;
        const h: usize = l.c.vision_hidden_size;
        const k = if (merge) h * area else h;
        const size = if (merge) k else l.c.vision_intermediate_size;
        const rows = if (merge) l.n / area else l.n;
        const prefix = if (merge) "" else "mlp.";
        const name = if (merge) "norm" else "norm2";
        const heads = l.c.vision_num_attention_heads;
        const p = if (!merge) Frame.Attention{ .n = l.n, .heads = heads, .kv = heads, .dim = h / heads, .rotary = h / heads, .theta = 10000, .height = -1, .width = 0, .pos = l.pos orelse return error.InvalidShape } else undefined;
        const V = graph.regions.Vision;
        var reg = std.EnumArray(V, CT).initUndefined();
        reg.set(.x, x);
        if (dy) |g| reg.set(.dy, g);
        const qkv = if (!merge) try l.projection("attn.qkv", l.n, h, h * 3) else undefined;
        const out = if (!merge) try l.projection("attn.proj", l.n, h, h) else undefined;
        const dense = DenseBlock{
            .frame = f,
            .expand = try l.projection(prefix ++ "linear_fc1", rows, k, size),
            .project = try l.projection(prefix ++ "linear_fc2", rows, size, if (merge) l.c.hidden_size else h),
            .op = if (!merge and l.c.vision_use_gelu_tanh) .gelu_tanh else .gelu,
        };
        var saved: ?Frame.Tape = null;
        const forward_only_sdpa = f.d.vision_sdpa and dy == null;
        const program = &f.d.vision_plans[@intFromBool(merge)][@intFromBool(dy != null)];
        for (program.steps()) |step| {
            const a = reg.get(step.args[0]);
            const b = step.args[1];
            const value = switch (step.op) {
                .affine_norm => if (b == .pre) try l.norm(a, "norm1", null) else try f.reshape(try l.norm(a, name, null), rows, k),
                .affine_norm_vjp => if (b == .pre) try l.norm(a, "norm1", reg.get(step.args[2])) else try l.norm(a, name, reg.get(step.args[2])),
                .dense => switch (b) {
                    .expand => try dense.linear(.expand, a),
                    .project => try dense.linear(.project, a),
                    .qkv => if (merge) return error.InvalidTrainingGraph else try qkv.forward(f, a),
                    .output => if (merge) return error.InvalidTrainingGraph else try out.forward(f, a),
                    else => return error.InvalidTrainingGraph,
                },
                .dense_vjp => blk: {
                    const g = reg.get(step.args[2]);
                    break :blk switch (b) {
                        .expand => try dense.linearVjp(.expand, a, g),
                        .project => try dense.linearVjp(.project, a, g),
                        .qkv => if (merge) return error.InvalidTrainingGraph else try qkv.backward(f, a, g),
                        .output => if (merge) return error.InvalidTrainingGraph else try out.backward(f, a, g),
                        else => return error.InvalidTrainingGraph,
                    };
                },
                .activation => try dense.activation(a),
                .activation_vjp => try dense.activationVjp(a, reg.get(step.args[2])),
                .residual => try f.add(a, reg.get(b)),
                .packed_attention => blk: {
                    if (merge) return error.InvalidTrainingGraph;
                    const q = try sliced(f, a, 0, h);
                    const key = try sliced(f, a, h, 2 * h);
                    const v = try sliced(f, a, 2 * h, 3 * h);
                    defer f.release(q);
                    defer f.release(key);
                    defer f.release(v);
                    if (forward_only_sdpa) break :blk try f.visionForward(p, q, key, v);
                    const attention = try f.selfAttention(p, q, key, v, true);
                    saved = attention.tape;
                    break :blk attention.output;
                },
                .packed_attention_vjp => blk: {
                    if (merge) return error.InvalidTrainingGraph;
                    const dq, const dk, const dv = try f.selfAttentionGrad(p, saved orelse return error.InvalidTrainingGraph, reg.get(step.args[2]));
                    break :blk try concat(f, try concat(f, dq, dk, l.n, h, h), dv, l.n, h * 2, h);
                },
                else => return error.InvalidTrainingGraph,
            };
            reg.set(step.dst, value);
            for (step.args, step.retire) |arg, last| {
                if (!last) continue;
                f.release(reg.get(arg));
                if (arg == .context and !forward_only_sdpa) {
                    const tape = saved orelse return error.InvalidTrainingGraph;
                    tape.release(f);
                    saved = null;
                }
            }
        }
        return reg.get(program.steps()[program.len - 1].dst);
    }
};

const Example = struct {
    record: union(enum) { single: train.Record, joint: decider.Record },
    digest: [32]u8 = undefined,
    labels: []const train.Label = &.{},
    images: bool = false,
    frozen: []?CT = &.{},

    fn prepare(self: *const Example, j: Job, a: A, file: []const u8) !train.PreparedExample {
        return switch (self.record) {
            .single => |r| train.prepareExample(a, j.a, j.io, file, j.session, j.tok, j.head, r),
            .joint => |r| r.visionExample(a, j.a, j.io, file, j.session, j.tok, j.head),
        };
    }
};

// Batch and shard decisions. Each selected marker still sees every question
// in the original state, including those assigned to another update.
const Row = struct {
    example: *const Example,
    marker: usize,

    fn label(r: Row) train.Label {
        return r.example.labels[r.marker];
    }
};

fn stateEnd(rows: []const Row, start: usize) usize {
    var end = start + 1;
    while (end < rows.len and rows[end].example == rows[start].example) end += 1;
    return end;
}

fn visualPrefix(c: Model) []const u8 {
    return if (std.mem.eql(u8, c.weight_prefix, "language_model")) "visual" else "model.visual";
}

const Split = struct { file: []const u8, rows: []const Row };

// Only the prefix before the first trainable layer is immutable across
// optimizer steps. Spend the remaining budget on a suffix of decoder
// blocks for one state, so the first backward blocks free space promptly.
const ActivationCache = struct {
    owner: Frame,
    limit: usize,
    frozen_bytes: usize = 0,
    peak_bytes: usize = 0,
    prefix_hits: usize = 0,
    saved_blocks: usize = 0,

    fn suffix(cache: *ActivationCache, c: Model, rows: usize) !usize {
        var used = cache.frozen_bytes;
        var i: usize = c.num_hidden_layers;
        while (i > 0) : (i -= 1) {
            const bytes = try DecoderLayer.savedBytes(c, i - 1, rows);
            if (bytes > cache.limit - used) break;
            used += bytes;
        }
        cache.peak_bytes = @max(cache.peak_bytes, used);
        const blocks = c.num_hidden_layers - i;
        cache.saved_blocks += blocks;
        return blocks;
    }
};

const Job = struct {
    a: A,
    io: std.Io,
    d: *kernels.Device,
    session: Session,
    tok: Tokenizer,
    head: *const glide.Head,
    c: Model,
    adapters: []Adapter,
    first: usize,
    teacher_weight: f64,
    cache: *ActivationCache,

    fn load(j: Job, tmp: A, file: []const u8, ids: *train.Digests, training: bool) !Split {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(j.io, file, tmp, .limited(64 * 1024 * 1024));
        var lines = std.mem.tokenizeAny(u8, bytes, "\r\n");
        var rows: std.ArrayList(Row) = .empty;
        var any = false;
        while (lines.next()) |line| {
            const example = try tmp.create(Example);
            example.* = .{ .record = if (j.head.config.joint)
                .{ .joint = try std.json.parseFromSliceLeaky(decider.Record, tmp, line, .{}) }
            else
                .{ .single = try std.json.parseFromSliceLeaky(train.Record, tmp, line, .{}) } };
            var arena = std.heap.ArenaAllocator.init(j.a);
            defer arena.deinit();
            var ex = try example.prepare(j, arena.allocator(), file);
            defer ex.deinit(j.a);
            if (training) try ids.put(ex.digest, {}) else if (ids.contains(ex.digest)) return error.OverlappingGlideTrainingSplit;
            any = any or ex.media.count > 0;
            example.digest = ex.digest;
            example.images = ex.media.count > 0;
            if (training and j.cache.limit != 0 and j.first > 0 and example.images) {
                example.frozen = try tmp.alloc(?CT, ex.media.count);
                @memset(example.frozen, null);
            }
            example.labels = switch (example.record) {
                .single => |r| try tmp.dupe(train.Label, &.{.{ .options = r.options.len, .target = r.target }}),
                .joint => |r| try r.labels(tmp, if (training) j.teacher_weight else 0),
            };
            for (0..example.labels.len) |marker| try rows.append(tmp, .{ .example = example, .marker = marker });
        }
        if (rows.items.len == 0) return error.EmptyGlideTrainingSplit;
        if (training and !any) return error.GlideVisionTrainingRequiresImages;
        return .{ .file = file, .rows = rows.items };
    }

    const Image = struct { pos: CT, n: usize, inputs: []CT };
    fn vision(j: Job, f: *Frame, image: ?Image, i: usize, x: CT, dy: ?CT) !CT {
        const merge = i == j.c.vision_num_hidden_layers;
        var buf: [100]u8 = undefined;
        const l = VisionLayer{ .f = f, .c = j.c, .adapters = j.adapters, .n = if (image) |img| img.n else kernels.count(x) / j.c.vision_hidden_size, .pos = if (image) |img| img.pos else null, .prefix = if (merge) try std.fmt.bufPrint(&buf, "{s}.merger", .{visualPrefix(j.c)}) else try std.fmt.bufPrint(&buf, "{s}.blocks.{d}", .{ visualPrefix(j.c), i }) };
        return if (merge) l.run(x, dy, true) else l.run(x, dy, false);
    }
    fn state(j: Job, file: []const u8, rows: []const Row, denominator: usize, capture: ?[]f32) !train.Metrics {
        var arena = std.heap.ArenaAllocator.init(j.a);
        defer arena.deinit();
        const a = arena.allocator();
        const example = rows[0].example;
        var ex = try example.prepare(j, a, file);
        defer ex.deinit(j.a);
        if (!std.mem.eql(u8, &ex.digest, &example.digest)) return error.GlideTrainingInputChanged;
        const cb = j.d.cb;
        var tape = Frame{ .d = j.d };
        defer tape.deinit();
        const bf16 = j.d.projection_math == .bf16;
        const backward = denominator > 0 and ex.media.count != 0;
        const n = ex.tokens.len;
        const c = j.c;
        const h = c.hidden_size;
        const ids = try a.alloc(i64, n);
        try prompt.packRow(&j.head.config, ex.tokens, 0, ids, try a.alloc(i64, n));
        const markers = try a.alloc(i64, example.labels.len);
        try prompt.readoutIndices(&j.head.config, ex.tokens, markers);
        const modes = try a.alloc(u8, n);
        for (ids, modes) |id, *m| m.* = if (id == c.image_token_index) plan.image_modality else plan.text_modality;
        const grids = try a.alloc(plan.VisionGrid, ex.media.count);
        const geometry = try a.alloc(projector.Geometry, grids.len);
        for (ex.media.tensors, grids, geometry) |img, *grid, *geo| {
            geo.* = try decoder.imageGeometry(c, img.dtype, img.shape);
            grid.* = .{ .temporal = 1, .height = @intCast(geo.grid_y), .width = @intCast(geo.grid_x) };
        }
        const layout = try plan.buildRequestPlan(a, modes, grids, c.vision_spatial_merge_size, .{ .max_input_tokens = n, .max_images = grids.len, .max_visual_tokens = n });
        const pos = try positions(&tape, layout.mrope_positions);
        const embedding = try tape.own(try gpt.getEmbeddingWeight(cb, c));
        var hidden = try tape.own(try cb.embeddingLookup(embedding, ids, n, h));
        const depth = c.vision_num_hidden_layers;
        const images = try a.alloc(Image, grids.len);
        // Attention stays image-local. The merger is a single GEMM batch
        // across the request. Splitting its rows changes BF16 accumulation.
        const joint = j.d.bf16_vision and images.len > 1;
        var patch_rows: usize = 0;
        var visual_rows: usize = 0;
        if (joint) {
            for (geometry, layout.visual_spans) |geo, span| {
                patch_rows = try std.math.add(usize, patch_rows, geo.patchCount());
                visual_rows = try std.math.add(usize, visual_rows, span.token_count);
            }
        }
        const merger_input = if (joint) try tape.alloc(patch_rows, c.vision_hidden_size) else null;
        var patch_offset: usize = 0;
        for (images, ex.media.tensors, geometry, layout.visual_spans, 0..) |*image, img, geo, span, index| {
            const count = geo.patchCount();
            image.* = .{ .n = count, .pos = try positions(&tape, try projector.visionPositions(a, geo, c.vision_spatial_merge_size)), .inputs = try a.alloc(CT, depth + 1) };
            const slot = if (example.frozen.len > 0) &example.frozen[index] else null;
            const cached = if (slot) |s| s.* else null;
            var x = cached orelse blk: {
                const patch = try upload(&tape, img.asFloat32(), count, @intCast(img.shape[2]));
                break :blk try tape.own(try projector.embedTrainingPatches(cb, j.a, c, patch, geo, &tape, bf16));
            };
            if (cached != null) j.cache.prefix_hits += 1;
            const start = if (cached != null) j.first else 0;
            for (start..depth + 1) |i| {
                var f = Frame{ .d = j.d };
                defer f.deinit();
                var borrowed = false;
                if (i == j.first) if (slot) |s| {
                    const bytes = kernels.count(x) * @sizeOf(f32);
                    if (s.* == null and bytes <= j.cache.limit - j.cache.frozen_bytes) {
                        s.* = try j.cache.owner.own(tape.take(x));
                        j.cache.frozen_bytes += bytes;
                        j.cache.peak_bytes = @max(j.cache.peak_bytes, j.cache.frozen_bytes);
                    }
                    borrowed = s.* != null;
                };
                if (i == depth and joint) {
                    if (!try cb.copyRows2D(j.a, merger_input.?, patch_offset, x, 0, count, c.vision_hidden_size)) return error.UnsupportedResidentQwenVision;
                    patch_offset += count;
                    if (!borrowed) tape.release(x);
                    break;
                }
                image.inputs[i] = x;
                const out = try j.vision(&f, image.*, i, x, null);
                if (!borrowed and (!backward or i < j.first)) tape.release(x);
                x = try tape.own(f.take(out));
            }
            if (!joint and !try cb.copyRows2D(j.a, hidden, span.token_offset, x, 0, span.token_count, h)) return error.UnsupportedResidentQwenVision;
        }
        if (merger_input) |input| {
            var f = Frame{ .d = j.d };
            defer f.deinit();
            const merged = try j.vision(&f, null, depth, input, null);
            var offset: usize = 0;
            for (layout.visual_spans) |span| {
                if (!try cb.copyRows2D(j.a, hidden, span.token_offset, merged, offset, span.token_count, h)) return error.UnsupportedResidentQwenVision;
                offset += span.token_count;
            }
            if (!backward) tape.release(input);
        }

        const midloop = j.head.config.midloop;
        const visits: usize = c.num_hidden_layers + @as(usize, if (midloop) 24 else 0);
        const checkpoints = try a.alloc(CT, visits);
        const retained = if (backward and j.cache.limit != 0) try j.cache.suffix(c, n) else 0;
        const first_saved = visits - retained;
        var states = try a.alloc(DecoderLayer.Saved, retained);
        for (states) |*s| s.* = .{ .block = .{ .owner = .{ .d = j.d } } };
        defer for (states) |*s| s.block.owner.deinit();
        var skip: ?CT = null;
        for (checkpoints, 0..) |*saved, i| {
            const step = decoder.layerStep(i, midloop);
            var f = Frame{ .d = j.d };
            defer f.deinit();
            saved.* = hidden;
            if (step.save_input) skip = hidden;
            const layer = DecoderLayer{ .f = &f, .config = c, .layer = step.layer, .n = n, .pos = pos, .saved = if (i >= first_saved) &states[i - first_saved] else null };
            var out = try layer.apply(hidden, null);
            if (step.interpolate) {
                out = try f.scale(try f.add(out, skip.?), 0.5);
                if (!backward) cb.free(tape.take(skip.?));
                skip = null;
            }
            if (!backward and !step.save_input) cb.free(tape.take(hidden));
            hidden = try tape.own(f.take(out));
        }
        const w = try tape.own(try gpt.getModelWeight(cb, c, "model.norm.weight"));
        var dy: CT = undefined;
        if (backward) {
            const zeros = try a.alloc(f32, n * h);
            @memset(zeros, 0);
            dy = try upload(&tape, zeros, n, h);
        }
        var m = train.Metrics{ .nll = 0, .correct = 0, .rows = rows.len };
        // Scatter the final norm adjoints at distinct question markers before
        // running one joint decoder VJP. Text-only decisions still count in
        // the denominator, but have no path to the vision parameters.
        for (rows, 0..) |r, index| {
            var f = Frame{ .d = j.d };
            defer f.deinit();
            const readout: usize = @intCast(markers[r.marker]);
            const last = try f.own(try cb.sliceRows2D(j.a, hidden, readout, 1, h));
            const final = try f.norm(last, w, null, null, h, c.norm_eps, c.norm_weight_offset);
            const values = try cb.toFloat32(final, j.a);
            defer j.a.free(values);
            const label = r.label();
            var scores: [glide.max_options]f32 = undefined;
            var seed: [glide.max_options]f32 = undefined;
            try j.head.applyOptions(values, 1, label.options, scores[0..label.options]);
            if (bf16) for (scores[0..label.options]) |*v| {
                v.* = roundBf16(v.*);
            };
            if (capture) |logits| @memcpy(logits[index * glide.max_options ..][0..label.options], scores[0..label.options]);
            const loss = try train.objective(scores[0..label.options], label.options, &.{label}, j.head.config.temperature, if (backward) seed[0..label.options] else null);
            m.nll += loss.nll;
            m.correct += loss.correct;
            if (!backward) continue;
            const d = try j.a.alloc(f32, h);
            defer j.a.free(d);
            @memset(d, 0);
            const denom: f32 = @floatFromInt(denominator);
            for (seed[0..label.options], 0..) |s, i| for (d, j.head.readout[i * h ..][0..h]) |*v, weight| {
                v.* += if (bf16) roundBf16(s / denom) * weight else s * weight / denom;
            };
            if (bf16) for (d) |*v| {
                v.* = roundBf16(v.*);
            };
            const grad = try f.norm(last, w, null, try upload(&f, d, 1, h), h, c.norm_eps, c.norm_weight_offset);
            if (!try cb.copyRows2D(j.a, dy, readout, grad, 0, 1, h)) return error.UnsupportedResidentQwenVision;
        }
        if (!backward) return m;
        var visit: usize = checkpoints.len;
        while (visit != 0) {
            visit -= 1;
            const step = decoder.layerStep(visit, midloop);
            var f = Frame{ .d = j.d };
            defer f.deinit();
            if (step.interpolate) {
                skip = try tape.own(f.take(try f.scale(dy, 0.5)));
                cb.free(tape.take(dy));
                dy = skip.?;
            }
            const layer = DecoderLayer{ .f = &f, .config = c, .layer = step.layer, .n = n, .pos = pos, .saved = if (visit >= first_saved) &states[visit - first_saved] else null };
            var dx = try layer.apply(checkpoints[visit], dy);
            if (layer.saved) |s| {
                s.block.owner.deinit();
                states = states[0 .. states.len - 1];
            }
            if (step.save_input) {
                dx = try f.add(dx, skip.?);
                cb.free(tape.take(skip.?));
                skip = null;
            }
            if (!step.interpolate) cb.free(tape.take(dy));
            cb.free(tape.take(checkpoints[visit]));
            dy = try tape.own(f.take(dx));
        }
        const merged_dx = if (merger_input) |input| blk: {
            var f = Frame{ .d = j.d };
            defer f.deinit();
            const seed = try f.alloc(visual_rows, h);
            var offset: usize = 0;
            for (layout.visual_spans) |span| {
                if (!try cb.copyRows2D(j.a, seed, offset, dy, span.token_offset, span.token_count, h)) return error.UnsupportedResidentQwenVision;
                offset += span.token_count;
            }
            const dx = try j.vision(&f, null, depth, input, seed);
            tape.release(input);
            break :blk try tape.own(f.take(dx));
        } else null;
        patch_offset = 0;
        for (images, layout.visual_spans) |image, span| {
            if (joint and j.first == depth) break;
            var g = if (merged_dx) |dx|
                try tape.own(try cb.sliceRows2D(j.a, dx, patch_offset, image.n, c.vision_hidden_size))
            else
                try tape.own(try cb.sliceRows2D(j.a, dy, span.token_offset, span.token_count, h));
            patch_offset += image.n;
            var i: usize = if (joint) depth else depth + 1;
            while (i > j.first) {
                i -= 1;
                var f = Frame{ .d = j.d };
                defer f.deinit();
                const dx = try j.vision(&f, image, i, image.inputs[i], g);
                cb.free(tape.take(g));
                g = try tape.own(f.take(dx));
            }
        }
        if (bf16) for (j.adapters) |*adapter| {
            var scope = Frame{ .d = j.d };
            defer scope.deinit();
            try adapter.finishRequest(&scope);
        };
        return m;
    }
    /// Evaluate each complete state through the same packed forward as the
    /// teacher exporter. Never replace a resident weight or its derived caches.
    fn inferenceEval(j: Job, split: Split, capture: ?[]f32) !train.Metrics {
        var owner = Frame{ .d = j.d };
        defer owner.deinit();
        var weights: projector.ProjectionWeights = .empty;
        defer weights.deinit(j.a);
        const cb = j.d.cb;
        for (j.adapters) |adapter| {
            var frame = Frame{ .d = j.d };
            defer frame.deinit();
            const base = try frame.own(try cb.getWeight(adapter.name));
            const effective = try adapter.effective(&frame, base);
            // The effective values are BF16-rounded, but their storage must
            // also match the loader for precision-dependent kernel dispatch.
            const weight = switch (cuda.tensorFromCt(base).dtype) {
                .bf16 => try cuda.packSourceBf16(cb, effective),
                .f32 => frame.take(effective),
                else => return error.UnsupportedProjectionDType,
            };
            try weights.putNoClobber(j.a, adapter.name, try owner.own(weight));
        }
        const pad = @max(j.tok.specialTokens().pad_id, 0);
        var result = train.Metrics{ .rows = split.rows.len, .nll = 0, .correct = 0 };
        var start: usize = 0;
        while (start < split.rows.len) {
            const end = stateEnd(split.rows, start);
            const example = split.rows[start].example;
            var arena = std.heap.ArenaAllocator.init(j.a);
            defer arena.deinit();
            var ex = try example.prepare(j, arena.allocator(), split.file);
            defer ex.deinit(j.a);
            if (!std.mem.eql(u8, &example.digest, &ex.digest)) return error.GlideTrainingInputChanged;
            const hidden = try factory.glideFeatureRowsWithProjections(j.session, cb, j.a, &.{ex.tokens}, pad, ex.media.tensors, false, &weights);
            defer j.a.free(hidden);
            const h = j.head.hidden_size;
            if (hidden.len != example.labels.len * h) return error.InvalidGlideFeatureShape;
            for (split.rows[start..end], start..) |row, i| {
                const label = row.label();
                var scores: [glide.max_options]f32 = undefined;
                const logits = scores[0..label.options];
                try j.head.applyOptions(hidden[row.marker * h ..][0..h], 1, label.options, logits);
                if (capture) |values| @memcpy(values[i * glide.max_options ..][0..label.options], logits);
                const metric = try train.objective(logits, label.options, &.{label}, j.head.config.temperature, null);
                result.nll += metric.nll;
                result.correct += metric.correct;
            }
            start = end;
        }
        result.nll /= @floatFromInt(result.rows);
        return result;
    }

    fn metrics(j: Job, split: Split, training: bool) !train.Metrics {
        return j.score(split, training, null);
    }
    fn score(j: Job, split: Split, training: bool, capture: ?[]f32) !train.Metrics {
        var result = train.Metrics{ .rows = split.rows.len, .nll = 0, .correct = 0 };
        var start: usize = 0;
        while (start < split.rows.len) {
            const end = stateEnd(split.rows, start);
            const m = try j.state(split.file, split.rows[start..end], if (training) split.rows.len else 0, if (capture) |logits| logits[start * glide.max_options .. end * glide.max_options] else null);
            start = end;
            result.nll += m.nll;
            result.correct += m.correct;
        }
        result.nll /= @as(f64, @floatFromInt(result.rows));
        return result;
    }
};

fn targets(a: A, c: Model, cfg: train.Config) ![]Adapter {
    const requested = if (cfg.vision_modules.len == 0) @as([]const []const u8, &.{"mlp.linear_fc2"}) else cfg.vision_modules;
    const depth = c.vision_num_hidden_layers;
    const h: usize = c.vision_hidden_size;
    const m: usize = c.vision_intermediate_size;
    const k = h * c.vision_spatial_merge_size * c.vision_spatial_merge_size;
    const shapes = [_][2]usize{ .{ h, 3 * h }, .{ h, h }, .{ h, m }, .{ m, h }, .{ k, k }, .{ k, c.hidden_size } };
    var list: std.ArrayList(Adapter) = .empty;
    for ((if (cfg.vision_layers == .all) @as(usize, 0) else depth - 1)..depth + 1) |i| {
        for (modules, shapes, 0..) |name, shape, index| {
            if ((index >= 4) != (i == depth) or !contains(requested, name)) continue;
            if (cfg.rank > @min(shape[0], shape[1])) return error.InvalidGlideAdapterConfig;
            const path = if (i == depth) try std.fmt.allocPrint(a, "{s}.{s}.weight", .{ visualPrefix(c), name }) else try std.fmt.allocPrint(a, "{s}.blocks.{d}.{s}.weight", .{ visualPrefix(c), i, name });
            try list.append(a, .{ .name = path, .input = shape[0], .output = shape[1], .rank = cfg.rank, .scale = cfg.alpha / @as(f32, @floatFromInt(cfg.rank)) });
        }
    }
    return list.items;
}

fn initTrainer(a: A, cb: *ops.ComputeBackend, adapters: []Adapter, cfg: train.Config) !controller.Trainer {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    var params: std.ArrayList(controller.Parameter) = .empty;
    for (adapters, 0..) |item, i| {
        const layer = try @import("lora_adapter_set.zig").LoRALayer.init(tmp, @intCast(i), item.name, item.input, item.output, cfg.rank);
        try params.append(tmp, .{ .name = try std.fmt.allocPrint(tmp, "{s}.lora_A", .{item.name}), .values = layer.A, .dimensions = try tmp.dupe(i32, &.{ @intCast(item.rank), @intCast(item.input) }), .group = 0 });
        try params.append(tmp, .{ .name = try std.fmt.allocPrint(tmp, "{s}.lora_B", .{item.name}), .values = layer.B, .dimensions = try tmp.dupe(i32, &.{ @intCast(item.output), @intCast(item.rank) }), .group = 0 });
    }
    return controller.Trainer.init(a, cb, params.items, .{ .groups = &.{.{ .optimizer = .{ .weight_decay = 0 }, .schedule = .{ .constant = @floatCast(cfg.learning_rate) } }}, .max_grad_norm = 0, .execution = .resident_cuda });
}

fn bind(j: Job, t: *controller.Trainer) void {
    const slots = t.owner.regular_params.items;
    for (j.adapters, 0..) |*item, i| {
        item.left = slots[2 * i].device.?.weight;
        item.right = slots[2 * i + 1].device.?.weight;
    }
}
fn snapshot(j: Job, t: *controller.Trainer, dir: []const u8, file: []const u8, gradients: []const controller.ResidentGradient) !void {
    var arena = std.heap.ArenaAllocator.init(j.a);
    defer arena.deinit();
    const a = arena.allocator();
    try t.ensureHostState(null);
    var tensors: std.ArrayList(checkpoint.NamedTensor) = .empty;
    for (t.owner.regular_params.items, 0..) |slot, i| {
        const shape = try a.alloc(usize, 2);
        for (shape, slot.dims) |*d, v| d.* = @intCast(v);
        try tensors.append(a, .{ .name = slot.name, .shape = shape, .data = slot.weights });
        if (gradients.len != 0) try tensors.append(a, .{ .name = try std.fmt.allocPrint(a, "grad.{s}", .{slot.name}), .shape = shape, .data = try j.d.cb.toFloat32(gradients[i].value.tensor, a) });
    }
    if (gradients.len != 0) for (j.adapters) |item| {
        try tensors.append(a, .{ .name = try std.fmt.allocPrint(a, "grad.{s}", .{item.name}), .shape = try a.dupe(usize, &.{ item.output, item.input }), .data = try j.d.cb.toFloat32(item.dense.?, a) });
    };
    try checkpoint.save(j.a, try std.fs.path.join(a, &.{ dir, file }), tensors.items);
}
fn update(j: Job, t: *controller.Trainer, batch: Split, capture: ?[]const u8) !f64 {
    defer for (j.adapters) |*item| item.clear(j.d.cb);
    var f = Frame{ .d = j.d };
    defer f.deinit();
    const m = try j.metrics(batch, true);
    const slots = t.owner.regular_params.items;
    const gradients = try j.a.alloc(controller.ResidentGradient, slots.len);
    defer j.a.free(gradients);
    for (j.adapters, 0..) |*item, i| {
        if (item.dense == null) {
            for (batch.rows) |r| if (r.example.images) return error.DisconnectedVisionAdapter;
            const zeros = try j.a.alloc(f32, item.input * item.output);
            defer j.a.free(zeros);
            @memset(zeros, 0);
            item.dense = f.take(try upload(&f, zeros, item.output, item.input));
        }
        const da, const db = try f.factorGradients(item.factors(), item.dense.?);
        gradients[2 * i] = .{ .name = slots[2 * i].name, .value = .{ .tensor = da } };
        gradients[2 * i + 1] = .{ .name = slots[2 * i + 1].name, .value = .{ .tensor = db } };
    }
    const result = try t.submitResident(t.identity(), @floatCast(m.nll), gradients, null);
    if (!result.optimizer_stepped) return error.MissingGlideOptimizerUpdate;
    bind(j, t);
    if (capture) |dir| {
        var buf: [96]u8 = undefined;
        try snapshot(j, t, dir, try std.fmt.bufPrint(&buf, "step-{d}.safetensors", .{result.identity.optimizer_step}), gradients);
    }
    return m.nll;
}

pub fn run(a: A, io: std.Io, cfg: train.Config, collective: ?*parallel.Group, session: Session, cb: *ops.ComputeBackend, tok: Tokenizer, head: *const glide.Head) !void {
    if (cfg.vision_eval == .inference and !head.config.joint) return error.UnsupportedGlideBackbone;
    const c = factory.getGptConfig(session) orelse return error.UnsupportedGlideBackbone;
    const supported = if (head.config.joint) !head.config.midloop and (c.num_hidden_layers == 32 or c.num_hidden_layers == 64) else head.config.midloop and c.num_hidden_layers == 64;
    if (!supported or !c.hasQwen35VisionArchitectureContract() or
        c.qwen35_linear_key_head_dim != 128 or c.qwen35_linear_value_head_dim != 128 or c.qwen35_linear_conv_kernel_dim != 4 or
        c.vision_num_hidden_layers == 0 or c.visionDeepstackVisualIndexes().len != 0) return error.UnsupportedGlideBackbone;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    const bf16 = cfg.vision_precision == .bf16;
    if (bf16 and !head.config.joint) return error.UnsupportedGlideBackbone;
    var training_head = head.*;
    if (bf16) {
        // Merged readouts can be F32. Apply the same conversion in both
        // directions without changing the session's inference head.
        training_head.readout = try tmp.dupe(f32, head.readout);
        for (training_head.readout) |*v| v.* = roundBf16(v.*);
        std.log.warn("Experimental Decider BF16 vision training uses native attention and recurrent reductions. Check gradient agreement before deployment.", .{});
    } else if (head.config.joint) std.log.warn("Experimental Decider vision LoRA uses FP32 projection math. Gradients can differ substantially from BF16 inference. See scripts/glide/DECIDER.md.", .{});
    var d = try kernels.Device.init(cb);
    defer d.deinit();
    if (head.config.joint) d.projection_math = if (bf16) .bf16 else .f32;
    d.decoder_autograd_order = bf16 and platform.env.getenvBool("ANTFLY_DECIDER_CUDA_DECODER_AUTOGRAD_ORDER");
    d.bf16_decoder = bf16 and platform.env.getenvBool("ANTFLY_CUDA_TRAINING_BF16_DECODER");
    d.bf16_vision = bf16 and platform.env.getenvBool("ANTFLY_CUDA_TRAINING_BF16_VISION");
    const online_backward = d.bf16_decoder or platform.env.getenvBool("ANTFLY_CUDA_TRAINING_ONLINE_BF16_BACKWARD");
    if (online_backward or platform.env.getenvBool("ANTFLY_CUDA_TRAINING_ONLINE_BF16_ATTENTION"))
        d.enableOnlineAttention(c.headDim(), online_backward);
    if (d.bf16_vision) {
        const dim = c.vision_hidden_size / c.vision_num_attention_heads;
        if (dim != 64 and dim != 72) return error.UnsupportedVisionGeometry;
        try cuda.prepareBf16SourceOperations(cb);
        d.vision_sdpa = true;
    } else {
        d.vision_sdpa = bf16 and d.compute.glide.gb10_vision_attention and d.compute.glide.bf16_vision_hd64 and
            c.vision_hidden_size / c.vision_num_attention_heads == 64;
    }
    try d.compute.enableResidentTrainingMath();
    const adapters = try targets(tmp, c, cfg);
    const first = if (std.mem.indexOf(u8, adapters[0].name, ".merger.") != null) c.vision_num_hidden_layers else if (cfg.vision_layers == .all) 0 else c.vision_num_hidden_layers - 1;
    if (cfg.vision_cache_mib != 0) {
        if (!head.config.joint) return error.UnsupportedGlideBackbone;
        // A small saved activation must not pin the much larger allocation
        // just released by a widened weight. Honor explicit allocator limits.
        d.compute.configureBoundedTemporaryReuse();
        // Sequence lengths vary with the image grids. Retire idle entries
        // from previous shapes before discarding buffers still in demand.
        d.compute.temp_lru = true;
    }
    var cache = ActivationCache{ .owner = .{ .d = &d }, .limit = try std.math.mul(usize, cfg.vision_cache_mib, 1024 * 1024) };
    defer cache.owner.deinit();
    const j = Job{ .a = a, .io = io, .d = &d, .c = c, .tok = tok, .session = session, .head = &training_head, .adapters = adapters, .first = first, .teacher_weight = cfg.teacher_weight, .cache = &cache };
    var ids = train.Digests.init(tmp);
    const global = try j.load(tmp, cfg.train_file, &ids, true);
    const evaluation = try j.load(tmp, cfg.eval_file, &ids, false);
    // Validate the complete ordered input before any rank starts its local
    // forward. A shard may contain only text, even when the global job
    // contains images. It must still submit every zero factor gradient.
    const world: parallel.World = if (collective) |group| group.world else .{};
    if (global.rows.len % world.size != 0) return error.TrainingBatchNotDivisibleByWorldSize;
    var digest = std.crypto.hash.sha2.Sha256.init(.{});
    digest.update(std.mem.sliceAsBytes(head.readout));
    for ([_]Split{ global, evaluation }) |split| {
        digest.update(std.mem.asBytes(&split.rows.len));
        for (split.rows) |r| {
            digest.update(&r.example.digest);
            const label = r.label();
            digest.update(std.mem.asBytes(&r.marker));
            digest.update(std.mem.asBytes(&label.target));
            digest.update(std.mem.sliceAsBytes(label.distribution));
        }
    }
    const identity = digest.finalResult();
    if (collective) |group| try group.agree(&d.compute.ctx, identity);
    const local = try tmp.alloc(Row, global.rows.len / world.size);
    for (local, 0..) |*r, i| r.* = global.rows[world.rank + i * world.size];
    const training = Split{ .file = global.file, .rows = local };
    var t = try initTrainer(a, cb, adapters, cfg);
    t.collective = collective;
    defer t.deinit();
    bind(j, &t);
    var stage = try Staging.create(a, io, cfg.output_dir, "training");
    defer stage.deinit();
    if (cfg.capture_trajectory) try snapshot(j, &t, stage.path, "initial.safetensors", &.{});
    const initial_train = try train.globalMetrics(collective, &d.compute.ctx, try j.metrics(training, false));
    const initial_eval = if (cfg.vision_eval == .inference) try j.inferenceEval(evaluation, null) else try j.metrics(evaluation, false);
    var losses: std.ArrayList(f64) = .empty;
    const update_window = try @import("cuda_training_window.zig").Window.begin(&d.compute.ctx);
    for (0..cfg.epochs) |_| {
        var start: usize = 0;
        while (start < training.rows.len) : (start += cfg.batch_size) {
            const batch = Split{ .file = training.file, .rows = training.rows[start..@min(start + cfg.batch_size, training.rows.len)] };
            const loss = try update(j, &t, batch, if (cfg.capture_trajectory) stage.path else null);
            try losses.append(tmp, if (collective) |group| try group.meanLoss(&d.compute.ctx, loss) else loss);
        }
    }
    try update_window.finish(&d.compute.ctx, losses.items.len);
    if (collective) |group| try group.agree(&d.compute.ctx, try t.stateFingerprint(identity, null));
    const final_train = try train.globalMetrics(collective, &d.compute.ctx, try j.metrics(training, false));
    // Vision adapters change the frozen decoder's inputs on every update.
    // Save the actual final marker logits for comparison with the merged model.
    const logits = if (head.config.joint and cfg.capture_trajectory) try tmp.alloc(f32, evaluation.rows.len * glide.max_options) else null;
    if (logits) |values| @memset(values, 0);
    const final_eval = if (cfg.vision_eval == .inference) try j.inferenceEval(evaluation, logits) else try j.score(evaluation, false, logits);
    if (world.rank != 0) return;
    if (logits) |values| try checkpoint.save(a, try std.fs.path.join(tmp, &.{ stage.path, "eval_logits.safetensors" }), &.{
        .{ .name = "logits", .shape = &.{ evaluation.rows.len, glide.max_options }, .data = values },
    });
    try snapshot(j, &t, stage.path, "adapter_model.safetensors", &.{});
    const names = try tmp.alloc([]const u8, adapters.len);
    for (adapters, names) |item, *name| name.* = item.name;
    const report = try std.json.Stringify.valueAlloc(tmp, .{
        .backend = "cuda",
        .trainer = "zig",
        .world_size = world.size,
        .training_metrics = "global",
        .method = "lora",
        .target = "vision",
        .joint = head.config.joint,
        .teacher_weight = if (head.config.joint) cfg.teacher_weight else 0,
        .backbone = "decoder",
        .vision_layers = cfg.vision_layers,
        .vision_modules = if (cfg.vision_modules.len == 0) @as([]const []const u8, &.{"mlp.linear_fc2"}) else cfg.vision_modules,
        .target_weights = names,
        .rank = cfg.rank,
        .alpha = cfg.alpha,
        .projection_dtype = "bf16",
        .readout_dtype = if (bf16) "bf16" else "f32",
        .quantization = "none",
        .updates = losses.items.len,
        .step_nll = losses.items,
        .initial_train = initial_train,
        .initial_eval = initial_eval,
        .final_train = final_train,
        .final_eval = final_eval,
        .vision_eval = cfg.vision_eval,
        .attention_kernel = if (d.bf16_vision) "cuda_hsd_flash_bf16_replay" else if (d.vision_sdpa) "cuda_vision_sdpa_f32_vjp" else "cuda_f32",
        .projection_math = d.projection_math,
        .vision_byte_welford = d.compute.glide.vision_byte_welford,
        .decoder_autograd_order = d.decoder_autograd_order,
        .online_bf16_attention = d.online_bf16_attention,
        .online_bf16_backward = d.online_bf16_backward,
        .bf16_decoder = d.bf16_decoder,
        .bf16_vision = d.bf16_vision,
        .vision_cache_mib = cfg.vision_cache_mib,
        .vision_cache_peak_bytes = cache.peak_bytes,
        .vision_prefix_hits = cache.prefix_hits,
        .decoder_blocks_saved = cache.saved_blocks,
        .trajectory_dense_gradient = if (bf16) "BF16 cotangent of BF16 effective weights, accumulated per request and widened to F32 for factor gradients" else "F32 cotangent of BF16 effective weights, summed over the mean batch loss",
    }, .{ .whitespace = .indent_2 });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(tmp, &.{ stage.path, "report.json" }), .data = report });
    try stage.publish(cfg.output_dir);
    std.debug.print("GLiDE CUDA vision LoRA, {d} updates, train NLL {d:.5} -> {d:.5}, eval NLL {d:.5} -> {d:.5}\n", .{ losses.items.len, initial_train.nll, final_train.nll, initial_eval.nll, final_eval.nll });
}

test "GLiDE CUDA vision cache budgets the decoder suffix after frozen image features" {
    const c = Model{
        .family = .qwen3_5,
        .hidden_size = 2560,
        .intermediate_size = 9216,
        .num_hidden_layers = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 4,
        .attention_head_dim = 256,
        .qwen35_has_linear_attention = true,
        .qwen35_full_attention_interval = 4,
        .qwen35_linear_num_key_heads = 16,
        .qwen35_linear_num_value_heads = 32,
    };
    const rows = 127;
    const block = 2560 + 2 * 9216;
    const full = (block + 2 * (16 + 4) * 256) * rows * 4;
    const recurrent = (block + 64 * 128 + 32 * 128 + 2 * 32) * rows * 4;
    try std.testing.expectEqual(full, try DecoderLayer.savedBytes(c, 3, rows));
    try std.testing.expectEqual(recurrent, try DecoderLayer.savedBytes(c, 2, rows));
    var cache = ActivationCache{ .owner = undefined, .limit = full, .frozen_bytes = 1 };
    try std.testing.expectEqual(0, try cache.suffix(c, rows));
    cache.limit += 1;
    try std.testing.expectEqual(1, try cache.suffix(c, rows));
    cache.limit += recurrent;
    try std.testing.expectEqual(2, try cache.suffix(c, rows));
    try std.testing.expectEqual(cache.limit, cache.peak_bytes);
    cache.limit += 2 * recurrent;
    try std.testing.expectEqual(4, try cache.suffix(c, rows));
    try std.testing.expectEqual(0, try cache.suffix(c, 8 * rows));
    try std.testing.expectEqual(7, cache.saved_blocks);
}

test "GLiDE CUDA vision selects every projection once and rejects invalid jobs" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var cfg = train.Config{ .model_dir = "base", .output_dir = "run", .train_file = "train", .eval_file = "eval", .method = .lora, .target = .vision };
    var c: Model = .{};
    c.vision_hidden_size = 1152;
    c.vision_num_hidden_layers = 27;
    c.vision_spatial_merge_size = 2;
    c.hidden_size = 5120;
    c.vision_intermediate_size = 4304;
    const one = try targets(arena.allocator(), c, cfg);
    try std.testing.expectEqual(1, one.len);
    try std.testing.expectEqualStrings("model.visual.blocks.26.mlp.linear_fc2.weight", one[0].name);
    cfg.vision_layers = .all;
    cfg.vision_modules = &modules;
    const all = try targets(arena.allocator(), c, cfg);
    try std.testing.expectEqual(110, all.len);
    try std.testing.expectEqualStrings("model.visual.merger.linear_fc2.weight", all[109].name);
    try std.testing.expectEqual(4608, all[109].input);
    c.weight_prefix = "language_model";
    const large = try targets(arena.allocator(), c, cfg);
    try std.testing.expectEqualStrings("visual.blocks.26.mlp.linear_fc2.weight", large[107].name);
    try std.testing.expectEqualStrings("visual.merger.linear_fc2.weight", large[109].name);
    c.vision_num_hidden_layers = 24;
    c.vision_hidden_size = 1024;
    c.vision_intermediate_size = 4096;
    c.hidden_size = 2560;
    const flash = try targets(arena.allocator(), c, cfg);
    try std.testing.expectEqual(98, flash.len);
    try std.testing.expectEqualStrings("visual.blocks.23.attn.qkv.weight", flash[92].name);
    try std.testing.expectEqual(3072, flash[92].output);
    try std.testing.expectEqual(4096, flash[97].input);
    try std.testing.expectEqual(2560, flash[97].output);
    try std.testing.expectError(error.InvalidGlideVisionModule, validateModules(&.{ "attn.qkv", "attn.qkv" }));
    try std.testing.expectError(error.InvalidGlideVisionModule, validateModules(&.{"linear_fc1"}));
}

test "GLiDE CUDA vision batches retain joint marker offsets at update boundaries" {
    var a = Example{ .record = undefined, .labels = &.{
        .{ .options = 2, .target = 0 },
        .{ .options = 3, .target = 2 },
        .{ .options = 2, .target = 1 },
    } };
    var b = Example{ .record = undefined };
    const rows = [_]Row{
        .{ .example = &a, .marker = 0 },
        .{ .example = &a, .marker = 1 },
        .{ .example = &a, .marker = 2 },
        .{ .example = &b, .marker = 0 },
    };
    try std.testing.expectEqual(2, stateEnd(rows[0..2], 0));
    try std.testing.expectEqual(1, stateEnd(rows[2..], 0));
    try std.testing.expectEqual(1, rows[2..][0].label().target);
    try std.testing.expectEqual(3, stateEnd(&rows, 0));
}

fn testData(f: *Frame, n: usize, phase: usize) !CT {
    const a = std.testing.allocator;
    const values = try a.alloc(f32, n);
    defer a.free(values);
    for (values, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt((i * 59 + phase * 23 + i * i % 53) % 349)) * 0.18) * 0.6;
    return upload(f, values, 1, n);
}
fn inner(f: *Frame, x: CT, y: CT) !f64 {
    const a = std.testing.allocator;
    const xs = try f.d.cb.toFloat32(x, a);
    defer a.free(xs);
    const ys = try f.d.cb.toFloat32(y, a);
    defer a.free(ys);
    var sum: f64 = 0;
    for (xs, ys) |u, v| sum += @as(f64, u) * v;
    return sum;
}

test "GLiDE CUDA online BF16 attention matches masked SDPA on grouped heads and a partial key tile" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    const dim = 256;
    const n = 129;
    const heads = 4;
    const kv = 2;
    d.projection_math = .f32;
    d.enableOnlineAttention(dim, true);
    try std.testing.expect(!d.online_bf16_attention and !d.online_bf16_backward);
    d.projection_math = .bf16;
    d.enableOnlineAttention(64, true);
    try std.testing.expect(!d.online_bf16_attention and !d.online_bf16_backward);
    d.enableOnlineAttention(dim, true);
    try std.testing.expect(d.online_bf16_attention);

    var f = Frame{ .d = &d };
    defer f.deinit();
    const data = try a.alloc(f32, n * heads * dim);
    defer a.free(data);
    @memset(data, 0);
    for (0..n) |row| {
        for (0..heads) |h| {
            const x: f32 = @floatFromInt(h + 1);
            data[(row * heads + h) * dim] = if (row == n - 1) -x else x;
        }
    }
    const q = try upload(&f, data, n, heads * dim);
    const narrow = data[0 .. n * kv * dim];
    @memset(narrow, 0);
    for (0..kv) |h| {
        narrow[h * dim] = 1;
        narrow[((n - 1) * kv + h) * dim] = 19;
    }
    const k = try upload(&f, narrow, n, kv * dim);
    for (0..kv) |h| {
        narrow[h * dim] = 3;
        narrow[((n - 1) * kv + h) * dim] = if (h == 0) -1 else 3;
    }
    const v = try upload(&f, narrow, n, kv * dim);
    const p = Frame.Attention{ .n = n, .heads = heads, .kv = kv, .dim = dim, .rotary = 0, .theta = 10000, .height = 0, .width = 0, .pos = try positions(&f, &@as([n * 3]u32, @splat(0))) };
    // PyTorch efficient SDPA, all keys visible. A normalized F32 P×V
    // rounds the first head of the final row to 0.0196533203125 instead.
    const first = [_]f32{ -0.00064849853515625, -0.052978515625, 0.66796875, 1.4375 };
    const last = [_]f32{ 0.01953125, 0.02001953125, 0.0201416015625, 0.0184326171875 };
    for ([_]bool{ false, true }) |save| {
        const result = try f.selfAttention(p, q, k, v, save);
        try std.testing.expectEqual(save, result.tape != null);
        const out = try cb.toFloat32(result.output, a);
        defer a.free(out);
        for (0..n) |row| {
            for (0..heads) |h| {
                const start = (row * heads + h) * dim;
                try std.testing.expectEqual(if (row == n - 1) last[h] else first[h], out[start]);
                for (out[start + 1 .. start + dim]) |x| try std.testing.expectEqual(@as(f32, 0), x);
            }
        }
        if (!save) continue;

        // Torch efficient SDPA backward with repeat_interleave(2) on K/V.
        // Different cotangents per head expose rounding before the group sum.
        @memset(data, 0);
        for (0..n) |row| {
            for (0..heads) |h| {
                const g: f32 = @floatFromInt(h + 1);
                data[(row * heads + h) * dim] = if (row == n - 1) -2 * g else g;
            }
        }
        const grads = try f.selfAttentionGrad(p, result.tape.?, try upload(&f, data, n, heads * dim));
        const dq = [_][heads]f32{
            .{ -0.0281982421875, -0.171875, 1.796875, 3.53125 },
            .{ 0.0030364990234375, -0.00159454345703125, -0.011962890625, -0.010986328125 },
        };
        const dk = [_][kv]f32{ .{ 1.0078125, 2.359375 }, .{ 0.01214599609375, -1.046875 }, .{ -2.5625, 131 } };
        const dv = [_][kv]f32{ .{ 3.09375, 5.4375 }, .{ 2.765625, 4.3125 }, .{ 23.125, 326 } };
        for (grads, 0..) |grad, i| {
            const values = try cb.toFloat32(grad, a);
            defer a.free(values);
            const columns: usize = if (i == 0) heads else kv;
            for (0..n) |row| {
                const index: usize = if (row == 0) 0 else if (row == n - 1) 2 else 1;
                for (0..columns) |h| {
                    const start = (row * columns + h) * dim;
                    const expected = if (i == 0) dq[@intFromBool(row == n - 1)][h] else if (i == 1) dk[index][h] else dv[index][h];
                    try std.testing.expectEqual(expected, values[start]);
                    for (values[start + 1 .. start + dim]) |x| try std.testing.expectEqual(@as(f32, 0), x);
                }
            }
        }
    }
}

test "GLiDE CUDA BF16 attention replay spans a partial head batch inside a KV group" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    var f = Frame{ .d = &d };
    defer f.deinit();

    // Only three score matrices fit in a 64 MiB plane. The last two
    // query heads share K/V but replay in different batches. Constant
    // keys give uniform probabilities with a distinct LSE for each head.
    const n = 2049;
    const dim = 256;
    const heads = 4;
    const kv = 2;
    d.projection_math = .bf16;
    d.enableOnlineAttention(dim, true);
    const data = try a.alloc(f32, n * heads * dim);
    defer a.free(data);
    @memset(data, 0);
    for (0..n * heads) |i| data[i * dim] = @floatFromInt(i % heads + 1);
    const q = try upload(&f, data, n, heads * dim);
    const narrow = data[0 .. n * kv * dim];
    for (0..n * kv) |i| narrow[i * dim] = 1;
    const k = try upload(&f, narrow, n, kv * dim);
    @memset(narrow, 0);
    const v = try upload(&f, narrow, n, kv * dim);
    const p = Frame.Attention{ .n = n, .heads = heads, .kv = kv, .dim = dim, .rotary = 0, .theta = 10000, .height = 0, .width = 0, .pos = try positions(&f, &@as([n * 3]u32, @splat(0))) };
    const result = try f.selfAttention(p, q, k, v, true);
    const grads = try f.selfAttentionGrad(p, result.tape.?, q);
    const dv = try cb.toFloat32(grads[2], a);
    defer a.free(dv);
    // Each of 2049 rows contributes BF16(1/2049) = 1/2048
    // times the seed. Publication rounds back to the per-head seed.
    for (0..n) |row| {
        try std.testing.expectEqual(@as(f32, 3), dv[(row * kv) * dim]);
        try std.testing.expectEqual(@as(f32, 7), dv[(row * kv + 1) * dim]);
    }
}

test "GLiDE CUDA decoder accumulates BF16 mixer branches in autograd order" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();

    // Each row puts a unit contribution on a different side of a cancelling
    // pair. At the mantissa boundary adding 1 rounds back to the even value.
    // Autograd visits V,K,Q and A,B,Z,QKV. FP32 keeps the original order.
    for ([_]bool{ false, true, true }, [_]bool{ false, false, true }) |bf16, reverse| {
        d.projection_math = if (bf16) .bf16 else .f32;
        d.decoder_autograd_order = reverse;
        var f = Frame{ .d = &d };
        defer f.deinit();
        const large: f32 = if (bf16) 256 else 16777216;
        const first = try upload(&f, &.{ large, large }, 2, 1);
        const second = try upload(&f, &.{ 1, -large }, 2, 1);
        const third = try upload(&f, &.{ -large, -1 }, 2, 1);
        const weight = try upload(&f, &.{1}, 1, 1);
        const zero = try upload(&f, &.{ 0, 0 }, 2, 1);
        const expected: [2]f32 = if (reverse) .{ 1, 0 } else .{ 0, -1 };
        const full = try DecoderLayer.mixerInputGrad(&f, 2, 1, 3, .{ first, second, third }, @splat(weight), @splat(1));
        const recurrent = try DecoderLayer.mixerInputGrad(&f, 2, 1, 4, .{ first, second, zero, third }, @splat(weight), @splat(1));
        for ([_]CT{ full, recurrent }) |result| {
            const actual = try cb.toFloat32(result, a);
            defer a.free(actual);
            try std.testing.expectEqualSlices(f32, &expected, actual);
        }
    }
}

test "GLiDE CUDA retained FP32 block survives forward cleanup and matches the replayed input gradient" {
    const Mixer = struct {
        frame: *Frame,
        forwards: usize = 0,

        pub fn applyMixer(self: *@This(), x: CT, dy: ?CT) !CT {
            if (dy == null) self.forwards += 1;
            return self.frame.scale(dy orelse x, 0.5);
        }
    };
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    d.projection_math = .f32;
    var f = Frame{ .d = &d };
    defer f.deinit();
    const w = Frame.BlockWeights{
        .input_norm = try testData(&f, 16, 1),
        .post_norm = try testData(&f, 16, 2),
        .gate = try testData(&f, 16 * 32, 3),
        .up = try testData(&f, 16 * 32, 4),
        .down = try testData(&f, 16 * 32, 5),
        .rows = 3,
        .hidden = 16,
        .intermediate = 32,
        .eps = 1e-6,
        .offset = 1,
    };
    const x = try f.reshape(try testData(&f, 3 * 16, 6), 3, 16);
    const dy = try f.reshape(try testData(&f, 3 * 16, 7), 3, 16);
    var mixer = Mixer{ .frame = &f };
    const expected = try cb.toFloat32(try f.gatedBlock(w, &mixer, x, dy, null), a);
    defer a.free(expected);
    try std.testing.expectEqual(1, mixer.forwards);
    var state = Frame.BlockState{ .owner = .{ .d = &d } };
    defer state.owner.deinit();
    {
        var forward = Frame{ .d = &d };
        defer forward.deinit();
        mixer.frame = &forward;
        _ = try forward.gatedBlock(w, &mixer, x, null, &state);
    }
    mixer.frame = &f;
    const actual = try cb.toFloat32(try f.gatedBlock(w, &mixer, x, dy, &state), a);
    defer a.free(actual);
    try std.testing.expectEqual(2, mixer.forwards);
    try std.testing.expectEqualSlices(f32, expected, actual);
}

test "GLiDE CUDA BF16 decoder reuses projection workspace across frame retirement" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    d.projection_math = .bf16;
    d.bf16_decoder = true;
    const k = 2560;
    const n = 32;
    const weights = try a.alloc(u16, n * k);
    defer a.free(weights);
    @memset(weights, 0);
    for (0..n) |i| weights[i * k + i] = 0x3f80;
    const w = (try cb.fromConstantBytes(std.mem.sliceAsBytes(weights), .bf16, &.{ n, k })).?;
    defer cb.free(w);
    var workspace: ?CT = null;
    for ([_]usize{ 217, 287 }) |rows| {
        var f = Frame{ .d = &d };
        defer f.deinit();
        const x = try a.alloc(f32, rows * k);
        defer a.free(x);
        for (x, 0..) |*v, i| v.* = 1 + @as(f32, @floatFromInt(i % 251)) / 256;
        const output = try f.project(try upload(&f, x, rows, k), w, null, rows, k, n);
        const y = try cb.toFloat32(output, a);
        defer a.free(y);
        for (y, 0..) |v, i| try std.testing.expectEqual(roundBf16(x[i / n * k + i % n]), v);
        try std.testing.expect(d.projection_workspace != null);
        if (workspace) |previous| try std.testing.expect(previous == d.projection_workspace.?);
        workspace = d.projection_workspace;
    }
}

test "GLiDE CUDA BF16 grouped delta retains state through two full chunks and a short tail" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    d.projection_math = .bf16;
    d.bf16_decoder = true;
    var f = Frame{ .d = &d };
    defer f.deinit();
    const fixture = struct {
        fn values(frame: *Frame, len: usize, stride: usize) !CT {
            const xs = try std.testing.allocator.alloc(f32, len);
            defer std.testing.allocator.free(xs);
            for (xs, 0..) |*x, i| x.* = (@as(f32, @floatFromInt((i * stride) % 251)) - 125) / 64;
            return upload(frame, xs, 1, len);
        }
    };
    const n = 131;
    const h = 4;
    const width = (2 * 2 + h) * 128;
    const p = Frame.Delta{
        .n = n,
        .kh = 2,
        .vh = h,
        .mixed = try fixture.values(&f, n * width, 17),
        .z = try fixture.values(&f, n * h * 128, 3),
        .a = try fixture.values(&f, n * h, 7),
        .b = try fixture.values(&f, n * h, 11),
        .conv = try fixture.values(&f, width * 4, 9),
        .log_a = try fixture.values(&f, h, 13),
        .bias = try fixture.values(&f, h, 23),
        .w = try fixture.values(&f, 128, 19),
        .eps = 1e-6,
    };
    const out = try cb.toFloat32((try f.delta(p, null)).output, a);
    defer a.free(out);
    // PyTorch chunk_gated_delta_rule with BF16 convolution and gated RMS.
    const expected = [_][h]f32{
        .{ 0.064453125, -0.02685546875, 0.2138671875, -0.08935546875 },
        .{ 0.478515625, -0.06640625, 0.2890625, -0.01904296875 },
        .{ 1.0, -0.119140625, 0.54296875, -0.115234375 },
        .{ -0.375, -0.208984375, -0.15234375, 3.140625 },
        .{ -0.359375, -0.298828125, 0.00051116943359375, -0.54296875 },
        .{ 0.431640625, -0.036865234375, 0.287109375, -0.404296875 },
    };
    for ([_]usize{ 0, 63, 64, 127, 128, 130 }, expected) |row, sample| {
        for (sample, 0..) |value, head| try std.testing.expectEqual(value, out[(row * h + head) * 128 + 11]);
    }

    // The reverse scan is tokenwise. Check the four autograd norms and
    // individual Q/K channels after folding the two copies of each head.
    const dy = try fixture.values(&f, n * h * 128, 29);
    const grads = (try f.delta(p, dy)).grad;
    for (grads, [_]f64{ 281.0368, 212.5807, 39.3777, 10.1641 }, 0..) |g, reference, i| {
        const values = try cb.toFloat32(g, a);
        defer a.free(values);
        var squared: f64 = 0;
        for (values) |v| squared += @as(f64, v) * v;
        try std.testing.expectApproxEqRel(reference, @sqrt(squared), 0.001);
        if (i == 0) {
            const boundary = [_]f32{ -0.0257568359375, 0.08837890625, 0.0033111572265625, 0.396484375 };
            // The third channel nearly cancels. Use absolute error for
            // this slice, bounded by half a BF16 step at its largest value.
            for (boundary, 0..) |value, head| try std.testing.expectApproxEqAbs(value, values[64 * width + head * 128 + 11], 1.0 / 1024.0);
        }
    }
}

test "GLiDE CUDA hybrid adjoints match directional differences for repeated heads and four causal taps" {
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(std.testing.allocator);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    var f = Frame{ .d = &d };
    defer f.deinit();
    const n = 6;
    const v = 3;
    const k = 1;
    const w = (2 * k + v) * 128;
    const p = Frame.Delta{ .n = n, .kh = k, .vh = v, .mixed = try testData(&f, n * w, 1), .z = try testData(&f, n * v * 128, 2), .a = try testData(&f, n * v, 3), .b = try testData(&f, n * v, 4), .conv = try testData(&f, w * 4, 5), .log_a = try testData(&f, v, 6), .bias = try testData(&f, v, 7), .w = try testData(&f, 128, 8), .eps = 1e-6 };
    const dy = try testData(&f, n * v * 128, 9);
    const gradients = (try f.delta(p, dy)).grad;
    const eps = 0.002;
    inline for (.{ "mixed", "z", "b", "a" }, 0..) |field, i| {
        const base = @field(p, field);
        const tangent = try testData(&f, kernels.count(base), 13 + i);
        var pair: [2]f64 = undefined;
        for ([_]f32{ eps, -eps }, 0..) |sign, j| {
            var probe = p;
            @field(probe, field) = try f.add(base, try f.scale(tangent, sign));
            pair[j] = try inner(&f, (try f.delta(probe, null)).output, dy);
        }
        const numeric = (pair[0] - pair[1]) / (2 * eps);
        const analytic = try inner(&f, gradients[i], tangent);
        try std.testing.expectApproxEqAbs(numeric, analytic, 0.001 + 0.003 * @abs(numeric));
    }
    const pos = [_]u32{ 0, 1, 2, 3, 4, 5, 0, 1, 1, 2, 3, 4, 0, 1, 2, 1, 3, 4 };
    const att = Frame.Attention{ .n = n, .heads = v, .kv = k, .dim = 16, .rotary = 12, .theta = 10000, .height = 2, .width = 2, .pos = try positions(&f, &pos) };
    const inputs = [_]CT{ try testData(&f, n * v * 16, 21), try testData(&f, n * k * 16, 22), try testData(&f, n * k * 16, 23) };
    const seed = try testData(&f, n * v * 16, 24);
    const heads = try f.attention(att, inputs[0], inputs[1], inputs[2]);
    const grads = try f.attentionGrad(att, heads, seed);
    for (inputs, grads, 0..) |base, g, i| {
        const t = try testData(&f, kernels.count(base), 25 + i);
        var pair: [2]f64 = undefined;
        for ([_]f32{ eps, -eps }, 0..) |sign, j| {
            var probe = inputs;
            probe[i] = try f.add(base, try f.scale(t, sign));
            const h = try f.attention(att, probe[0], probe[1], probe[2]);
            pair[j] = try inner(&f, try f.attend(att, h), seed);
        }
        try std.testing.expectApproxEqAbs((pair[0] - pair[1]) / (2 * eps), try inner(&f, g, t), 0.001);
    }
}

test "GLiDE CUDA vision FP32 projections retain small activations and cotangents with narrow weights" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    d.projection_math = .f32;
    var f = Frame{ .d = &d };
    defer f.deinit();
    const x = try upload(&f, &.{ 1.0001220703125, -1, 2 }, 1, 3);
    const bias = try upload(&f, &.{ -2, 2 }, 1, 2);
    const tiny: f32 = 0x1p-28;
    const dy = try upload(&f, &.{ tiny, -2 * tiny }, 1, 2);
    for ([_]bool{ false, true }) |bf16| {
        const one: u16 = if (bf16) 0x3f80 else 0x3c00;
        const data = [_]u16{ one, one, one, one, 0, one | 0x8000 };
        const w = try f.own((try cb.fromConstantBytes(std.mem.asBytes(&data), if (bf16) .bf16 else .f16, &.{ 2, 3 })).?);
        const y = try cb.toFloat32(try f.project(x, w, bias, 1, 3, 2), a);
        defer a.free(y);
        try std.testing.expectEqualSlices(f32, &.{ 0x1p-13, 1 + 0x1p-13 }, y);
        const dx = try cb.toFloat32(try f.inputGrad(dy, w, 1, 3, 2), a);
        defer a.free(dx);
        try std.testing.expectEqualSlices(f32, &.{ -tiny, tiny, 3 * tiny }, dx);
    }
}

test "GLiDE CUDA BF16 patch convolution keeps temporal planes distinct and publishes before bias" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    d.projection_math = .bf16;
    var f = Frame{ .d = &d };
    defer f.deinit();
    const rows = 80;
    const depth = 3 * 2 * 16 * 16;
    const width = 1024;
    const input = try a.alloc(f32, rows * depth);
    defer a.free(input);
    const weight = try a.alloc(f32, width * depth);
    defer a.free(weight);
    @memset(input, 0);
    @memset(weight, 0);
    for (0..rows) |i| {
        input[i * depth] = 1;
        input[i * depth + 256] = 0x1p-8;
        input[i * depth + depth - 1] = @floatFromInt(i);
    }
    weight[0] = 1;
    weight[256] = 1;
    weight[weight.len - 1] = -1;
    const x = try upload(&f, input, rows, depth);
    const w = try upload(&f, weight, width, depth);
    const out = f.patchConv3d(x, w, rows, 3, 2, 16, width) catch |err| switch (err) {
        error.CudnnUnavailable => return error.SkipZigTest,
        else => return err,
    };
    const actual = try cb.toFloat32(out, a);
    defer a.free(actual);
    for (0..rows) |i| {
        try std.testing.expectEqual(@as(f32, 1), actual[i * width]);
        try std.testing.expectEqual(-@as(f32, @floatFromInt(i)), actual[(i + 1) * width - 1]);
    }
    try std.testing.expectError(error.InvalidShape, f.patchConv3d(x, w, rows, 3, 1, 16, width));
}

test "GLiDE CUDA BF16 vision forward agrees with attention replay for the adjoint" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    d.projection_math = .bf16;
    d.vision_sdpa = true;
    var f = Frame{ .d = &d };
    defer f.deinit();
    const p = Frame.Attention{ .n = 4, .heads = 16, .kv = 16, .dim = 64, .rotary = 64, .theta = 10000, .height = -1, .width = 0, .pos = try positions(&f, &.{ 0, 0, 1, 1, 0, 1, 0, 1 }) };
    var inputs: [3]CT = undefined;
    for (&inputs, 0..) |*v, i| v.* = try f.reshape(try f.publish(try testData(&f, 4 * 1024, 7 + i)), 4, 1024);
    const q, const k, const v = inputs;
    const forward = try cb.toFloat32(try f.visionForward(p, q, k, v), a);
    defer a.free(forward);
    const replay = try cb.toFloat32(try f.attend(p, try f.attention(p, q, k, v)), a);
    defer a.free(replay);
    try std.testing.expectEqualSlices(f32, replay, forward);
    d.bf16_vision = true;
    for ([_]usize{ 64, 72 }) |dim| {
        var axial = p;
        axial.dim = dim;
        axial.rotary = dim;
        const width = p.heads * dim;
        for (&inputs, 0..) |*value, i| value.* = try f.reshape(try f.publish(try testData(&f, p.n * width, 17 + i)), p.n, width);
        const direct = try cb.toFloat32(try f.visionForward(axial, inputs[0], inputs[1], inputs[2]), a);
        defer a.free(direct);
        const saved = try f.selfAttention(axial, inputs[0], inputs[1], inputs[2], true);
        const tape = saved.tape.?;
        try std.testing.expect(tape == .online);
        defer tape.release(&f);
        const restored = try cb.toFloat32(saved.output, a);
        defer a.free(restored);
        try std.testing.expectEqualSlices(f32, direct, restored);
        const grads = try f.selfAttentionGrad(axial, tape, inputs[0]);
        for (grads) |grad| {
            const values = try cb.toFloat32(grad, a);
            defer a.free(values);
            try std.testing.expectEqual(p.n * width, values.len);
            for (values) |val| try std.testing.expect(std.math.isFinite(val));
        }
    }
}

test "GLiDE CUDA BF16 attention replay preserves a short K16 tail after cancellation" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    d.projection_math = .bf16;
    d.bf16_vision = true;
    d.vision_sdpa = true;
    var f = Frame{ .d = &d };
    defer f.deinit();

    const n = 320;
    const heads = 16;
    const dim = 72;
    const width = heads * dim;
    const axes: [2 * n]u32 = @splat(0);
    const p = Frame.Attention{ .n = n, .heads = heads, .kv = heads, .dim = dim, .rotary = dim, .theta = 10000, .height = -1, .width = 0, .pos = try positions(&f, &axes) };
    const data = try a.alloc(f32, n * width);
    defer a.free(data);
    @memset(data, 0);
    const v = try upload(&f, data, n, width);
    for (0..heads) |h| {
        data[h * dim] = 1;
        data[h * dim + 56] = 1;
        data[h * dim + 71] = 1;
    }
    const q = try upload(&f, data, n, width);
    for (0..heads) |h| {
        data[h * dim] = 0x1p26;
        data[h * dim + 56] = -0x1p26;
        data[h * dim + 71] = 0.125;
    }
    const k = try upload(&f, data, n, width);
    const attention = try f.selfAttention(p, q, k, v, true);
    // PyTorch Flash SDPA with a unit seed in the first row exposes P
    // through dV. Accumulating the tail first loses the entire 0.125.
    @memset(data, 0);
    for (0..heads) |h| data[h * dim] = 1;
    const grads = try f.selfAttentionGrad(p, attention.tape.?, try upload(&f, data, n, width));
    const dv = try cb.toFloat32(grads[2], a);
    defer a.free(dv);
    for (0..n) |row| {
        const prob: f32 = if (row == 0) 0.003173828125 else 0.0031280517578125;
        for (0..heads) |h| try std.testing.expectEqual(prob, dv[row * width + h * dim]);
    }
}

test "GLiDE CUDA vision BF16 affine LayerNorm matches publisher rounding in both directions" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    d.projection_math = .bf16;

    d.compute.glide.vision_byte_welford = true;
    // PyTorch CUDA BF16 layer_norm and autograd at the two tower widths.
    // These rows straddle rounding boundaries for the centered sum reduction.
    const Case = struct { width: usize, row: usize, col: usize, backward: bool, expected: f32 };
    for ([_]Case{
        .{ .width = 1024, .row = 9, .col = 118, .backward = false, .expected = -0.00009202957153320312 },
        .{ .width = 1024, .row = 85, .col = 259, .backward = true, .expected = 0.007232666015625 },
        .{ .width = 1152, .row = 12, .col = 1076, .backward = false, .expected = -0.00003719329833984375 },
        .{ .width = 1152, .row = 309, .col = 200, .backward = true, .expected = 1.65625 },
    }) |case| {
        var f = Frame{ .d = &d };
        defer f.deinit();
        const width = case.width;
        var x: [1152]f32 = undefined;
        var w: [1152]f32 = undefined;
        var b: [1152]f32 = undefined;
        var dy: [1152]f32 = undefined;
        for (0..width) |i| {
            x[i] = (@as(f32, @floatFromInt((i * 17 + case.row * 13) % 251)) - 125) / 64;
            w[i] = @as(f32, @floatFromInt((i * 3) % 43 + 8)) / 32;
            b[i] = (@as(f32, @floatFromInt((i * 7) % 23)) - 11) / 128;
            dy[i] = (@as(f32, @floatFromInt((i * 11 + case.row * 19) % 119)) - 59) / 32;
        }
        const result = try f.norm(
            try upload(&f, x[0..width], 1, width),
            try upload(&f, w[0..width], 1, width),
            try upload(&f, b[0..width], 1, width),
            if (case.backward) try upload(&f, dy[0..width], 1, width) else null,
            width,
            1e-6,
            0,
        );
        const values = try cb.toFloat32(result, a);
        defer a.free(values);
        try std.testing.expectEqual(case.expected, values[case.col]);
    }
}

test "GLiDE CUDA BF16 vector RMS preserves separate column sums before warp reduction" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    d.projection_math = .bf16;
    d.bf16_decoder = true;
    var f = Frame{ .d = &d };
    defer f.deinit();
    // PyTorch BF16 fixtures with a large feature every 97 columns.
    // Both the forward and the adjoint straddle a rounding midpoint.
    const width = 2560;
    var x: [width]f32 = undefined;
    var w: [width]f32 = undefined;
    var dy: [width]f32 = undefined;
    for ([_]usize{ 73, 55 }) |row| {
        for (0..width) |i| {
            const index = row * width + i;
            x[i] = (@as(f32, @floatFromInt((index * 17) % 251)) - 125) / 64;
            if (i % 97 == 0) x[i] *= 512;
            w[i] = @as(f32, @floatFromInt((i * 3) % 43 + 8)) / 32;
            dy[i] = (@as(f32, @floatFromInt((index * 11) % 379)) - 189) / 64;
        }
        const backward = row == 55;
        const result = try f.norm(try upload(&f, &x, 1, width), try upload(&f, &w, 1, width), null, if (backward) try upload(&f, &dy, 1, width) else null, width, 1e-6, 1);
        const values = try cb.toFloat32(result, a);
        defer a.free(values);
        if (backward) {
            try std.testing.expectEqual(@as(f32, -0.01519775390625), values[650]);
        } else {
            try std.testing.expectEqual(@as(f32, -0.047119140625), values[1949]);
        }
    }
}

test "GLiDE CUDA vision BF16 rounds once per request across images" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    try d.compute.enableResidentTrainingMath();
    d.projection_math = .bf16;
    var f = Frame{ .d = &d };
    defer f.deinit();
    var adapter = Adapter{ .name = "test", .input = 1, .output = 1, .rank = 1, .scale = 1 };
    defer adapter.clear(&cb);
    const one = try upload(&f, &.{1}, 1, 1);
    // The CUDA BF16 backward rounds 1-sigmoid and the first product.
    // A widened derivative would produce 0.01324462890625 instead.
    const grad, _ = try f.activate(.sigmoid, try upload(&f, &.{-4}, 1, 1), one, try upload(&f, &.{0.75}, 1, 1));
    const result = try cb.toFloat32(grad, a);
    defer a.free(result);
    try std.testing.expectEqualSlices(f32, &.{0.01318359375}, result);
    // Half a BF16 ulp at one. Across requests ties round to even. Within
    // one request cancellation must precede rounding the weight adjoint.
    const tiny: f32 = 0x1p-8;
    for ([_]bool{ true, false }) |split| {
        for ([_]f32{ 1, tiny, -1 }) |v| {
            try adapter.accumulate(&f, one, try upload(&f, &.{v}, 1, 1), 1);
            if (split) try adapter.finishRequest(&f);
        }
        if (!split) try adapter.finishRequest(&f);
        const got = try cb.toFloat32(adapter.dense.?, a);
        defer a.free(got);
        try std.testing.expectEqualSlices(f32, &.{if (split) 0 else tiny}, got);
        adapter.clear(&cb);
    }
}

test "GLiDE CUDA vision factor gradients cross the resident optimizer boundary" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    try d.compute.enableResidentTrainingMath();
    var f = Frame{ .d = &d };
    defer f.deinit();
    const cfg = train.Config{ .model_dir = "base", .output_dir = "out", .train_file = "train", .eval_file = "eval", .method = .lora, .target = .vision, .rank = 2, .alpha = 4, .learning_rate = 0.001 };
    var adapters = [_]Adapter{.{ .name = "model.visual.merger.linear_fc2.weight", .input = 8, .output = 4, .rank = cfg.rank, .scale = 2 }};
    var t = try initTrainer(a, &cb, &adapters, cfg);
    defer t.deinit();
    const slots = t.owner.regular_params.items;
    const left = slots[0].device.?.weight;
    const right = slots[1].device.?.weight;
    const step = try f.reshape(try testData(&f, 32, 17), 4, 8);
    const expected_a = try f.factorGradient(try f.dot(right, step, 2, 4, 8, true, false), 2);
    const expected_b = try f.factorGradient(try f.dot(step, left, 4, 8, 2, false, true), 2);
    adapters[0].left = left;
    adapters[0].right = right;
    const da, const db = try f.factorGradients(adapters[0].factors(), step);
    for ([_]CT{ da, db }, [_]CT{ expected_a, expected_b }) |actual, expected| {
        const x = try cb.toFloat32(actual, a);
        defer a.free(x);
        const y = try cb.toFloat32(expected, a);
        defer a.free(y);
        try std.testing.expectEqualSlices(f32, y, x);
    }
    const result = try t.submitResident(t.identity(), 0.5, &.{
        .{ .name = slots[0].name, .value = .{ .tensor = da } },
        .{ .name = slots[1].name, .value = .{ .tensor = db } },
    }, null);
    try std.testing.expect(result.optimizer_stepped);
    try t.ensureHostState(null);
    for (t.owner.regular_params.items[1].weights) |value| try std.testing.expectApproxEqAbs(@as(f32, 0.001), @abs(value), 1e-6);
}

test "GLiDE CUDA vision shared block matches directional derivatives for inputs and both adapter weights" {
    const a = std.testing.allocator;
    var device = try @import("../graph/resident_training_fixture.zig").CudaDevice.init(a);
    defer device.deinit();
    var cb = device.backend.computeBackend();
    var d = try kernels.Device.init(&cb);
    defer d.deinit();
    try d.compute.enableResidentTrainingMath();
    for ([_]Frame.Activation{ .gelu_tanh, .gelu }) |op| {
        var f = Frame{ .d = &d };
        defer f.deinit();
        var expand = Adapter{ .name = "expand", .input = 8, .output = 16, .rank = 2, .scale = 1 };
        var project = Adapter{ .name = "project", .input = 16, .output = 4, .rank = 2, .scale = 1 };
        defer expand.clear(&cb);
        defer project.clear(&cb);
        const block = DenseBlock{
            .frame = &f,
            .op = op,
            .expand = .{
                .weight = try f.reshape(try testData(&f, 16 * 8, 1), 16, 8),
                .bias = try testData(&f, 16, 2),
                .adapter = &expand,
                .rows = 3,
                .input = 8,
                .output = 16,
            },
            .project = .{
                .weight = try f.reshape(try testData(&f, 4 * 16, 3), 4, 16),
                .bias = try testData(&f, 4, 4),
                .adapter = &project,
                .rows = 3,
                .input = 16,
                .output = 4,
            },
        };
        const x = try f.reshape(try testData(&f, 24, 5), 3, 8);
        const dy = try f.reshape(try testData(&f, 12, 6), 3, 4);
        const dx = try graph.FeedForward.run(.backward, block, x, dy);
        // Perturb the effective weights directly. This isolates dW before
        // the separate conversion to low-rank factor gradients.
        for ([_]CT{ dx, expand.dense.?, project.dense.? }, 0..) |grad, i| {
            const rows = [_]usize{ 3, 16, 4 };
            const cols = [_]usize{ 8, 8, 16 };
            const tangent = try f.reshape(try testData(&f, kernels.count(grad), 7 + i), rows[i], cols[i]);
            const eps = 0.002;
            var pair: [2]f64 = undefined;
            for ([_]f32{ eps, -eps }, 0..) |sign, side| {
                var trial = block;
                var input = x;
                const slot = switch (i) {
                    0 => &input,
                    1 => &trial.expand.weight,
                    else => &trial.project.weight,
                };
                slot.* = try f.add(slot.*, try f.scale(tangent, sign));
                pair[side] = try inner(&f, try graph.FeedForward.run(.forward, trial, input, {}), dy);
            }
            const numeric = (pair[0] - pair[1]) / (2 * eps);
            try std.testing.expectApproxEqAbs(numeric, try inner(&f, grad, tangent), 0.001 + 0.003 * @abs(numeric));
        }
    }
}
