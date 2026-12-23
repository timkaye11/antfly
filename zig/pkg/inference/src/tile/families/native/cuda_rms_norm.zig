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

//! Qualified native program instances and specialization exports.

const program = @import("../../native_program.zig");
const norm = @import("antfly_tile").native_normalization;
fn rms(comptime e: norm.RmsExport) []const u8 {
    return norm.cudaRms(e, "antfly_rms_norm_impl") ++ "\n";
}
pub const source_0 = program.join(&.{
    rms(.{ .name = "antfly_rms_norm_f32", .params_macro = "ANTFLY_CUDA_RMS_NORM_PARAMS", .register_row = .{ .width = 2560 } }),
    rms(.{ .name = "antfly_rms_norm_f32_bf16", .params_macro = "ANTFLY_CUDA_RMS_NORM_F32_BF16_PARAMS", .bf16 = true }),
    rms(.{ .name = "antfly_rms_norm_add_f32", .params_macro = "ANTFLY_CUDA_RMS_NORM_ADD_PARAMS", .residual = true, .register_row = .{ .width = 2560 } }),
    rms(.{ .name = "antfly_rms_norm_add_f32_bf16", .params_macro = "ANTFLY_CUDA_RMS_NORM_ADD_F32_BF16_PARAMS", .residual = true, .bf16 = true }),
    rms(.{ .name = "antfly_rms_norm_add_mul_scalar_f32", .params_macro = "ANTFLY_CUDA_RMS_NORM_ADD_MUL_SCALAR_PARAMS", .residual = true, .scale = .before_residual }),
    rms(.{ .name = "antfly_rms_norm_add_output_scale_f32", .params_macro = "ANTFLY_CUDA_RMS_NORM_ADD_MUL_SCALAR_PARAMS", .residual = true, .scale = .output, .register_row = .{ .width = 2560 } }),
    rms(.{ .name = "antfly_rms_norm_bare_f32", .params_macro = "ANTFLY_CUDA_RMS_NORM_BARE_PARAMS", .weighted = false }),
    \\
    \\#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    \\extern "C" __global__ void antfly_rms_norm_f32_register_2816(ANTFLY_CUDA_RMS_NORM_PARAMS) {
    \\    antfly_rms_register_2816_f32<0>(dst, input, weight, nullptr, nullptr, eps);
    \\}
    \\extern "C" __global__ void antfly_rms_norm_add_f32_register_2816(ANTFLY_CUDA_RMS_NORM_ADD_PARAMS) {
    \\    antfly_rms_register_2816_f32<1>(dst, input, weight, residual, nullptr, eps);
    \\}
    \\#endif
    \\
    ,
});

pub const source_1 =
    \\extern "C" __global__ void antfly_gemma4_a4b_rms_norm_triple_f32(ANTFLY_CUDA_GEMMA4_A4B_RMS_NORM_TRIPLE_PARAMS) {
    \\    const unsigned int row = blockIdx.x;
    \\    if (row >= rows) return;
    \\    const unsigned int tid = threadIdx.x;
    \\    const unsigned int base = row * dim;
    \\    __shared__ float partial[256];
    \\    const float scale = antfly_row_rms_tree_inverse(dim, eps, partial,
    \\        [&](unsigned i) { return input[base + i]; });
    \\
    \\    for (unsigned int i = tid; i < dim; i += blockDim.x) {
    \\        const unsigned int idx = base + i;
    \\        const float normalized = input[idx] * scale;
    \\        first[idx] = normalized * first_weight[i];
    \\        second[idx] = normalized * second_weight[i];
    \\        third[idx] = normalized * third_weight[i];
    \\    }
    \\}
    \\
    \\#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    \\__device__ __forceinline__ float antfly_register_row_rms_inverse_2816(
    \\    float partial_sum, float* partial, float eps) {
    \\    const float sum = antfly_rms_sum_tree_256_f32(partial_sum, partial);
    \\    float mean;
    \\    asm volatile("div.rn.f32 %0, %1, %2;" : "=f"(mean) : "f"(sum), "f"(2816.0f));
    \\    return rsqrtf(mean + eps);
    \\}
    \\
    \\extern "C" __global__ void antfly_rms_norm_triple_f32_register_2816(ANTFLY_CUDA_GEMMA4_A4B_RMS_NORM_TRIPLE_PARAMS) {
    \\    __shared__ float partial[256];
    \\    float x[11], w0[11], w1[11], w2[11];
    \\    float sum = 0.0f;
    \\    #pragma unroll
    \\    for (unsigned j = 0; j < 11; ++j) {
    \\        const unsigned i = threadIdx.x + 256 * j;
    \\        x[j] = input[i];
    \\        w0[j] = first_weight[i];
    \\        w1[j] = second_weight[i];
    \\        w2[j] = third_weight[i];
    \\        sum += x[j] * x[j];
    \\    }
    \\    const float scale = antfly_register_row_rms_inverse_2816(sum, partial, eps);
    \\    #pragma unroll
    \\    for (unsigned j = 0; j < 11; ++j) {
    \\        const unsigned i = threadIdx.x + 256 * j;
    \\        const float normalized = x[j] * scale;
    \\        first[i] = normalized * w0[j];
    \\        second[i] = normalized * w1[j];
    \\        third[i] = normalized * w2[j];
    \\    }
    \\}
    \\#endif
    \\
;

/// Contiguous row reductions for BF16 training. Each lane accumulates four
/// adjacent columns independently across the row, folds them left to right,
/// then exchanges partials in descending warp order. Preserve separate FP32
/// multiplies and adds in the standalone training image.
pub const training = struct {
    const plan = @import("../../cuda_standalone.zig").VectorRowNorm;
    const fmt = @import("std").fmt.comptimePrint;
    const f = @import("antfly_tile").fexpr;
    const dx = f.operand("dy").times(f.operand("inv")).plus(f.operand("twice").times(f.operand("dsq")));
    pub const source_0 = program.render(
        \\struct AntflyRowMoments {
        \\    float square[{{vec}}] = {}, dot[{{vec}}] = {};
        \\    __device__ void add(unsigned j, float x, float dy) {
        \\        square[j] += x * x;
        \\        dot[j] += dy * x;
        \\    }
        \\    __device__ static float sum(const float* partial) {
        \\        float value = partial[0];
        \\        #pragma unroll
        \\        for (unsigned j = 1; j < {{vec}}; ++j) value += partial[j];
        \\        return warp_sum(value);
        \\    }
        \\    __device__ float inverse(float factor, float eps) const {
        \\        return rsqrtf(sum(square) * factor + eps);
        \\    }
        \\    __device__ float square_grad(float inv, unsigned divisor) const {
        \\        return (-0.5f * sum(dot)) * (inv * inv * inv) / divisor;
        \\    }
        \\    __device__ static float grad(float x, float dy, float inv, float dsq) {
        \\        return {{gradient}};
        \\    }
        \\};
        \\
        \\// The SiLU quotient is evaluated in F32 even when the normalized
        \\// activation and weighted product are published separately in BF16.
        \\__device__ static float antfly_vec4_silu(float v) { return {{silu}}; }
        \\__device__ static float antfly_vec4_rms_dy(
        \\    const float* gate, unsigned i, float seed, float w) {
        \\    return gate ? bf16(bf16(seed * antfly_vec4_silu(gate[i])) * w) : seed * w;
        \\}
        \\
        \\extern "C" __global__ void {{rms}}(
        \\    const float* input, const float* weight, const float* dy, float* out,
        \\    unsigned width, float eps, float offset, const float* gate, float* dgate) {
        \\    const unsigned row = blockIdx.x * width;
        \\    const unsigned first = threadIdx.x * {{vec}};
        \\    AntflyRowMoments moments;
        \\    for (unsigned base = first; base < width; base += {{dim}}) {
        \\        #pragma unroll
        \\        for (unsigned j = 0; j < {{vec}}; ++j) {
        \\            const unsigned i = base + j;
        \\            const float d = dy ? antfly_vec4_rms_dy(gate, row+i, dy[row+i], weight[i] + offset) : 0.0f;
        \\            moments.add(j, input[row+i], d);
        \\        }
        \\    }
        \\    const float inv = moments.inverse(1.0f / width, eps);
        \\    const float dsq = dy ? moments.square_grad(inv, width) : 0.0f;
        \\    for (unsigned i = threadIdx.x; i < width; i += {{threads}}) {
        \\        const float x = input[row+i], w = weight[i] + offset;
        \\        const float weighted = gate ? bf16(bf16(x * inv) * w) : (x * inv) * w;
        \\        if (dy) {
        \\            const float d = antfly_vec4_rms_dy(gate, row+i, dy[row+i], w);
        \\            out[row+i] = bf16(moments.grad(x, d, inv, dsq));
        \\            if (gate) dgate[row+i] = bf16((dy[row+i] * weighted) * silu_grad(gate[row+i]));
        \\        } else out[row+i] = bf16(gate ? weighted * antfly_vec4_silu(gate[row+i]) : weighted);
        \\    }
        \\}
        \\
        \\extern "C" __global__ void {{depthwise}}(
        \\    const float* x, const float* taps, float* out, const float* grad,
        \\    unsigned kh, unsigned vh, unsigned copies) {
        \\    const unsigned heads = 2 * kh + vh, width = heads * {{dim}};
        \\    const unsigned head = blockIdx.x % heads, t = blockIdx.x / heads;
        \\    const unsigned channel = head * {{dim}} + threadIdx.x * {{vec}};
        \\    const unsigned start = t * width + channel;
        \\    const unsigned repeats = head < 2 * kh ? copies : 1;
        \\    const unsigned expanded = 2 * kh * copies + vh;
        \\    const unsigned first = head < 2 * kh ? head * copies : head + expanded - heads;
        \\    const unsigned base = (t * expanded + first) * {{dim}} + threadIdx.x * {{vec}};
        \\    const float scale = head < kh ? {{scale}} : 1.0f;
        \\    float conv[{{vec}}], z[{{vec}}], sum[{{vec}}] = {};
        \\    AntflyRowMoments moments;
        \\    #pragma unroll
        \\    for (unsigned j = 0; j < {{vec}}; ++j) {
        \\        conv[j] = bf16(antfly_causal_depthwise<true,false,false,false,4>(
        \\            x, taps, nullptr, t, channel+j, width, 4u, 0u));
        \\        z[j] = bf16(antfly_vec4_silu(conv[j]));
        \\        moments.add(j, z[j], 0.0f);
        \\    }
        \\    const float inv = head < 2 * kh ? moments.inverse(1.0f, 1e-6f) : 1.0f;
        \\    // Each repeated head has an independent normalization adjoint.
        \\    // Round each contribution before summing across the repeated axis.
        \\    for (unsigned r = 0; r < repeats; ++r) {
        \\        const unsigned row = base + r * {{dim}};
        \\        if (!grad) {
        \\            #pragma unroll
        \\            for (unsigned j = 0; j < {{vec}}; ++j) out[row+j] = (z[j] * inv) * scale;
        \\            continue;
        \\        }
        \\        float dz[{{vec}}];
        \\        #pragma unroll
        \\        for (unsigned j = 0; j < {{vec}}; ++j) {
        \\            dz[j] = grad[row+j] * scale;
        \\            moments.dot[j] = dz[j] * z[j];
        \\        }
        \\        const float dsq = head < 2 * kh ? moments.square_grad(inv, 1) : 0.0f;
        \\        #pragma unroll
        \\        for (unsigned j = 0; j < {{vec}}; ++j)
        \\            sum[j] += bf16(moments.grad(z[j], dz[j], inv, dsq));
        \\    }
        \\    if (grad) {
        \\        #pragma unroll
        \\        for (unsigned j = 0; j < {{vec}}; ++j)
        \\            out[start+j] = bf16(bf16(sum[j]) * silu_grad(conv[j]));
        \\    }
        \\}
        \\
    , .{
        .rms = plan.rms,
        .depthwise = plan.depthwise,
        .threads = fmt("{d}", .{plan.threads}),
        .vec = fmt("{d}", .{plan.elements}),
        .dim = fmt("{d}", .{plan.head_dim}),
        .scale = fmt("{d}f", .{1.0 / @sqrt(@as(f32, plan.head_dim))}),
        .gradient = dx.renderNative(.{}, .{ .dy = "dy", .inv = "inv", .twice = "(2.0f * x)", .dsq = "dsq" }, null),
        .silu = f.operand("x").siluOf().renderNative(.{ .exp = "expf" }, .{ .x = "v" }, null),
    });
};

/// Use the shared 128-lane Welford tree with the BF16 count grouping.
pub const affine_training = struct {
    pub const source_0 = @import("../../native_program.zig").render(
        \\#define ANTFLY_WELFORD_MOMENTS_ONLY
        \\#include "../kernels/training_welford_layer_norm.cuh"
        \\#undef ANTFLY_WELFORD_MOMENTS_ONLY
        \\extern "C" __global__ void {{entry}}(
        \\    float* out, const float* x, const float* gamma, const float* beta,
        \\    unsigned width, float eps) {
        \\    __shared__ float scratch[8];
        \\    const unsigned start = blockIdx.x * width;
        \\    const float2 stats = antfly_training_norm::moments<true>(x + start, width, eps, scratch);
        \\    for (unsigned col = threadIdx.x; col < width; col += 128) {
        \\        const float normalized = (x[start + col] - stats.x) * stats.y;
        \\        out[start + col] = bf16(__fmaf_rn(normalized, gamma[col], beta[col]));
        \\    }
        \\}
        \\
    , .{ .entry = @import("../../cuda_standalone.zig").bidirectional_delta_training_entries.affine_vec4 });
};
