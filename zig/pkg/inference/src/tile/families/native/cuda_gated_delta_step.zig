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

//! The Gated DeltaNet step (`lib/tile` `gated_delta_step`) for CUDA.

const step = @import("antfly_tile").gated_delta_step;

pub const source_0 = step.render(.cuda, step.qualified);

/// FP32 chunked delta rule. The unit lower triangular solves and matrix
/// products use the shared BLAS backend. These stages own the log-space
/// prefix, layout, masks and separately rounded additions around them.
pub const chunk = struct {
    const plan = @import("../../cuda_standalone.zig").DeltaChunk;
    const program = @import("../../native_program.zig");
    const fmt = @import("std").fmt.comptimePrint;
    const f = @import("antfly_tile").fexpr;
    const state = f.operand("previous").times(f.operand("decay")).plus(f.operand("update"));
    pub const source_0 = program.render(
        \\namespace delta_chunk {
        \\constexpr unsigned T = {{rows}}, D = {{dim}};
        \\static_assert(T == 64 && D == 2*T);
        \\
        \\// One warp covers a chunk. For many independent rows, the second
        \\// half starts with the carry from the first half before its scan.
        \\extern "C" __global__ void {{prefix}}(
        \\    const float* a, const float* b, const float* log_a, const float* bias,
        \\    float2* gates, float* prefix, unsigned n, unsigned heads) {
        \\    const unsigned h = blockIdx.x % heads, base = blockIdx.x / heads * T;
        \\    const unsigned lane = threadIdx.x;
        \\    __shared__ float s[T];
        \\    #pragma unroll
        \\    for (unsigned j = lane; j < T; j += 32) {
        \\        const unsigned i = (base+j)*heads+h;
        \\        float g = 0.0f;
        \\        if (base+j < n) {
        \\            const float v = a[i] + bias[h];
        \\            g = -expf(log_a[h]) * (v > 20.0f ? v : log1pf(expf(v)));
        \\            gates[i] = make_float2(expf(g), bf16(sigmoid(b[i])));
        \\        }
        \\        s[j] = g;
        \\    }
        \\    __syncwarp();
        \\    const unsigned span = gridDim.x > 32 ? 32 : T;
        \\    for (unsigned start = 0; start < T; start += span) {
        \\        if (start && lane == 0) s[start] += s[start-1];
        \\        __syncwarp();
        \\        for (unsigned stride = 1; stride < span; stride *= 2) {
        \\            const unsigned middle = start + 2*(lane & ~(stride-1)) + stride;
        \\            if (lane < span/2) s[middle + lane%stride] += s[middle-1];
        \\            __syncwarp();
        \\        }
        \\    }
        \\    for (unsigned j = lane; j < T; j += 32) prefix[blockIdx.x*T+j] = s[j];
        \\}
        \\
        \\// Q already includes its head scale. Pad all four operands with
        \\// zeros so a partial chunk has an identity tail in the unit solve.
        \\extern "C" __global__ void {{pack}}(
        \\    const float* qkv, const float2* gates, float* q, float* k, float* kb, float* vb,
        \\    float* state, float* system, float** tables, unsigned first, unsigned n, unsigned kh, unsigned vh) {
        \\    const unsigned h = blockIdx.x/T, t = first + blockIdx.x%T, c = threadIdx.x;
        \\    const unsigned i = blockIdx.x*D + c;
        \\    if (first == 0) {
        \\        state[2*i] = 0.0f;
        \\        state[2*i+1] = 0.0f;
        \\        if (c == 0 && blockIdx.x%T == 0) {
        \\            tables[h] = tables[vh+h] = system + h*T*T;
        \\            tables[2*vh+h] = kb + h*T*D;
        \\            tables[3*vh+h] = vb + h*T*D;
        \\        }
        \\    }
        \\    if (t >= n) { q[i] = k[i] = kb[i] = vb[i] = 0.0f; return; }
        \\    const unsigned base = t*(2*kh+vh)*D + c;
        \\    const unsigned j = base + h/(vh/kh)*D;
        \\    const float beta = gates[t*vh+h].y;
        \\    q[i] = qkv[j];
        \\    k[i] = qkv[j+kh*D];
        \\    kb[i] = k[i]*beta;
        \\    vb[i] = qkv[base+(2*kh+h)*D]*beta;
        \\}
        \\
        \\// Read the state with decayed Q and beta*K, write it with K
        \\// decayed to the chunk end. Form both causal matrices in place.
        \\extern "C" __global__ void {{decay}}(
        \\    const float* prefix, float* q, float* k, float* kb, float* system, float* att) {
        \\    const unsigned row = blockIdx.x, c = threadIdx.x, i = row*D+c;
        \\    const float* s = prefix + row/T*T;
        \\    const float g = prefix[row], d = expf(g);
        \\    q[i] *= d;
        \\    kb[i] *= d;
        \\    k[i] *= expf(s[T-1] - g);
        \\    if (c < T) {
        \\        const unsigned j = row*T+c;
        \\        const float pair = c <= row%T ? expf(g - s[c]) : 0.0f;
        \\        system[j] *= pair;
        \\        att[j] *= pair;
        \\    }
        \\}
        \\
        \\extern "C" __global__ void {{innovation}}(float* values, const float* prediction) {
        \\    const unsigned i = blockIdx.x*D + threadIdx.x;
        \\    values[i] -= prediction[i];
        \\}
        \\
        \\extern "C" __global__ void {{update}}(
        \\    const float* inter, const float* intra, const float* prefix, const float* delta,
        \\    float* state, float* core, unsigned first, unsigned n, unsigned heads) {
        \\    const unsigned h = blockIdx.x/T, t = first + blockIdx.x%T, c = threadIdx.x;
        \\    const unsigned i = blockIdx.x*D+c;
        \\    if (t < n) core[(t*heads+h)*D+c] = (first == 0 ? 0.0f : inter[i]) + intra[i];
        \\    if (n-first <= T) return;
        \\    const float decay = expf(prefix[(h+1)*T-1]);
        \\    #pragma unroll
        \\    for (unsigned j = 2*i; j < 2*i+2; ++j) state[j] = {{state}};
        \\}
        \\} // namespace delta_chunk
        \\
    , .{
        .rows = fmt("{d}", .{plan.rows}),
        .dim = fmt("{d}", .{plan.dim}),
        .prefix = plan.prefix,
        .pack = plan.pack,
        .decay = plan.decay,
        .innovation = plan.innovation,
        .update = plan.update,
        .state = state.renderNative(.{}, .{ .previous = "state[j]", .decay = "decay", .update = "delta[j]" }, null),
    });
};
