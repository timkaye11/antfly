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

#include "../../gpu/depthwise_program.h"
#include <math.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Activations and their adjoints retain the existing F32 workspace layout.
// Narrow only at the graph's BF16 boundaries, never inside reductions.
static __device__ float bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

static __device__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }
// Match the CUDA BF16 sigmoid adjoint, including the intermediate
// subtraction and product. Reassociating these changes rounded gradients.
static __device__ float sigmoid_grad_bf16(float seed, float output) {
    return bf16(bf16(seed*bf16(1.f-output))*output);
}
static __device__ float silu_grad(float x) {
    float g = sigmoid(x);
    return g * (1 + x * (1 - g));
}
static __device__ float warp_sum(float x) {
    for (int i=16;i;i/=2) x += __shfl_xor_sync(0xffffffff,x,i);
    return x;
}
static __device__ float total(float x) {
    __shared__ float sums[32];
    int i=threadIdx.x;
    x=warp_sum(x);
    __syncthreads();
    if (!(i%32)) sums[i/32]=x;
    __syncthreads();
    return warp_sum(i%32 < blockDim.x/32 ? sums[i%32] : 0.f);
}

// Row norm and its input adjoint. Scale and offset are frozen.
extern "C" __global__ void row_norm_f32_vjp(const float *x,const float *w,const float *b,
        const float *dy,float *out,int width,float epsilon,float offset,
        int narrow,int narrow_normalized) {
    int row=blockIdx.x*width;
    float mean=0, sq=0, dot=0, sum=0;
    if(b) {
        for(int i=threadIdx.x;i<width;i+=blockDim.x) mean+=x[row+i];
        mean=total(mean)/width;
    }
    for(int i=threadIdx.x;i<width;i+=blockDim.x) {
        float v=x[row+i]-mean;
        sq+=v*v;
        if(dy) {
            float d=dy[row+i]*(w[i]+offset);
            if(narrow_normalized) d=bf16(d);
            sum+=d;
            dot+=d*v;
        }
    }
    float inv=rsqrtf(total(sq)/width+epsilon);
    if(dy) {
        dot=total(dot)*inv*inv/width;
        sum=b ? total(sum)/width : 0;
    }
    for(int i=threadIdx.x;i<width;i+=blockDim.x) {
        float v=x[row+i]-mean;
        float result;
        if(dy) {
            float d=dy[row+i]*(w[i]+offset);
            result=inv*((narrow_normalized ? bf16(d) : d)-sum-v*dot);
        } else {
            float normalized=v*inv;
            result=(narrow_normalized ? bf16(normalized) : normalized)*(w[i]+offset)+(b ? b[i] : 0.f);
        }
        out[row+i]=narrow ? bf16(result) : result;
    }
}

// SiLU product, sigmoid product, tanh GELU and erf GELU respectively.
extern "C" __global__ void activation_product_f32_vjp(const float *x,const float *y,
        const float *dy,float *dx,float *other,int n,int op,int narrow,int float_gate) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float v=x[i], a, da;
    if(op<2) {
        float s=sigmoid(v);
        a=op ? s : v*s;
        da=op ? s*(1-s) : silu_grad(v);
        if(narrow) {
            // The recurrent gate applies SiLU in F32. The MLP and
            // sigmoid gates expose a BF16 activation before multiplication.
            if(!float_gate) a=bf16(a);
            if(dy) {
                other[i]=bf16(dy[i]*a);
                float seed=dy[i]*y[i];
                if(!float_gate) seed=bf16(seed);
                dx[i]=op ? sigmoid_grad_bf16(seed,a) : bf16(seed*da);
            } else dx[i]=bf16(a*y[i]);
            return;
        }
        if(dy) other[i]=dy[i]*a;
        a*=y[i];
        da*=y[i];
    } else if(op==2) {
        float t=tanhf(0.7978845608f*v*(1+0.044715f*v*v));
        a=v*0.5f*(1+t);
        da=0.5f*(1+t+v*(1-t*t)*0.7978845608f*(1+3*0.044715f*v*v));
    } else {
        float c=0.5f*(1+erff(v*0.7071067812f));
        a=v*c;
        da=c+v*0.3989422804f*expf(-0.5f*v*v);
    }
    float result=dy ? dy[i]*da : a;
    dx[i]=narrow ? bf16(result) : result;
}

extern "C" __global__ void add_low_rank_bf16(const void *base,float *delta,float scale,int dtype,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float w=dtype==0 ? ((const float*)base)[i] : dtype==1 ?
        __half2float(((const half*)base)[i]) : __bfloat162float(((const __nv_bfloat16*)base)[i]);
    delta[i]=__bfloat162float(__float2bfloat16(w+scale*delta[i]));
}

// Token-major <-> head-major. Transposing the repetition of a KV head
// sums over its query group. The transpose of a rotary pair negates sine.
extern "C" __global__ void rotary_grouped_heads_f32(const float *x,float *y,
        const unsigned *pos,int n,int heads,int repeat,int dim,int rotary,
        float theta,int height,int width,int inverse,int narrow) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*heads*dim) return;
    int d=i%dim,h=(i/dim)%heads,t=i/(dim*heads);
    int pair=d%(rotary ? rotary/2 : 1), shift=d<rotary/2 ? rotary/2 : -rotary/2;
    float u=0,v=0;
    if(inverse) {
        for(int j=0;j<repeat;j++) {
            int k=((h*repeat+j)*n+t)*dim+d;
            u+=x[k];
            if(d<rotary) v+=x[k+shift];
        }
    } else {
        u=x[i];
        if(d<rotary) v=x[i+shift];
    }
    if(d<rotary) {
        int axis=height<0 ? pair/(rotary/4) :
          (pair%3==1 && pair<3*height ? 1 : pair%3==2 && pair<3*width ? 2 : 0);
        int freq=height<0 ? pair%(rotary/4) : pair;
        float angle=pos[axis*n+t]*powf(theta,-(height<0 ? 4.f : 2.f)*freq/rotary);
        float partner=(shift>0)^inverse ? -v : v;
        if(narrow && height>=0) {
            u=bf16(bf16(u)*bf16(cosf(angle)))+bf16(bf16(partner)*bf16(sinf(angle)));
        } else u=u*cosf(angle)+partner*sinf(angle);
    }
    if(narrow) u=bf16(u);
    if(inverse) y[i]=u;
    else for(int j=0;j<repeat;j++) y[((h*repeat+j)*n+t)*dim+d]=u;
}

extern "C" __global__ void softmax_rows_scaled_f32_vjp(float *x,const float *p,int n,float scale) {
    __shared__ float maxima[256];
    int lane=threadIdx.x;
    x+=blockIdx.x*n;
    if(p) p+=blockIdx.x*n;
    float sum=0;
    if(!p) {
        float m=-INFINITY;
        for(int i=lane;i<n;i+=256) m=fmaxf(m,x[i]);
        maxima[lane]=m;
        for(int k=128;k;k/=2) {
            __syncthreads();
            if(lane<k) maxima[lane]=fmaxf(maxima[lane],maxima[lane+k]);
        }
        __syncthreads();
        for(int i=lane;i<n;i+=256) {
            x[i]=expf((x[i]-maxima[0])*scale);
            sum+=x[i];
        }
    } else for(int i=lane;i<n;i+=256) sum+=x[i]*p[i];
    sum=total(sum);
    for(int i=lane;i<n;i+=256) x[i]=p ? scale*p[i]*(x[i]-sum) : x[i]/sum;
}

// Four causal taps. Q and K use L2 normalization, only Q gets 1/sqrt(128).
extern "C" __global__ void causal_depthwise4_l2_f32_vjp(const float *x,const float *w,
        float *qkv,float *g,int kh,int vh,int narrow) {
    int head=blockIdx.x%(2*kh+vh), t=blockIdx.x/(2*kh+vh);
    int width=(2*kh+vh)*128,c=head*128+threadIdx.x,i=t*width+c;
    float v=antfly_causal_depthwise<true,false,false,false,4>(x,w,nullptr,t,c,width,4u,0u);
    if(narrow) v=bf16(v);
    float z=v*sigmoid(v), dz=g ? g[i] : 0;
    if(narrow) z=bf16(z);
    if(head<2*kh) {
        float inv=rsqrtf(total(z*z)+1e-6f), s=head<kh ? 0.08838834764831845f : 1.f;
        if(g) dz=(dz-z*inv*inv*total(dz*z))*inv*s;
        z*=inv*s;
    }
    if(g) g[i]=narrow ? bf16(bf16(dz)*silu_grad(v)) : dz*silu_grad(v);
    else qkv[i]=z;
}
extern "C" __global__ void causal_depthwise4_f32_adjoint(const float *g,const float *w,
        float *dx,int width,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float z=0;
    for(int j=0;j<4 && i+j*width<n;j++) z+=g[i+j*width]*w[4*(i%width)+3-j];
    dx[i]=z;
}
extern "C" __global__ void delta_gates_f32(const float *a,const float *b,const float *log_a,
        const float *bias,float2 *gates,int vh,int n,int narrow) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float v=a[i]+bias[i%vh];
    float beta=sigmoid(b[i]);
    gates[i]=make_float2(expf(-expf(log_a[i%vh])*(v>20 ? v : log1pf(expf(v)))),narrow ? bf16(beta) : beta);
}

// One warp per value channel. S = decay*Sprev + k*u, u = beta*(v - decay*k.Sprev).
// Retain the prediction error, never the state trajectory, on the forward pass.
extern "C" __global__ void delta128_innovation_f32(const float *qkv,const float2 *gates,
        float *core,float *residual,int n,int kh,int vh) {
    int h=blockIdx.x/128,c=blockIdx.x%128,lane=threadIdx.x;
    float s[4]={};
    for(int t=0;t<n;t++) {
        int i=t*vh+h, base=t*(2*kh+vh)*128;
        const float *q=qkv+base+h/(vh/kh)*128, *k=q+128*kh;
        float2 g=gates[i];
        float pred=0;
        #pragma unroll
        for(int j=0;j<4;j++) {
            s[j]*=g.x;
            pred+=s[j]*k[lane+32*j];
        }
        float e=qkv[base+(2*kh+h)*128+c]-warp_sum(pred);
        float y=0;
        #pragma unroll
        for(int j=0;j<4;j++) {
            s[j]+=k[lane+32*j]*(g.y*e);
            y+=s[j]*q[lane+32*j];
        }
        y=warp_sum(y);
        if(!lane) {
            core[i*128+c]=y;
            residual[i*128+c]=e;
        }
    }
}

// Reverse scan independent of S. Only this scan's dS is materialized,
// for a bounded stripe of heads. The forward scan below reconstructs S.
extern "C" __global__ void delta128_value_adjoint_f32(const float *qkv,const float2 *gates,
        const float *dy,float *ds,float *grad,int n,int kh,int vh,int start) {
    int h=start+blockIdx.x/128,c=blockIdx.x%128,lane=threadIdx.x;
    float s[4]={};
    for(int t=n-1;t>=0;t--) {
        int i=t*vh+h,base=t*(2*kh+vh)*128;
        const float *q=qkv+base+h/(vh/kh)*128,*k=q+128*kh;
        float2 g=gates[i];
        float du=0;
        #pragma unroll
        for(int j=0;j<4;j++) {
            int r=lane+32*j;
            s[j]+=dy[i*128+c]*q[r];
            ds[((size_t)t*gridDim.x+blockIdx.x)*128+r]=s[j];
            du+=s[j]*k[r];
        }
        float dv=warp_sum(du)*g.y;
        if(!lane) grad[base+(2*kh+h)*128+c]=dv;
        #pragma unroll
        for(int j=0;j<4;j++) s[j]=g.x*(s[j]-k[lane+32*j]*dv);
    }
}

// A block per key channel reduces value channels in a fixed order. Repeated
// heads are reduced locally, so no gradient uses a floating point atomic.
extern "C" __global__ void delta128_key_adjoint_f32(const float *qkv,const float2 *gates,
        const float *dy,const float *e,const float *ds,float *grad,float *dg,int n,int kh,int vh,int start) {
    int key=blockIdx.x/128,r=blockIdx.x%128,c=threadIdx.x,group=vh/kh;
    float state[3]={};
    for(int t=0;t<n;t++) {
        int base=t*(2*kh+vh)*128, qi=base+(start/group+key)*128+r;
        float k=qkv[qi+kh*128],dq=0,dk=0;
        for(int j=0;j<group;j++) {
            int h=start+key*group+j,i=t*vh+h;
            float2 g=gates[i];
            float u=g.y*e[i*128+c];
            float dv=grad[base+(2*kh+h)*128+c];
            float d=ds[(((size_t)t*gridDim.x*group+(h-start)*128+c)*128)+r];
            float decay_grad=total((d-k*dv)*state[j]);
            if(!c) dg[i*128+r]=decay_grad;
            dk+=d*u-dv*g.x*state[j];
            state[j]=g.x*state[j]+k*u;
            dq+=state[j]*dy[i*128+c];
        }
        dq=total(dq);
        dk=total(dk);
        if(!c) {
            grad[qi]=dq;
            grad[qi+kh*128]=dk;
        }
    }
}

extern "C" __global__ void delta128_gate_adjoint_f32(const float *a,const float *log_a,
        const float *bias,const float2 *gates,const float *e,const float *dg,
        const float *grad,float *da,float *db,int kh,int vh,int narrow) {
    int i=blockIdx.x, h=i%vh, t=i/vh, c=threadIdx.x;
    float2 g=gates[i];
    float dv=grad[(t*(2*kh+vh)+2*kh+h)*128+c];
    float product=total(dv*e[i*128+c]);
    float b=narrow && g.y>0 ? sigmoid_grad_bf16(bf16(product/g.y),g.y) : product*(1-g.y);
    float v=a[i]+bias[h];
    float x=total(dg[i*128+c])*g.x*(-expf(log_a[h]))*(v>20 ? 1.f : sigmoid(v));
    if(!c) { da[i]=narrow ? bf16(x) : x; db[i]=narrow ? bf16(b) : b; }
}

// tile-codegen:begin attention.hsd_bf16 family (do not edit; run: zig build tile-kernel-codegen -- --write)
#include "../kernels/online_attention_bf16.cuh"
extern "C" __global__ __launch_bounds__(128, 4) void antfly_sdpa_hsd_bf16_d256_m16n128(
    __nv_bfloat16* out, const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, unsigned rows, float* lse) {
    using Tile = AntflyAttentionTileTraits<AntflyAttentionSchedule::EfficientBF16, 256, false>;
    static_assert(Tile::query_tile == 16 && Tile::key_tile == 128);
    antfly_attention_block_bf16<AntflyAttentionSchedule::EfficientBF16, 256>(
        out, q, k, v, nullptr, gridDim.z, rows, rows, 1, 1, 0, nullptr, lse, 1, 0, 0.0625f);
}
extern "C" __global__ __launch_bounds__(128) void antfly_sdpa_hsd_bf16_d64_m64n128(
    __nv_bfloat16* out, const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, unsigned rows, float* lse) {
    static_assert(128 / 32 * 16 == 64);
    antfly_attention_warp_bf16<64, 128, false>(
        out, q, k, v, rows, lse, 0.125f, 0.18033688f);
}
extern "C" __global__ __launch_bounds__(128) void antfly_sdpa_hsd_bf16_d72_m64n64(
    __nv_bfloat16* out, const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, unsigned rows, float* lse) {
    static_assert(128 / 32 * 16 == 64);
    antfly_attention_warp_bf16<72, 64, false>(
        out, q, k, v, rows, lse, 0.11785113f, 0.17002325f);
}
extern "C" __global__ __launch_bounds__(128) void antfly_sdpa_hsd_bf16_d72_m64n128_split2(
    __nv_bfloat16* out, const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, unsigned rows, float* lse) {
    static_assert(128 / 32 * 16 == 64);
    antfly_attention_warp_bf16<72, 128, true>(
        out, q, k, v, rows, lse, 0.11785113f, 0.17002325f);
}
// tile-codegen:end attention.hsd_bf16 family

// tile-codegen:begin attention.hsd_bf16_vjp family (do not edit; run: zig build tile-kernel-codegen -- --write)
extern "C" __global__ void antfly_sdpa_hsd_bf16_d256_score_vjp(
    __nv_bfloat16* prob, __nv_bfloat16* ds, const float* scores, const float* dp,
    const __nv_bfloat16* out, const __nv_bfloat16* dout, const float* lse, unsigned rows) {
    constexpr float scale = 0.0625f;
    const unsigned row = blockIdx.x, lane = threadIdx.x;
    const size_t channel = (size_t)row * 256 + lane;
    const float center = total(__bfloat162float(out[channel]) * __bfloat162float(dout[channel]));
    for (unsigned col = lane; col < rows; col += blockDim.x) {
        const size_t i = (size_t)row * rows + col;
        const __nv_bfloat16 p = __float2bfloat16_rn(expf(scores[i] * scale - lse[row]));
        prob[i] = p;
        ds[i] = __float2bfloat16_rn((dp[i] - center) * __bfloat162float(p) * scale);
    }
}
// Flash keeps P in F32 for dS and scales dQ/dK after contraction.
extern "C" __global__ void antfly_sdpa_hsd_bf16_flash_score_vjp(
    __nv_bfloat16* prob, __nv_bfloat16* ds, const float* scores, const float* dp,
    const __nv_bfloat16* out, const __nv_bfloat16* dout, const float* lse,
    unsigned rows, unsigned width, float log2_scale) {
    const unsigned row = blockIdx.x, lane = threadIdx.x;
    const size_t channel = (size_t)row * width + lane;
    const float center = total(lane < width ? __bfloat162float(out[channel]) * __bfloat162float(dout[channel]) : 0.f);
    const float log2_z = __fmul_rn(lse[row], 1.4426950408889634074f);
    for (unsigned col = lane; col < rows; col += blockDim.x) {
        const size_t i = (size_t)row * rows + col;
        const float p = antfly_attention_exp2_bf16(__fsub_rn(__fmul_rn(scores[i], log2_scale), log2_z));
        prob[i] = antfly_attention_probability_bf16(p);
        ds[i] = __float2bfloat16_rn((dp[i] - center) * p);
    }
}
// tile-codegen:end attention.hsd_bf16_vjp family

// tile-codegen:begin normalization.affine_vec4 family (do not edit; run: zig build tile-kernel-codegen -- --write)
#define ANTFLY_WELFORD_MOMENTS_ONLY
#include "../kernels/training_welford_layer_norm.cuh"
#undef ANTFLY_WELFORD_MOMENTS_ONLY
extern "C" __global__ void antfly_affine_layer_norm_bf16_vec4_block128(
    float* out, const float* x, const float* gamma, const float* beta,
    unsigned width, float eps) {
    __shared__ float scratch[8];
    const unsigned start = blockIdx.x * width;
    const float2 stats = antfly_training_norm::moments<true>(x + start, width, eps, scratch);
    for (unsigned col = threadIdx.x; col < width; col += 128) {
        const float normalized = (x[start + col] - stats.x) * stats.y;
        out[start + col] = bf16(__fmaf_rn(normalized, gamma[col], beta[col]));
    }
}
// tile-codegen:end normalization.affine_vec4 family

// tile-codegen:begin normalization.vec4_warp_vjp family (do not edit; run: zig build tile-kernel-codegen -- --write)
struct AntflyRowMoments {
    float square[4] = {}, dot[4] = {};
    __device__ void add(unsigned j, float x, float dy) {
        square[j] += x * x;
        dot[j] += dy * x;
    }
    __device__ static float sum(const float* partial) {
        float value = partial[0];
        #pragma unroll
        for (unsigned j = 1; j < 4; ++j) value += partial[j];
        return warp_sum(value);
    }
    __device__ float inverse(float factor, float eps) const {
        return rsqrtf(sum(square) * factor + eps);
    }
    __device__ float square_grad(float inv, unsigned divisor) const {
        return (-0.5f * sum(dot)) * (inv * inv * inv) / divisor;
    }
    __device__ static float grad(float x, float dy, float inv, float dsq) {
        return dy * inv + (2.0f * x) * dsq;
    }
};

// The SiLU quotient is evaluated in F32 even when the normalized
// activation and weighted product are published separately in BF16.
__device__ static float antfly_vec4_silu(float v) { return v / (1.0f + expf(-v)); }
__device__ static float antfly_vec4_rms_dy(
    const float* gate, unsigned i, float seed, float w) {
    return gate ? bf16(bf16(seed * antfly_vec4_silu(gate[i])) * w) : seed * w;
}

extern "C" __global__ void antfly_rms_bf16_vec4_warp_vjp(
    const float* input, const float* weight, const float* dy, float* out,
    unsigned width, float eps, float offset, const float* gate, float* dgate) {
    const unsigned row = blockIdx.x * width;
    const unsigned first = threadIdx.x * 4;
    AntflyRowMoments moments;
    for (unsigned base = first; base < width; base += 128) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned i = base + j;
            const float d = dy ? antfly_vec4_rms_dy(gate, row+i, dy[row+i], weight[i] + offset) : 0.0f;
            moments.add(j, input[row+i], d);
        }
    }
    const float inv = moments.inverse(1.0f / width, eps);
    const float dsq = dy ? moments.square_grad(inv, width) : 0.0f;
    for (unsigned i = threadIdx.x; i < width; i += 32) {
        const float x = input[row+i], w = weight[i] + offset;
        const float weighted = gate ? bf16(bf16(x * inv) * w) : (x * inv) * w;
        if (dy) {
            const float d = antfly_vec4_rms_dy(gate, row+i, dy[row+i], w);
            out[row+i] = bf16(moments.grad(x, d, inv, dsq));
            if (gate) dgate[row+i] = bf16((dy[row+i] * weighted) * silu_grad(gate[row+i]));
        } else out[row+i] = bf16(gate ? weighted * antfly_vec4_silu(gate[row+i]) : weighted);
    }
}

extern "C" __global__ void antfly_causal_depthwise4_l2_d128_bf16_vec4_warp_vjp(
    const float* x, const float* taps, float* out, const float* grad,
    unsigned kh, unsigned vh, unsigned copies) {
    const unsigned heads = 2 * kh + vh, width = heads * 128;
    const unsigned head = blockIdx.x % heads, t = blockIdx.x / heads;
    const unsigned channel = head * 128 + threadIdx.x * 4;
    const unsigned start = t * width + channel;
    const unsigned repeats = head < 2 * kh ? copies : 1;
    const unsigned expanded = 2 * kh * copies + vh;
    const unsigned first = head < 2 * kh ? head * copies : head + expanded - heads;
    const unsigned base = (t * expanded + first) * 128 + threadIdx.x * 4;
    const float scale = head < kh ? 0.088388346f : 1.0f;
    float conv[4], z[4], sum[4] = {};
    AntflyRowMoments moments;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        conv[j] = bf16(antfly_causal_depthwise<true,false,false,false,4>(
            x, taps, nullptr, t, channel+j, width, 4u, 0u));
        z[j] = bf16(antfly_vec4_silu(conv[j]));
        moments.add(j, z[j], 0.0f);
    }
    const float inv = head < 2 * kh ? moments.inverse(1.0f, 1e-6f) : 1.0f;
    // Each repeated head has an independent normalization adjoint.
    // Round each contribution before summing across the repeated axis.
    for (unsigned r = 0; r < repeats; ++r) {
        const unsigned row = base + r * 128;
        if (!grad) {
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) out[row+j] = (z[j] * inv) * scale;
            continue;
        }
        float dz[4];
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            dz[j] = grad[row+j] * scale;
            moments.dot[j] = dz[j] * z[j];
        }
        const float dsq = head < 2 * kh ? moments.square_grad(inv, 1) : 0.0f;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            sum[j] += bf16(moments.grad(z[j], dz[j], inv, dsq));
    }
    if (grad) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            out[start+j] = bf16(bf16(sum[j]) * silu_grad(conv[j]));
    }
}
// tile-codegen:end normalization.vec4_warp_vjp family

// tile-codegen:begin recurrence.delta_chunk family (do not edit; run: zig build tile-kernel-codegen -- --write)
namespace delta_chunk {
constexpr unsigned T = 64, D = 128;
static_assert(T == 64 && D == 2*T);

// One warp covers a chunk. For many independent rows, the second
// half starts with the carry from the first half before its scan.
extern "C" __global__ void antfly_delta_f32_d128_t64_prefix(
    const float* a, const float* b, const float* log_a, const float* bias,
    float2* gates, float* prefix, unsigned n, unsigned heads) {
    const unsigned h = blockIdx.x % heads, base = blockIdx.x / heads * T;
    const unsigned lane = threadIdx.x;
    __shared__ float s[T];
    #pragma unroll
    for (unsigned j = lane; j < T; j += 32) {
        const unsigned i = (base+j)*heads+h;
        float g = 0.0f;
        if (base+j < n) {
            const float v = a[i] + bias[h];
            g = -expf(log_a[h]) * (v > 20.0f ? v : log1pf(expf(v)));
            gates[i] = make_float2(expf(g), bf16(sigmoid(b[i])));
        }
        s[j] = g;
    }
    __syncwarp();
    const unsigned span = gridDim.x > 32 ? 32 : T;
    for (unsigned start = 0; start < T; start += span) {
        if (start && lane == 0) s[start] += s[start-1];
        __syncwarp();
        for (unsigned stride = 1; stride < span; stride *= 2) {
            const unsigned middle = start + 2*(lane & ~(stride-1)) + stride;
            if (lane < span/2) s[middle + lane%stride] += s[middle-1];
            __syncwarp();
        }
    }
    for (unsigned j = lane; j < T; j += 32) prefix[blockIdx.x*T+j] = s[j];
}

// Q already includes its head scale. Pad all four operands with
// zeros so a partial chunk has an identity tail in the unit solve.
extern "C" __global__ void antfly_delta_f32_d128_t64_pack_pair(
    const float* qkv, const float2* gates, float* q, float* k, float* kb, float* vb,
    float* state, float* system, float** tables, unsigned first, unsigned n, unsigned kh, unsigned vh) {
    const unsigned h = blockIdx.x/T, t = first + blockIdx.x%T, c = threadIdx.x;
    const unsigned i = blockIdx.x*D + c;
    if (first == 0) {
        state[2*i] = 0.0f;
        state[2*i+1] = 0.0f;
        if (c == 0 && blockIdx.x%T == 0) {
            tables[h] = tables[vh+h] = system + h*T*T;
            tables[2*vh+h] = kb + h*T*D;
            tables[3*vh+h] = vb + h*T*D;
        }
    }
    if (t >= n) { q[i] = k[i] = kb[i] = vb[i] = 0.0f; return; }
    const unsigned base = t*(2*kh+vh)*D + c;
    const unsigned j = base + h/(vh/kh)*D;
    const float beta = gates[t*vh+h].y;
    q[i] = qkv[j];
    k[i] = qkv[j+kh*D];
    kb[i] = k[i]*beta;
    vb[i] = qkv[base+(2*kh+h)*D]*beta;
}

// Read the state with decayed Q and beta*K, write it with K
// decayed to the chunk end. Form both causal matrices in place.
extern "C" __global__ void antfly_delta_f32_d128_t64_decay(
    const float* prefix, float* q, float* k, float* kb, float* system, float* att) {
    const unsigned row = blockIdx.x, c = threadIdx.x, i = row*D+c;
    const float* s = prefix + row/T*T;
    const float g = prefix[row], d = expf(g);
    q[i] *= d;
    kb[i] *= d;
    k[i] *= expf(s[T-1] - g);
    if (c < T) {
        const unsigned j = row*T+c;
        const float pair = c <= row%T ? expf(g - s[c]) : 0.0f;
        system[j] *= pair;
        att[j] *= pair;
    }
}

extern "C" __global__ void antfly_delta_f32_d128_t64_innovation(float* values, const float* prediction) {
    const unsigned i = blockIdx.x*D + threadIdx.x;
    values[i] -= prediction[i];
}

extern "C" __global__ void antfly_delta_f32_d128_t64_update(
    const float* inter, const float* intra, const float* prefix, const float* delta,
    float* state, float* core, unsigned first, unsigned n, unsigned heads) {
    const unsigned h = blockIdx.x/T, t = first + blockIdx.x%T, c = threadIdx.x;
    const unsigned i = blockIdx.x*D+c;
    if (t < n) core[(t*heads+h)*D+c] = (first == 0 ? 0.0f : inter[i]) + intra[i];
    if (n-first <= T) return;
    const float decay = expf(prefix[(h+1)*T-1]);
    #pragma unroll
    for (unsigned j = 2*i; j < 2*i+2; ++j) state[j] = state[j] * decay + delta[j];
}
} // namespace delta_chunk
// tile-codegen:end recurrence.delta_chunk family

// tile-codegen:begin reduce.rotary.grouped_bf16 family (do not edit; run: zig build tile-kernel-codegen -- --write)
static __constant__ float antfly_axial_a[] = { 1e0f, 5.6234133e-1f, 3.1622776e-1f, 1.7782794e-1f, 1e-1f, 5.623413e-2f, 3.162278e-2f, 1.7782794e-2f, 1e-2f, 5.6234132e-3f, 3.1622779e-3f, 1.7782794e-3f, 1e-3f, 5.623413e-4f, 3.162278e-4f, 1.7782794e-4f, };
static __constant__ float antfly_axial_b[] = { 1e0f, 5.994842e-1f, 3.5938138e-1f, 2.1544345e-1f, 1.2915497e-1f, 7.742636e-2f, 4.6415884e-2f, 2.7825594e-2f, 1.6681006e-2f, 1e-2f, 5.9948415e-3f, 3.5938139e-3f, 2.1544343e-3f, 1.2915498e-3f, 7.742636e-4f, 4.6415895e-4f, 2.7825593e-4f, 1.668101e-4f, };
static __device__ float antfly_grouped_phase(
    const unsigned* positions, unsigned token_count, unsigned chunk, unsigned d,
    unsigned head_dim, float theta, unsigned section_height, unsigned section_width) {
    const unsigned chunks_per_token = 1;
    const float freq_scale = 1.0f;
    unsigned int rotary_pairs = head_dim / 2u;
    unsigned int pair = d < rotary_pairs ? d : d - rotary_pairs;
    unsigned int axis = 0u;
    if ((pair % 3u) == 1u && pair < section_height * 3u) {
        axis = 1u;
    } else if ((pair % 3u) == 2u && pair < section_width * 3u) {
        axis = 2u;
    }
    unsigned int token = chunk / chunks_per_token;
    unsigned int position = positions[axis * token_count + token];
    float exponent = (2.0f * (float)pair) / (float)head_dim;
    float frequency = 1.0f / powf(theta, exponent);
    float angle = (float)position * freq_scale * frequency;
    return angle;
}

extern "C" __global__ void antfly_rotary_grouped_heads_bf16(
    const float* x, float* y, const unsigned* positions,
    unsigned n, unsigned heads, unsigned repeat, unsigned dim, unsigned rotary,
    float theta, int height, unsigned width, unsigned inverse) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * heads * dim) return;
    const unsigned d = i % dim, h = (i / dim) % heads, t = i / (dim * heads);
    const unsigned first = (h * repeat * n + t) * dim + d;
    const int half_dim = (int)rotary / 2;
    const int shift = d < rotary / 2 ? half_dim : -half_dim;
    float u = 0.0f, v = 0.0f;
    for (unsigned j = 0; j < (inverse ? repeat : 1u); ++j) {
        const unsigned k = inverse ? first + j * n * dim : i;
        u += x[k];
        if (d < rotary) v += x[k + shift];
    }
    if (d < rotary) {
        const float partner = (shift > 0) != (inverse != 0) ? -v : v;
        if (height < 0) {
            // Axial rotation keeps both products in F32. Reproduce the
            // host frequency table's F32 power and separate reciprocal.
            const unsigned axis_width = rotary / 4, pair = d % half_dim;
            const unsigned freq = pair % axis_width;
            const float frequency = rotary == 64 ? antfly_axial_a[freq] : antfly_axial_b[freq];
            const float a = positions[(pair / axis_width) * n + t] * frequency;
            u = u * cosf(a) + partner * sinf(a);
        } else {
            const float a = antfly_grouped_phase(positions, n, t, d, rotary, theta, height, width);
            u = bf16(bf16(u) * bf16(cosf(a))) + bf16(bf16(partner) * bf16(sinf(a)));
        }
    }
    if (inverse) y[i] = bf16(u);
    else for (unsigned j = 0; j < repeat; ++j) y[first + j * n * dim] = bf16(u);
}
// tile-codegen:end reduce.rotary.grouped_bf16 family
