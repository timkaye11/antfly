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
// tile-codegen:end attention.hsd_bf16_vjp family
