#include <cstdio>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <vector>
#include <string>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#define EXPORT extern "C" __declspec(dllexport)

struct PsbTables {
    int32_t n, p, ld, nnz;
    const float* ltau;
    const float* ltau_t;
    const uint32_t* o_off;
    const uint32_t* o_idx;
    const float* o_val;
    const float* wlin;
    const float* ya;
    const float* ltau_out;
    float a2, rr;
};

static void set_err(char* err, int len, const char* fmt, const char* a, const char* b, int line) {
    if (err && len > 0) {
        snprintf(err, (size_t)len, fmt, a, b, line);
    }
}

#define CK(x)                                                                                          \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            set_err(err, errlen, "%s failed: %s (line %d)", #x, cudaGetErrorString(e_), __LINE__);     \
            return 1;                                                                                  \
        }                                                                                              \
    } while (0)

__global__ void k_colsum(const float* __restrict__ bR, float* __restrict__ S, int P, int ld, int* step_counter) {
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (step_counter && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) *step_counter += 1;
    if (c >= ld) return;
    const float* base = bR + (size_t)r * P * ld + c;
    float acc = 0.0f;
    for (int p = 0; p < P; ++p) acc = __fadd_rn(acc, base[(size_t)p * ld]);
    S[(size_t)r * ld + c] = acc;
}

__global__ void k_overlap(const float* __restrict__ S, float* __restrict__ OS, const uint32_t* __restrict__ o_off,
                          const uint32_t* __restrict__ o_idx, const float* __restrict__ o_val, int n, int ld) {
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const float* s = S + (size_t)r * ld;
    float acc = 0.0f;
    for (uint32_t e = o_off[c]; e < o_off[c + 1]; ++e) acc = __fadd_rn(acc, __fmul_rn(o_val[e], s[o_idx[e]]));
    OS[(size_t)r * ld + c] = acc;
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN)) k_gemm(const float* __restrict__ A, int lda, const float* __restrict__ B, int ldb,
                                                                float* __restrict__ W, int ldw, int K, int skip, unsigned long long* skipped) {
    constexpr int NT = (BM / TM) * (BN / TN);
    constexpr int TX = BN / TN;
    __shared__ __align__(16) float As[BK][BM];
    __shared__ __align__(16) float Bs[BK][BN];
    __shared__ int nz[BK];
    const int tid = threadIdx.x;
    const int tx = tid % TX;
    const int ty = tid / TX;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    long long skipped_k = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (tid < BK) nz[tid] = 0;
        __syncthreads();
        constexpr int A4 = BM * BK / 4;
        for (int i = tid; i < A4; i += NT) {
            int row = i / (BK / 4);
            int kq = (i % (BK / 4)) * 4;
            float4 v = *reinterpret_cast<const float4*>(A + (size_t)(m0 + row) * lda + k0 + kq);
            As[kq + 0][row] = v.x;
            As[kq + 1][row] = v.y;
            As[kq + 2][row] = v.z;
            As[kq + 3][row] = v.w;
            if (v.x != 0.0f) nz[kq + 0] = 1;
            if (v.y != 0.0f) nz[kq + 1] = 1;
            if (v.z != 0.0f) nz[kq + 2] = 1;
            if (v.w != 0.0f) nz[kq + 3] = 1;
        }
        constexpr int B4 = BN * BK / 4;
        for (int i = tid; i < B4; i += NT) {
            int kr = i / (BN / 4);
            int nq = (i % (BN / 4)) * 4;
            *reinterpret_cast<float4*>(&Bs[kr][nq]) = *reinterpret_cast<const float4*>(B + (size_t)(k0 + kr) * ldb + n0 + nq);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            if (skip && !nz[k]) {
                ++skipped_k;
                continue;
            }
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM / 2; ++i) {
                a[i] = As[k][ty * (TM / 2) + i];
                a[TM / 2 + i] = As[k][BM / 2 + ty * (TM / 2) + i];
            }
#pragma unroll
            for (int j = 0; j < TN / 2; ++j) {
                b[j] = Bs[k][tx * (TN / 2) + j];
                b[TN / 2 + j] = Bs[k][BN / 2 + tx * (TN / 2) + j];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int row = (i < TM / 2) ? (ty * (TM / 2) + i) : (BM / 2 + ty * (TM / 2) + i - TM / 2);
        float* wrow = W + (size_t)(m0 + row) * ldw + n0;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int col = (j < TN / 2) ? (tx * (TN / 2) + j) : (BN / 2 + tx * (TN / 2) + j - TN / 2);
            wrow[col] = acc[i][j];
        }
    }
    if (skipped && tid == 0 && skipped_k > 0) atomicAdd(skipped, (unsigned long long)skipped_k);
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN)) k_gemm_db(const float* __restrict__ A, int lda, const float* __restrict__ B, int ldb,
                                                                   float* __restrict__ W, int ldw, int K) {
    constexpr int NT = (BM / TM) * (BN / TN);
    constexpr int TX = BN / TN;
    constexpr int A4 = BM * BK / 4, B4 = BN * BK / 4;
    constexpr int APT = (A4 + NT - 1) / NT, BPT = (B4 + NT - 1) / NT;
    __shared__ __align__(16) float As[2][BK][BM];
    __shared__ __align__(16) float Bs[2][BK][BN];
    const int tid = threadIdx.x;
    const int tx = tid % TX;
    const int ty = tid / TX;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    float4 ra[APT], rb[BPT];
    auto load = [&](int k0) {
#pragma unroll
        for (int j = 0; j < APT; ++j) {
            int i = tid + j * NT;
            if (i < A4) {
                int row = i / (BK / 4), kq = (i % (BK / 4)) * 4;
                ra[j] = *reinterpret_cast<const float4*>(A + (size_t)(m0 + row) * lda + k0 + kq);
            }
        }
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            int i = tid + j * NT;
            if (i < B4) {
                int kr = i / (BN / 4), nq = (i % (BN / 4)) * 4;
                rb[j] = *reinterpret_cast<const float4*>(B + (size_t)(k0 + kr) * ldb + n0 + nq);
            }
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int j = 0; j < APT; ++j) {
            int i = tid + j * NT;
            if (i < A4) {
                int row = i / (BK / 4), kq = (i % (BK / 4)) * 4;
                As[buf][kq + 0][row] = ra[j].x;
                As[buf][kq + 1][row] = ra[j].y;
                As[buf][kq + 2][row] = ra[j].z;
                As[buf][kq + 3][row] = ra[j].w;
            }
        }
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            int i = tid + j * NT;
            if (i < B4) {
                int kr = i / (BN / 4), nq = (i % (BN / 4)) * 4;
                *reinterpret_cast<float4*>(&Bs[buf][kr][nq]) = rb[j];
            }
        }
    };
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    load(0);
    store(0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) load(k0 + BK);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM / 2; ++i) {
                a[i] = As[buf][k][ty * (TM / 2) + i];
                a[TM / 2 + i] = As[buf][k][BM / 2 + ty * (TM / 2) + i];
            }
#pragma unroll
            for (int j = 0; j < TN / 2; ++j) {
                b[j] = Bs[buf][k][tx * (TN / 2) + j];
                b[TN / 2 + j] = Bs[buf][k][BN / 2 + tx * (TN / 2) + j];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        if (more) store(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int row = (i < TM / 2) ? (ty * (TM / 2) + i) : (BM / 2 + ty * (TM / 2) + i - TM / 2);
        float* wrow = W + (size_t)(m0 + row) * ldw + n0;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int col = (j < TN / 2) ? (tx * (TN / 2) + j) : (BN / 2 + tx * (TN / 2) + j - TN / 2);
            wrow[col] = acc[i][j];
        }
    }
}

template <int BM, int BN, int BK>
__global__ void __launch_bounds__(256) k_gemm_tc(const __half* __restrict__ A, int lda, const __half* __restrict__ Bh, const __half* __restrict__ Bl,
                                                 int ldb, float* __restrict__ W, int ldw, int K) {
    using namespace nvcuda;
    constexpr int AP = BK + 8, BP = BN + 8;
    __shared__ __align__(32) __half As[BM * AP];
    __shared__ __align__(32) __half Bhs[BK * BP];
    __shared__ __align__(32) __half Bls[BK * BP];
    const int tid = threadIdx.x;
    const int warp = tid / 32, wm = warp / 4, wn = warp % 4;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < BM * BK / 8; i += 256) {
            int row = i / (BK / 8), c8 = (i % (BK / 8)) * 8;
            *reinterpret_cast<uint4*>(&As[row * AP + c8]) = *reinterpret_cast<const uint4*>(A + (size_t)(m0 + row) * lda + k0 + c8);
        }
        for (int i = tid; i < BK * BN / 8; i += 256) {
            int kr = i / (BN / 8), c8 = (i % (BN / 8)) * 8;
            *reinterpret_cast<uint4*>(&Bhs[kr * BP + c8]) = *reinterpret_cast<const uint4*>(Bh + (size_t)(k0 + kr) * ldb + n0 + c8);
            *reinterpret_cast<uint4*>(&Bls[kr * BP + c8]) = *reinterpret_cast<const uint4*>(Bl + (size_t)(k0 + kr) * ldb + n0 + c8);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(a[i], &As[(wm * 64 + i * 16) * AP + kk], AP);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bh, bl;
                wmma::load_matrix_sync(bh, &Bhs[kk * BP + wn * 32 + j * 16], BP);
                wmma::load_matrix_sync(bl, &Bls[kk * BP + wn * 32 + j * 16], BP);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wmma::mma_sync(acc[i][j], a[i], bh, acc[i][j]);
                    wmma::mma_sync(acc[i][j], a[i], bl, acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(W + (size_t)(m0 + wm * 64 + i * 16) * ldw + n0 + wn * 32 + j * 16, acc[i][j], ldw, wmma::mem_row_major);
}

__global__ void k_split_half(const float* __restrict__ v, __half* __restrict__ hi, __half* __restrict__ lo, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float x = v[i];
    __half h = __float2half_rn(x);
    hi[i] = h;
    lo[i] = __float2half_rn(x - __half2float(h));
}

struct RowView {
    const float* C3;
    const float* E;
    const float* S;
    const float* OS;
    const float* Frow;
    const float* Grow;
    const float* bRrow;
    const float* ya;
    const float* ltau_out;
    float a2, rr, cq, e_next, e_prev;
    int p;
    bool nx, pv;
};

__device__ __forceinline__ RowView row_view(const float* C3all, const float* Eall, const float* Sall, const float* OSall, const float* W, const float* bR,
                                            const float* ya, const float* ltau_out, float a2, float rr, int row, int P, int ld, int ldw) {
    RowView q;
    const int r = row / P;
    q.p = row % P;
    q.C3 = C3all + (size_t)r * P * 3;
    q.E = Eall + (size_t)r * P;
    q.S = Sall + (size_t)r * ld;
    q.OS = OSall + (size_t)r * ld;
    q.nx = q.p + 1 < P;
    q.pv = q.p >= 1;
    q.Frow = q.nx ? W + (size_t)(row + 1) * ldw : nullptr;
    q.Grow = q.pv ? W + (size_t)(row - 1) * ldw + ld : nullptr;
    q.bRrow = bR + (size_t)row * ld;
    q.ya = ya;
    q.ltau_out = ltau_out;
    q.a2 = a2;
    q.rr = rr;
    q.cq = q.C3[3 * q.p];
    q.e_next = q.nx ? q.E[q.p + 1] : 0.0f;
    q.e_prev = q.pv ? q.E[q.p - 1] : 0.0f;
    return q;
}

__device__ __forceinline__ float ov_elem(const RowView& q, int i) {
    float acc;
    if (i == 0) {
        float vv = q.E[q.p];
        acc = __fmul_rn(q.a2, __fsub_rn(q.cq, vv));
        if (q.pv) acc = __fadd_rn(acc, q.C3[3 * (q.p - 1) + 2]);
        if (q.nx) acc = __fadd_rn(acc, __fmul_rn(q.rr, q.C3[3 * (q.p + 1) + 1]));
    } else {
        int c = i - 1;
        float vv = q.bRrow[c];
        acc = __fmul_rn(q.a2, __fsub_rn(q.cq, vv));
        acc = __fadd_rn(acc, q.OS[c]);
        acc = __fadd_rn(acc, __fmul_rn(q.ya[c], __fsub_rn(q.S[c], vv)));
        if (q.nx) {
            acc = __fadd_rn(acc, q.Frow[c]);
            acc = __fadd_rn(acc, __fmul_rn(q.ltau_out[c], q.e_next));
        }
        if (q.pv) {
            acc = __fadd_rn(acc, q.Grow[c]);
            acc = __fadd_rn(acc, __fmul_rn(q.rr, q.e_prev));
        }
    }
    return acc;
}

struct UpdArgs {
    float* x;
    float* y;
    float* bR;
    __half* bH;
    int ldh;
    float* E[2];
    float* C3[2];
    const int* step_counter;
    const float* a_sched;
    const float* W;
    const float* S;
    const float* OS;
    const float* wlin;
    const float* ya;
    const float* ltau_out;
    unsigned* active;
    int n, P, ld, ldw, steps, step, discrete, prep, exact;
    float a2, rr, c0, dt, a;
};

__device__ __forceinline__ float b_of(float x, int discrete) {
    return discrete ? (x >= 0.0f ? 1.0f : 0.0f) : __fmul_rn(__fadd_rn(1.0f, x), 0.5f);
}

__global__ void k_update(UpdArgs g) {
    extern __shared__ float sh[];
    float* bnew = sh;
    __shared__ float red[3][32];
    __shared__ unsigned on_sh;
    const int row = blockIdx.x;
    const int step = g.prep ? -1 : (g.step_counter ? *g.step_counter : g.step);
    const int cur = step & 1;
    const float* E_cur = g.E[cur];
    const float* C3_cur = g.C3[cur];
    float* E_next = g.prep ? g.E[0] : g.E[cur ^ 1];
    float* C3_next = g.prep ? g.C3[0] : g.C3[cur ^ 1];
    const int r = row / g.P;
    const int p = row % g.P;
    const int n = g.n, P = g.P, ld = g.ld, m = n + 1;
    const size_t base = (size_t)row * m;
    if (threadIdx.x == 0) on_sh = 0;
    __syncthreads();
    unsigned on = 0;
    if (g.prep) {
        for (int i = threadIdx.x; i < m; i += blockDim.x) {
            float xv = g.x[base + i];
            float b = b_of(xv, g.discrete);
            on += xv >= 0.0f;
            bnew[i] = b;
            if (i == 0) E_next[row] = b;
            else {
                g.bR[(size_t)row * ld + i - 1] = b;
                if (g.bH) g.bH[(size_t)row * g.ldh + i - 1] = __float2half_rn(b);
            }
        }
    } else {
        const float a0 = 1.0f;
        const RowView q = row_view(C3_cur, E_cur, g.S, g.OS, g.W, g.bR, g.ya, g.ltau_out, g.a2, g.rr, row, P, ld, g.ldw);
        const float a = g.step_counter ? g.a_sched[step] : g.a;
        const float ma = -__fsub_rn(a0, a);
        const float dta0 = __fmul_rn(g.dt, a0);
        for (int i = threadIdx.x; i < m; i += blockDim.x) {
            float acc = ov_elem(q, i);
            const size_t k = base + i;
            float force = __fmul_rn(0.5f, __fsub_rn(g.wlin[(size_t)p * m + i], acc));
            float xv = g.x[k];
            float yv = g.y[k];
            yv = __fadd_rn(yv, __fmul_rn(g.dt, __fadd_rn(__fmul_rn(ma, xv), __fmul_rn(g.c0, force))));
            xv = __fadd_rn(xv, __fmul_rn(dta0, yv));
            if (xv > 1.0f) {
                xv = 1.0f;
                yv = 0.0f;
            } else if (xv < -1.0f) {
                xv = -1.0f;
                yv = 0.0f;
            }
            g.x[k] = xv;
            g.y[k] = yv;
            float b = b_of(xv, g.discrete);
            on += xv >= 0.0f;
            bnew[i] = b;
            if (i == 0) E_next[row] = b;
            else {
                g.bR[(size_t)row * ld + i - 1] = b;
                if (g.bH) g.bH[(size_t)row * g.ldh + i - 1] = __float2half_rn(b);
            }
        }
    }
    atomicAdd(&on_sh, on);
    __syncthreads();
    float* C3n = C3_next + (size_t)row * 3;
    if (g.exact) {
        if (threadIdx.x == 0) {
            float nr = 0.0f;
            for (int c = 0; c < n; ++c) nr = __fadd_rn(nr, bnew[1 + c]);
            C3n[0] = __fadd_rn(bnew[0], nr);
            C3n[1] = nr;
        } else if (threadIdx.x == 32) {
            float to = 0.0f;
            for (int c = 0; c < n; ++c) to = __fadd_rn(to, __fmul_rn(g.ltau_out[c], bnew[1 + c]));
            C3n[2] = to;
        }
    } else {
        float nr = 0.0f, to = 0.0f;
        for (int c = threadIdx.x; c < n; c += blockDim.x) {
            nr += bnew[1 + c];
            to += g.ltau_out[c] * bnew[1 + c];
        }
        for (int o = 16; o > 0; o >>= 1) {
            nr += __shfl_down_sync(0xffffffffu, nr, o);
            to += __shfl_down_sync(0xffffffffu, to, o);
        }
        int w = threadIdx.x / 32, l = threadIdx.x % 32;
        if (l == 0) {
            red[0][w] = nr;
            red[1][w] = to;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float a = 0.0f, b = 0.0f;
            for (int i = 0; i < (int)(blockDim.x + 31) / 32; ++i) {
                a += red[0][i];
                b += red[1][i];
            }
            C3n[0] = bnew[0] + a;
            C3n[1] = a;
            C3n[2] = b;
        }
    }
    if (g.active && threadIdx.x == 0) {
        int slot = step + 1;
        if (slot < g.steps) atomicAdd(&g.active[(size_t)r * g.steps + slot], on_sh);
    }
}

__device__ __forceinline__ double block_sum_d(double v, double* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    int w = threadIdx.x / 32, l = threadIdx.x % 32;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    double t = 0.0;
    if (threadIdx.x == 0)
        for (int i = 0; i < (int)(blockDim.x + 31) / 32; ++i) t += red[i];
    return t;
}

__device__ __forceinline__ float block_sum_f(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    int w = threadIdx.x / 32, l = threadIdx.x % 32;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = 0.0f;
    if (threadIdx.x == 0)
        for (int i = 0; i < (int)(blockDim.x + 31) / 32; ++i) t += red[i];
    return t;
}

__global__ void k_pnorm(double* v, const double* norm2, float* bR, float* E, float* C3, const float* ltau_out, int n, int ld) {
    __shared__ float redf[32];
    const int row = blockIdx.x, m = n + 1;
    const double norm = fmax(sqrt(*norm2), 1e-300);
    float nr = 0.0f, to = 0.0f;
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        size_t k = (size_t)row * m + i;
        double vv = v[k] / norm;
        v[k] = vv;
        float f = (float)vv;
        if (i == 0) E[row] = f;
        else {
            bR[(size_t)row * ld + i - 1] = f;
            nr += f;
            to += ltau_out[i - 1] * f;
        }
    }
    float tnr = block_sum_f(nr, redf);
    float tto = block_sum_f(to, redf);
    if (threadIdx.x == 0) {
        C3[(size_t)row * 3 + 0] = E[row] + tnr;
        C3[(size_t)row * 3 + 1] = tnr;
        C3[(size_t)row * 3 + 2] = tto;
    }
}

__global__ void k_passemble(double* v, const float* bR, const float* E, const float* C3, const float* W, const float* S, const float* OS,
                            const float* ya, const float* ltau_out, float a2, float rr, int n, int P, int ld, int ldw, double sign, double shift,
                            double* lam_acc, double* norm_acc) {
    __shared__ double redd[32];
    const int row = blockIdx.x, m = n + 1;
    const RowView q = row_view(C3, E, S, OS, W, bR, ya, ltau_out, a2, rr, row, P, ld, ldw);
    double lp = 0.0, np = 0.0;
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        size_t k = (size_t)row * m + i;
        double jv = -(double)ov_elem(q, i) / 4.0;
        double vv = v[k];
        lp += vv * jv;
        double vn = sign * jv + shift * vv;
        v[k] = vn;
        np += vn * vn;
    }
    double tl = block_sum_d(lp, redd);
    double tn = block_sum_d(np, redd);
    if (threadIdx.x == 0) {
        atomicAdd(lam_acc, tl);
        atomicAdd(norm_acc, tn);
    }
}

__global__ void k_pfin(double* lam_acc, double* norm_acc, double* norm2, double* lam_hist, int* it) {
    lam_hist[*it] = *lam_acc;
    *norm2 = *norm_acc;
    *lam_acc = 0.0;
    *norm_acc = 0.0;
    *it += 1;
}

struct Ctx {
    int n, P, ld, nnz, m, nspins, ldw;
    float a2, rr;
    float* d_ltau2 = nullptr;
    uint32_t* d_o_off = nullptr;
    uint32_t* d_o_idx = nullptr;
    float* d_o_val = nullptr;
    float* d_wlin = nullptr;
    float* d_ya = nullptr;
    float* d_ltau_out = nullptr;
    int capR = 0, capSteps = 0, Mp = 0;
    float *d_x = nullptr, *d_y = nullptr, *d_bR = nullptr, *d_W = nullptr, *d_S = nullptr, *d_OS = nullptr;
    float *d_E[2] = {nullptr, nullptr}, *d_C3[2] = {nullptr, nullptr};
    unsigned* d_active = nullptr;
    unsigned long long* d_skipped = nullptr;
    int sms = 0;
    int opt_gemm = 0, opt_skip = 0, opt_exact = 1, opt_threads = 256, opt_profile = 0, opt_graph = 10;
    int* d_step = nullptr;
    float* d_a = nullptr;
    int opt_tc = 0, ldh = 0;
    __half *d_l2hi = nullptr, *d_l2lo = nullptr, *d_bH = nullptr;
    cudaEvent_t pev[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
};

static void free_run_buffers(Ctx* c) {
    cudaFree(c->d_x);
    cudaFree(c->d_y);
    cudaFree(c->d_bR);
    cudaFree(c->d_W);
    cudaFree(c->d_S);
    cudaFree(c->d_OS);
    for (int i = 0; i < 2; ++i) {
        cudaFree(c->d_E[i]);
        cudaFree(c->d_C3[i]);
        c->d_E[i] = c->d_C3[i] = nullptr;
    }
    cudaFree(c->d_active);
    cudaFree(c->d_a);
    cudaFree(c->d_bH);
    c->d_a = nullptr;
    c->d_bH = nullptr;
    c->d_x = c->d_y = c->d_bR = c->d_W = c->d_S = c->d_OS = nullptr;
    c->d_active = nullptr;
    c->capR = c->capSteps = 0;
}

EXPORT int psb_gpu_device(char* name, int len) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        if (name && len > 0) snprintf(name, (size_t)len, "no CUDA device");
        return 1;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 1;
    if (name && len > 0) snprintf(name, (size_t)len, "%s (cc %d.%d, %d SMs)", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    return 0;
}

static int upload(void** dst, const void* src, size_t bytes, char* err, int errlen) {
    CK(cudaMalloc(dst, bytes > 0 ? bytes : 4));
    if (bytes > 0) CK(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice));
    return 0;
}

EXPORT void psb_gpu_free(void* ctx) {
    Ctx* c = (Ctx*)ctx;
    if (!c) return;
    free_run_buffers(c);
    cudaFree(c->d_ltau2);
    cudaFree(c->d_o_off);
    cudaFree(c->d_o_idx);
    cudaFree(c->d_o_val);
    cudaFree(c->d_wlin);
    cudaFree(c->d_ya);
    cudaFree(c->d_ltau_out);
    cudaFree(c->d_skipped);
    cudaFree(c->d_step);
    cudaFree(c->d_l2hi);
    cudaFree(c->d_l2lo);
    if (c->ev0) cudaEventDestroy(c->ev0);
    if (c->ev1) cudaEventDestroy(c->ev1);
    for (int i = 0; i < 5; ++i)
        if (c->pev[i]) cudaEventDestroy(c->pev[i]);
    if (c->stream) cudaStreamDestroy(c->stream);
    delete c;
}

static int create_into(Ctx* c, const PsbTables* t, char* err, int errlen) {
    c->n = t->n;
    c->P = t->p;
    c->ld = t->ld;
    c->nnz = t->nnz;
    c->m = t->n + 1;
    c->nspins = t->p * (t->n + 1);
    c->ldw = ((2 * t->ld + 127) / 128) * 128;
    c->a2 = t->a2;
    c->rr = t->rr;
    CK(cudaSetDevice(0));
    CK(cudaDeviceGetAttribute(&c->sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking));
    CK(cudaEventCreate(&c->ev0));
    CK(cudaEventCreate(&c->ev1));
    for (int i = 0; i < 5; ++i) CK(cudaEventCreate(&c->pev[i]));
    std::vector<float> l2((size_t)c->ld * c->ldw, 0.0f);
    for (int s = 0; s < c->n; ++s) {
        for (int j = 0; j < c->n; ++j) {
            l2[(size_t)s * c->ldw + j] = t->ltau_t[(size_t)s * c->ld + j];
            l2[(size_t)s * c->ldw + c->ld + j] = t->ltau[(size_t)s * c->ld + j];
        }
    }
    if (upload((void**)&c->d_ltau2, l2.data(), l2.size() * 4, err, errlen)) return 1;
    if (upload((void**)&c->d_o_off, t->o_off, (size_t)(c->n + 1) * 4, err, errlen)) return 1;
    if (upload((void**)&c->d_o_idx, t->o_idx, (size_t)c->nnz * 4, err, errlen)) return 1;
    if (upload((void**)&c->d_o_val, t->o_val, (size_t)c->nnz * 4, err, errlen)) return 1;
    if (upload((void**)&c->d_wlin, t->wlin, (size_t)c->nspins * 4, err, errlen)) return 1;
    if (upload((void**)&c->d_ya, t->ya, (size_t)c->n * 4, err, errlen)) return 1;
    if (upload((void**)&c->d_ltau_out, t->ltau_out, (size_t)c->n * 4, err, errlen)) return 1;
    CK(cudaMalloc((void**)&c->d_skipped, sizeof(unsigned long long)));
    CK(cudaMalloc((void**)&c->d_step, sizeof(int)));
    c->ldh = ((c->ld + 31) / 32) * 32;
    size_t hcount = (size_t)c->ldh * c->ldw;
    CK(cudaMalloc((void**)&c->d_l2hi, hcount * 2));
    CK(cudaMalloc((void**)&c->d_l2lo, hcount * 2));
    CK(cudaMemset(c->d_l2hi, 0, hcount * 2));
    CK(cudaMemset(c->d_l2lo, 0, hcount * 2));
    size_t fcount = (size_t)c->ld * c->ldw;
    k_split_half<<<(unsigned)((fcount + 255) / 256), 256>>>(c->d_ltau2, c->d_l2hi, c->d_l2lo, fcount);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    return 0;
}

EXPORT void* psb_gpu_create(const PsbTables* t, char* err, int errlen) {
    if (!t || t->n < 1 || t->p < 1 || t->ld < t->n || t->ld % 16 != 0) {
        set_err(err, errlen, "%s%s bad tables (line %d)", "", "", __LINE__);
        return nullptr;
    }
    Ctx* c = new Ctx();
    if (create_into(c, t, err, errlen)) {
        psb_gpu_free(c);
        return nullptr;
    }
    return c;
}

EXPORT int psb_gpu_option(void* ctx, const char* name, int value) {
    Ctx* c = (Ctx*)ctx;
    if (!c || !name) return 1;
    if (!strcmp(name, "gemm")) c->opt_gemm = value;
    else if (!strcmp(name, "skip")) c->opt_skip = value;
    else if (!strcmp(name, "exact")) c->opt_exact = value;
    else if (!strcmp(name, "threads")) c->opt_threads = value;
    else if (!strcmp(name, "profile")) c->opt_profile = value;
    else if (!strcmp(name, "graph")) c->opt_graph = value;
    else if (!strcmp(name, "tc")) c->opt_tc = value;
    else return 1;
    return 0;
}

static int ensure(Ctx* c, int R, int steps, char* err, int errlen) {
    if (R <= c->capR && steps <= c->capSteps) return 0;
    free_run_buffers(c);
    int M = R * c->P;
    c->Mp = ((M + 127) / 128) * 128;
    CK(cudaMalloc((void**)&c->d_x, (size_t)R * c->nspins * 4));
    CK(cudaMalloc((void**)&c->d_y, (size_t)R * c->nspins * 4));
    CK(cudaMalloc((void**)&c->d_bR, (size_t)c->Mp * c->ld * 4));
    CK(cudaMemset(c->d_bR, 0, (size_t)c->Mp * c->ld * 4));
    CK(cudaMalloc((void**)&c->d_W, (size_t)c->Mp * c->ldw * 4));
    CK(cudaMalloc((void**)&c->d_bH, (size_t)c->Mp * c->ldh * 2));
    CK(cudaMemset(c->d_bH, 0, (size_t)c->Mp * c->ldh * 2));
    CK(cudaMalloc((void**)&c->d_S, (size_t)R * c->ld * 4));
    CK(cudaMemset(c->d_S, 0, (size_t)R * c->ld * 4));
    CK(cudaMalloc((void**)&c->d_OS, (size_t)R * c->ld * 4));
    for (int i = 0; i < 2; ++i) {
        CK(cudaMalloc((void**)&c->d_E[i], (size_t)R * c->P * 4));
        CK(cudaMalloc((void**)&c->d_C3[i], (size_t)R * c->P * 3 * 4));
    }
    CK(cudaMalloc((void**)&c->d_active, (size_t)R * steps * 4));
    CK(cudaMalloc((void**)&c->d_a, (size_t)steps * 4));
    c->capR = R;
    c->capSteps = steps;
    return 0;
}

typedef void (*GemmFn)(const float*, int, const float*, int, float*, int, int, int, unsigned long long*);

struct GemmVariant {
    int bm, bn, threads;
};

static GemmVariant variant(int v) {
    switch (v) {
        case 1: case 4: case 7: return {128, 128, 256};
        case 2: case 5: return {64, 64, 256};
        case 3: case 6: return {32, 64, 256};
        default: return {64, 64, 256};
    }
}

static int pick_gemm(Ctx* c, int M) {
    if (c->opt_gemm > 0) return c->opt_gemm;
    int n_tiles_128 = ((M + 127) / 128) * (c->ldw / 128);
    return n_tiles_128 >= 40 ? 4 : 5;
}

static void launch_gemm(Ctx* c, int v, int M, unsigned long long* skipped) {
    GemmVariant g = variant(v);
    dim3 grid(c->ldw / g.bn, (M + g.bm - 1) / g.bm);
    switch (v) {
        case 7: k_gemm_tc<128, 128, 32><<<grid, 256, 0, c->stream>>>(c->d_bH, c->ldh, c->d_l2hi, c->d_l2lo, c->ldw, c->d_W, c->ldw, c->ldh); break;
        case 1: k_gemm<128, 128, 16, 8, 8><<<grid, g.threads, 0, c->stream>>>(c->d_bR, c->ld, c->d_ltau2, c->ldw, c->d_W, c->ldw, c->ld, c->opt_skip, skipped); break;
        case 2: k_gemm<64, 64, 16, 4, 4><<<grid, g.threads, 0, c->stream>>>(c->d_bR, c->ld, c->d_ltau2, c->ldw, c->d_W, c->ldw, c->ld, c->opt_skip, skipped); break;
        case 3: k_gemm<32, 64, 16, 2, 4><<<grid, g.threads, 0, c->stream>>>(c->d_bR, c->ld, c->d_ltau2, c->ldw, c->d_W, c->ldw, c->ld, c->opt_skip, skipped); break;
        case 4: k_gemm_db<128, 128, 16, 8, 8><<<grid, g.threads, 0, c->stream>>>(c->d_bR, c->ld, c->d_ltau2, c->ldw, c->d_W, c->ldw, c->ld); break;
        case 5: k_gemm_db<64, 64, 16, 4, 4><<<grid, g.threads, 0, c->stream>>>(c->d_bR, c->ld, c->d_ltau2, c->ldw, c->d_W, c->ldw, c->ld); break;
        default: k_gemm_db<32, 64, 16, 2, 4><<<grid, g.threads, 0, c->stream>>>(c->d_bR, c->ld, c->d_ltau2, c->ldw, c->d_W, c->ldw, c->ld); break;
    }
}

EXPORT int psb_gpu_run(void* ctx, int R, int steps, float c0, float dt, const float* a_sched, int discrete, const float* x0, const float* y0,
                       float* x_out, unsigned* active_out, double* timing, char* err, int errlen) {
    auto t_all = std::chrono::high_resolution_clock::now();
    Ctx* c = (Ctx*)ctx;
    if (!c || R < 1 || steps < 0 || !x0 || !y0 || !x_out || (steps > 0 && !a_sched)) {
        set_err(err, errlen, "%s%s bad run arguments (line %d)", "", "", __LINE__);
        return 1;
    }
    if (ensure(c, R, steps > 0 ? steps : 1, err, errlen)) return 1;
    const size_t st = (size_t)R * c->nspins;
    CK(cudaMemcpyAsync(c->d_x, x0, st * 4, cudaMemcpyHostToDevice, c->stream));
    CK(cudaMemcpyAsync(c->d_y, y0, st * 4, cudaMemcpyHostToDevice, c->stream));
    CK(cudaMemsetAsync(c->d_active, 0, (size_t)R * (steps > 0 ? steps : 1) * 4, c->stream));
    CK(cudaMemsetAsync(c->d_skipped, 0, sizeof(unsigned long long), c->stream));
    CK(cudaStreamSynchronize(c->stream));
    auto t_up = std::chrono::high_resolution_clock::now();
    const int M = R * c->P;
    const bool tc = c->opt_tc && discrete;
    const int gv = tc ? 7 : pick_gemm(c, M);
    UpdArgs u;
    memset(&u, 0, sizeof(u));
    u.x = c->d_x;
    u.y = c->d_y;
    u.bR = c->d_bR;
    u.bH = tc ? c->d_bH : nullptr;
    u.ldh = c->ldh;
    u.W = c->d_W;
    u.S = c->d_S;
    u.OS = c->d_OS;
    u.wlin = c->d_wlin;
    u.ya = c->d_ya;
    u.ltau_out = c->d_ltau_out;
    u.active = steps > 0 ? c->d_active : nullptr;
    u.n = c->n;
    u.P = c->P;
    u.ld = c->ld;
    u.ldw = c->ldw;
    u.steps = steps;
    u.discrete = discrete;
    u.exact = c->opt_exact;
    u.a2 = c->a2;
    u.rr = c->rr;
    u.c0 = c0;
    u.dt = dt;
    const int thr = c->opt_threads;
    const size_t shm = (size_t)c->m * 4;
    CK(cudaEventRecord(c->ev0, c->stream));
    u.E[0] = c->d_E[0];
    u.E[1] = c->d_E[1];
    u.C3[0] = c->d_C3[0];
    u.C3[1] = c->d_C3[1];
    const int K = (c->opt_graph > 0 && !c->opt_profile) ? c->opt_graph : 0;
    if (K > 0 && steps > 0) {
        CK(cudaMemcpyAsync(c->d_a, a_sched, (size_t)steps * 4, cudaMemcpyHostToDevice, c->stream));
        int minus1 = -1;
        CK(cudaMemcpyAsync(c->d_step, &minus1, sizeof(int), cudaMemcpyHostToDevice, c->stream));
        u.step_counter = c->d_step;
        u.a_sched = c->d_a;
    }
    int* counter = K > 0 ? c->d_step : nullptr;
    u.prep = 1;
    k_update<<<M, thr, shm, c->stream>>>(u);
    CK(cudaGetLastError());
    u.prep = 0;
    dim3 gcol((c->ld + 127) / 128, R), gov((c->n + 127) / 128, R);
    double prof[4] = {0, 0, 0, 0};
    const bool profile = c->opt_profile != 0;
    auto one_step = [&](int step) {
        if (profile) cudaEventRecord(c->pev[0], c->stream);
        k_colsum<<<gcol, 128, 0, c->stream>>>(c->d_bR, c->d_S, c->P, c->ld, counter);
        if (profile) cudaEventRecord(c->pev[1], c->stream);
        k_overlap<<<gov, 128, 0, c->stream>>>(c->d_S, c->d_OS, c->d_o_off, c->d_o_idx, c->d_o_val, c->n, c->ld);
        if (profile) cudaEventRecord(c->pev[2], c->stream);
        launch_gemm(c, gv, M, c->d_skipped);
        if (profile) cudaEventRecord(c->pev[3], c->stream);
        u.step = step;
        u.a = step < steps ? a_sched[step] : 0.0f;
        k_update<<<M, thr, shm, c->stream>>>(u);
    };
    int done = 0;
    cudaGraphExec_t gexec = nullptr;
    if (K > 0 && steps >= K) {
        cudaGraph_t graph = nullptr;
        CK(cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < K; ++i) one_step(i);
        CK(cudaStreamEndCapture(c->stream, &graph));
        CK(cudaGraphInstantiate(&gexec, graph, 0));
        CK(cudaGraphDestroy(graph));
        for (; done + K <= steps; done += K) CK(cudaGraphLaunch(gexec, c->stream));
    }
    for (int step = done; step < steps; ++step) {
        one_step(step);
        if (step == 0) CK(cudaGetLastError());
        if (profile) {
            CK(cudaEventRecord(c->pev[4], c->stream));
            CK(cudaEventSynchronize(c->pev[4]));
            for (int i = 0; i < 4; ++i) {
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, c->pev[i], c->pev[i + 1]));
                prof[i] += ms / 1000.0;
            }
        }
    }
    if (gexec) CK(cudaGraphExecDestroy(gexec));
    CK(cudaGetLastError());
    CK(cudaEventRecord(c->ev1, c->stream));
    CK(cudaStreamSynchronize(c->stream));
    float kms = 0.0f;
    CK(cudaEventElapsedTime(&kms, c->ev0, c->ev1));
    auto t_k = std::chrono::high_resolution_clock::now();
    CK(cudaMemcpy(x_out, c->d_x, st * 4, cudaMemcpyDeviceToHost));
    if (active_out && steps > 0) CK(cudaMemcpy(active_out, c->d_active, (size_t)R * steps * 4, cudaMemcpyDeviceToHost));
    unsigned long long skipped = 0;
    CK(cudaMemcpy(&skipped, c->d_skipped, sizeof(skipped), cudaMemcpyDeviceToHost));
    auto t_end = std::chrono::high_resolution_clock::now();
    if (timing) {
        GemmVariant g = variant(gv);
        double k_total = (double)steps * ((M + g.bm - 1) / g.bm) * (c->ldw / g.bn) * c->ld;
        timing[0] = std::chrono::duration<double>(t_end - t_all).count();
        timing[1] = std::chrono::duration<double>(t_up - t_all).count();
        timing[2] = kms / 1000.0;
        timing[3] = std::chrono::duration<double>(t_end - t_k).count();
        timing[4] = gv;
        timing[5] = k_total > 0 ? (double)skipped / k_total : 0.0;
        for (int i = 0; i < 4; ++i) timing[6 + i] = prof[i];
    }
    return 0;
}

EXPORT int psb_gpu_spectrum(void* ctx, int iters, double early_tol, double shift, double* lam_out, int* iters_out, double* secs, char* err, int errlen) {
    auto t0 = std::chrono::high_resolution_clock::now();
    Ctx* c = (Ctx*)ctx;
    if (!c || iters < 1 || !lam_out || !iters_out) {
        set_err(err, errlen, "%s%s bad spectrum arguments (line %d)", "", "", __LINE__);
        return 1;
    }
    if (ensure(c, 1, 1, err, errlen)) return 1;
    const int ns = c->nspins, P = c->P;
    const int CH = 25;
    double *d_v = nullptr, *d_acc = nullptr, *d_hist = nullptr;
    int* d_it = nullptr;
    CK(cudaMalloc((void**)&d_v, (size_t)ns * 8));
    CK(cudaMalloc((void**)&d_acc, 3 * 8));
    CK(cudaMalloc((void**)&d_hist, (size_t)(iters + CH) * 8));
    CK(cudaMalloc((void**)&d_it, sizeof(int)));
    std::vector<double> v0(ns), hist(iters + CH);
    double n2 = 0.0;
    for (int i = 0; i < ns; ++i) {
        unsigned long long h = (unsigned long long)i * 2654435761ull;
        v0[i] = ((h >> 7) & 1ull) == 0 ? 1.0 : -0.7;
        n2 += v0[i] * v0[i];
    }
    const int gv = pick_gemm(c, P);
    dim3 gcol((c->ld + 127) / 128, 1), gov((c->n + 127) / 128, 1);
    const int thr = 256;
    int rc = 0;
    for (int si = 0; si < 2 && rc == 0; ++si) {
        const double sign = si == 0 ? 1.0 : -1.0;
        double acc0[3] = {0.0, 0.0, n2};
        int zero = 0;
        CK(cudaMemcpy(d_v, v0.data(), (size_t)ns * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_acc, acc0, 3 * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_it, &zero, sizeof(int), cudaMemcpyHostToDevice));
        auto one = [&]() {
            k_pnorm<<<P, thr, 0, c->stream>>>(d_v, d_acc + 2, c->d_bR, c->d_E[0], c->d_C3[0], c->d_ltau_out, c->n, c->ld);
            k_colsum<<<gcol, 128, 0, c->stream>>>(c->d_bR, c->d_S, P, c->ld, nullptr);
            k_overlap<<<gov, 128, 0, c->stream>>>(c->d_S, c->d_OS, c->d_o_off, c->d_o_idx, c->d_o_val, c->n, c->ld);
            int skip = c->opt_skip;
            c->opt_skip = 0;
            launch_gemm(c, gv, P, nullptr);
            c->opt_skip = skip;
            k_passemble<<<P, thr, 0, c->stream>>>(d_v, c->d_bR, c->d_E[0], c->d_C3[0], c->d_W, c->d_S, c->d_OS, c->d_ya, c->d_ltau_out, c->a2, c->rr,
                                                  c->n, P, c->ld, c->ldw, sign, shift, d_acc, d_acc + 1);
            k_pfin<<<1, 1, 0, c->stream>>>(d_acc, d_acc + 1, d_acc + 2, d_hist, d_it);
        };
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CK(cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < CH; ++i) one();
        CK(cudaStreamEndCapture(c->stream, &graph));
        CK(cudaGraphInstantiate(&gexec, graph, 0));
        CK(cudaGraphDestroy(graph));
        int done = 0, used = iters;
        double lam = 0.0, prev = 0.0, prev_d = 0.0;
        bool has_prev = false, has_pd = false, stop = false;
        int calm = 0;
        while (done < iters && !stop) {
            CK(cudaGraphLaunch(gexec, c->stream));
            CK(cudaMemcpyAsync(hist.data() + done, d_hist + done, CH * 8, cudaMemcpyDeviceToHost, c->stream));
            CK(cudaStreamSynchronize(c->stream));
            int upto = done + CH < iters ? done + CH : iters;
            for (int j = done; j < upto; ++j) {
                lam = hist[j];
                if (early_tol > 0.0) {
                    if (has_prev) {
                        double d = fabs(lam - prev);
                        double est = (has_pd && prev_d > 0.0 && d < prev_d) ? d * (d / prev_d) / (1.0 - d / prev_d) : INFINITY;
                        if (d == 0.0 || est <= early_tol * fabs(lam)) calm += 1;
                        else calm = 0;
                        prev_d = d;
                        has_pd = true;
                        if (calm >= 3) {
                            used = j + 1;
                            stop = true;
                            break;
                        }
                    }
                    prev = lam;
                    has_prev = true;
                }
            }
            done = upto;
        }
        if (!stop) used = iters;
        CK(cudaGraphExecDestroy(gexec));
        CK(cudaGetLastError());
        lam_out[si] = lam;
        iters_out[si] = used;
    }
    cudaFree(d_v);
    cudaFree(d_acc);
    cudaFree(d_hist);
    cudaFree(d_it);
    if (secs) *secs = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    return rc;
}
