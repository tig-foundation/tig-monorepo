#include <cuda_fp16.h>
#include <float.h>
#include <math_constants.h>
#include <mma.h>

using namespace nvcuda;

#define SW_DIMS 250
#define SW_DPAD 256

__device__ __forceinline__ unsigned daripal_pack2(float a, float b) {
    return (unsigned)__half_as_ushort(__float2half(a)) | ((unsigned)__half_as_ushort(__float2half(b)) << 16);
}

#define SW_PT 16
#define SW_CHUNK 6144
#define SW_PREFIX 1
#define SW_SUFFIX 2
#define SW_TRACE 3

__device__ __forceinline__ int daripal_band_offset(int rows, int chunk, int phase) {
    const int code = phase - SW_TRACE;
    const int step = (code & 1) ? ((code >> 1) % 21) : ((code >> 1) / 21);
    return rows + step * ((rows + SW_CHUNK - 1) / SW_CHUNK) + chunk;
}

extern "C" __global__ void __launch_bounds__(256) daripal_pack_tiles(
    const float* __restrict__ q_src,
    const float* __restrict__ db_src,
    unsigned short* __restrict__ q_dst,
    unsigned short* __restrict__ db_dst,
    int nq,
    int nq_pad,
    int ndb,
    int ndb_pad,
    int qblocks
) {
    __shared__ __align__(16) float tile[SW_PT * SW_DIMS];
    __shared__ unsigned hl[SW_PT];
    const int t = (int)threadIdx.x;

    if ((int)blockIdx.x < qblocks) {
        const int lane = t & 31;
        const int kt = lane >> 1;
        const int off = (lane & 1) * 8;
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(q_dst);
        for (int row = (int)blockIdx.x * 8 + (t >> 5); row < nq_pad; row += qblocks * 8) {
            float v[8];
            if (row >= nq) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) v[c] = 0.0f;
            } else {
                const float2* __restrict__ s2 = reinterpret_cast<const float2*>(q_src + (long long)row * SW_DIMS) + lane * 4;
                float2 p0 = s2[0];
                float2 p1 = make_float2(0.0f, 0.0f), p2 = p1, p3 = p1;
                if (lane < 31) { p1 = s2[1]; p2 = s2[2]; p3 = s2[3]; }
                v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
                v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
                float sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) sum = fmaf(v[c], v[c], sum);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                float half_norm = 0.5f * sum;
                half hi = __float2half(half_norm);
                half lo = __float2half(half_norm - __half2float(hi));
                if (lane == 31) { v[2] = -1.0f; v[3] = -1.0f; v[4] = __half2float(hi); v[5] = __half2float(lo); v[6] = 0.0f; v[7] = 0.0f; }
            }
            long long idx4 = (long long)(row / 32) * (32 * SW_DPAD / 8) + (long long)kt * 64 + (long long)(row % 32) * 2 + (off >> 3);
            uint4 pk;
            pk.x = daripal_pack2(v[0], v[1]);
            pk.y = daripal_pack2(v[2], v[3]);
            pk.z = daripal_pack2(v[4], v[5]);
            pk.w = daripal_pack2(v[6], v[7]);
            dst4[idx4] = pk;
        }
        return;
    }

    const int ntiles = ndb_pad / SW_PT;
    const int nblk = (int)gridDim.x - qblocks;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 r0 = z4, r1 = z4, r2 = z4, r3 = z4;
    auto fetch = [&](int tl) {
        r0 = z4; r1 = z4; r2 = z4; r3 = z4;
        if (tl < ntiles && tl * SW_PT + SW_PT <= ndb) {
            const uint4* __restrict__ src = reinterpret_cast<const uint4*>(db_src + (long long)tl * SW_PT * SW_DIMS);
            r0 = src[t]; r1 = src[t + 256]; r2 = src[t + 512];
            if (t < SW_PT * SW_DIMS / 4 - 768) r3 = src[t + 768];
        }
    };
    int tl = (int)blockIdx.x - qblocks;
    fetch(tl);
    for (; tl < ntiles; tl += nblk) {
        const int row0 = tl * SW_PT;
        const int nreal = min(SW_PT, ndb - row0);
        if (nreal == SW_PT) {
            uint4* sm = reinterpret_cast<uint4*>(tile);
            sm[t] = r0; sm[t + 256] = r1; sm[t + 512] = r2;
            if (t < SW_PT * SW_DIMS / 4 - 768) sm[t + 768] = r3;
        } else if (nreal > 0) {
            const float* __restrict__ src = db_src + (long long)row0 * SW_DIMS;
            for (int e = t; e < nreal * SW_DIMS; e += 256) tile[e] = src[e];
        }
        fetch(tl + nblk);
        __syncthreads();
        {
            const int r = t >> 4, j = t & 15;
            float a = 0.0f, b = 0.0f;
            if (r < nreal) {
                const float* __restrict__ x = tile + r * SW_DIMS;
                #pragma unroll
                for (int c = 0; c < 8; ++c) { float v = x[8 * j + c]; a = fmaf(v, v, a); }
                if (j < 15) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) { float v = x[8 * (j + 16) + c]; b = fmaf(v, v, b); }
                } else {
                    float v0 = x[248], v1 = x[249];
                    b = fmaf(v0, v0, b);
                    b = fmaf(v1, v1, b);
                }
            }
            float sum = a + b;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (j == 0) {
                float half_norm = 0.5f * sum;
                half hi = __float2half(half_norm);
                half lo = __float2half(half_norm - __half2float(hi));
                hl[r] = (unsigned)__half_as_ushort(hi) | ((unsigned)__half_as_ushort(lo) << 16);
            }
        }
        __syncthreads();
        uint4* __restrict__ out = reinterpret_cast<uint4*>(db_dst) + (long long)tl * (SW_PT * SW_DPAD / 8);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int u = t + 256 * k;
            const int kt = u >> 5, r = (u >> 1) & 15, h = u & 1;
            uint4 pk;
            if (r < nreal) {
                const float* __restrict__ x = tile + r * SW_DIMS + kt * 16 + h * 8;
                if (kt < 15 || h == 0) {
                    pk.x = daripal_pack2(x[0], x[1]);
                    pk.y = daripal_pack2(x[2], x[3]);
                    pk.z = daripal_pack2(x[4], x[5]);
                    pk.w = daripal_pack2(x[6], x[7]);
                } else {
                    pk.x = daripal_pack2(x[0], x[1]);
                    pk.y = hl[r];
                    pk.z = daripal_pack2(-1.0f, -1.0f);
                    pk.w = 0u;
                }
            } else {
                pk = z4;
                if (kt == 15 && h == 1) pk.y = daripal_pack2(30000.0f, 0.0f);
            }
            out[u] = pk;
        }
        __syncthreads();
    }
}

template<bool Indexed>
__device__ __forceinline__ void daripal_pack_fold_impl(
    const float* __restrict__ q_src,
    const float* __restrict__ db_src,
    unsigned short* __restrict__ q_dst,
    unsigned short* __restrict__ db_dst,
    int nq,
    int nq_pad,
    int ndb,
    int ndb_pad,
    const int* original, int phase
) {
    const int lane = (int)(threadIdx.x & 31);
    const int warps_total = (int)((gridDim.x * blockDim.x) >> 5);
    const int total_rows = nq_pad + ndb_pad;
    const int kt = lane >> 1;
    const int off = (lane & 1) * 8;

    for (int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5); gw < total_rows; gw += warps_total) {
        const bool is_query = gw < nq_pad;
        const int row = is_query ? gw : gw - nq_pad;
        const int QT = is_query ? 32 : 16;
        const int rows = is_query ? nq : ndb;
        const float* __restrict__ src = is_query ? q_src : db_src;
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(is_query ? q_dst : db_dst);

        int slot = row;
        bool padded = row >= rows;
        if (!is_query && phase != 0) {
            const int chunk = row / SW_CHUNK;
            const int start = chunk * SW_CHUNK;
            const int low = original[phase >= SW_TRACE ? daripal_band_offset(ndb, chunk, phase) : ndb + chunk];
            const int end = phase >= SW_TRACE ? original[daripal_band_offset(ndb, chunk, phase + 1)] : min(SW_CHUNK, ndb - start);
            const int count = phase == SW_PREFIX ? low : end - low;
            if (row - start >= ((count + 63) & ~63)) continue;
            padded = row - start >= count;
            if (phase >= SW_SUFFIX) slot += low;
        }
        float v[8];
        if (padded) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) v[c] = 0.0f;
            if (!is_query && lane == 31) v[2] = 30000.0f;
        } else {
            const float2* __restrict__ s2 = reinterpret_cast<const float2*>(src + (long long)((Indexed && !is_query) ? original[slot] : row) * SW_DIMS) + lane * 4;
            float2 p0 = s2[0];
            float2 p1 = make_float2(0.0f, 0.0f), p2 = p1, p3 = p1;
            if (lane < 31) { p1 = s2[1]; p2 = s2[2]; p3 = s2[3]; }
            v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
            v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) sum = fmaf(v[c], v[c], sum);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            float half_norm = 0.5f * sum;
            half hi = __float2half(half_norm);
            half lo = __float2half(half_norm - __half2float(hi));
            if (lane == 31) {
                if (is_query) { v[2] = -1.0f; v[3] = -1.0f; v[4] = __half2float(hi); v[5] = __half2float(lo); }
                else          { v[2] = __half2float(hi); v[3] = __half2float(lo); v[4] = -1.0f; v[5] = -1.0f; }
                v[6] = 0.0f; v[7] = 0.0f;
            }
        }

        long long idx4 = (long long)(row / QT) * (QT * SW_DPAD / 8)
                       + (long long)kt * (QT * 2)
                       + (long long)(row % QT) * 2
                       + (off >> 3);
        uint4 pk;
        pk.x = daripal_pack2(v[0], v[1]);
        pk.y = daripal_pack2(v[2], v[3]);
        pk.z = daripal_pack2(v[4], v[5]);
        pk.w = daripal_pack2(v[6], v[7]);
        dst4[idx4] = pk;
    }
}

extern "C" __global__ void __launch_bounds__(256) daripal_pack_fold_selected(
    const float* __restrict__ q_src,
    const float* __restrict__ db_src,
    unsigned short* __restrict__ q_dst,
    unsigned short* __restrict__ db_dst,
    int nq,
    int nq_pad,
    int ndb,
    int ndb_pad,
    const int* original, int phase
) {
    daripal_pack_fold_impl<true>(q_src, db_src, q_dst, db_dst, nq, nq_pad, ndb, ndb_pad, original, phase);
}
__device__ __forceinline__ float daripal_exact_d2(
    const float* __restrict__ x, const float qs[8], int lane
) {
    float d = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int k = lane * 8 + c;
        if (k < SW_DIMS) {
            float df = qs[c] - x[k];
            d = fmaf(df, df, d);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    return d;
}

__device__ __forceinline__ void daripal_exact_d2_x4(
    const float* __restrict__ dbv, int j, const float qs[8], int lane, float d[4]
) {
    float2 p[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float2* __restrict__ s2 = reinterpret_cast<const float2*>(dbv + (long long)(j + r) * SW_DIMS) + lane * 4;
        p[r][0] = s2[0];
        p[r][1] = make_float2(0.0f, 0.0f); p[r][2] = p[r][1]; p[r][3] = p[r][1];
        if (lane < 31) { p[r][1] = s2[1]; p[r][2] = s2[2]; p[r][3] = s2[3]; }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int k = lane * 8 + 2 * c;
            if (k < SW_DIMS) {
                float df = qs[2 * c] - p[r][c].x;
                acc = fmaf(df, df, acc);
                float dg = qs[2 * c + 1] - p[r][c].y;
                acc = fmaf(dg, dg, acc);
            }
        }
        d[r] = acc;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) d[r] += __shfl_xor_sync(0xffffffffu, d[r], o);
    }
}

__device__ __forceinline__ void daripal_take_min(float d, int idx, float& best, int& best_idx) {
    if (d < best || (d == best && idx < best_idx)) {
        best = d;
        best_idx = idx;
    }
}


typedef wmma::fragment<wmma::matrix_a, 32, 8, 16, half, wmma::row_major> daripal_fa;
typedef wmma::fragment<wmma::matrix_b, 32, 8, 16, half, wmma::col_major> daripal_fb;
typedef wmma::fragment<wmma::accumulator, 32, 8, 16, half> daripal_fc;

static_assert(daripal_fb::num_elements == 16, "daripal expects sixteen half values in a B fragment");

template <int LD, int K, int N>
__device__ __forceinline__ void daripal_mma_one(
    daripal_fc (&acc)[4], const daripal_fa (&a)[16], unsigned shared_base) {
    daripal_fb b;
    unsigned* values = reinterpret_cast<unsigned*>(b.x);
    asm volatile("wmma.load.b.sync.aligned.col.m32n8k16.shared.f16 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8+%10], %9;"
        : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3]),
          "=r"(values[4]), "=r"(values[5]), "=r"(values[6]), "=r"(values[7])
        : "r"(shared_base), "r"(LD), "n"((K * 32 + N * 8) * LD * 2) : "memory");
    wmma::mma_sync(acc[N], a[K], b, acc[N]);
}

template <int LD, int K> struct daripal_mma_steps {
    __device__ __forceinline__ static void run(
        daripal_fc (&acc)[4], const daripal_fa (&a)[16], unsigned shared_base) {
        daripal_mma_one<LD, K, 0>(acc, a, shared_base);
        daripal_mma_one<LD, K, 1>(acc, a, shared_base);
        daripal_mma_one<LD, K, 2>(acc, a, shared_base);
        daripal_mma_one<LD, K, 3>(acc, a, shared_base);
        daripal_mma_steps<LD, K + 1>::run(acc, a, shared_base);
    }
};

template <int LD> struct daripal_mma_steps<LD, 16> {
    __device__ __forceinline__ static void run(
        daripal_fc (&)[4], const daripal_fa (&)[16], unsigned) {}
};

#define SW_NEG2 0xFC00FC00u
#define SW_WARPS 8

__device__ __forceinline__ unsigned& daripal_pair(daripal_fc& f, int j) { return reinterpret_cast<unsigned*>(f.x)[j]; }

__device__ __forceinline__ unsigned daripal_gt2(unsigned a, unsigned b) {
    unsigned m;
    asm("set.gt.u32.f16x2 %0, %1, %2;" : "=r"(m) : "r"(a), "r"(b));
    return m;
}

__device__ __forceinline__ unsigned daripal_sel(unsigned m, unsigned a, unsigned b) { return (a & m) | (b & ~m); }

__device__ __forceinline__ void daripal_top2(unsigned v, unsigned idx, unsigned& s1, unsigned& s2, unsigned& i1) {
    unsigned m = daripal_gt2(v, s1);
    unsigned t = daripal_sel(m, s1, v);
    s1 = daripal_sel(m, v, s1);
    i1 = daripal_sel(m, idx, i1);
    unsigned m2 = daripal_gt2(t, s2);
    s2 = daripal_sel(m2, t, s2);
}

template <int LD, bool Dynamic = false>
__device__ __forceinline__ void daripal_scan_body(
    const unsigned short* __restrict__ q_u16, const unsigned short* __restrict__ db_u16,
    unsigned* __restrict__ out_scores, int* __restrict__ out_i1,
    int database_size, int query_stride, int chunk_db, int nqb, int nchunks, int bank_depth,
    const int* original, int phase) {
    constexpr int NT = 32, KT = 16, THREADS = 256;
    constexpr int GROUP_HALVES = NT * KT * LD;
    constexpr int PER_T = NT * 32 / THREADS;
    const half* __restrict__ q_half = reinterpret_cast<const half*>(q_u16);
    const half* __restrict__ db_half = reinterpret_cast<const half*>(db_u16);

    extern __shared__ __align__(32) int4 daripal_dyn[];
    half* bufs = reinterpret_cast<half*>(daripal_dyn);

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    half* ms0 = bufs + warp * 768;
    half* ms1 = ms0 + 256;
    unsigned short* ms2 = reinterpret_cast<unsigned short*>(ms0 + 512);
    for (int e = lane; e < 256; e += 32) ms0[e] = __int2half_rn(e & 7);
    __syncwarp();
    unsigned cp[4];
    {
        daripal_fc cf;
        wmma::load_matrix_sync(cf, ms0, 8, wmma::mem_row_major);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            cp[j] = (unsigned)__half2int_rn(cf.x[2 * j]) | ((unsigned)__half2int_rn(cf.x[2 * j + 1]) << 16);
    }

    int soff[PER_T];
    #pragma unroll
    for (int i = 0; i < PER_T; ++i) {
        int gi = tid + i * THREADS;
        int r = (gi >> 9) * 16 + ((gi & 31) >> 1);
        int kt = (gi & 511) >> 5;
        soff[i] = (kt * NT + r) * (LD / 8) + (gi & 1);
    }

    const int total = nqb * nchunks;
    for (int item = (int)blockIdx.x; item < total; item += (int)gridDim.x) {
        const int qb = item % nqb;
        const int chunk = item / nqb;
        const int chunk_start = chunk * chunk_db;
        const int total_rows = min(database_size - chunk_start, chunk_db);
        const int low = phase == 0 ? 0 : original[phase >= SW_TRACE ? daripal_band_offset(database_size, chunk, phase) : database_size + chunk];
        const int end = phase >= SW_TRACE ? original[daripal_band_offset(database_size, chunk, phase + 1)] : total_rows;
        const int chunk_len = phase == SW_PREFIX ? low : end - low;
        const int q_tile = qb * SW_WARPS + warp;
        const bool active = q_tile * 32 < query_stride;

        if (chunk_len == 0) {
            if ((phase == SW_PREFIX || (phase >= SW_TRACE && low == 0)) && active) {
                const int o = chunk * query_stride + q_tile * 32 + lane;
                out_scores[o] = SW_NEG2;
                out_i1[o] = 0x7fffffff;
            }
            continue;
        }
        daripal_fa a[KT];
        if (active) {
            const half* __restrict__ qt = q_half + (long long)q_tile * (32 * SW_DPAD);
            #pragma unroll
            for (int k = 0; k < KT; ++k) wmma::load_matrix_sync(a[k], qt + k * (32 * 16), 16);
        } else {
            #pragma unroll
            for (int k = 0; k < KT; ++k) wmma::fill_fragment(a[k], __float2half(0.0f));
        }

        unsigned s1[4], s2[4], i1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { s1[j] = SW_NEG2; s2[j] = SW_NEG2; i1[j] = 0u; }

        const int ng = ((chunk_len + NT - 1) / NT + 1) & ~1;
        const int4* __restrict__ gsrc = reinterpret_cast<const int4*>(db_half + (long long)chunk_start * SW_DPAD);

        int4 pre[PER_T];
        auto load_group = [&](int g) {
            const int4* __restrict__ src = gsrc + (long long)min(g, ng - 1) * (NT * 32);
            #pragma unroll
            for (int i = 0; i < PER_T; ++i) pre[i] = src[tid + i * THREADS];
        };
        auto store_group = [&](half* buf) {
            int4* dst = reinterpret_cast<int4*>(buf);
            #pragma unroll
            for (int i = 0; i < PER_T; ++i) dst[soff[i]] = pre[i];
        };

        daripal_fc accA[4], accB[4];
        auto mma = [&](daripal_fc (&acc)[4], const half* __restrict__ dbs) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) wmma::fill_fragment(acc[n], __float2half(0.0f));
            if (Dynamic) {
                const unsigned shared_base = static_cast<unsigned>(__cvta_generic_to_shared(dbs));
                daripal_mma_steps<LD, 0>::run(acc, a, shared_base);
            } else {
                #pragma unroll
                for (int k = 0; k < KT; ++k) {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        daripal_fb b;
                        wmma::load_matrix_sync(b, dbs + (k * NT + n * 8) * LD, LD);
                        wmma::mma_sync(acc[n], a[k], b, acc[n]);
                    }
                }
            }
        };
        auto epi = [&](daripal_fc (&acc)[4], int g) {
            const unsigned base = (unsigned)(g * 32) * 0x10001u;
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    daripal_top2(daripal_pair(acc[n], j), base + (unsigned)(n * 8) * 0x10001u + cp[j], s1[j], s2[j], i1[j]);
        };

        #pragma unroll
        for (int n = 0; n < 4; ++n) wmma::fill_fragment(accB[n], __ushort_as_half((unsigned short)0xFC00));

        half* b0 = bufs;
        half* b1 = bufs + GROUP_HALVES;
        if (Dynamic) {
            const int depth = min(bank_depth, ng);
            half* read = bufs;
            half* write = bufs + depth * GROUP_HALVES;
            __syncthreads();
            for (int i = 0; i < depth; ++i) {
                load_group(i);
                store_group(read + i * GROUP_HALVES);
            }
            __syncthreads();
            int offset = 0;
            auto step = [&](int group, daripal_fc (&acc)[4], daripal_fc (&previous)[4]) {
                const int next = group + depth;
                if (next < ng) load_group(next);
                mma(acc, read + offset * GROUP_HALVES);
                epi(previous, group - 1);
                if (next < ng) store_group(write + offset * GROUP_HALVES);
                if (++offset == depth) {
                    __syncthreads();
                    half* tmp = read;
                    read = write;
                    write = tmp;
                    offset = 0;
                }
            };
            for (int g = 0; g < ng; g += 2) {
                step(g, accA, accB);
                step(g + 1, accB, accA);
            }
            if (offset != 0) __syncthreads();
        } else {
            half* b2 = bufs + 2 * GROUP_HALVES;
            half* b3 = bufs + 3 * GROUP_HALVES;
            auto pair = [&](int g, half* ra, half* rb, half* wa, half* wb) {
                load_group(g + 2);
                mma(accA, ra);
                epi(accB, g - 1);
                store_group(wa);
                load_group(g + 3);
                mma(accB, rb);
                epi(accA, g);
                store_group(wb);
                __syncthreads();
            };

            __syncthreads();
            load_group(0);
            store_group(b0);
            load_group(1);
            store_group(b1);
            __syncthreads();
            int g = 0;
            for (; g + 4 <= ng; g += 4) {
                pair(g, b0, b1, b2, b3);
                pair(g + 2, b2, b3, b0, b1);
            }
            if (g < ng) pair(g, b0, b1, b2, b3);
        }
        epi(accB, ng - 1);

        if (active) {
            daripal_fc f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) daripal_pair(f, j) = s1[j];
            wmma::store_matrix_sync(ms0, f, 8, wmma::mem_row_major);
            #pragma unroll
            for (int j = 0; j < 4; ++j) daripal_pair(f, j) = s2[j];
            wmma::store_matrix_sync(ms1, f, 8, wmma::mem_row_major);
            #pragma unroll
            for (int j = 0; j < 4; ++j) daripal_pair(f, j) = i1[j];
            wmma::store_matrix_sync(reinterpret_cast<half*>(ms2), f, 8, wmma::mem_row_major);
            __syncwarp();
            float b1 = -FLT_MAX, b2 = -FLT_MAX;
            int bi = 0x7fffffff;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float v1 = __half2float(ms0[lane * 8 + c]);
                float v2 = __half2float(ms1[lane * 8 + c]);
                int ix = (int)ms2[lane * 8 + c];
                b2 = fmaxf(b2, v2);
                bool better = v1 > b1 || (v1 == b1 && ix < bi);
                b2 = fmaxf(b2, better ? b1 : v1);
                b1 = better ? v1 : b1;
                bi = better ? ix : bi;
            }
            long long o = (long long)chunk * query_stride + (long long)q_tile * 32 + lane;
            int index = chunk_start + bi;
            if (phase != 0) {
                index = bi < chunk_len ? original[index + (phase >= SW_SUFFIX ? low : 0)] : 0x7fffffff;
                if (chunk_len == 1) b2 = -CUDART_INF_F;
            }
            if (phase >= SW_SUFFIX && low > 0) {
                const unsigned previous = out_scores[o];
                const float first = __half2float(__ushort_as_half((unsigned short)previous));
                const float second = __half2float(__ushort_as_half((unsigned short)(previous >> 16)));
                const int prior = out_i1[o];
                if (first > b1 || (first == b1 && prior < index)) {
                    b2 = fmaxf(second, b1);
                    b1 = first;
                    index = prior;
                } else {
                    b2 = fmaxf(b2, first);
                }
            }
            out_scores[o] = daripal_pack2(b1, b2);
            out_i1[o] = index;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) daripal_scan(
    const unsigned short* __restrict__ q_u16, const unsigned short* __restrict__ db_u16,
    unsigned* __restrict__ out_scores, int* __restrict__ out_i1,
    int database_size, int query_stride, int chunk_db, int nqb, int nchunks, int bank_depth,
    const int* original, int phase) {
    daripal_scan_body<24>(q_u16, db_u16, out_scores, out_i1, database_size, query_stride, chunk_db, nqb, nchunks, bank_depth, original, phase);
}

extern "C" __global__ void __launch_bounds__(256, 1) daripal_scan_compact(
    const unsigned short* __restrict__ q_u16, const unsigned short* __restrict__ db_u16,
    unsigned* __restrict__ out_scores, int* __restrict__ out_i1,
    int database_size, int query_stride, int chunk_db, int nqb, int nchunks, int bank_depth,
    const int* original, int phase) {
    daripal_scan_body<16>(q_u16, db_u16, out_scores, out_i1, database_size, query_stride, chunk_db, nqb, nchunks, bank_depth, original, phase);
}

extern "C" __global__ void __launch_bounds__(256, 1) daripal_scan_dynamic(
    const unsigned short* __restrict__ q_u16, const unsigned short* __restrict__ db_u16,
    unsigned* __restrict__ out_scores, int* __restrict__ out_i1,
    int database_size, int query_stride, int chunk_db, int nqb, int nchunks, int bank_depth,
    const int* original, int phase) {
    daripal_scan_body<24, true>(q_u16, db_u16, out_scores, out_i1, database_size, query_stride, chunk_db, nqb, nchunks, bank_depth, original, phase);
}

__device__ __forceinline__ unsigned long long daripal_key(float d, int idx) {
    return ((unsigned long long)__float_as_uint(d) << 32) | (unsigned)idx;
}

template<bool Indexed>
__device__ __forceinline__ void daripal_merge_impl(
    const unsigned* __restrict__ scores,
    const int* __restrict__ i1,
    unsigned long long* __restrict__ best_out,
    int2* __restrict__ rescan,
    int* __restrict__ rescan_count,
    int nq,
    int nchunks,
    int query_stride,
    int database_size,
    float tau_half,
    const int* original
) {
    const int q = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (q >= nq) return;
    float maximum = -FLT_MAX;
    for (int c = 0; c < nchunks; ++c) {
        unsigned pair = scores[(long long)c * query_stride + q];
        maximum = fmaxf(maximum, __half2float(__ushort_as_half((unsigned short)pair)));
    }
    const float threshold = maximum - tau_half;
    const int capacity = nq * nchunks;
    int pending = -1;
    bool other = false;
    for (int c = 0; c < nchunks; ++c) {
        long long offset = (long long)c * query_stride + q;
        unsigned pair = scores[offset];
        if (__half2float(__ushort_as_half((unsigned short)pair)) < threshold) continue;
        if (__half2float(__ushort_as_half((unsigned short)(pair >> 16))) >= threshold) {
            int slot = atomicAdd(rescan_count + 1, 1);
            rescan[capacity - 1 - slot] = make_int2(q, c);
            other = true;
            continue;
        }
        int index = i1[offset];
        if ((unsigned)index >= (unsigned)database_size) continue;
        if (Indexed) index = original[index];
        if (pending < 0) {
            pending = index;
        } else {
            rescan[atomicAdd(rescan_count, 1)] = make_int2(q, index);
            other = true;
        }
    }
    if (pending >= 0 && !other) {
        best_out[q] = daripal_key(0.0f, pending);
        return;
    }
    if (pending >= 0) rescan[atomicAdd(rescan_count, 1)] = make_int2(q, pending);
    best_out[q] = daripal_key(FLT_MAX, 0x7fffffff);
}

extern "C" __global__ void daripal_merge(
    const unsigned* __restrict__ scores,
    const int* __restrict__ i1,
    unsigned long long* __restrict__ best_out,
    int2* __restrict__ rescan,
    int* __restrict__ rescan_count,
    int nq,
    int nchunks,
    int query_stride,
    int database_size,
    float tau_half
) {
    daripal_merge_impl<false>(scores, i1, best_out, rescan, rescan_count, nq, nchunks, query_stride, database_size, tau_half, nullptr);
}

extern "C" __global__ void daripal_merge_selected(
    const unsigned* __restrict__ scores,
    const int* __restrict__ i1,
    unsigned long long* __restrict__ best_out,
    int2* __restrict__ rescan,
    int* __restrict__ rescan_count,
    int nq,
    int nchunks,
    int query_stride,
    int database_size,
    float tau_half,
    const int* original
) {
    daripal_merge_impl<true>(scores, i1, best_out, rescan, rescan_count, nq, nchunks, query_stride, database_size, tau_half, original);
}

template<bool Indexed>
__device__ __forceinline__ void daripal_rescan_impl(
    const int2* __restrict__ rescan,
    const int* __restrict__ rescan_count,
    const float* __restrict__ qv,
    const float* __restrict__ dbv,
    unsigned long long* __restrict__ best_out,
    int chunk_db,
    int nq,
    int database_size,
    const int* original, int phase
) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int warps = (int)(blockDim.x >> 5);
    const int singles = rescan_count[0];
    const int fulls = rescan_count[1];
    for (int e = (int)blockIdx.x * warps + warp; e < singles; e += (int)gridDim.x * warps) {
        int2 p = rescan[e];
        const float* __restrict__ qr = qv + (long long)p.x * SW_DIMS;
        float qs[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int k = lane * 8 + c;
            qs[c] = k < SW_DIMS ? qr[k] : 0.0f;
        }
        float d = daripal_exact_d2(dbv + (long long)p.y * SW_DIMS, qs, lane);
        if (lane == 0) atomicMin(&best_out[p.x], daripal_key(d, p.y));
    }
    const int nchunks = (database_size + chunk_db - 1) / chunk_db;
    const int capacity = nq * nchunks;
    for (int e = (int)blockIdx.x; e < fulls; e += (int)gridDim.x) {
        int2 p = rescan[capacity - 1 - e];
        const float* __restrict__ qr = qv + (long long)p.x * SW_DIMS;
        float qs[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            int k = lane * 8 + c;
            qs[c] = k < SW_DIMS ? qr[k] : 0.0f;
        }
        int start = p.y * chunk_db;
        int end = phase == SW_PREFIX ? start + original[database_size + p.y] : min(start + chunk_db, database_size);
        if (phase >= SW_TRACE) end = start + original[daripal_band_offset(database_size, p.y, phase + 1)];
        float best = FLT_MAX;
        int best_idx = 0x7fffffff;
        if (Indexed) {
            for (int j = start + warp; j < end; j += warps) {
                const int index = original[j];
                float d = daripal_exact_d2(dbv + (long long)index * SW_DIMS, qs, lane);
                daripal_take_min(d, index, best, best_idx);
            }
        } else {
            int j = start + warp * 4;
            for (; j + 4 <= end; j += warps * 4) {
                float d[4];
                daripal_exact_d2_x4(dbv, j, qs, lane, d);
                #pragma unroll
                for (int r = 0; r < 4; ++r) daripal_take_min(d[r], j + r, best, best_idx);
            }
            for (; j < end; ++j) {
                float d = daripal_exact_d2(dbv + (long long)j * SW_DIMS, qs, lane);
                daripal_take_min(d, j, best, best_idx);
            }
        }
        if (lane == 0 && best_idx != 0x7fffffff) atomicMin(&best_out[p.x], daripal_key(best, best_idx));
    }
}

extern "C" __global__ void __launch_bounds__(256) daripal_rescan(
    const int2* __restrict__ rescan,
    const int* __restrict__ rescan_count,
    const float* __restrict__ qv,
    const float* __restrict__ dbv,
    unsigned long long* __restrict__ best_out,
    int chunk_db,
    int nq,
    int database_size
) {
    daripal_rescan_impl<false>(rescan, rescan_count, qv, dbv, best_out, chunk_db, nq, database_size, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(256) daripal_rescan_selected(
    const int2* __restrict__ rescan,
    const int* __restrict__ rescan_count,
    const float* __restrict__ qv,
    const float* __restrict__ dbv,
    unsigned long long* __restrict__ best_out,
    int chunk_db,
    int nq,
    int database_size,
    const int* original, int phase
) {
    daripal_rescan_impl<true>(rescan, rescan_count, qv, dbv, best_out, chunk_db, nq, database_size, original, phase);
}

extern "C" __global__ void __launch_bounds__(256) daripal_v3_query_norm(
    const float* __restrict__ queries, int length, double* __restrict__ sums
) {
    double sum = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < length; i += gridDim.x * blockDim.x) {
        const float x = queries[i];
        sum += (double)x * (double)x;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ double warps[8];
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (lane == 0) warps[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < 8 ? warps[lane] : 0.0;
        #pragma unroll
        for (int step = 4; step > 0; step >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, step);
        if (lane == 0) sums[blockIdx.x] = sum;
    }
}

extern "C" __global__ void __launch_bounds__(256) daripal_v3_floor_distances(
    const float* __restrict__ queries,
    const float* __restrict__ database,
    unsigned long long* __restrict__ best,
    int num_queries,
    int rows
) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= num_queries) return;
    unsigned index = (unsigned)best[q];
    if (index >= (unsigned)rows) return;
    const float* query = queries + (long long)q * SW_DIMS;
    const float* neighbor = database + (long long)index * SW_DIMS;
    float distance = 0.0f;
    for (int i = 0; i < SW_DIMS; ++i) {
        const float diff = query[i] - neighbor[i];
        distance += diff * diff;
    }
    best[q] = daripal_key(sqrtf(distance), index);
}

__device__ __forceinline__ unsigned daripal_histogram_bin(double norm) {
    return (unsigned)fmin(16383.0, fmax(0.0, (norm - 64.0) * 512.0));
}

extern "C" __global__ void daripal_quota_norms(
    const float* database, unsigned rows, double* norms, unsigned* bins
) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    double sum = 0.0;
    for (int i = lane; i < SW_DIMS; i += 32) {
        const double x = database[(long long)row * SW_DIMS + i];
        sum += x * x;
    }
    for (int step = 16; step > 0; step >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (lane == 0) {
        norms[row] = sum;
        if (isfinite(sum)) atomicAdd(bins + daripal_histogram_bin(sum), 1u);
    }
}


extern "C" __global__ void daripal_boundary_keys(
    const double* norms, unsigned rows, const unsigned* wanted, unsigned capacity,
    unsigned long long* keys
) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || !wanted[daripal_histogram_bin(norms[row])]) return;
    const unsigned long long slot = atomicAdd(keys, 1ull);
    if (slot < capacity) {
        keys[2 * slot + 1] = __double_as_longlong(norms[row]);
        keys[2 * slot + 2] = row;
    }
}

__device__ __forceinline__ unsigned daripal_band(double norm, unsigned id, const unsigned long long* pivots) {
    unsigned lo = 0, hi = 19;
    const unsigned long long bits = __double_as_longlong(norm);
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (bits > pivots[2 * mid] || (bits == pivots[2 * mid] && id > pivots[2 * mid + 1]))
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

extern "C" __global__ void daripal_bands(
    const double* norms, unsigned rows, const unsigned long long* pivots, int* original
) {
    __shared__ unsigned counts[20][256];
    __shared__ unsigned totals[20];
    const unsigned thread = threadIdx.x;
    const unsigned chunk = blockIdx.x;
    const unsigned start = chunk * SW_CHUNK;
    const unsigned chunks = (rows + SW_CHUNK - 1) / SW_CHUNK;
    const unsigned first = start + thread * 24;
    const unsigned end = min(first + 24, rows);
    for (unsigned band = 0; band < 20; ++band) counts[band][thread] = 0;
    for (unsigned row = first; row < end; ++row)
        ++counts[daripal_band(norms[row], row, pivots)][thread];
    __syncthreads();
    if (thread < 20) {
        unsigned sum = 0;
        for (unsigned i = 0; i < 256; ++i) {
            const unsigned count = counts[thread][i];
            counts[thread][i] = sum;
            sum += count;
        }
        totals[thread] = sum;
    }
    __syncthreads();
    if (thread == 0) {
        unsigned sum = 0;
        original[rows + chunk] = 0;
        for (unsigned i = 0; i < 20; ++i) {
            unsigned count = totals[i];
            totals[i] = sum;
            sum += count;
            original[rows + (i + 1) * chunks + chunk] = (int)sum;
        }
    }
    __syncthreads();
    for (unsigned row = first; row < end; ++row) {
        const unsigned band = daripal_band(norms[row], row, pivots);
        const unsigned slot = start + totals[band] + counts[band][thread]++;
        original[slot] = (int)row;
    }
}
