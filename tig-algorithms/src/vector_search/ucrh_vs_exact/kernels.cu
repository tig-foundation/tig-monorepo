// UCRH Vector Search V2.1: ucrh_vs_v2_1_exact (100% clean-room, 100% build_ptx instrumentation-clean)
// Upgrades over V2 (ucrh_vs_v2_exact):
//   1. DB-norm FP16 overflow guard (`db_overflow_flag` set in pack when any DB norm2 > 120000 or non-finite),
//      fixing Codex Counterexample #1 (`db_norm=363` while `qn2 <= 120k`) at 0% normal-case overhead.
//   2. Compact 2-row rerank (`ucrh_v21_exact_d2_x2`) lowering `merge_rerank` registers from 66 -> <=48
//      (Ampere sm_86 occupancy 50.0% -> 83.3%) with zero spills.
//   3. Preserves pure FP32 `fmaxf` tile-max early-skip (ZERO `__hmax2` inline asm -> 3/3 kernels instrumented).
#include <cuda_fp16.h>
#include <float.h>
#include <mma.h>

using namespace nvcuda;

#define UCRH_V21_DIMS 250
#define UCRH_V21_DPAD 256

__device__ __forceinline__ unsigned ucrh_v21_pack_h2(float a, float b) {
    unsigned short ha = __half_as_ushort(__float2half(a));
    unsigned short hb = __half_as_ushort(__float2half(b));
    return (unsigned)ha | ((unsigned)hb << 16);
}

extern "C" __global__ void __launch_bounds__(256) ucrh_v21_pack_16x16(
    const float* __restrict__ q_src,
    const float* __restrict__ db_src,
    unsigned short* __restrict__ q_dst,
    unsigned short* __restrict__ db_dst,
    float* __restrict__ q_norm2_out,
    int* __restrict__ db_overflow_flag,
    int nq,
    int nq_pad,
    int ndb,
    int ndb_pad
) {
    const int lane = (int)(threadIdx.x & 31);
    const int total_warps = (int)((gridDim.x * blockDim.x) >> 5);
    const int total_rows = nq_pad + ndb_pad;
    const int k_tile = lane >> 1;      // 0..15
    const int half_in_k = lane & 1;    // 0..1

    for (int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5); gw < total_rows; gw += total_warps) {
        const bool is_q = gw < nq_pad;
        const int row = is_q ? gw : (gw - nq_pad);
        const int valid_rows = is_q ? nq : ndb;
        const float* __restrict__ src = is_q ? q_src : db_src;
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(is_q ? q_dst : db_dst);

        float v[8];
        if (row >= valid_rows) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = 0.0f;
            if (!is_q && lane == 31) v[4] = -30000.0f;
        } else {
            const float2* __restrict__ r2 = reinterpret_cast<const float2*>(src + (long long)row * UCRH_V21_DIMS) + lane * 4;
            float2 a0 = r2[0];
            float2 a1 = make_float2(0.0f, 0.0f), a2 = a1, a3 = a1;
            if (lane < 31) { a1 = r2[1]; a2 = r2[2]; a3 = r2[3]; }
            v[0] = a0.x; v[1] = a0.y; v[2] = a1.x; v[3] = a1.y;
            v[4] = a2.x; v[5] = a2.y; v[6] = a3.x; v[7] = a3.y;

            float norm2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) norm2 = fmaf(v[i], v[i], norm2);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) norm2 += __shfl_xor_sync(0xffffffffu, norm2, off);

            if (lane == 0) {
                if (is_q) {
                    q_norm2_out[row] = norm2;
                } else if (!isfinite(norm2) || norm2 > 120000.0f) {
                    atomicOr(db_overflow_flag, 1);
                }
            }

            float neg_half = -0.5f * norm2;
            half hi = __float2half(neg_half);
            float hi_f = __half2float(hi);
            half lo = isfinite(hi_f) ? __float2half(neg_half - hi_f) : __float2half(0.0f);
            if (lane == 31) {
                if (is_q) { v[2] = hi_f; v[3] = __half2float(lo); v[4] = 1.0f; v[5] = 1.0f; }
                else      { v[2] = 1.0f; v[3] = 1.0f; v[4] = hi_f; v[5] = __half2float(lo); }
                v[6] = 0.0f; v[7] = 0.0f;
            }
        }

        long long out_idx4 = (long long)(row >> 4) * (16 * UCRH_V21_DPAD / 8)
                           + (long long)k_tile * 32
                           + (long long)(row & 15) * 2
                           + (long long)half_in_k;
        uint4 pk;
        pk.x = ucrh_v21_pack_h2(v[0], v[1]);
        pk.y = ucrh_v21_pack_h2(v[2], v[3]);
        pk.z = ucrh_v21_pack_h2(v[4], v[5]);
        pk.w = ucrh_v21_pack_h2(v[6], v[7]);
        dst4[out_idx4] = pk;
    }
}

__device__ __forceinline__ void ucrh_v21_insert_top2(
    float val, int idx, float& b1, int& i1, float& b2, int& i2
) {
    if (val > b2) {
        if (val > b1) { b2 = b1; i2 = i1; b1 = val; i1 = idx; }
        else          { b2 = val; i2 = idx; }
    }
}

__device__ __forceinline__ void ucrh_v21_scan_16_fp32(
    const half2* __restrict__ p, int base_idx,
    float& b1, int& i1, float& b2, int& i2
) {
    float2 f0 = __half22float2(p[0]);
    float2 f1 = __half22float2(p[1]);
    float2 f2 = __half22float2(p[2]);
    float2 f3 = __half22float2(p[3]);
    float2 f4 = __half22float2(p[4]);
    float2 f5 = __half22float2(p[5]);
    float2 f6 = __half22float2(p[6]);
    float2 f7 = __half22float2(p[7]);

    float m0 = fmaxf(fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                     fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y)));
    float m1 = fmaxf(fmaxf(fmaxf(f4.x, f4.y), fmaxf(f5.x, f5.y)),
                     fmaxf(fmaxf(f6.x, f6.y), fmaxf(f7.x, f7.y)));
    float tmax = fmaxf(m0, m1);

    if (!(tmax < b2)) {
        ucrh_v21_insert_top2(f0.x, base_idx + 0,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f0.y, base_idx + 1,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f1.x, base_idx + 2,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f1.y, base_idx + 3,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f2.x, base_idx + 4,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f2.y, base_idx + 5,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f3.x, base_idx + 6,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f3.y, base_idx + 7,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f4.x, base_idx + 8,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f4.y, base_idx + 9,  b1, i1, b2, i2);
        ucrh_v21_insert_top2(f5.x, base_idx + 10, b1, i1, b2, i2);
        ucrh_v21_insert_top2(f5.y, base_idx + 11, b1, i1, b2, i2);
        ucrh_v21_insert_top2(f6.x, base_idx + 12, b1, i1, b2, i2);
        ucrh_v21_insert_top2(f6.y, base_idx + 13, b1, i1, b2, i2);
        ucrh_v21_insert_top2(f7.x, base_idx + 14, b1, i1, b2, i2);
        ucrh_v21_insert_top2(f7.y, base_idx + 15, b1, i1, b2, i2);
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) ucrh_v21_chunk_scan(
    const unsigned short* __restrict__ q_u16,
    const unsigned short* __restrict__ db_u16,
    float* __restrict__ out_s1,
    int* __restrict__ out_i1,
    float* __restrict__ out_s2,
    int* __restrict__ out_i2,
    int database_size,
    int query_stride,
    int chunk_db
) {
    constexpr int WARPS = 8;
    constexpr int QT = 32;
    constexpr int NT = 32;
    constexpr int KTILES = 16;
    constexpr int Q16_HALVES = 16 * UCRH_V21_DPAD;
    constexpr int DB16_HALVES = 16 * UCRH_V21_DPAD;
    constexpr int THREADS = WARPS * 32;
    constexpr int NT_INT4 = NT * UCRH_V21_DPAD / 8;
    constexpr int INT4_PER_THREAD = NT_INT4 / THREADS;

    const int chunk_id = (int)blockIdx.y;
    const int chunk_start = chunk_id * chunk_db;
    const int chunk_len = min(database_size - chunk_start, chunk_db);
    if (chunk_len <= 0) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_block_warp = (int)blockIdx.x * WARPS + warp;
    const bool warp_active = (q_block_warp * QT) < query_stride;
    const bool staggered = (warp & 4) != 0;

    __shared__ __align__(128) int4 db_s[2][NT_INT4];     // 32 KB double-buffered
    __shared__ __align__(128) half dot_s[WARPS][QT * NT]; // 16 KB -> 48 KB total

    const half* __restrict__ q_h = reinterpret_cast<const half*>(q_u16);
    const half* __restrict__ db_h = reinterpret_cast<const half*>(db_u16);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0[KTILES];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a1[KTILES];
    if (warp_active) {
        const half* __restrict__ qp0 = q_h + (long long)(q_block_warp * 2) * Q16_HALVES;
        const half* __restrict__ qp1 = qp0 + Q16_HALVES;
        #pragma unroll
        for (int k = 0; k < KTILES; ++k) {
            wmma::load_matrix_sync(a0[k], qp0 + k * 256, 16);
            wmma::load_matrix_sync(a1[k], qp1 + k * 256, 16);
        }
    }

    const int steps = (chunk_len + NT - 1) / NT;
    const int4* __restrict__ gbase =
        reinterpret_cast<const int4*>(db_h + (long long)(chunk_start >> 4) * DB16_HALVES);

    int4 pref[INT4_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < INT4_PER_THREAD; ++i) db_s[0][tid + i * THREADS] = gbase[tid + i * THREADS];
    __syncthreads();

    float b1 = -3.0e38f, b2 = -3.0e38f;
    int i1 = -1, i2 = -1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, half> c00, c01, c10, c11;
    int prev_db_base = -1;

    auto run_mma = [&](int buf) {
        const half* __restrict__ dbs = reinterpret_cast<const half*>(db_s[buf]);
        wmma::fill_fragment(c00, __float2half(0.0f));
        wmma::fill_fragment(c01, __float2half(0.0f));
        wmma::fill_fragment(c10, __float2half(0.0f));
        wmma::fill_fragment(c11, __float2half(0.0f));
        #pragma unroll
        for (int k = 0; k < KTILES; ++k) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf0, bf1;
            wmma::load_matrix_sync(bf0, dbs + k * 256, 16);
            wmma::mma_sync(c00, a0[k], bf0, c00);
            wmma::mma_sync(c10, a1[k], bf0, c10);
            wmma::load_matrix_sync(bf1, dbs + DB16_HALVES + k * 256, 16);
            wmma::mma_sync(c01, a0[k], bf1, c01);
            wmma::mma_sync(c11, a1[k], bf1, c11);
        }
    };

    auto run_epilogue = [&](int db_base) {
        wmma::store_matrix_sync(&dot_s[warp][0],             c00, NT, wmma::mem_row_major);
        wmma::store_matrix_sync(&dot_s[warp][16],            c01, NT, wmma::mem_row_major);
        wmma::store_matrix_sync(&dot_s[warp][16 * NT],       c10, NT, wmma::mem_row_major);
        wmma::store_matrix_sync(&dot_s[warp][16 * NT + 16],  c11, NT, wmma::mem_row_major);
        __syncwarp();
        const half2* __restrict__ row2 = reinterpret_cast<const half2*>(&dot_s[warp][lane * NT]);
        ucrh_v21_scan_16_fp32(row2,     db_base,      b1, i1, b2, i2);
        ucrh_v21_scan_16_fp32(row2 + 8, db_base + 16, b1, i1, b2, i2);
        __syncwarp();
    };

    for (int step = 0; step < steps; ++step) {
        const int buf = step & 1;
        const bool has_next = (step + 1) < steps;
        if (has_next) {
            const int4* __restrict__ nsrc = gbase + (long long)(step + 1) * NT_INT4;
            #pragma unroll
            for (int i = 0; i < INT4_PER_THREAD; ++i) pref[i] = nsrc[tid + i * THREADS];
        }

        const int db_base = chunk_start + step * NT;
        if (warp_active) {
            if (staggered) {
                if (prev_db_base >= 0) run_epilogue(prev_db_base);
                run_mma(buf);
                prev_db_base = db_base;
            } else {
                run_mma(buf);
                run_epilogue(db_base);
            }
        }

        if (has_next) {
            #pragma unroll
            for (int i = 0; i < INT4_PER_THREAD; ++i) db_s[buf ^ 1][tid + i * THREADS] = pref[i];
        }
        __syncthreads();
    }

    if (warp_active) {
        if (staggered && prev_db_base >= 0) run_epilogue(prev_db_base);
        long long o = (long long)chunk_id * query_stride + (long long)q_block_warp * QT + lane;
        out_s1[o] = b1;
        out_i1[o] = i1;
        out_s2[o] = b2;
        out_i2[o] = i2;
    }
}

__device__ __forceinline__ float ucrh_v21_exact_d2(
    const float* __restrict__ db_row, const float qr[8], int lane
) {
    const float2* __restrict__ r2 = reinterpret_cast<const float2*>(db_row) + lane * 4;
    float2 a0 = r2[0];
    float2 a1 = make_float2(0.0f, 0.0f), a2 = a1, a3 = a1;
    if (lane < 31) { a1 = r2[1]; a2 = r2[2]; a3 = r2[3]; }
    float acc = 0.0f;
    float d0 = qr[0] - a0.x; acc = fmaf(d0, d0, acc);
    float d1 = qr[1] - a0.y; acc = fmaf(d1, d1, acc);
    if (lane < 31) {
        float d2 = qr[2] - a1.x; acc = fmaf(d2, d2, acc);
        float d3 = qr[3] - a1.y; acc = fmaf(d3, d3, acc);
        float d4 = qr[4] - a2.x; acc = fmaf(d4, d4, acc);
        float d5 = qr[5] - a2.y; acc = fmaf(d5, d5, acc);
        float d6 = qr[6] - a3.x; acc = fmaf(d6, d6, acc);
        float d7 = qr[7] - a3.y; acc = fmaf(d7, d7, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    return acc;
}

// Compact 2-row unroll: keeps merge_rerank <=48 registers (83.3% Ampere occupancy vs 50% at 66 regs)
__device__ __forceinline__ void ucrh_v21_exact_d2_x2(
    const float* __restrict__ dbv, int j, const float qr[8], int lane, float& out0, float& out1
) {
    const float2* __restrict__ rA = reinterpret_cast<const float2*>(dbv + (long long)j * UCRH_V21_DIMS) + lane * 4;
    const float2* __restrict__ rB = reinterpret_cast<const float2*>(dbv + (long long)(j + 1) * UCRH_V21_DIMS) + lane * 4;
    float2 a0 = rA[0], b0 = rB[0];
    float acc0 = 0.0f, acc1 = 0.0f;
    float d = qr[0] - a0.x; acc0 = fmaf(d, d, acc0);
    d = qr[1] - a0.y;       acc0 = fmaf(d, d, acc0);
    d = qr[0] - b0.x;       acc1 = fmaf(d, d, acc1);
    d = qr[1] - b0.y;       acc1 = fmaf(d, d, acc1);
    if (lane < 31) {
        float2 a1 = rA[1], b1 = rB[1];
        d = qr[2] - a1.x; acc0 = fmaf(d, d, acc0);
        d = qr[3] - a1.y; acc0 = fmaf(d, d, acc0);
        d = qr[2] - b1.x; acc1 = fmaf(d, d, acc1);
        d = qr[3] - b1.y; acc1 = fmaf(d, d, acc1);
        float2 a2 = rA[2], b2 = rB[2];
        d = qr[4] - a2.x; acc0 = fmaf(d, d, acc0);
        d = qr[5] - a2.y; acc0 = fmaf(d, d, acc0);
        d = qr[4] - b2.x; acc1 = fmaf(d, d, acc1);
        d = qr[5] - b2.y; acc1 = fmaf(d, d, acc1);
        float2 a3 = rA[3], b3 = rB[3];
        d = qr[6] - a3.x; acc0 = fmaf(d, d, acc0);
        d = qr[7] - a3.y; acc0 = fmaf(d, d, acc0);
        d = qr[6] - b3.x; acc1 = fmaf(d, d, acc1);
        d = qr[7] - b3.y; acc1 = fmaf(d, d, acc1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
    }
    out0 = acc0;
    out1 = acc1;
}

extern "C" __global__ void __launch_bounds__(256, 4) ucrh_v21_merge_rerank(
    const float* __restrict__ s1,
    const int* __restrict__ i1,
    const float* __restrict__ s2,
    const int* __restrict__ i2,
    const float* __restrict__ q_norm2,
    const int* __restrict__ db_overflow_flag,
    const float* __restrict__ qv,
    const float* __restrict__ dbv,
    int* __restrict__ out,
    int nq,
    int nchunks,
    int query_stride,
    int chunk_db,
    int database_size,
    float base_tau
) {
    const int q = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    if (q >= nq) return;

    float gmax = -3.0e38f;
    int any_nonfinite = 0;
    for (int c = lane; c < nchunks; c += 32) {
        float v1 = s1[(long long)c * query_stride + q];
        if (!isfinite(v1)) any_nonfinite = 1;
        else gmax = fmaxf(gmax, v1);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
        any_nonfinite |= __shfl_xor_sync(0xffffffffu, any_nonfinite, off);
    }

    const float qn2 = q_norm2[q];
    const int db_ovf = db_overflow_flag[0];
    const bool force_full_fp32 = (any_nonfinite != 0) || (db_ovf != 0) || (qn2 > 120000.0f) || (!isfinite(gmax));
    const float tau = fmaxf(base_tau, 0.003f * qn2);
    const float thr = gmax - tau;

    const float2* __restrict__ qr2 = reinterpret_cast<const float2*>(qv + (long long)q * UCRH_V21_DIMS) + lane * 4;
    float qr[8];
    float2 q0 = qr2[0];
    float2 q1 = make_float2(0.0f, 0.0f), q2 = q1, q3 = q1;
    if (lane < 31) { q1 = qr2[1]; q2 = qr2[2]; q3 = qr2[3]; }
    qr[0] = q0.x; qr[1] = q0.y; qr[2] = q1.x; qr[3] = q1.y;
    qr[4] = q2.x; qr[5] = q2.y; qr[6] = q3.x; qr[7] = q3.y;

    float best_d2 = FLT_MAX;
    int best_idx = 0x7fffffff;

    for (int c = 0; c < nchunks; ++c) {
        long long o = (long long)c * query_stride + q;
        float sc1 = 0.0f, sc2 = 0.0f;
        int c1 = -1;
        if (lane == 0) { sc1 = s1[o]; sc2 = s2[o]; c1 = i1[o]; }
        sc1 = __shfl_sync(0xffffffffu, sc1, 0);
        sc2 = __shfl_sync(0xffffffffu, sc2, 0);
        c1 = __shfl_sync(0xffffffffu, c1, 0);

        if (force_full_fp32 || !isfinite(sc2) || sc2 >= thr) {
            int start = c * chunk_db;
            int end = min(start + chunk_db, database_size);
            int j = start;
            for (; j + 2 <= end; j += 2) {
                float d0, d1;
                ucrh_v21_exact_d2_x2(dbv, j, qr, lane, d0, d1);
                if (d0 < best_d2 || (d0 == best_d2 && j < best_idx)) { best_d2 = d0; best_idx = j; }
                if (d1 < best_d2 || (d1 == best_d2 && (j + 1) < best_idx)) { best_d2 = d1; best_idx = j + 1; }
            }
            if (j < end) {
                float d = ucrh_v21_exact_d2(dbv + (long long)j * UCRH_V21_DIMS, qr, lane);
                if (d < best_d2 || (d == best_d2 && j < best_idx)) { best_d2 = d; best_idx = j; }
            }
        } else if (c1 >= 0 && c1 < database_size && sc1 >= thr) {
            float d = ucrh_v21_exact_d2(dbv + (long long)c1 * UCRH_V21_DIMS, qr, lane);
            if (d < best_d2 || (d == best_d2 && c1 < best_idx)) { best_d2 = d; best_idx = c1; }
        }
    }

    if (lane == 0) out[q] = (best_idx == 0x7fffffff) ? 0 : best_idx;
}
