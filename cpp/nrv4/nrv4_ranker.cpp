#include "nrv4_ranker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define NRV4_USE_NEON 1
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#endif
#else
#define NRV4_USE_NEON 0
#endif

#if NRV4_USE_NEON && (defined(__clang__) || defined(__GNUC__))
#define NRV4_CAN_RUNTIME_DOTPROD 1
#else
#define NRV4_CAN_RUNTIME_DOTPROD 0
#endif

namespace nrv4 {

namespace {

using Clock = std::chrono::steady_clock;

constexpr float kInvSqrt2 = 0.7071067811865475244f;

inline size_t align64(size_t n) {
    return (n + 63u) & ~static_cast<size_t>(63u);
}

inline bool is_cancelled(const std::atomic<int64_t> * cancel_rev, int64_t expected_rev,
                         bool has_deadline, Clock::time_point deadline) {
    if (cancel_rev != nullptr && expected_rev > 0) {
        const int64_t cur = cancel_rev->load(std::memory_order_relaxed);
        if (cur > 0 && cur != expected_rev) {
            return true;
        }
    }
    if (has_deadline && Clock::now() >= deadline) {
        return true;
    }
    return false;
}

inline void quantize_row_sym_int8(const float * __restrict src, uint32_t dim,
                                  int8_t * __restrict dst, float & out_scale) {
    float max_abs = 0.0f;
#if NRV4_USE_NEON
    float32x4_t vm0 = vdupq_n_f32(0.0f);
    float32x4_t vm1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(src + i)));
        vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(src + i + 4)));
    }
    vm0 = vmaxq_f32(vm0, vm1);
    for (; i + 4 <= dim; i += 4) {
        vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(src + i)));
    }
    max_abs = vmaxvq_f32(vm0);
    for (; i < dim; ++i) {
        const float a = std::fabs(src[i]);
        if (a > max_abs) max_abs = a;
    }
#else
    for (uint32_t i = 0; i < dim; ++i) {
        const float a = std::fabs(src[i]);
        if (a > max_abs) max_abs = a;
    }
#endif
    if (max_abs <= 1e-8f) {
        out_scale = 0.0f;
        std::memset(dst, 0, dim);
        return;
    }
    out_scale = max_abs / 127.0f;
    const float inv_scale = 127.0f / max_abs;
#if NRV4_USE_NEON
    const float32x4_t vinv = vdupq_n_f32(inv_scale);
    const int32x4_t vmin = vdupq_n_s32(-127);
    const int32x4_t vmax = vdupq_n_s32(127);
    uint32_t j = 0;
    for (; j + 8 <= dim; j += 8) {
        int32x4_t q0 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j), vinv))));
        int32x4_t q1 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j + 4), vinv))));
        int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int8x8_t q8 = vqmovn_s16(q16);
        vst1_s8(dst + j, q8);
    }
    for (; j < dim; ++j) {
        const int v = static_cast<int>(std::nearbyint(src[j] * inv_scale));
        dst[j] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
    }
#else
    for (uint32_t j = 0; j < dim; ++j) {
        const int v = static_cast<int>(std::nearbyint(src[j] * inv_scale));
        dst[j] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
    }
#endif
}

// 4x4 tiled ARMv8.2-A SDOT INT8 GEMM (outputs y[r, o] for o in [o_begin, o_end)).
#if NRV4_CAN_RUNTIME_DOTPROD
__attribute__((target("dotprod")))
void gemm_int8_sdot_range(
    const int8_t * __restrict qx,
    const float * __restrict x_scales,
    int32_t rows,
    const int8_t * __restrict w,
    const float * __restrict w_scales,
    uint32_t in_dim,
    uint32_t out_dim,
    int32_t o_begin,
    int32_t o_end,
    float * __restrict y) {
    int32_t o = o_begin;
    // 4 output rows x 4 input rows tiled micro-kernel
    for (; o + 4 <= o_end; o += 4) {
        const int8_t * w0 = w + static_cast<size_t>(o) * in_dim;
        const int8_t * w1 = w0 + in_dim;
        const int8_t * w2 = w1 + in_dim;
        const int8_t * w3 = w2 + in_dim;
        const float ws0 = w_scales[o];
        const float ws1 = w_scales[o + 1];
        const float ws2 = w_scales[o + 2];
        const float ws3 = w_scales[o + 3];

        int32_t r = 0;
        for (; r + 4 <= rows; r += 4) {
            const int8_t * x0 = qx + static_cast<size_t>(r) * in_dim;
            const int8_t * x1 = x0 + in_dim;
            const int8_t * x2 = x1 + in_dim;
            const int8_t * x3 = x2 + in_dim;

            int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
            int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
            int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
            int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0), a32 = vdupq_n_s32(0), a33 = vdupq_n_s32(0);

            uint32_t k = 0;
            for (; k + 16 <= in_dim; k += 16) {
                const int8x16_t vx0 = vld1q_s8(x0 + k);
                const int8x16_t vx1 = vld1q_s8(x1 + k);
                const int8x16_t vx2 = vld1q_s8(x2 + k);
                const int8x16_t vx3 = vld1q_s8(x3 + k);

                const int8x16_t vw0 = vld1q_s8(w0 + k);
                a00 = vdotq_s32(a00, vx0, vw0);
                a10 = vdotq_s32(a10, vx1, vw0);
                a20 = vdotq_s32(a20, vx2, vw0);
                a30 = vdotq_s32(a30, vx3, vw0);

                const int8x16_t vw1 = vld1q_s8(w1 + k);
                a01 = vdotq_s32(a01, vx0, vw1);
                a11 = vdotq_s32(a11, vx1, vw1);
                a21 = vdotq_s32(a21, vx2, vw1);
                a31 = vdotq_s32(a31, vx3, vw1);

                const int8x16_t vw2 = vld1q_s8(w2 + k);
                a02 = vdotq_s32(a02, vx0, vw2);
                a12 = vdotq_s32(a12, vx1, vw2);
                a22 = vdotq_s32(a22, vx2, vw2);
                a32 = vdotq_s32(a32, vx3, vw2);

                const int8x16_t vw3 = vld1q_s8(w3 + k);
                a03 = vdotq_s32(a03, vx0, vw3);
                a13 = vdotq_s32(a13, vx1, vw3);
                a23 = vdotq_s32(a23, vx2, vw3);
                a33 = vdotq_s32(a33, vx3, vw3);
            }

            float * y0 = y + static_cast<size_t>(r) * out_dim + o;
            float * y1 = y0 + out_dim;
            float * y2 = y1 + out_dim;
            float * y3 = y2 + out_dim;
            const float xs0 = x_scales[r], xs1 = x_scales[r + 1], xs2 = x_scales[r + 2], xs3 = x_scales[r + 3];

            y0[0] = static_cast<float>(vaddvq_s32(a00)) * xs0 * ws0;
            y0[1] = static_cast<float>(vaddvq_s32(a01)) * xs0 * ws1;
            y0[2] = static_cast<float>(vaddvq_s32(a02)) * xs0 * ws2;
            y0[3] = static_cast<float>(vaddvq_s32(a03)) * xs0 * ws3;

            y1[0] = static_cast<float>(vaddvq_s32(a10)) * xs1 * ws0;
            y1[1] = static_cast<float>(vaddvq_s32(a11)) * xs1 * ws1;
            y1[2] = static_cast<float>(vaddvq_s32(a12)) * xs1 * ws2;
            y1[3] = static_cast<float>(vaddvq_s32(a13)) * xs1 * ws3;

            y2[0] = static_cast<float>(vaddvq_s32(a20)) * xs2 * ws0;
            y2[1] = static_cast<float>(vaddvq_s32(a21)) * xs2 * ws1;
            y2[2] = static_cast<float>(vaddvq_s32(a22)) * xs2 * ws2;
            y2[3] = static_cast<float>(vaddvq_s32(a23)) * xs2 * ws3;

            y3[0] = static_cast<float>(vaddvq_s32(a30)) * xs3 * ws0;
            y3[1] = static_cast<float>(vaddvq_s32(a31)) * xs3 * ws1;
            y3[2] = static_cast<float>(vaddvq_s32(a32)) * xs3 * ws2;
            y3[3] = static_cast<float>(vaddvq_s32(a33)) * xs3 * ws3;
        }
        // Remaining rows 1..3
        for (; r < rows; ++r) {
            const int8_t * xr = qx + static_cast<size_t>(r) * in_dim;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
            for (uint32_t k = 0; k + 16 <= in_dim; k += 16) {
                const int8x16_t vx = vld1q_s8(xr + k);
                a0 = vdotq_s32(a0, vx, vld1q_s8(w0 + k));
                a1 = vdotq_s32(a1, vx, vld1q_s8(w1 + k));
                a2 = vdotq_s32(a2, vx, vld1q_s8(w2 + k));
                a3 = vdotq_s32(a3, vx, vld1q_s8(w3 + k));
            }
            float * yr = y + static_cast<size_t>(r) * out_dim + o;
            const float xsr = x_scales[r];
            yr[0] = static_cast<float>(vaddvq_s32(a0)) * xsr * ws0;
            yr[1] = static_cast<float>(vaddvq_s32(a1)) * xsr * ws1;
            yr[2] = static_cast<float>(vaddvq_s32(a2)) * xsr * ws2;
            yr[3] = static_cast<float>(vaddvq_s32(a3)) * xsr * ws3;
        }
    }
    // Tail output channels (if any)
    for (; o < o_end; ++o) {
        const int8_t * wo = w + static_cast<size_t>(o) * in_dim;
        const float wso = w_scales[o];
        for (int32_t r = 0; r < rows; ++r) {
            const int8_t * xr = qx + static_cast<size_t>(r) * in_dim;
            int32x4_t a = vdupq_n_s32(0);
            uint32_t k = 0;
            for (; k + 16 <= in_dim; k += 16) {
                a = vdotq_s32(a, vld1q_s8(xr + k), vld1q_s8(wo + k));
            }
            int32_t s = vaddvq_s32(a);
            for (; k < in_dim; ++k) s += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wo[k]);
            y[static_cast<size_t>(r) * out_dim + o] = static_cast<float>(s) * x_scales[r] * wso;
        }
    }
}
#endif

#if NRV4_USE_NEON
void gemm_int8_neon_fallback_range(
    const int8_t * __restrict qx,
    const float * __restrict x_scales,
    int32_t rows,
    const int8_t * __restrict w,
    const float * __restrict w_scales,
    uint32_t in_dim,
    uint32_t out_dim,
    int32_t o_begin,
    int32_t o_end,
    float * __restrict y) {
    for (int32_t o = o_begin; o < o_end; ++o) {
        const int8_t * wo = w + static_cast<size_t>(o) * in_dim;
        const float wso = w_scales[o];
        for (int32_t r = 0; r < rows; ++r) {
            const int8_t * xr = qx + static_cast<size_t>(r) * in_dim;
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            uint32_t k = 0;
            for (; k + 16 <= in_dim; k += 16) {
                const int8x16_t vx = vld1q_s8(xr + k);
                const int8x16_t vw = vld1q_s8(wo + k);
                acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(vx), vget_low_s8(vw)));
                acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(vx), vget_high_s8(vw)));
            }
            int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
            for (; k < in_dim; ++k) {
                sum += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wo[k]);
            }
            y[static_cast<size_t>(r) * out_dim + o] = static_cast<float>(sum) * x_scales[r] * wso;
        }
    }
}
#endif

void gemm_int8_scalar_range(
    const int8_t * __restrict qx,
    const float * __restrict x_scales,
    int32_t rows,
    const int8_t * __restrict w,
    const float * __restrict w_scales,
    uint32_t in_dim,
    uint32_t out_dim,
    int32_t o_begin,
    int32_t o_end,
    float * __restrict y) {
    for (int32_t o = o_begin; o < o_end; ++o) {
        const int8_t * wo = w + static_cast<size_t>(o) * in_dim;
        const float wso = w_scales[o];
        for (int32_t r = 0; r < rows; ++r) {
            const int8_t * xr = qx + static_cast<size_t>(r) * in_dim;
            int32_t sum = 0;
            for (uint32_t k = 0; k < in_dim; ++k) {
                sum += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wo[k]);
            }
            y[static_cast<size_t>(r) * out_dim + o] = static_cast<float>(sum) * x_scales[r] * wso;
        }
    }
}

inline void rms_norm(const float * __restrict x, const float * __restrict gamma,
                     int32_t rows, uint32_t dim, float eps, float * __restrict out) {
    for (int32_t r = 0; r < rows; ++r) {
        const float * xr = x + static_cast<size_t>(r) * dim;
        float * yr = out + static_cast<size_t>(r) * dim;
        float sq = 0.0f;
#if NRV4_USE_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        uint32_t i = 0;
        for (; i + 8 <= dim; i += 8) {
            float32x4_t v0 = vld1q_f32(xr + i);
            float32x4_t v1 = vld1q_f32(xr + i + 4);
            acc0 = vfmaq_f32(acc0, v0, v0);
            acc1 = vfmaq_f32(acc1, v1, v1);
        }
        acc0 = vaddq_f32(acc0, acc1);
        sq = vaddvq_f32(acc0);
        for (; i < dim; ++i) sq += xr[i] * xr[i];
#else
        for (uint32_t i = 0; i < dim; ++i) sq += xr[i] * xr[i];
#endif
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(dim) + eps);
#if NRV4_USE_NEON
        const float32x4_t vinv = vdupq_n_f32(inv);
        uint32_t j = 0;
        for (; j + 4 <= dim; j += 4) {
            vst1q_f32(yr + j, vmulq_f32(vmulq_f32(vld1q_f32(xr + j), vinv), vld1q_f32(gamma + j)));
        }
        for (; j < dim; ++j) yr[j] = xr[j] * inv * gamma[j];
#else
        for (uint32_t j = 0; j < dim; ++j) yr[j] = xr[j] * inv * gamma[j];
#endif
    }
}

inline void apply_rope_inplace(float * __restrict vec, int32_t rows,
                               const int32_t * pos_ids, uint32_t n_heads, uint32_t d_head,
                               const float * rope_cos, const float * rope_sin) {
    const uint32_t half = d_head / 2;
    const uint32_t H = n_heads * d_head;
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t p = pos_ids ? pos_ids[r] : r;
        const float * c = rope_cos + static_cast<size_t>(p) * half;
        const float * s = rope_sin + static_cast<size_t>(p) * half;
        float * row = vec + static_cast<size_t>(r) * H;
        for (uint32_t h = 0; h < n_heads; ++h) {
            float * vh = row + h * d_head;
            for (uint32_t i = 0; i < half; ++i) {
                const float x0 = vh[i];
                const float x1 = vh[i + half];
                vh[i] = x0 * c[i] - x1 * s[i];
                vh[i + half] = x0 * s[i] + x1 * c[i];
            }
        }
    }
}

inline void gelu_inplace(float * __restrict x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
    }
}

inline void add_residual_inplace(float * __restrict dst, const float * __restrict src, size_t n) {
#if NRV4_USE_NEON
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
#else
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
#endif
}

inline float dot_f32(const float * __restrict a, const float * __restrict b, uint32_t d) {
#if NRV4_USE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= d; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; i + 4 <= d; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float s = vaddvq_f32(acc0);
    for (; i < d; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (uint32_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
#endif
}

inline void axpy_f32(float * __restrict dst, const float * __restrict src, float alpha, uint32_t d) {
#if NRV4_USE_NEON
    const float32x4_t va = vdupq_n_f32(alpha);
    uint32_t i = 0;
    for (; i + 4 <= d; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
    }
    for (; i < d; ++i) dst[i] += alpha * src[i];
#else
    for (uint32_t i = 0; i < d; ++i) dst[i] += alpha * src[i];
#endif
}

inline float neg_softplus(float u) {
    // Overflow-safe -log(1 + exp(u)) = -(max(u, 0) + log1p(exp(-|u|)))
    const float pos = (u > 0.0f) ? u : 0.0f;
    return -(pos + std::log1pf(std::expf(-std::fabs(u))));
}

}  // namespace

// -------------------- BoundedThreadPool --------------------

void BoundedThreadPool::init(int32_t n_threads) {
    shutdown();
    n_threads_ = std::max<int32_t>(1, n_threads);
    if (n_threads_ <= 1) {
        return;
    }
    stop_.store(false, std::memory_order_release);
    epoch_.store(0, std::memory_order_release);
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int32_t tid = 1; tid < n_threads_; ++tid) {
        workers_.emplace_back(&BoundedThreadPool::worker_loop, this, tid);
    }
}

void BoundedThreadPool::shutdown() {
    if (workers_.empty()) {
        n_threads_ = 1;
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_work_.notify_all();
    for (auto & th : workers_) {
        if (th.joinable()) th.join();
    }
    workers_.clear();
    n_threads_ = 1;
}

void BoundedThreadPool::worker_loop(int32_t tid) {
    uint64_t seen_epoch = 0;
    while (true) {
        // Bounded short spin (<= 50 us) to avoid Android thermal/battery burn while keeping fast wake.
        const auto spin_end = Clock::now() + std::chrono::microseconds(50);
        while (epoch_.load(std::memory_order_acquire) == seen_epoch && Clock::now() < spin_end) {
            // brief yield
        }
        if (epoch_.load(std::memory_order_acquire) == seen_epoch) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&] {
                return stop_.load(std::memory_order_acquire) ||
                       epoch_.load(std::memory_order_acquire) != seen_epoch;
            });
        }
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        seen_epoch = epoch_.load(std::memory_order_acquire);
        const int32_t total = cur_total_;
        const int32_t begin = (total * tid) / n_threads_;
        const int32_t end = (total * (tid + 1)) / n_threads_;
        if (begin < end && cur_fn_ != nullptr) {
            (*cur_fn_)(begin, end);
        }
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_done_.notify_one();
        }
    }
}

void BoundedThreadPool::parallel_for_chunks(
    int32_t total_items,
    const std::function<void(int32_t, int32_t)> & fn) {
    if (n_threads_ <= 1 || total_items <= 4) {
        fn(0, total_items);
        return;
    }
    cur_total_ = total_items;
    cur_fn_ = &fn;
    remaining_.store(n_threads_ - 1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mu_);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
    }
    cv_work_.notify_all();

    // Caller executes chunk 0
    const int32_t end0 = total_items / n_threads_;
    if (0 < end0) {
        fn(0, end0);
    }

    // Bounded wait for workers
    const auto spin_end = Clock::now() + std::chrono::microseconds(50);
    while (remaining_.load(std::memory_order_acquire) > 0 && Clock::now() < spin_end) {
    }
    if (remaining_.load(std::memory_order_acquire) > 0) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
    }
}

// -------------------- DirectNeuralRanker --------------------

bool DirectNeuralRanker::runtime_has_sdot() {
#if !NRV4_CAN_RUNTIME_DOTPROD
    return false;
#elif defined(__ARM_FEATURE_DOTPROD) || defined(__APPLE__)
    return true;
#elif defined(__linux__)
    static const bool supported = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
    return supported;
#else
    return false;
#endif
}

const char * DirectNeuralRanker::active_kernel_name() const {
    switch (resolved_kernel_) {
        case KernelMode::SDOT: return "arm64_sdot_4x4";
        case KernelMode::NEON_FALLBACK: return "arm64_neon_fallback";
        default: return "portable_scalar";
    }
}

uint32_t DirectNeuralRanker::compute_crc32(const uint8_t * data, size_t len) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        init = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        // Zero out the 4-byte crc32 field at offset 56..59 inside the 64B header
        const uint8_t b = (i >= 56 && i < 60) ? 0u : data[i];
        crc = table[(crc ^ b) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

std::string DirectNeuralRanker::clip_left_utf8(const std::string & s, int32_t max_chars) {
    if (max_chars <= 0 || s.empty()) return {};
    std::vector<size_t> starts;
    starts.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        starts.push_back(i);
        i += std::min(utf8_char_len(static_cast<unsigned char>(s[i])), s.size() - i);
    }
    if (static_cast<int32_t>(starts.size()) <= max_chars) return s;
    return s.substr(starts[starts.size() - static_cast<size_t>(max_chars)]);
}

std::string DirectNeuralRanker::clip_right_utf8(const std::string & s, int32_t max_chars) {
    if (max_chars <= 0 || s.empty()) return {};
    size_t i = 0;
    int32_t cnt = 0;
    while (i < s.size() && cnt < max_chars) {
        i += std::min(utf8_char_len(static_cast<unsigned char>(s[i])), s.size() - i);
        ++cnt;
    }
    return s.substr(0, i);
}

void DirectNeuralRanker::unload() {
    pool_.shutdown();
    if (map_ptr_ != nullptr && map_ptr_ != MAP_FAILED) {
        munmap(map_ptr_, map_len_);
    }
    map_ptr_ = nullptr;
    map_len_ = 0;
    file_base_ = nullptr;
    file_len_ = 0;
    loaded_ = false;
    ctx_cache_valid_ = false;
    ctx_layers_.clear();
    cand_layers_.clear();
    arena_buf_.clear();
}

bool DirectNeuralRanker::load_file(const std::string & path, const RankerOptions & opts) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Nrv4Header))) {
        close(fd);
        return false;
    }
    const bool ok = load_fd_offset(fd, 0, static_cast<uint64_t>(st.st_size), opts);
    close(fd);
    return ok;
}

bool DirectNeuralRanker::load_fd_offset(int fd, uint64_t start_offset, uint64_t byte_length,
                                        const RankerOptions & opts) {
    unload();
    if (byte_length < sizeof(Nrv4Header)) return false;

    const long ps = sysconf(_SC_PAGESIZE);
    const uint64_t page_size = (ps > 0) ? static_cast<uint64_t>(ps) : 4096ull;
    const uint64_t aligned_off = start_offset & ~(page_size - 1ull);
    const uint64_t delta = start_offset - aligned_off;
    const size_t total_map = static_cast<size_t>(byte_length + delta);

    void * ptr = mmap(nullptr, total_map, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(aligned_off));
    if (ptr == MAP_FAILED) {
        return false;
    }
    map_ptr_ = ptr;
    map_len_ = total_map;
    file_base_ = static_cast<const uint8_t *>(ptr) + delta;
    file_len_ = static_cast<size_t>(byte_length);

    if (!init_from_mapped_memory(file_base_, file_len_, opts)) {
        unload();
        return false;
    }
    return true;
}

bool DirectNeuralRanker::init_from_mapped_memory(const uint8_t * base, size_t len, const RankerOptions & opts) {
    opts_ = opts;
    std::memcpy(&hdr_, base, sizeof(Nrv4Header));
    if (hdr_.magic != kNrv4Magic || hdr_.version != kNrv4Version) return false;
    if (hdr_.file_size != len || hdr_.vocab_offset < 64 || hdr_.weights_offset <= hdr_.vocab_offset ||
        hdr_.weights_offset >= len) {
        return false;
    }
    if (hdr_.hidden_size == 0 || hdr_.n_heads == 0 || (hdr_.hidden_size % hdr_.n_heads) != 0) {
        return false;
    }
    if (opts.verify_crc32 && compute_crc32(base, len) != hdr_.crc32) {
        return false;
    }

    // Resolve active kernel
    if (opts.kernel_mode == KernelMode::SCALAR) {
        resolved_kernel_ = KernelMode::SCALAR;
    } else if (opts.kernel_mode == KernelMode::NEON_FALLBACK) {
#if NRV4_USE_NEON
        resolved_kernel_ = KernelMode::NEON_FALLBACK;
#else
        resolved_kernel_ = KernelMode::SCALAR;
#endif
    } else if (opts.kernel_mode == KernelMode::SDOT) {
        if (!runtime_has_sdot()) return false;
        resolved_kernel_ = KernelMode::SDOT;
    } else {
        if (runtime_has_sdot()) {
            resolved_kernel_ = KernelMode::SDOT;
        } else {
#if NRV4_USE_NEON
            resolved_kernel_ = KernelMode::NEON_FALLBACK;
#else
            resolved_kernel_ = KernelMode::SCALAR;
#endif
        }
    }

    const bool tok_ok = (hdr_.flags & kFlagFlatTrie)
        ? tokenizer_.load_flat_mmap(base + hdr_.vocab_offset,
                                    hdr_.weights_offset - hdr_.vocab_offset,
                                    hdr_.vocab_size)
        : tokenizer_.load_from_buffer(base + hdr_.vocab_offset,
                                      hdr_.weights_offset - hdr_.vocab_offset,
                                      hdr_.vocab_size);
    if (!tok_ok) {
        return false;
    }

    // Bind zero-copy tensor views inside weights section (each tensor 64B-aligned relative to weights_offset)
    size_t cursor = hdr_.weights_offset;
    auto take_bytes = [&](size_t bytes) -> const uint8_t * {
        cursor = align64(cursor);
        if (cursor + bytes > len) return nullptr;
        const uint8_t * p = base + cursor;
        cursor += bytes;
        return p;
    };
    auto take_f32 = [&](size_t count) -> const float * {
        return reinterpret_cast<const float *>(take_bytes(count * sizeof(float)));
    };
    auto take_i8 = [&](size_t count) -> const int8_t * {
        return reinterpret_cast<const int8_t *>(take_bytes(count));
    };
    auto take_linear = [&](QuantLinearView & lv, uint32_t in_d, uint32_t out_d) -> bool {
        lv.in_dim = in_d;
        lv.out_dim = out_d;
        lv.weights = take_i8(static_cast<size_t>(out_d) * in_d);
        lv.scales = take_f32(out_d);
        return lv.weights != nullptr && lv.scales != nullptr;
    };

    const uint32_t V = hdr_.vocab_size;
    const uint32_t D = hdr_.d_emb;
    const uint32_t H = hdr_.hidden_size;
    const uint32_t F = hdr_.ffn_dim;

    emb_weights_ = take_i8(static_cast<size_t>(V) * D);
    emb_scales_ = take_f32(V);
    if (!emb_weights_ || !emb_scales_) return false;

    has_proj_ = (D != H);
    if (has_proj_) {
        if (!take_linear(w_proj_, D, H)) return false;
    }

    ctx_layers_.resize(hdr_.l_ctx);
    for (uint16_t l = 0; l < hdr_.l_ctx; ++l) {
        auto & ly = ctx_layers_[l];
        ly.norm1 = take_f32(H);
        if (!ly.norm1 || !take_linear(ly.wq, H, H) || !take_linear(ly.wk, H, H) ||
            !take_linear(ly.wv, H, H) || !take_linear(ly.wo, H, H)) return false;
        ly.norm2 = take_f32(H);
        if (!ly.norm2 || !take_linear(ly.w_up, H, F) || !take_linear(ly.w_down, F, H)) return false;
    }

    cand_layers_.resize(hdr_.l_cand);
    for (uint16_t l = 0; l < hdr_.l_cand; ++l) {
        auto & ly = cand_layers_[l];
        ly.norm1 = take_f32(H);
        if (!ly.norm1 || !take_linear(ly.sq, H, H) || !take_linear(ly.sk, H, H) ||
            !take_linear(ly.sv, H, H) || !take_linear(ly.so, H, H)) return false;
        ly.norm2 = take_f32(H);
        if (!ly.norm2 || !take_linear(ly.cq, H, H) || !take_linear(ly.ck, H, H) ||
            !take_linear(ly.cv, H, H) || !take_linear(ly.co, H, H)) return false;
        ly.norm3 = take_f32(H);
        if (!ly.norm3 || !take_linear(ly.w_up, H, F) || !take_linear(ly.w_down, F, H)) return false;
    }

    final_norm_ = take_f32(H);
    if (!final_norm_) return false;
    is_sn_tcdr_ = (hdr_.flags & 0x02u) != 0u;
    has_out_proj_ = false;
    if (is_sn_tcdr_) {
        if (H != D) {
            has_out_proj_ = true;
            if (!take_linear(w_out_proj_, H, D)) return false;
        }
        vocab_bias_ = take_f32(hdr_.vocab_size);
        logz_w1_ = take_f32(32u * H);
        logz_b1_ = take_f32(32u);
        logz_w2_ = take_f32(32u);
        const float * lb2 = take_f32(1u);
        if (!vocab_bias_ || !logz_w1_ || !logz_b1_ || !logz_w2_ || !lb2) return false;
        logz_b2_ = *lb2;
        w_score_ = nullptr;
        e_style_head_ = nullptr;
        b_score_ = 0.0f;
    } else {
        w_score_ = take_f32(H);
        e_style_head_ = take_f32(static_cast<size_t>(hdr_.n_styles) * H);
        const float * b_ptr = take_f32(1);
        if (!w_score_ || !e_style_head_ || !b_ptr) return false;
        b_score_ = *b_ptr;
    }

    // Precompute RoPE tables
    const uint32_t d_head = H / hdr_.n_heads;
    const uint32_t half = d_head / 2;
    const uint32_t max_pos = std::max<uint32_t>(hdr_.max_ctx_len, hdr_.max_cand_len) + 4;
    rope_cos_.resize(static_cast<size_t>(max_pos) * half);
    rope_sin_.resize(static_cast<size_t>(max_pos) * half);
    for (uint32_t p = 0; p < max_pos; ++p) {
        for (uint32_t i = 0; i < half; ++i) {
            const double freq = 1.0 / std::pow(static_cast<double>(hdr_.rope_theta),
                                               (2.0 * static_cast<double>(i)) / static_cast<double>(d_head));
            const double ang = static_cast<double>(p) * freq;
            rope_cos_[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
            rope_sin_[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
        }
    }

    allocate_arena();
    pool_.init(opts.n_threads);

    static std::atomic<uint64_t> s_gen{1};
    model_generation_ = s_gen.fetch_add(1, std::memory_order_relaxed);
    ctx_cache_valid_ = false;
    loaded_ = true;
    return true;
}

void DirectNeuralRanker::allocate_arena() {
    const size_t max_ctx = hdr_.max_ctx_len;
    const size_t max_trie = static_cast<size_t>(std::max<int32_t>(opts_.trie_arena_cap, hdr_.max_cand_len + 2));
    const size_t max_tok = std::max(max_ctx, max_trie);
    const size_t max_kv = std::max(max_ctx, max_trie);
    const size_t H = hdr_.hidden_size;
    const size_t F = hdr_.ffn_dim;
    const size_t D = hdr_.d_emb;
    const size_t max_in = std::max({H, F, D});

    size_t off = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        off = align64(off);
        const size_t start = off;
        off += bytes;
        return start;
    };

    const size_t o_ck = reserve(static_cast<size_t>(hdr_.l_cand) * max_ctx * H * sizeof(float));
    const size_t o_cv = reserve(static_cast<size_t>(hdr_.l_cand) * max_ctx * H * sizeof(float));
    const size_t o_x = reserve(max_tok * H * sizeof(float));
    const size_t o_norm = reserve(max_tok * H * sizeof(float));
    const size_t o_q = reserve(max_tok * H * sizeof(float));
    const size_t o_k = reserve(max_tok * H * sizeof(float));
    const size_t o_v = reserve(max_tok * H * sizeof(float));
    const size_t o_o = reserve(max_tok * H * sizeof(float));
    const size_t o_ffn = reserve(max_tok * F * sizeof(float));
    const size_t o_attn = reserve(static_cast<size_t>(hdr_.n_heads) * max_tok * max_kv * sizeof(float));
    const size_t o_qi8 = reserve(max_tok * max_in * sizeof(int8_t));
    const size_t o_qsc = reserve(max_tok * sizeof(float));
    const size_t o_emb = reserve(max_tok * D * sizeof(float));

    arena_buf_.assign(off + 64, 0u);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(arena_buf_.data());
    uint8_t * base = reinterpret_cast<uint8_t *>((raw + 63u) & ~static_cast<uintptr_t>(63u));

    cached_cross_k_ = reinterpret_cast<float *>(base + o_ck);
    cached_cross_v_ = reinterpret_cast<float *>(base + o_cv);
    buf_x_ = reinterpret_cast<float *>(base + o_x);
    buf_norm_ = reinterpret_cast<float *>(base + o_norm);
    buf_q_ = reinterpret_cast<float *>(base + o_q);
    buf_k_ = reinterpret_cast<float *>(base + o_k);
    buf_v_ = reinterpret_cast<float *>(base + o_v);
    buf_o_ = reinterpret_cast<float *>(base + o_o);
    buf_ffn_ = reinterpret_cast<float *>(base + o_ffn);
    buf_attn_ = reinterpret_cast<float *>(base + o_attn);
    buf_qint8_ = reinterpret_cast<int8_t *>(base + o_qi8);
    buf_qscale_ = reinterpret_cast<float *>(base + o_qsc);
    buf_emb_tmp_ = reinterpret_cast<float *>(base + o_emb);
}

void DirectNeuralRanker::run_linear_int8(const float * x, int32_t rows,
                                         const QuantLinearView & w, float * y) {
    for (int32_t r = 0; r < rows; ++r) {
        quantize_row_sym_int8(x + static_cast<size_t>(r) * w.in_dim, w.in_dim,
                              buf_qint8_ + static_cast<size_t>(r) * w.in_dim, buf_qscale_[r]);
    }
    const int32_t out_dim = static_cast<int32_t>(w.out_dim);
    pool_.parallel_for_chunks(out_dim, [&](int32_t o0, int32_t o1) {
        if (resolved_kernel_ == KernelMode::SDOT) {
#if NRV4_CAN_RUNTIME_DOTPROD
            gemm_int8_sdot_range(buf_qint8_, buf_qscale_, rows, w.weights, w.scales,
                                 w.in_dim, w.out_dim, o0, o1, y);
            return;
#endif
        }
        if (resolved_kernel_ == KernelMode::NEON_FALLBACK) {
#if NRV4_USE_NEON
            gemm_int8_neon_fallback_range(buf_qint8_, buf_qscale_, rows, w.weights, w.scales,
                                          w.in_dim, w.out_dim, o0, o1, y);
            return;
#endif
        }
        gemm_int8_scalar_range(buf_qint8_, buf_qscale_, rows, w.weights, w.scales,
                               w.in_dim, w.out_dim, o0, o1, y);
    });
}

ScoreMetrics DirectNeuralRanker::score(
    const std::string & left,
    const std::string & right,
    const std::vector<std::string> & candidates,
    uint8_t style_id,
    double timeout_ms,
    const std::atomic<int64_t> * cancel_revision,
    int64_t expected_revision) {
    ScoreMetrics out;
    if (!loaded_ || candidates.empty()) return out;

    const auto t0 = Clock::now();
    const bool has_deadline = (timeout_ms > 0.0);
    const auto deadline = t0 + std::chrono::duration_cast<Clock::duration>(
                                   std::chrono::duration<double, std::milli>(timeout_ms));

    const size_t K = candidates.size();
    out.scores.assign(K, 0.0f);
    out.token_lengths.assign(K, 0);
    out.byte_fallback_counts.assign(K, 0);

    if (style_id >= hdr_.n_styles) style_id = 0;

    // 1. Tokenize left, right, and candidates
    const auto t_tok0 = Clock::now();
    const std::string clip_l = clip_left_utf8(left, opts_.max_left_chars);
    const std::string clip_r = clip_right_utf8(right, opts_.max_right_chars);
    int32_t dummy_bfb = 0;
    tokenizer_.encode(clip_l, tmp_left_ids_, dummy_bfb);
    tokenizer_.encode(clip_r, tmp_right_ids_, dummy_bfb);

    // Deterministic X_ctx truncation: [STYLE_*] + L_tail + [SEP] + R_head + [EOS] (<= max_ctx_len)
    const int32_t max_ctx = hdr_.max_ctx_len;
    const int32_t r_keep = std::min<int32_t>(static_cast<int32_t>(tmp_right_ids_.size()),
                                             std::min<int32_t>(opts_.max_right_tokens, max_ctx - 3));
    const int32_t l_budget = std::max<int32_t>(0, (max_ctx - 3) - r_keep);
    const int32_t l_keep = std::min<int32_t>(static_cast<int32_t>(tmp_left_ids_.size()), l_budget);
    const size_t l_start = tmp_left_ids_.size() - static_cast<size_t>(l_keep);

    tmp_ctx_ids_.clear();
    tmp_ctx_ids_.push_back(style_id_to_token(style_id));
    tmp_ctx_ids_.insert(tmp_ctx_ids_.end(), tmp_left_ids_.begin() + static_cast<std::ptrdiff_t>(l_start), tmp_left_ids_.end());
    tmp_ctx_ids_.push_back(kTokSep);
    tmp_ctx_ids_.insert(tmp_ctx_ids_.end(), tmp_right_ids_.begin(), tmp_right_ids_.begin() + r_keep);
    tmp_ctx_ids_.push_back(kTokEos);
    const int32_t T_ctx = static_cast<int32_t>(tmp_ctx_ids_.size());
    out.ctx_tokens = T_ctx;

    tmp_cand_ids_.resize(K);
    tmp_cand_bfb_.resize(K);
    for (size_t k = 0; k < K; ++k) {
        tokenizer_.encode(candidates[k], tmp_cand_ids_[k], tmp_cand_bfb_[k]);
        out.token_lengths[k] = static_cast<int32_t>(tmp_cand_ids_[k].size());
        out.byte_fallback_counts[k] = tmp_cand_bfb_[k];
        if (static_cast<int32_t>(tmp_cand_ids_[k].size()) > hdr_.max_cand_len) {
            // Hard batch-independence guard: never drop prefix tokens independently in C++
            out.fallback_overflow = true;
            out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return out;
        }
    }
    out.tokenize_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_tok0).count();

    // Helper: embed token IDs into buf_x_ [rows, H]
    const uint32_t H = hdr_.hidden_size;
    const uint32_t D = hdr_.d_emb;
    const uint32_t n_heads = hdr_.n_heads;
    const uint32_t d_head = H / n_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

    auto embed_tokens = [&](const int32_t * ids, int32_t count) {
        float * dst = has_proj_ ? buf_emb_tmp_ : buf_x_;
        for (int32_t r = 0; r < count; ++r) {
            const uint32_t tid = static_cast<uint32_t>(ids[r] >= 0 && ids[r] < static_cast<int32_t>(hdr_.vocab_size) ? ids[r] : kTokUnk);
            const int8_t * row_w = emb_weights_ + static_cast<size_t>(tid) * D;
            const float sc = emb_scales_[tid];
            float * out_row = dst + static_cast<size_t>(r) * D;
            for (uint32_t j = 0; j < D; ++j) {
                out_row[j] = static_cast<float>(row_w[j]) * sc;
            }
        }
        if (has_proj_) {
            run_linear_int8(buf_emb_tmp_, count, w_proj_, buf_x_);
        }
    };

    // 2. Context Encoder (cached by ContextCacheKey{left_tokens, right_tokens, style_id, model_generation})
    const auto t_ctx0 = Clock::now();
    ContextCacheKey req_key;
    req_key.left_tokens.assign(tmp_left_ids_.begin() + static_cast<std::ptrdiff_t>(l_start), tmp_left_ids_.end());
    req_key.right_tokens.assign(tmp_right_ids_.begin(), tmp_right_ids_.begin() + r_keep);
    req_key.style_id = style_id;
    req_key.model_generation = model_generation_;

    if (ctx_cache_valid_ && cached_t_ctx_ == T_ctx && ctx_cache_key_ == req_key) {
        out.context_cache_hit = true;
    } else {
        out.context_cache_hit = false;
        ctx_cache_valid_ = false;  // Invalidate BEFORE mutating cached_cross_k_/v_

        embed_tokens(tmp_ctx_ids_.data(), T_ctx);
        for (uint16_t l = 0; l < hdr_.l_ctx; ++l) {
            if (is_cancelled(cancel_revision, expected_revision, has_deadline, deadline)) {
                out.timed_out = true;
                out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                return out;
            }
            const auto & ly = ctx_layers_[l];
            rms_norm(buf_x_, ly.norm1, T_ctx, H, hdr_.rms_norm_eps, buf_norm_);
            run_linear_int8(buf_norm_, T_ctx, ly.wq, buf_q_);
            run_linear_int8(buf_norm_, T_ctx, ly.wk, buf_k_);
            run_linear_int8(buf_norm_, T_ctx, ly.wv, buf_v_);
            apply_rope_inplace(buf_q_, T_ctx, nullptr, n_heads, d_head, rope_cos_.data(), rope_sin_.data());
            apply_rope_inplace(buf_k_, T_ctx, nullptr, n_heads, d_head, rope_cos_.data(), rope_sin_.data());

            // Bidirectional Multi-Head Self-Attention (FP32)
            std::memset(buf_o_, 0, static_cast<size_t>(T_ctx) * H * sizeof(float));
            pool_.parallel_for_chunks(static_cast<int32_t>(n_heads), [&](int32_t h0, int32_t h1) {
                for (int32_t h = h0; h < h1; ++h) {
                    const size_t h_off = static_cast<size_t>(h) * d_head;
                    float * sc_base = buf_attn_ + static_cast<size_t>(h) * hdr_.max_ctx_len * hdr_.max_ctx_len;
                    for (int32_t i = 0; i < T_ctx; ++i) {
                        const float * qi = buf_q_ + static_cast<size_t>(i) * H + h_off;
                        float * row_s = sc_base + static_cast<size_t>(i) * T_ctx;
                        float mx = -std::numeric_limits<float>::infinity();
                        for (int32_t j = 0; j < T_ctx; ++j) {
                            const float * kj = buf_k_ + static_cast<size_t>(j) * H + h_off;
                            const float s = dot_f32(qi, kj, d_head) * attn_scale;
                            row_s[j] = s;
                            if (s > mx) mx = s;
                        }
                        float sum = 0.0f;
                        for (int32_t j = 0; j < T_ctx; ++j) {
                            const float e = std::expf(row_s[j] - mx);
                            row_s[j] = e;
                            sum += e;
                        }
                        const float inv = 1.0f / sum;
                        float * oi = buf_o_ + static_cast<size_t>(i) * H + h_off;
                        for (int32_t j = 0; j < T_ctx; ++j) {
                            const float * vj = buf_v_ + static_cast<size_t>(j) * H + h_off;
                            axpy_f32(oi, vj, row_s[j] * inv, d_head);
                        }
                    }
                }
            });
            run_linear_int8(buf_o_, T_ctx, ly.wo, buf_norm_);
            add_residual_inplace(buf_x_, buf_norm_, static_cast<size_t>(T_ctx) * H);

            // GELU FFN
            rms_norm(buf_x_, ly.norm2, T_ctx, H, hdr_.rms_norm_eps, buf_norm_);
            run_linear_int8(buf_norm_, T_ctx, ly.w_up, buf_ffn_);
            gelu_inplace(buf_ffn_, static_cast<size_t>(T_ctx) * hdr_.ffn_dim);
            run_linear_int8(buf_ffn_, T_ctx, ly.w_down, buf_o_);
            add_residual_inplace(buf_x_, buf_o_, static_cast<size_t>(T_ctx) * H);
        }

        // Pre-project Cross-Attention K_ctx, V_ctx for all l_cand layers ONCE
        for (uint16_t l = 0; l < hdr_.l_cand; ++l) {
            if (is_cancelled(cancel_revision, expected_revision, has_deadline, deadline)) {
                out.timed_out = true;
                out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                return out;
            }
            float * ck_l = cached_cross_k_ + static_cast<size_t>(l) * hdr_.max_ctx_len * H;
            float * cv_l = cached_cross_v_ + static_cast<size_t>(l) * hdr_.max_ctx_len * H;
            run_linear_int8(buf_x_, T_ctx, cand_layers_[l].ck, ck_l);
            run_linear_int8(buf_x_, T_ctx, cand_layers_[l].cv, cv_l);
        }

        ctx_cache_key_ = std::move(req_key);
        cached_t_ctx_ = T_ctx;
        ctx_cache_valid_ = true;  // Only mark valid after ALL layers completed cleanly!
    }
    out.context_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ctx0).count();

    // 3. Candidate Trie-Shared Causal Cross-Attention Decoder with zero-alloc sub-batch partitioning
    const auto t_cand0 = Clock::now();
    const int32_t trie_cap = std::max<int32_t>(opts_.trie_arena_cap, hdr_.max_cand_len + 2);

    struct TrieNode {
        int32_t token = kTokBosCand;
        int32_t parent = -1;
        int32_t depth = 0;
        std::vector<std::pair<int32_t, int32_t>> children;
    };

    // Precompute effective style scoring vector w_eff = w_score + e_style_head[style_id] (v1 head only)
    std::vector<float> w_eff;
    if (!is_sn_tcdr_) {
        w_eff.resize(H);
        const float * es = e_style_head_ + static_cast<size_t>(style_id) * H;
        for (uint32_t j = 0; j < H; ++j) w_eff[j] = w_score_[j] + es[j];
    }

    size_t cand_cursor = 0;
    while (cand_cursor < K) {
        std::vector<TrieNode> nodes;
        nodes.reserve(static_cast<size_t>(trie_cap));
        nodes.push_back(TrieNode{kTokBosCand, -1, 0, {}});  // root = 0

        std::vector<size_t> batch_cands;
        std::vector<int32_t> batch_leaf;

        while (cand_cursor < K) {
            const auto & toks = tmp_cand_ids_[cand_cursor];
            // Count how many new nodes this candidate would add
            int32_t cur = 0;
            int32_t new_needed = 0;
            for (int32_t tid : toks) {
                int32_t nxt = -1;
                if (cur >= 0) {
                    for (const auto & ch : nodes[static_cast<size_t>(cur)].children) {
                        if (ch.first == tid) { nxt = ch.second; break; }
                    }
                }
                if (nxt < 0) {
                    ++new_needed;
                    cur = -1;
                } else {
                    cur = nxt;
                }
            }
            if (!batch_cands.empty() && static_cast<int32_t>(nodes.size()) + new_needed > trie_cap) {
                break;  // Partition into next sub-batch with bit-exact scores!
            }
            // Insert candidate path into Trie
            cur = 0;
            for (int32_t tid : toks) {
                int32_t nxt = -1;
                for (const auto & ch : nodes[static_cast<size_t>(cur)].children) {
                    if (ch.first == tid) { nxt = ch.second; break; }
                }
                if (nxt < 0) {
                    nxt = static_cast<int32_t>(nodes.size());
                    nodes[static_cast<size_t>(cur)].children.emplace_back(tid, nxt);
                    nodes.push_back(TrieNode{tid, cur, nodes[static_cast<size_t>(cur)].depth + 1, {}});
                }
                cur = nxt;
            }
            batch_cands.push_back(cand_cursor);
            batch_leaf.push_back(cur);
            ++cand_cursor;
        }

        const int32_t N = static_cast<int32_t>(nodes.size());
        out.total_trie_nodes += N;
        ++out.sub_batches;

        std::vector<int32_t> trie_toks(static_cast<size_t>(N));
        std::vector<int32_t> trie_depths(static_cast<size_t>(N));
        for (int32_t u = 0; u < N; ++u) {
            trie_toks[static_cast<size_t>(u)] = nodes[static_cast<size_t>(u)].token;
            trie_depths[static_cast<size_t>(u)] = nodes[static_cast<size_t>(u)].depth;
        }

        // Precompute ancestor chains once per sub-batch for fast Trie-causal self-attention
        std::vector<std::vector<int32_t>> ancestors(static_cast<size_t>(N));
        for (int32_t u = 0; u < N; ++u) {
            auto & anc = ancestors[static_cast<size_t>(u)];
            anc.reserve(static_cast<size_t>(nodes[static_cast<size_t>(u)].depth + 1));
            for (int32_t p = u; p >= 0; p = nodes[static_cast<size_t>(p)].parent) {
                anc.push_back(p);
            }
        }

        embed_tokens(trie_toks.data(), N);

        const auto t_bb0 = Clock::now();
        for (uint16_t l = 0; l < hdr_.l_cand; ++l) {
            if (is_cancelled(cancel_revision, expected_revision, has_deadline, deadline)) {
                out.timed_out = true;
                out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                return out;
            }
            const auto & ly = cand_layers_[l];

            // 3a. Trie Causal Self-Attention (depth-based RoPE + ancestor-path mask)
            rms_norm(buf_x_, ly.norm1, N, H, hdr_.rms_norm_eps, buf_norm_);
            run_linear_int8(buf_norm_, N, ly.sq, buf_q_);
            run_linear_int8(buf_norm_, N, ly.sk, buf_k_);
            run_linear_int8(buf_norm_, N, ly.sv, buf_v_);
            apply_rope_inplace(buf_q_, N, trie_depths.data(), n_heads, d_head, rope_cos_.data(), rope_sin_.data());
            apply_rope_inplace(buf_k_, N, trie_depths.data(), n_heads, d_head, rope_cos_.data(), rope_sin_.data());

            std::memset(buf_o_, 0, static_cast<size_t>(N) * H * sizeof(float));
            pool_.parallel_for_chunks(static_cast<int32_t>(n_heads), [&](int32_t h0, int32_t h1) {
                std::vector<float> tmp_s(static_cast<size_t>(hdr_.max_cand_len + 4));
                for (int32_t h = h0; h < h1; ++h) {
                    const size_t h_off = static_cast<size_t>(h) * d_head;
                    for (int32_t u = 0; u < N; ++u) {
                        const auto & anc = ancestors[static_cast<size_t>(u)];
                        const size_t m = anc.size();
                        const float * qu = buf_q_ + static_cast<size_t>(u) * H + h_off;
                        float mx = -std::numeric_limits<float>::infinity();
                        for (size_t idx = 0; idx < m; ++idx) {
                            const float * ka = buf_k_ + static_cast<size_t>(anc[idx]) * H + h_off;
                            const float s = dot_f32(qu, ka, d_head) * attn_scale;
                            tmp_s[idx] = s;
                            if (s > mx) mx = s;
                        }
                        float sum = 0.0f;
                        for (size_t idx = 0; idx < m; ++idx) {
                            const float e = std::expf(tmp_s[idx] - mx);
                            tmp_s[idx] = e;
                            sum += e;
                        }
                        const float inv = 1.0f / sum;
                        float * ou = buf_o_ + static_cast<size_t>(u) * H + h_off;
                        for (size_t idx = 0; idx < m; ++idx) {
                            const float * va = buf_v_ + static_cast<size_t>(anc[idx]) * H + h_off;
                            axpy_f32(ou, va, tmp_s[idx] * inv, d_head);
                        }
                    }
                }
            });
            run_linear_int8(buf_o_, N, ly.so, buf_norm_);
            add_residual_inplace(buf_x_, buf_norm_, static_cast<size_t>(N) * H);

            // 3b. Cross-Attention to cached (K_ctx^{(l)}, V_ctx^{(l)})
            rms_norm(buf_x_, ly.norm2, N, H, hdr_.rms_norm_eps, buf_norm_);
            run_linear_int8(buf_norm_, N, ly.cq, buf_q_);
            const float * ck_l = cached_cross_k_ + static_cast<size_t>(l) * hdr_.max_ctx_len * H;
            const float * cv_l = cached_cross_v_ + static_cast<size_t>(l) * hdr_.max_ctx_len * H;

            std::memset(buf_o_, 0, static_cast<size_t>(N) * H * sizeof(float));
            pool_.parallel_for_chunks(static_cast<int32_t>(n_heads), [&](int32_t h0, int32_t h1) {
                std::vector<float> tmp_s(static_cast<size_t>(hdr_.max_ctx_len));
                for (int32_t h = h0; h < h1; ++h) {
                    const size_t h_off = static_cast<size_t>(h) * d_head;
                    for (int32_t u = 0; u < N; ++u) {
                        const float * qu = buf_q_ + static_cast<size_t>(u) * H + h_off;
                        float mx = -std::numeric_limits<float>::infinity();
                        for (int32_t j = 0; j < T_ctx; ++j) {
                            const float * kj = ck_l + static_cast<size_t>(j) * H + h_off;
                            const float s = dot_f32(qu, kj, d_head) * attn_scale;
                            tmp_s[static_cast<size_t>(j)] = s;
                            if (s > mx) mx = s;
                        }
                        float sum = 0.0f;
                        for (int32_t j = 0; j < T_ctx; ++j) {
                            const float e = std::expf(tmp_s[static_cast<size_t>(j)] - mx);
                            tmp_s[static_cast<size_t>(j)] = e;
                            sum += e;
                        }
                        const float inv = 1.0f / sum;
                        float * ou = buf_o_ + static_cast<size_t>(u) * H + h_off;
                        for (int32_t j = 0; j < T_ctx; ++j) {
                            const float * vj = cv_l + static_cast<size_t>(j) * H + h_off;
                            axpy_f32(ou, vj, tmp_s[static_cast<size_t>(j)] * inv, d_head);
                        }
                    }
                }
            });
            run_linear_int8(buf_o_, N, ly.co, buf_norm_);
            add_residual_inplace(buf_x_, buf_norm_, static_cast<size_t>(N) * H);

            // 3c. GELU FFN
            rms_norm(buf_x_, ly.norm3, N, H, hdr_.rms_norm_eps, buf_norm_);
            run_linear_int8(buf_norm_, N, ly.w_up, buf_ffn_);
            gelu_inplace(buf_ffn_, static_cast<size_t>(N) * hdr_.ffn_dim);
            run_linear_int8(buf_ffn_, N, ly.w_down, buf_o_);
            add_residual_inplace(buf_x_, buf_o_, static_cast<size_t>(N) * H);
        }
        const auto t_hd0 = Clock::now();
        out.backbone_ms += std::chrono::duration<double, std::milli>(t_hd0 - t_bb0).count();

        // 3d. Final RMSNorm + scoring head
        rms_norm(buf_x_, final_norm_, N, H, hdr_.rms_norm_eps, buf_norm_);
        std::vector<float> path_sum(static_cast<size_t>(N), 0.0f);
        if (is_sn_tcdr_) {
            const float * u_base = buf_norm_;
            if (has_out_proj_) {
                run_linear_int8(buf_norm_, N, w_out_proj_, buf_emb_tmp_);
                u_base = buf_emb_tmp_;
            }
            std::vector<float> logz(static_cast<size_t>(N), 0.0f);
            float lz_hid[32];
            for (int32_t u = 0; u < N; ++u) {
                const float * hu = buf_norm_ + static_cast<size_t>(u) * H;
                for (int32_t j = 0; j < 32; ++j) {
                    lz_hid[j] = dot_f32(logz_w1_ + static_cast<size_t>(j) * H, hu, H) + logz_b1_[j];
                }
                gelu_inplace(lz_hid, 32);
                logz[static_cast<size_t>(u)] = dot_f32(logz_w2_, lz_hid, 32) + logz_b2_;
            }
            auto eval_sn_tok = [&](int32_t node_idx, int32_t target_tok) -> float {
                const uint32_t tid = (target_tok >= 0 && static_cast<uint32_t>(target_tok) < hdr_.vocab_size)
                                         ? static_cast<uint32_t>(target_tok)
                                         : static_cast<uint32_t>(kTokUnk);
                const float * uv = u_base + static_cast<size_t>(node_idx) * D;
                const int8_t * ew = emb_weights_ + static_cast<size_t>(tid) * D;
                float acc = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    acc += uv[d] * static_cast<float>(ew[d]);
                }
                return acc * emb_scales_[tid] + vocab_bias_[tid] - logz[static_cast<size_t>(node_idx)];
            };
            for (int32_t u = 1; u < N; ++u) {
                const int32_t par = nodes[static_cast<size_t>(u)].parent;
                path_sum[static_cast<size_t>(u)] =
                    path_sum[static_cast<size_t>(par)] + eval_sn_tok(par, nodes[static_cast<size_t>(u)].token);
            }
            for (size_t i = 0; i < batch_cands.size(); ++i) {
                const int32_t leaf = batch_leaf[i];
                out.scores[batch_cands[i]] =
                    (path_sum[static_cast<size_t>(leaf)] + eval_sn_tok(leaf, kTokEos)) * hdr_.score_scale;
            }
        } else {
            for (int32_t u = 1; u < N; ++u) {
                const float * zu = buf_norm_ + static_cast<size_t>(u) * H;
                const float logit = dot_f32(w_eff.data(), zu, H) + b_score_;
                const float delta = neg_softplus(logit);
                path_sum[static_cast<size_t>(u)] =
                    path_sum[static_cast<size_t>(nodes[static_cast<size_t>(u)].parent)] + delta;
            }
            for (size_t i = 0; i < batch_cands.size(); ++i) {
                out.scores[batch_cands[i]] =
                    path_sum[static_cast<size_t>(batch_leaf[i])] * hdr_.score_scale;
            }
        }
        out.head_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_hd0).count();
    }

    out.candidate_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_cand0).count();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return out;
}

}  // namespace nrv4
