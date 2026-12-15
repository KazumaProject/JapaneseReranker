#include "snlm_ranker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace nrv4 {

namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline size_t align64(size_t n) { return (n + 63u) & ~size_t(63u); }

uint32_t compute_crc32(const uint8_t * data, size_t len) {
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
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

inline void rms_norm_rows(const float * x, const float * w, float * out, int32_t n_rows, int32_t dim, float eps) {
    for (int32_t r = 0; r < n_rows; ++r) {
        const float * xr = x + static_cast<size_t>(r) * dim;
        float * orow = out + static_cast<size_t>(r) * dim;
        float ss = 0.0f;
        for (int32_t i = 0; i < dim; ++i) ss += xr[i] * xr[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
        for (int32_t i = 0; i < dim; ++i) orow[i] = xr[i] * inv * w[i];
    }
}

inline void apply_rope_vec(
    float * vec, int32_t n_heads, int32_t head_dim,
    const float * cos_row, const float * sin_row) {
    const int32_t half = head_dim / 2;
    for (int32_t h = 0; h < n_heads; ++h) {
        float * vh = vec + static_cast<size_t>(h) * head_dim;
        for (int32_t i = 0; i < half; ++i) {
            const float x1 = vh[i];
            const float x2 = vh[i + half];
            const float c = cos_row[i];
            const float s = sin_row[i];
            vh[i] = x1 * c - x2 * s;
            vh[i + half] = x2 * c + x1 * s;
        }
    }
}

/// Quantize M activation rows [M, K] into group-32 Q8_0 blocks (K % 32 == 0),
/// storing even indices [0..15] then odd indices [16..31] per block so NEON SDOT uses contiguous vld1q_s8!
inline void quantize_act_q8_0(
    const float * x, int32_t M, int32_t K,
    int8_t * xq, float * xs) {
    const int32_t nb = K / 32;
    for (int32_t m = 0; m < M; ++m) {
        const float * xm = x + static_cast<size_t>(m) * K;
        int8_t * qm = xq + static_cast<size_t>(m) * K;
        float * sm = xs + static_cast<size_t>(m) * nb;
        for (int32_t b = 0; b < nb; ++b) {
            const float * xb = xm + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float a = std::fabs(xb[i]);
                if (a > amax) amax = a;
            }
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sm[b] = sc;
            int8_t * q_ev = qm + b * 32;
            int8_t * q_od = q_ev + 16;
            for (int i = 0; i < 16; ++i) {
                int v0 = static_cast<int>(std::lrintf(xb[2 * i] * inv));
                int v1 = static_cast<int>(std::lrintf(xb[2 * i + 1] * inv));
                q_ev[i] = static_cast<int8_t>(std::max(-127, std::min(127, v0)));
                q_od[i] = static_cast<int8_t>(std::max(-127, std::min(127, v1)));
            }
        }
    }
}

/// Batched Q4_0 x Q8_0 GEMM slice over rows [r_start, r_end): Y[M, R] = X[M, K] @ W[R, K]^T
void q4_0_gemm_range(
    const Q4MatrixView & W,
    const int8_t * xq, const float * xs,
    int32_t M,
    int32_t r_start, int32_t r_end,
    float * Y) {
    const int32_t R = static_cast<int32_t>(W.rows);
    const int32_t K = static_cast<int32_t>(W.cols);
    const int32_t nb = K / 32;
    const int32_t row_bytes = K / 2;

    int8_t w_ev_buf[2048];
    int8_t w_od_buf[2048];
    float ws_buf[128];

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t bias_8 = vdupq_n_s8(8);

    for (int32_t r = r_start; r < r_end; ++r) {
        const uint8_t * wr = W.qs + static_cast<size_t>(r) * row_bytes;
        const uint16_t * wsr = W.sc + static_cast<size_t>(r) * nb;
        for (int32_t b = 0; b < nb; ++b) {
            const uint8x16_t packed = vld1q_u8(wr + b * 16);
            vst1q_s8(w_ev_buf + b * 16, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), bias_8));
            vst1q_s8(w_od_buf + b * 16, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias_8));
            ws_buf[b] = fp16_to_fp32(wsr[b]);
        }

        int32_t m = 0;
        for (; m + 3 < M; m += 4) {
            const int8_t * q0 = xq + static_cast<size_t>(m + 0) * K;
            const int8_t * q1 = xq + static_cast<size_t>(m + 1) * K;
            const int8_t * q2 = xq + static_cast<size_t>(m + 2) * K;
            const int8_t * q3 = xq + static_cast<size_t>(m + 3) * K;
            const float * s0 = xs + static_cast<size_t>(m + 0) * nb;
            const float * s1 = xs + static_cast<size_t>(m + 1) * nb;
            const float * s2 = xs + static_cast<size_t>(m + 2) * nb;
            const float * s3 = xs + static_cast<size_t>(m + 3) * nb;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (int32_t b = 0; b < nb; ++b) {
                const int8x16_t we = vld1q_s8(w_ev_buf + b * 16);
                const int8x16_t wo = vld1q_s8(w_od_buf + b * 16);
                const float ws = ws_buf[b];
                const int32_t bo = b * 32;

                int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, vld1q_s8(q0 + bo)), wo, vld1q_s8(q0 + bo + 16));
                int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, vld1q_s8(q1 + bo)), wo, vld1q_s8(q1 + bo + 16));
                int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, vld1q_s8(q2 + bo)), wo, vld1q_s8(q2 + bo + 16));
                int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, vld1q_s8(q3 + bo)), wo, vld1q_s8(q3 + bo + 16));

                acc0 += static_cast<float>(vaddvq_s32(d0)) * (ws * s0[b]);
                acc1 += static_cast<float>(vaddvq_s32(d1)) * (ws * s1[b]);
                acc2 += static_cast<float>(vaddvq_s32(d2)) * (ws * s2[b]);
                acc3 += static_cast<float>(vaddvq_s32(d3)) * (ws * s3[b]);
            }
            Y[static_cast<size_t>(m + 0) * R + r] = acc0;
            Y[static_cast<size_t>(m + 1) * R + r] = acc1;
            Y[static_cast<size_t>(m + 2) * R + r] = acc2;
            Y[static_cast<size_t>(m + 3) * R + r] = acc3;
        }
        for (; m < M; ++m) {
            const int8_t * q0 = xq + static_cast<size_t>(m) * K;
            const float * s0 = xs + static_cast<size_t>(m) * nb;
            float acc0 = 0.0f;
            for (int32_t b = 0; b < nb; ++b) {
                const int8x16_t we = vld1q_s8(w_ev_buf + b * 16);
                const int8x16_t wo = vld1q_s8(w_od_buf + b * 16);
                const int32_t bo = b * 32;
                int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, vld1q_s8(q0 + bo)), wo, vld1q_s8(q0 + bo + 16));
                acc0 += static_cast<float>(vaddvq_s32(d0)) * (ws_buf[b] * s0[b]);
            }
            Y[static_cast<size_t>(m) * R + r] = acc0;
        }
    }
#else
    for (int32_t r = r_start; r < r_end; ++r) {
        const uint8_t * wr = W.qs + static_cast<size_t>(r) * row_bytes;
        const uint16_t * wsr = W.sc + static_cast<size_t>(r) * nb;
        for (int32_t b = 0; b < nb; ++b) {
            const uint8_t * wb = wr + b * 16;
            for (int i = 0; i < 16; ++i) {
                w_ev_buf[b * 16 + i] = static_cast<int8_t>(static_cast<int>(wb[i] & 0x0Fu) - 8);
                w_od_buf[b * 16 + i] = static_cast<int8_t>(static_cast<int>(wb[i] >> 4) - 8);
            }
            ws_buf[b] = fp16_to_fp32(wsr[b]);
        }
        for (int32_t m = 0; m < M; ++m) {
            const int8_t * q0 = xq + static_cast<size_t>(m) * K;
            const float * s0 = xs + static_cast<size_t>(m) * nb;
            float acc = 0.0f;
            for (int32_t b = 0; b < nb; ++b) {
                const int8_t * qe = q0 + b * 32;
                const int8_t * qo = qe + 16;
                const int8_t * we = w_ev_buf + b * 16;
                const int8_t * wo = w_od_buf + b * 16;
                int32_t dot = 0;
                for (int i = 0; i < 16; ++i) {
                    dot += static_cast<int32_t>(we[i]) * static_cast<int32_t>(qe[i]) +
                           static_cast<int32_t>(wo[i]) * static_cast<int32_t>(qo[i]);
                }
                acc += static_cast<float>(dot) * (ws_buf[b] * s0[b]);
            }
            Y[static_cast<size_t>(m) * R + r] = acc;
        }
    }
#endif
}

void q4_0_gemm(
    const Q4MatrixView & W,
    const int8_t * xq, const float * xs,
    int32_t M,
    int32_t n_threads,
    float * Y) {
    const int32_t R = static_cast<int32_t>(W.rows);
    if (n_threads <= 1 || M < 4 || R < 128) {
        q4_0_gemm_range(W, xq, xs, M, 0, R, Y);
        return;
    }
    const int32_t nt = std::min<int32_t>(n_threads, 4);
    std::vector<std::thread> workers;
    workers.reserve(nt - 1);
    const int32_t chunk = (R + nt - 1) / nt;
    for (int32_t t = 1; t < nt; ++t) {
        const int32_t rs = t * chunk;
        const int32_t re = std::min(R, rs + chunk);
        if (rs < re) {
            workers.emplace_back([&, rs, re]() { q4_0_gemm_range(W, xq, xs, M, rs, re, Y); });
        }
    }
    q4_0_gemm_range(W, xq, xs, M, 0, std::min(R, chunk), Y);
    for (auto & th : workers) th.join();
}

}  // namespace

SnlmRanker::~SnlmRanker() { unload(); }

void SnlmRanker::unload() {
    if (mapped_ != nullptr) {
        munmap(mapped_, mapped_size_);
        mapped_ = nullptr;
        mapped_size_ = 0;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
    unique_layers_.clear();
    layer_map_.clear();
    clear_prefix_cache();
}

void SnlmRanker::clear_prefix_cache() {
    cached_prefix_ids_.clear();
    cached_prefix_last_h_.clear();
    for (auto & kv : prefix_k_) kv.clear();
    for (auto & kv : prefix_v_) kv.clear();
}

std::string SnlmRanker::kernel_name() const {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return "arm64_neon_sdot_q4_0_tile4";
#elif defined(__aarch64__) && defined(__ARM_NEON)
    return "arm64_scalar_q4_0";
#else
    return "scalar_q4_0";
#endif
}

bool SnlmRanker::load(const std::string & path, bool verify_crc32) {
    unload();
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SnlmHeader))) {
        unload();
        return false;
    }
    mapped_size_ = static_cast<size_t>(st.st_size);
    void * ptr = mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        unload();
        return false;
    }
    mapped_ = static_cast<uint8_t *>(ptr);
    std::memcpy(&hdr_, mapped_, sizeof(SnlmHeader));

    if (hdr_.magic != kSnlmMagic || hdr_.version != kSnlmVersion || hdr_.file_size != mapped_size_) {
        unload();
        return false;
    }
    if (verify_crc32) {
        const uint32_t actual = compute_crc32(mapped_ + 64, mapped_size_ - 64);
        if (actual != hdr_.crc32) {
            unload();
            return false;
        }
    }

    tie_emb_ = (hdr_.flags & 0x01u) != 0;
    const bool weight_share = (hdr_.flags & 0x02u) != 0;
    const bool emb_q4 = (hdr_.flags & 0x04u) != 0;

    size_t off = hdr_.weights_offset;
    auto take_f32 = [&](size_t count) -> const float * {
        off = align64(off);
        const float * p = reinterpret_cast<const float *>(mapped_ + off);
        off += count * sizeof(float);
        return p;
    };
    auto take_q4 = [&](uint32_t rows, uint32_t cols) -> Q4MatrixView {
        Q4MatrixView m;
        m.rows = rows;
        m.cols = cols;
        off = align64(off);
        m.qs = mapped_ + off;
        off += static_cast<size_t>(rows) * (cols / 2);
        off = align64(off);
        m.sc = reinterpret_cast<const uint16_t *>(mapped_ + off);
        off += static_cast<size_t>(rows) * (cols / kQ4BlockSize) * sizeof(uint16_t);
        return m;
    };
    auto take_i8 = [&](uint32_t rows, uint32_t cols) -> I8MatrixView {
        I8MatrixView m;
        m.rows = rows;
        m.cols = cols;
        off = align64(off);
        m.q = reinterpret_cast<const int8_t *>(mapped_ + off);
        off += static_cast<size_t>(rows) * cols;
        off = align64(off);
        m.sc = reinterpret_cast<const float *>(mapped_ + off);
        off += static_cast<size_t>(rows) * sizeof(float);
        return m;
    };
    auto take_emb = [&]() -> SnlmEmbView {
        SnlmEmbView e;
        const uint32_t u_dim = (hdr_.emb_rank > 0) ? hdr_.emb_rank : hdr_.hidden_size;
        e.rank = hdr_.emb_rank;
        e.is_q4 = emb_q4 && (u_dim % kQ4BlockSize == 0);
        if (e.is_q4) {
            e.u_q4 = take_q4(hdr_.vocab_size, u_dim);
        } else {
            e.u_i8 = take_i8(hdr_.vocab_size, u_dim);
        }
        if (hdr_.emb_rank > 0) {
            e.v_proj = take_f32(static_cast<size_t>(hdr_.hidden_size) * hdr_.emb_rank);
        }
        return e;
    };

    tok_emb_ = take_emb();
    if (!tie_emb_) {
        out_emb_ = take_emb();
    } else {
        out_emb_ = tok_emb_;
    }

    const uint32_t H = hdr_.hidden_size;
    const uint32_t hd = H / hdr_.n_heads;
    const uint32_t kv_dim = hdr_.n_kv_heads * hd;
    const uint32_t F = hdr_.ffn_dim;

    unique_layers_.resize(hdr_.n_unique_layers);
    for (uint32_t u = 0; u < hdr_.n_unique_layers; ++u) {
        auto & ly = unique_layers_[u];
        ly.norm1 = take_f32(H);
        ly.wq = take_q4(H, H);
        ly.wk = take_q4(kv_dim, H);
        ly.wv = take_q4(kv_dim, H);
        ly.wo = take_q4(H, H);
        ly.norm2 = take_f32(H);
        ly.w_gate = take_q4(F, H);
        ly.w_up = take_q4(F, H);
        ly.w_down = take_q4(H, F);
    }

    layer_map_.resize(hdr_.n_layers);
    for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
        layer_map_[l] = weight_share ? std::min<uint32_t>(l / 2, hdr_.n_unique_layers - 1) : l;
    }

    final_norm_ = take_f32(H);
    logz_w1_ = take_f32(static_cast<size_t>(hdr_.logz_hidden) * H);
    logz_b1_ = take_f32(hdr_.logz_hidden);
    logz_w2_ = take_f32(hdr_.logz_hidden);
    logz_b2_ = take_f32(1);

    if (off > mapped_size_) {
        unload();
        return false;
    }

    // Precompute RoPE tables
    const uint32_t half = hd / 2;
    const uint32_t max_pos = hdr_.max_seq_len + 8;
    rope_cos_.resize(static_cast<size_t>(max_pos) * half);
    rope_sin_.resize(static_cast<size_t>(max_pos) * half);
    for (uint32_t p = 0; p < max_pos; ++p) {
        for (uint32_t i = 0; i < half; ++i) {
            const float freq = 1.0f / std::pow(hdr_.rope_theta, static_cast<float>(2 * i) / static_cast<float>(hd));
            const float ang = static_cast<float>(p) * freq;
            rope_cos_[static_cast<size_t>(p) * half + i] = std::cos(ang);
            rope_sin_[static_cast<size_t>(p) * half + i] = std::sin(ang);
        }
    }

    prefix_k_.resize(hdr_.n_layers);
    prefix_v_.resize(hdr_.n_layers);
    return true;
}

void SnlmRanker::embed_lookup(int32_t tok_id, float * out_h) const {
    const uint32_t H = hdr_.hidden_size;
    if (tok_id < 0 || static_cast<uint32_t>(tok_id) >= hdr_.vocab_size) tok_id = 0;
    const uint32_t u_dim = (tok_emb_.rank > 0) ? tok_emb_.rank : H;

    float u_tmp[1024];  // stack buffer (u_dim <= 512)
    float * u_dst = (tok_emb_.v_proj != nullptr) ? u_tmp : out_h;
    if (tok_emb_.is_q4) {
        const uint32_t nb = u_dim / 32;
        const uint8_t * wr = tok_emb_.u_q4.qs + static_cast<size_t>(tok_id) * (u_dim / 2);
        const uint16_t * wsr = tok_emb_.u_q4.sc + static_cast<size_t>(tok_id) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const float ws = fp16_to_fp32(wsr[b]);
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = wr[b * 16 + i];
                u_dst[b * 32 + 2 * i] = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * ws;
                u_dst[b * 32 + 2 * i + 1] = static_cast<float>(static_cast<int>(byte >> 4) - 8) * ws;
            }
        }
    } else {
        const int8_t * qr = tok_emb_.u_i8.q + static_cast<size_t>(tok_id) * u_dim;
        const float sc = tok_emb_.u_i8.sc[tok_id];
        for (uint32_t i = 0; i < u_dim; ++i) u_dst[i] = static_cast<float>(qr[i]) * sc;
    }

    if (tok_emb_.v_proj != nullptr) {
        const uint32_t r = tok_emb_.rank;
        for (uint32_t h = 0; h < H; ++h) {
            const float * vr = tok_emb_.v_proj + static_cast<size_t>(h) * r;
            float acc = 0.0f;
            for (uint32_t j = 0; j < r; ++j) acc += vr[j] * u_tmp[j];
            out_h[h] = acc;
        }
    }
}

float SnlmRanker::target_dot(const float * h, int32_t tok_id) const {
    const uint32_t H = hdr_.hidden_size;
    if (tok_id < 0 || static_cast<uint32_t>(tok_id) >= hdr_.vocab_size) tok_id = 0;
    const auto & oe = out_emb_;
    if (oe.v_proj == nullptr) {
        if (oe.is_q4) {
            const uint32_t nb = H / 32;
            const uint8_t * wr = oe.u_q4.qs + static_cast<size_t>(tok_id) * (H / 2);
            const uint16_t * wsr = oe.u_q4.sc + static_cast<size_t>(tok_id) * nb;
            float acc = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const float ws = fp16_to_fp32(wsr[b]);
                float bsum = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = wr[b * 16 + i];
                    bsum += h[b * 32 + 2 * i] * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                    bsum += h[b * 32 + 2 * i + 1] * static_cast<float>(static_cast<int>(byte >> 4) - 8);
                }
                acc += bsum * ws;
            }
            return acc;
        } else {
            const int8_t * qr = oe.u_i8.q + static_cast<size_t>(tok_id) * H;
            float acc = 0.0f;
            for (uint32_t i = 0; i < H; ++i) acc += h[i] * static_cast<float>(qr[i]);
            return acc * oe.u_i8.sc[tok_id];
        }
    }

    // Factorized: proj[j] = sum_k h[k] * v_proj[k, j], then dot(proj, U[tok_id])
    const uint32_t r = oe.rank;
    float proj[512];
    std::memset(proj, 0, sizeof(float) * r);
    for (uint32_t k = 0; k < H; ++k) {
        const float hk = h[k];
        const float * vk = oe.v_proj + static_cast<size_t>(k) * r;
        for (uint32_t j = 0; j < r; ++j) proj[j] += hk * vk[j];
    }
    if (oe.is_q4) {
        const uint32_t nb = r / 32;
        const uint8_t * wr = oe.u_q4.qs + static_cast<size_t>(tok_id) * (r / 2);
        const uint16_t * wsr = oe.u_q4.sc + static_cast<size_t>(tok_id) * nb;
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            const float ws = fp16_to_fp32(wsr[b]);
            float bsum = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = wr[b * 16 + i];
                bsum += proj[b * 32 + 2 * i] * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                bsum += proj[b * 32 + 2 * i + 1] * static_cast<float>(static_cast<int>(byte >> 4) - 8);
            }
            acc += bsum * ws;
        }
        return acc;
    } else {
        const int8_t * qr = oe.u_i8.q + static_cast<size_t>(tok_id) * r;
        float acc = 0.0f;
        for (uint32_t j = 0; j < r; ++j) acc += proj[j] * static_cast<float>(qr[j]);
        return acc * oe.u_i8.sc[tok_id];
    }
}

float SnlmRanker::predict_logz(const float * h) const {
    const uint32_t H = hdr_.hidden_size;
    const uint32_t M = hdr_.logz_hidden;
    float out = logz_b2_[0];
    for (uint32_t j = 0; j < M; ++j) {
        const float * w1j = logz_w1_ + static_cast<size_t>(j) * H;
        float z = logz_b1_[j];
        for (uint32_t i = 0; i < H; ++i) z += w1j[i] * h[i];
        const float act = z / (1.0f + std::exp(-z));  // SiLU
        out += logz_w2_[j] * act;
    }
    return out;
}

void SnlmRanker::run_layers_batched(
    const float * x_in,
    int32_t n_toks,
    const int32_t * pos_ids,
    const int32_t * parent_idx,
    int32_t prefix_len,
    bool store_prefix_kv,
    float * h_out) {
    const int32_t H = hdr_.hidden_size;
    const int32_t n_heads = hdr_.n_heads;
    const int32_t n_kv = hdr_.n_kv_heads;
    const int32_t hd = H / n_heads;
    const int32_t kv_dim = n_kv * hd;
    const int32_t F = hdr_.ffn_dim;
    const int32_t half = hd / 2;
    const int32_t head_group = n_heads / n_kv;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(hd));

    buf_x_.assign(x_in, x_in + static_cast<size_t>(n_toks) * H);
    buf_norm_.resize(static_cast<size_t>(n_toks) * H);
    buf_q_.resize(static_cast<size_t>(n_toks) * H);
    buf_k_.resize(static_cast<size_t>(n_toks) * kv_dim);
    buf_v_.resize(static_cast<size_t>(n_toks) * kv_dim);
    buf_att_.resize(static_cast<size_t>(n_toks) * H);
    buf_proj_.resize(static_cast<size_t>(n_toks) * H);
    buf_gate_.resize(static_cast<size_t>(n_toks) * F);
    buf_up_.resize(static_cast<size_t>(n_toks) * F);
    buf_down_.resize(static_cast<size_t>(n_toks) * H);

    const int32_t max_k_dim = std::max(H, F);
    buf_xq_.resize(static_cast<size_t>(n_toks) * max_k_dim);
    buf_xs_.resize(static_cast<size_t>(n_toks) * (max_k_dim / 32));
    buf_att_scores_.resize(static_cast<size_t>(prefix_len + n_toks));

    // Precompute ancestor lists for trie attention (when parent_idx != nullptr)
    std::vector<int32_t> anc_chain;
    if (parent_idx != nullptr) anc_chain.reserve(64);

    for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
        const auto & ly = unique_layers_[layer_map_[l]];

        // 1. RMSNorm + Batched Q/K/V projections (Q4_0 x Q8_0 tiled-4 SDOT!)
        rms_norm_rows(buf_x_.data(), ly.norm1, buf_norm_.data(), n_toks, H, hdr_.rms_eps);
        quantize_act_q8_0(buf_norm_.data(), n_toks, H, buf_xq_.data(), buf_xs_.data());
        q4_0_gemm(ly.wq, buf_xq_.data(), buf_xs_.data(), n_toks, n_threads_, buf_q_.data());
        q4_0_gemm(ly.wk, buf_xq_.data(), buf_xs_.data(), n_toks, n_threads_, buf_k_.data());
        q4_0_gemm(ly.wv, buf_xq_.data(), buf_xs_.data(), n_toks, n_threads_, buf_v_.data());

        // 2. Apply RoPE
        for (int32_t t = 0; t < n_toks; ++t) {
            const int32_t p = std::min<int32_t>(pos_ids[t], hdr_.max_seq_len);
            const float * cr = rope_cos_.data() + static_cast<size_t>(p) * half;
            const float * sr = rope_sin_.data() + static_cast<size_t>(p) * half;
            apply_rope_vec(buf_q_.data() + static_cast<size_t>(t) * H, n_heads, hd, cr, sr);
            apply_rope_vec(buf_k_.data() + static_cast<size_t>(t) * kv_dim, n_kv, hd, cr, sr);
        }

        if (store_prefix_kv) {
            prefix_k_[l].assign(buf_k_.begin(), buf_k_.end());
            prefix_v_[l].assign(buf_v_.begin(), buf_v_.end());
        }

        // 3. Causal / Trie-Ancestor Self-Attention
        const float * pk = (prefix_len > 0) ? prefix_k_[l].data() : nullptr;
        const float * pv = (prefix_len > 0) ? prefix_v_[l].data() : nullptr;
        std::fill(buf_att_.begin(), buf_att_.end(), 0.0f);

        for (int32_t t = 0; t < n_toks; ++t) {
            anc_chain.clear();
            if (parent_idx != nullptr) {
                int32_t cur = t;
                while (cur >= 0) {
                    anc_chain.push_back(cur);
                    cur = parent_idx[cur];
                }
            }
            const int32_t n_local = (parent_idx != nullptr) ? static_cast<int32_t>(anc_chain.size()) : (t + 1);
            const int32_t total_k = prefix_len + n_local;

            for (int32_t h = 0; h < n_heads; ++h) {
                const int32_t kvh = h / head_group;
                const float * qh = buf_q_.data() + static_cast<size_t>(t) * H + h * hd;
                float max_s = -1e30f;

                // Prefix keys
                for (int32_t s = 0; s < prefix_len; ++s) {
                    const float * kh = pk + static_cast<size_t>(s) * kv_dim + kvh * hd;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
                    const float sc = dot * inv_sqrt_hd;
                    buf_att_scores_[s] = sc;
                    if (sc > max_s) max_s = sc;
                }
                // Local (causal or trie-ancestor) keys
                for (int32_t j = 0; j < n_local; ++j) {
                    const int32_t kidx = (parent_idx != nullptr) ? anc_chain[j] : j;
                    const float * kh = buf_k_.data() + static_cast<size_t>(kidx) * kv_dim + kvh * hd;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
                    const float sc = dot * inv_sqrt_hd;
                    buf_att_scores_[prefix_len + j] = sc;
                    if (sc > max_s) max_s = sc;
                }

                // Softmax
                float sum_e = 0.0f;
                for (int32_t s = 0; s < total_k; ++s) {
                    const float e = std::exp(buf_att_scores_[s] - max_s);
                    buf_att_scores_[s] = e;
                    sum_e += e;
                }
                const float inv_sum = 1.0f / sum_e;
                float * ah = buf_att_.data() + static_cast<size_t>(t) * H + h * hd;

                for (int32_t s = 0; s < prefix_len; ++s) {
                    const float w = buf_att_scores_[s] * inv_sum;
                    const float * vh = pv + static_cast<size_t>(s) * kv_dim + kvh * hd;
                    for (int32_t d = 0; d < hd; ++d) ah[d] += w * vh[d];
                }
                for (int32_t j = 0; j < n_local; ++j) {
                    const float w = buf_att_scores_[prefix_len + j] * inv_sum;
                    const int32_t kidx = (parent_idx != nullptr) ? anc_chain[j] : j;
                    const float * vh = buf_v_.data() + static_cast<size_t>(kidx) * kv_dim + kvh * hd;
                    for (int32_t d = 0; d < hd; ++d) ah[d] += w * vh[d];
                }
            }
        }

        // 4. Output projection + residual
        quantize_act_q8_0(buf_att_.data(), n_toks, H, buf_xq_.data(), buf_xs_.data());
        q4_0_gemm(ly.wo, buf_xq_.data(), buf_xs_.data(), n_toks, n_threads_, buf_proj_.data());
        for (size_t i = 0; i < buf_x_.size(); ++i) buf_x_[i] += buf_proj_[i];

        // 5. SwiGLU FFN + residual
        rms_norm_rows(buf_x_.data(), ly.norm2, buf_norm_.data(), n_toks, H, hdr_.rms_eps);
        quantize_act_q8_0(buf_norm_.data(), n_toks, H, buf_xq_.data(), buf_xs_.data());
        q4_0_gemm(ly.w_gate, buf_xq_.data(), buf_xs_.data(), n_toks, n_threads_, buf_gate_.data());
        q4_0_gemm(ly.w_up, buf_xq_.data(), buf_xs_.data(), n_toks, n_threads_, buf_up_.data());
        for (size_t i = 0; i < buf_gate_.size(); ++i) {
            const float g = buf_gate_[i];
            buf_gate_[i] = (g / (1.0f + std::exp(-g))) * buf_up_[i];
        }
        quantize_act_q8_0(buf_gate_.data(), n_toks, F, buf_xq_.data(), buf_xs_.data());
        q4_0_gemm(ly.w_down, buf_xq_.data(), buf_xs_.data(), n_toks, n_threads_, buf_down_.data());
        for (size_t i = 0; i < buf_x_.size(); ++i) buf_x_[i] += buf_down_[i];
    }

    rms_norm_rows(buf_x_.data(), final_norm_, h_out, n_toks, H, hdr_.rms_eps);
}

SnlmMetrics SnlmRanker::score_token_ids(
    const std::vector<int32_t> & prefix_ids,
    const std::vector<std::vector<int32_t>> & cand_id_lists,
    const std::vector<int32_t> & suffix_ids,
    bool allow_prefix_cache) {
    const auto t_start = Clock::now();
    SnlmMetrics m;
    const size_t K = cand_id_lists.size();
    m.scores.assign(K, 0.0f);
    if (!is_loaded() || K == 0 || prefix_ids.empty()) return m;

    const int32_t H = hdr_.hidden_size;
    const int32_t P = static_cast<int32_t>(prefix_ids.size());
    m.prefix_tokens = P;

    // 1. Prefix KV Cache (hit = 0ms backbone compute on prefix!)
    const auto t_p0 = Clock::now();
    if (allow_prefix_cache && cached_prefix_ids_ == prefix_ids && !cached_prefix_last_h_.empty()) {
        m.prefix_cache_hit = true;
    } else {
        m.prefix_cache_hit = false;
        std::vector<float> px(static_cast<size_t>(P) * H);
        std::vector<int32_t> ppos(P);
        for (int32_t i = 0; i < P; ++i) {
            embed_lookup(prefix_ids[i], px.data() + static_cast<size_t>(i) * H);
            ppos[i] = i;
        }
        std::vector<float> ph(static_cast<size_t>(P) * H);
        run_layers_batched(px.data(), P, ppos.data(), nullptr, 0, true, ph.data());
        cached_prefix_ids_ = prefix_ids;
        cached_prefix_last_h_.assign(ph.data() + static_cast<size_t>(P - 1) * H, ph.data() + static_cast<size_t>(P) * H);
    }
    m.prefix_ms = ms_since(t_p0);

    // 2. Build Compact Candidate Prefix Trie over (cand + suffix)[:-1]
    // Node -1 represents the last prefix state `cached_prefix_last_h_` (predicts token 0 of each candidate).
    // Each trie node `u` corresponds to token `tok_id` at position `P + depth`, whose output hidden state
    // predicts all child tokens (i.e., next tokens in continuations passing through `u`).
    struct TrieNode {
        int32_t tok_id;
        int32_t parent;  // -1 = attached to prefix end
        int32_t pos;
    };
    std::vector<TrieNode> nodes;
    nodes.reserve(128);
    // Map (parent, tok_id) -> node_idx (linear scan on tiny children or flat vector)
    std::vector<std::vector<std::pair<int32_t, int32_t>>> children(1);  // index 0 = root (parent -1)

    // Store per-candidate (parent_node_idx_predicting_it, target_tok_id) steps!
    std::vector<std::vector<std::pair<int32_t, int32_t>>> cand_steps(K);

    for (size_t k = 0; k < K; ++k) {
        std::vector<int32_t> seq = cand_id_lists[k];
        seq.insert(seq.end(), suffix_ids.begin(), suffix_ids.end());
        int32_t cur = -1;
        cand_steps[k].reserve(seq.size());
        for (size_t s = 0; s < seq.size(); ++s) {
            const int32_t tgt = seq[s];
            cand_steps[k].push_back({cur, tgt});
            // Only need a trie node if there is a NEXT token to predict from `tgt`!
            if (s + 1 < seq.size()) {
                auto & ch = children[static_cast<size_t>(cur + 1)];
                int32_t found = -1;
                for (const auto & pr : ch) {
                    if (pr.first == tgt) {
                        found = pr.second;
                        break;
                    }
                }
                if (found < 0) {
                    found = static_cast<int32_t>(nodes.size());
                    nodes.push_back({tgt, cur, P + static_cast<int32_t>(s)});
                    ch.push_back({tgt, found});
                    children.emplace_back();
                }
                cur = found;
            }
        }
    }

    const int32_t N_trie = static_cast<int32_t>(nodes.size());
    m.trie_nodes = N_trie;

    // 3. ONE Batched Forward Pass over ALL Trie Nodes!
    const auto t_tr0 = Clock::now();
    std::vector<float> trie_h(static_cast<size_t>(N_trie) * H);
    if (N_trie > 0) {
        std::vector<float> tx(static_cast<size_t>(N_trie) * H);
        std::vector<int32_t> tpos(N_trie);
        std::vector<int32_t> tpar(N_trie);
        for (int32_t u = 0; u < N_trie; ++u) {
            embed_lookup(nodes[u].tok_id, tx.data() + static_cast<size_t>(u) * H);
            tpos[u] = nodes[u].pos;
            tpar[u] = nodes[u].parent;
        }
        run_layers_batched(tx.data(), N_trie, tpos.data(), tpar.data(), P, false, trie_h.data());
    }
    m.trie_ms = ms_since(t_tr0);

    // 4. Self-Normalized Scoring Head (ZERO full-vocab LM Head! Precompute h @ V^T ONCE per trie node!)
    const auto t_hd0 = Clock::now();
    const float root_logz = predict_logz(cached_prefix_last_h_.data());
    std::vector<float> node_logz(N_trie);
    for (int32_t u = 0; u < N_trie; ++u) {
        node_logz[u] = predict_logz(trie_h.data() + static_cast<size_t>(u) * H);
    }

    const auto & oe = out_emb_;
    if (oe.v_proj != nullptr) {
        const uint32_t r = oe.rank;
        std::vector<float> node_proj(static_cast<size_t>(N_trie + 1) * r, 0.0f);
        auto project_one = [&](const float * h, float * dst) {
            for (uint32_t k = 0; k < static_cast<uint32_t>(H); ++k) {
                const float hk = h[k];
                const float * vk = oe.v_proj + static_cast<size_t>(k) * r;
                for (uint32_t j = 0; j < r; ++j) dst[j] += hk * vk[j];
            }
        };
        project_one(cached_prefix_last_h_.data(), node_proj.data());
        for (int32_t u = 0; u < N_trie; ++u) {
            project_one(trie_h.data() + static_cast<size_t>(u) * H, node_proj.data() + static_cast<size_t>(u + 1) * r);
        }
        for (size_t k = 0; k < K; ++k) {
            float tot = 0.0f;
            for (const auto & st : cand_steps[k]) {
                const int32_t src = st.first;
                int32_t tgt = st.second;
                if (tgt < 0 || static_cast<uint32_t>(tgt) >= hdr_.vocab_size) tgt = 0;
                const float * pj = node_proj.data() + static_cast<size_t>(src + 1) * r;
                const float lz = (src < 0) ? root_logz : node_logz[src];
                float dot = 0.0f;
                if (oe.is_q4) {
                    const uint32_t nb = r / 32;
                    const uint8_t * wr = oe.u_q4.qs + static_cast<size_t>(tgt) * (r / 2);
                    const uint16_t * wsr = oe.u_q4.sc + static_cast<size_t>(tgt) * nb;
                    for (uint32_t b = 0; b < nb; ++b) {
                        const float ws = fp16_to_fp32(wsr[b]);
                        float bs = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            const uint8_t byte = wr[b * 16 + i];
                            bs += pj[b * 32 + 2 * i] * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                            bs += pj[b * 32 + 2 * i + 1] * static_cast<float>(static_cast<int>(byte >> 4) - 8);
                        }
                        dot += bs * ws;
                    }
                } else {
                    const int8_t * qr = oe.u_i8.q + static_cast<size_t>(tgt) * r;
                    for (uint32_t j = 0; j < r; ++j) dot += pj[j] * static_cast<float>(qr[j]);
                    dot *= oe.u_i8.sc[tgt];
                }
                tot += dot - lz;
            }
            m.scores[k] = tot;
        }
    } else {
        for (size_t k = 0; k < K; ++k) {
            float tot = 0.0f;
            for (const auto & st : cand_steps[k]) {
                const int32_t src = st.first;
                const int32_t tgt = st.second;
                const float * h_src = (src < 0) ? cached_prefix_last_h_.data() : (trie_h.data() + static_cast<size_t>(src) * H);
                const float lz = (src < 0) ? root_logz : node_logz[src];
                tot += target_dot(h_src, tgt) - lz;
            }
            m.scores[k] = tot;
        }
    }
    m.head_ms = ms_since(t_hd0);
    m.elapsed_ms = ms_since(t_start);
    return m;
}

}  // namespace nrv4
