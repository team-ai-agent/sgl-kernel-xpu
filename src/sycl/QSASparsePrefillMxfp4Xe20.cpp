// SPDX-License-Identifier: Apache-2.0
//
// QSA sparse chunk prefill over an MXFP4 KV pool on Xe2 (BMG), with XMX DPAS.
//
// One sub-group of 16 lanes computes one query row for one KV head: the GQA group of
// 8 query heads is the M = 8 of every DPAS, so no MMA rows are padding. Per block of
// 16 selected tokens:
//   S = Q.K^T  M = 8 heads, N = 16 tokens (lane = token), K = 256 dims. Each lane
//              dequantizes its own token's K codes straight into the VNNI B operand.
//   O += P.V   M = 8 heads, N = 16 dims, K = 16 tokens. Lane n owns the output dims
//              16n .. 16n + 15 (one per N tile), so for every token it reads 8 code
//              bytes and one scale, and the sub-group reads each V row whole.
// The DPAS operands are fp16 (Q and P are rounded to fp16, not bf16) and the FP4 codes
// are dequantized in registers, without SLM (see "E2M1 codes" below); P reaches the A
// layout with sub-group shuffles. Only the Q operand of each sub-group sits in SLM.
// B70, 4096-row chunk at 64K over 2048 selected tokens: 4.8 ms per layer at 1 KV head
// and 9.6 ms at 2 (the Triton kernel: 17.0 and 33.7 ms).
//
// qsa_sparse_decode_mxfp4 runs the same per-block math for decode and speculative
// verify rows, split-K over each row's selection (see launch_mxfp4_decode).
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <cmath>
#include <cstdint>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include "Utils.h"
#include "sgl_kernel/stage/xe20/xmx.hpp"
#include "sgl_kernel_export.h"

namespace {

namespace xe = sgl_kernel::stage::xe20;
using xe::v4u;
using xe::v8f;
using xe::v8u;
using bf16 = sycl::ext::oneapi::bfloat16;
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kHeadDim = 256;
constexpr int kCodes = kHeadDim / 2;    // bytes per token and head
constexpr int kScales = kHeadDim / 32;  // UE8M0 scales per token and head
constexpr int kGroup = 8;               // query heads per KV head (the DPAS M)
constexpr int kBlockN = 16;             // tokens per block (the DPAS N of S, K of P.V)
constexpr int kKSteps = kHeadDim / 16;  // DPAS K steps of S, N tiles of O
constexpr float kLog2e = 1.4426950408889634f;

using h2 = sycl::vec<sycl::half, 2>;

// two fp16 (round to nearest even) in one word, a in the low half
inline uint32_t pack_half(float a, float b) {
  return sycl::bit_cast<uint32_t>(h2(static_cast<sycl::half>(a), static_cast<sycl::half>(b)));
}
inline uint32_t pack_bf16(float a, float b) {
  return static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16(a))) |
         (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(bf16(b))) << 16);
}

// E2M1 codes: a code with its magnitude bits at fp16 bits 9..11 and its sign at bit 15
// reads as v * 2^-14 (0.5 is the fp16 subnormal 0x0200; DPAS takes fp16 subnormals).
//   K goes to DPAS so; its UE8M0 scale, times 2^14, scales the fp32 scores of each
//     32-dim block.
//   V is multiplied by its fp16 scale 2^(e - 127), and P carries the 2^14 (P * 2^14
//     stays a normal fp16 down to P = 2^-28). The products, V * 2^-14, are exact for
//     118 <= e <= 142 (the codes have 2 significant bits and fp16 ends at 2^-24):
//     below, V keeps only its multiples of 2^-10 (an absolute error under 2^-10); above,
//     the scale saturates at 2^15. The Qwen4 MXFP4 pool spans e = 122 .. 131.

// x * scale for the two fp16 values of each word, as one SIMD32 fp16 multiply over the
// sub-group's packed words (IGC splits sycl::vec<half, 2> arithmetic per component and
// repacks). NoMask: a SIMD16 dispatch enables only 16 of the 32 channels, and this is
// register-only.
inline uint32_t mul_half2(uint32_t x, uint32_t scale) {
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl X v_type=G type=hf num_elts=32 alias=<%0,0>\n"
      ".decl S v_type=G type=hf num_elts=32 alias=<%1,0>\n"
      "mul (M1_NM, 32) X(0,0)<1> X(0,0)<1;1,0> S(0,0)<1;1,0>\n"
      "}\n"
      : "+rw"(x)
      : "rw"(scale));
  return x;
#else
  return sycl::bit_cast<uint32_t>(sycl::bit_cast<h2>(x) * sycl::bit_cast<h2>(scale));
#endif
}

inline uint32_t rotl(uint32_t x, int k) {
  k &= 31;
  return k == 0 ? x : (x << k) | (x >> (32 - k));
}

// E2M1 code at bit A of a (low half) and at bit B of b (high half) as fp16 bits
template <int A, int B>
inline uint32_t e2m1_pair_as_half(uint32_t a, uint32_t b) {
  return (rotl(a, 9 - A) & 0x00000E00u) | (rotl(a, 12 - A) & 0x00008000u) | (rotl(b, 25 - B) & 0x0E000000u) |
         (rotl(b, 28 - B) & 0x80000000u);
}

// fp16 bits of 2^(e - 127) for a UE8M0 exponent byte e, saturated at 2^15
inline uint32_t ue8m0_half_bits(uint32_t e) {
  const float scale = sycl::fmin(sycl::bit_cast<float>(e << 23), 32768.0f);
  return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(scale));
}

// B operand words of N tile T (codes at bit 4 (T % 8) of each token's word) for the
// eight token pairs
template <int T>
inline void v_tile(v8u& bop, const uint32_t* w, const uint32_t* scale) {
#pragma unroll
  for (int pr = 0; pr < 8; ++pr)
    bop[pr] = mul_half2(e2m1_pair_as_half<4 * (T % 8), 4 * (T % 8)>(w[2 * pr], w[2 * pr + 1]), scale[pr]);
}

template <int T>
inline void pv_tiles(v8f* acc, const v4u& pa, const uint32_t* vlo, const uint32_t* vhi, const uint32_t* scale) {
  if constexpr (T < kKSteps) {
    v8u bop;
    v_tile<T>(bop, T < 8 ? vlo : vhi, scale);
    xe::dpas_hf(acc[T], pa, bop);
    pv_tiles<T + 1>(acc, pa, vlo, vhi, scale);
  }
}

struct Mxfp4PrefillParams {
  const uint16_t* q;
  const uint8_t* k;
  const uint8_t* v;
  const uint8_t* k_scales;
  const uint8_t* v_scales;
  uint16_t* out;
  const int32_t* slots;
  const int64_t* cu_q;
  const int32_t* kv_lens;
  float q_scale;  // softmax scale * log2(e)
  int64_t topk;
  int64_t sq_m, sq_h;
  int64_t sk_n, sk_h;
  int64_t sv_n, sv_h;
  int64_t ss_n, ss_h;
  int64_t so_m, so_h;
  int64_t si_m;
  int num_kv_heads;
};

template <int NSG>
class QSAPrefillMxfp4Kernel;

template <int NSG>
void launch_mxfp4_prefill(sycl::queue& queue, const Mxfp4PrefillParams& p, int64_t max_q, int64_t num_entries) {
  const size_t row_groups = (max_q + NSG - 1) / NSG;
  const size_t heads = static_cast<size_t>(num_entries) * p.num_kv_heads;
  queue.submit([&](sycl::handler& cgh) {
    // per sub-group: the Q operand of every K step, in the DPAS A layout
    sycl::local_accessor<v4u, 1> q_slm(sycl::range<1>(NSG * kKSteps * 16), cgh);
    syclex::properties props{syclex::sub_group_size<16>, intelex::grf_size<256>};
    cgh.parallel_for<QSAPrefillMxfp4Kernel<NSG>>(
        sycl::nd_range<2>({heads, row_groups * NSG * 16}, {1, NSG * 16}), props, [=](sycl::nd_item<2> it) {
          auto sg = it.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int sgid = static_cast<int>(sg.get_group_linear_id());
          const int64_t batch_group = it.get_group(0);
          const int group = static_cast<int>(batch_group % p.num_kv_heads);
          const int64_t batch = batch_group / p.num_kv_heads;
          const int64_t q_start = p.cu_q[batch];
          const int64_t q_end = p.cu_q[batch + 1];
          const int64_t query_relative = static_cast<int64_t>(it.get_group(1)) * NSG + sgid;
          const int64_t query = q_start + query_relative;
          if (query >= q_end) return;
          const int64_t visible = query_relative + p.kv_lens[batch] - (q_end - q_start) + 1;
          const int64_t row_topk = sycl::min(p.topk, visible);
          const int64_t row_limit = sycl::min(p.topk, (row_topk + kBlockN - 1) / kBlockN * kBlockN);

          // Q operand: lane l, word j of K step s = heads 2j + l/8, dims 16s + 2(l%8) + {0, 1}
          v4u* qa = &q_slm[sgid * kKSteps * 16];
          {
            const int row = lane / 8;
            const int col = 2 * (lane % 8);
            const uint16_t* qrow = p.q + query * p.sq_m + static_cast<int64_t>(group) * kGroup * p.sq_h;
            for (int s = 0; s < kKSteps; ++s) {
              v4u a;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(qrow + (2 * j + row) * p.sq_h + 16 * s + col);
                const float lo = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>(w & 0xFFFFu)));
                const float hi = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>(w >> 16)));
                a[j] = pack_half(lo * p.q_scale, hi * p.q_scale);
              }
              qa[s * 16 + lane] = a;
            }
          }
          sycl::group_barrier(sg);

          const uint8_t* k_base = p.k + static_cast<int64_t>(group) * p.sk_h;
          const uint8_t* v_base = p.v + static_cast<int64_t>(group) * p.sv_h;
          const uint8_t* ks_base = p.k_scales + static_cast<int64_t>(group) * p.ss_h;
          const uint8_t* vs_base = p.v_scales + static_cast<int64_t>(group) * p.ss_h;
          const int32_t* slot_row = p.slots + query * p.si_m;

          v8f acc[kKSteps];
#pragma unroll
          for (int t = 0; t < kKSteps; ++t)
            acc[t] = v8f(0.0f);
          float max_value[kGroup];
          float normalizer[kGroup];  // this lane's tokens only, reduced at the end
#pragma unroll
          for (int i = 0; i < kGroup; ++i) {
            max_value[i] = -INFINITY;
            normalizer[i] = 0.0f;
          }

          for (int64_t start = 0; start < row_limit; start += kBlockN) {
            const int64_t column = start + lane;
            const int32_t slot_raw = column < p.topk ? slot_row[column] : -1;
            const bool valid = slot_raw >= 0;
            const int64_t slot = valid ? slot_raw : 0;

            // ---- S = Q.K^T: this lane's token is column `lane`
            v8f scores(0.0f);
            {
              const uint8_t* krow = k_base + slot * p.sk_n;
              const uint8_t* ksrow = ks_base + slot * p.ss_n;
              const auto kscale_bytes = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(ksrow);
              for (int b = 0; b < kScales; ++b) {
                const auto codes = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(krow + 16 * b);
                const uint32_t eb = (kscale_bytes[b / 4] >> (8 * (b % 4))) & 0xFFu;
                const float blk_scale = sycl::bit_cast<float>((eb + 14u) << 23);
                v8f part(0.0f);
#pragma unroll
                for (int half_step = 0; half_step < 2; ++half_step) {
                  v8u bop;
#pragma unroll
                  for (int w = 0; w < 2; ++w) {
                    const uint32_t word = codes[2 * half_step + w];
                    bop[4 * w + 0] = e2m1_pair_as_half<0, 4>(word, word);
                    bop[4 * w + 1] = e2m1_pair_as_half<8, 12>(word, word);
                    bop[4 * w + 2] = e2m1_pair_as_half<16, 20>(word, word);
                    bop[4 * w + 3] = e2m1_pair_as_half<24, 28>(word, word);
                  }
                  xe::dpas_hf(part, qa[(2 * b + half_step) * 16 + lane], bop);
                }
#pragma unroll
                for (int i = 0; i < kGroup; ++i)
                  scores[i] += part[i] * blk_scale;
              }
            }

            // ---- online softmax over the block (row max across lanes)
            float alpha[kGroup];
            bool rescale = false;
#pragma unroll
            for (int i = 0; i < kGroup; ++i) {
              const float s = valid ? scores[i] : -INFINITY;
              const float block_max = sycl::reduce_over_group(sg, s, sycl::maximum<float>());
              const float next_max = sycl::max(max_value[i], block_max);
              const float base = next_max == -INFINITY ? 0.0f : next_max;
              alpha[i] = sycl::native::exp2(max_value[i] - base);
              rescale |= alpha[i] != 1.0f;
              scores[i] = sycl::native::exp2(s - base + 14.0f);  // P * 2^14, see above
              normalizer[i] = normalizer[i] * alpha[i] + scores[i];
              max_value[i] = next_max;
            }
            if (rescale) {
#pragma unroll
              for (int t = 0; t < kKSteps; ++t)
#pragma unroll
                for (int i = 0; i < kGroup; ++i)
                  acc[t][i] *= alpha[i];
            }

            // ---- P to the A layout: lane l, word j = P[2j + l/8][2(l%8) + {0, 1}]
            v4u pa;
            {
              const bool upper = lane >= 8;
              const int src = 2 * (lane % 8);
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint32_t pair = pack_half(scores[2 * j], scores[2 * j + 1]);
                const uint32_t a = sycl::select_from_group(sg, pair, src);
                const uint32_t b = sycl::select_from_group(sg, pair, src + 1);
                const uint32_t lo = upper ? (a >> 16) : (a & 0xFFFFu);
                const uint32_t hi = upper ? (b >> 16) : (b & 0xFFFFu);
                pa[j] = lo | (hi << 16);
              }
            }

            // ---- O += P.V: lane n owns dims 16n + t of N tile t
            uint32_t vlo[kBlockN], vhi[kBlockN];
            uint32_t vsc[kBlockN];
#pragma unroll
            for (int tok = 0; tok < kBlockN; ++tok) {
              const int64_t s_tok = sycl::select_from_group(sg, slot, tok);
              const auto codes = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(v_base + s_tok * p.sv_n + 8 * lane);
              vlo[tok] = codes[0];
              vhi[tok] = codes[1];
              vsc[tok] = ue8m0_half_bits(vs_base[s_tok * p.ss_n + lane / 2]);
            }
            uint32_t pair_scale[8];
#pragma unroll
            for (int pr = 0; pr < 8; ++pr)
              pair_scale[pr] = vsc[2 * pr] | (vsc[2 * pr + 1] << 16);
            pv_tiles<0>(acc, pa, vlo, vhi, pair_scale);
          }

          // ---- normalize and store: head i, dims 16 lane + t
          uint16_t* orow = p.out + query * p.so_m + static_cast<int64_t>(group) * kGroup * p.so_h + 16 * lane;
#pragma unroll
          for (int i = 0; i < kGroup; ++i) {
            const float total = sycl::reduce_over_group(sg, normalizer[i], sycl::plus<float>());
            // total sums P * 2^14, while acc holds P * 2^14 times V * 2^-14
            const float inverse = total > 0.0f ? 16384.0f / total : 0.0f;
            sycl::vec<uint32_t, 8> words;
#pragma unroll
            for (int t = 0; t < 8; ++t)
              words[t] = pack_bf16(acc[2 * t][i] * inverse, acc[2 * t + 1][i] * inverse);
            *reinterpret_cast<sycl::vec<uint32_t, 8>*>(orow + i * p.so_h) = words;
          }
        });
  });
}

// ---- decode / speculative verify: split-K over each row's selection
//
// A decode or verify step has a few rows only, and one sub-group runs its blocks
// latency-bound, so one sub-group per (row, KV head) would leave most of the GPU idle:
// the selection of each row is split into chunks of `split_len` tokens, one sub-group
// per (row, KV head, chunk), each producing the normalized partial output and its
// log2-sum-exp; a second kernel merges the chunks. The per-block math is the prefill's
// (same operand layouts and rounding); the row's selection holds logical positions,
// mapped to pool slots through req_to_token. B70, 64K context, 2051 selected tokens,
// 2 KV heads: 8 verify rows 48 us, 128 rows 0.32 ms (the Triton kernel: 0.20, 2.8 ms).
struct Mxfp4DecodeParams {
  const uint16_t* q;
  const uint8_t* k;
  const uint8_t* v;
  const uint8_t* k_scales;
  const uint8_t* v_scales;
  float* part_out;  // [rows, heads, splits, 256]
  float* part_lse;  // [rows, heads, splits], log2 units
  const int32_t* req_to_token;
  const void* row_req;  // int32 or int64 request pool index per row
  bool row_req_int64;
  const int32_t* indices;
  const int32_t* seq_lens;
  float q_scale;  // softmax scale * log2(e)
  int64_t topk;
  int64_t split_len;
  int64_t rows;
  int num_splits;
  int num_kv_heads;
  int64_t sq_m, sq_h;
  int64_t sk_n, sk_h;
  int64_t sv_n, sv_h;
  int64_t ss_n, ss_h;
  int64_t sr_m, si_m;
};

template <int NSG>
class QSADecodeMxfp4Kernel;

template <int NSG>
void launch_mxfp4_decode(sycl::queue& queue, const Mxfp4DecodeParams& p) {
  // the NSG sub-groups of a work-group take consecutive splits of one (row, KV head) and
  // share its Q operand in SLM
  const int64_t chunks = (p.num_splits + NSG - 1) / NSG;
  const size_t groups = static_cast<size_t>(p.rows * p.num_kv_heads * chunks);
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<v4u, 1> q_slm(sycl::range<1>(kKSteps * 16), cgh);
    syclex::properties props{syclex::sub_group_size<16>, intelex::grf_size<256>};
    cgh.parallel_for<QSADecodeMxfp4Kernel<NSG>>(
        sycl::nd_range<1>(groups * NSG * 16, NSG * 16), props, [=](sycl::nd_item<1> it) {
          auto sg = it.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int sgid = static_cast<int>(sg.get_group_linear_id());
          const int64_t wg = it.get_group(0);
          const int split = static_cast<int>((wg % chunks) * NSG + sgid);
          const int64_t row_group = wg / chunks;
          const int group = static_cast<int>(row_group % p.num_kv_heads);
          const int64_t row = row_group / p.num_kv_heads;

          // Q operand: lane l, word j of K step s = heads 2j + l/8, dims 16s + 2(l%8) + {0, 1};
          // sub-group g stages the K steps g, g + NSG, ...
          v4u* qa = &q_slm[0];
          {
            const int qrow_idx = lane / 8;
            const int col = 2 * (lane % 8);
            const uint16_t* qrow = p.q + row * p.sq_m + static_cast<int64_t>(group) * kGroup * p.sq_h;
            for (int s = sgid; s < kKSteps; s += NSG) {
              v4u a;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint32_t w =
                    *reinterpret_cast<const uint32_t*>(qrow + (2 * j + qrow_idx) * p.sq_h + 16 * s + col);
                const float lo = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>(w & 0xFFFFu)));
                const float hi = static_cast<float>(sycl::bit_cast<bf16>(static_cast<uint16_t>(w >> 16)));
                a[j] = pack_half(lo * p.q_scale, hi * p.q_scale);
              }
              qa[s * 16 + lane] = a;
            }
          }
          sycl::group_barrier(it.get_group());
          if (split >= p.num_splits) return;

          const uint8_t* k_base = p.k + static_cast<int64_t>(group) * p.sk_h;
          const uint8_t* v_base = p.v + static_cast<int64_t>(group) * p.sv_h;
          const uint8_t* ks_base = p.k_scales + static_cast<int64_t>(group) * p.ss_h;
          const uint8_t* vs_base = p.v_scales + static_cast<int64_t>(group) * p.ss_h;
          const int32_t* idx_row = p.indices + row * p.si_m;
          const int64_t req = p.row_req_int64 ? static_cast<const int64_t*>(p.row_req)[row]
                                              : static_cast<const int32_t*>(p.row_req)[row];
          const int32_t* slot_row = p.req_to_token + req * p.sr_m;
          const int32_t seq_len = p.seq_lens[row];
          const int64_t split_start = static_cast<int64_t>(split) * p.split_len;
          const int64_t split_end = sycl::min(p.topk, split_start + p.split_len);

          v8f acc[kKSteps];
#pragma unroll
          for (int t = 0; t < kKSteps; ++t)
            acc[t] = v8f(0.0f);
          float max_value[kGroup];
          float normalizer[kGroup];
#pragma unroll
          for (int i = 0; i < kGroup; ++i) {
            max_value[i] = -INFINITY;
            normalizer[i] = 0.0f;
          }

          for (int64_t start = split_start; start < split_end; start += kBlockN) {
            const int64_t column = start + lane;
            const int32_t position = column < split_end ? idx_row[column] : -1;
            const bool valid = position >= 0 && position < seq_len;
            // a block of padding (-1) or of positions past the row's length adds nothing
            if (!sycl::any_of_group(sg, valid)) continue;
            const int64_t slot = valid ? slot_row[position] : 0;

            v8f scores(0.0f);
            {
              const uint8_t* krow = k_base + slot * p.sk_n;
              const uint8_t* ksrow = ks_base + slot * p.ss_n;
              const auto kscale_bytes = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(ksrow);
              for (int b = 0; b < kScales; ++b) {
                const auto codes = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(krow + 16 * b);
                const uint32_t eb = (kscale_bytes[b / 4] >> (8 * (b % 4))) & 0xFFu;
                const float blk_scale = sycl::bit_cast<float>((eb + 14u) << 23);
                v8f part(0.0f);
#pragma unroll
                for (int half_step = 0; half_step < 2; ++half_step) {
                  v8u bop;
#pragma unroll
                  for (int w = 0; w < 2; ++w) {
                    const uint32_t word = codes[2 * half_step + w];
                    bop[4 * w + 0] = e2m1_pair_as_half<0, 4>(word, word);
                    bop[4 * w + 1] = e2m1_pair_as_half<8, 12>(word, word);
                    bop[4 * w + 2] = e2m1_pair_as_half<16, 20>(word, word);
                    bop[4 * w + 3] = e2m1_pair_as_half<24, 28>(word, word);
                  }
                  xe::dpas_hf(part, qa[(2 * b + half_step) * 16 + lane], bop);
                }
#pragma unroll
                for (int i = 0; i < kGroup; ++i)
                  scores[i] += part[i] * blk_scale;
              }
            }

            float alpha[kGroup];
            bool rescale = false;
#pragma unroll
            for (int i = 0; i < kGroup; ++i) {
              const float s = valid ? scores[i] : -INFINITY;
              const float block_max = sycl::reduce_over_group(sg, s, sycl::maximum<float>());
              const float next_max = sycl::max(max_value[i], block_max);
              const float base = next_max == -INFINITY ? 0.0f : next_max;
              alpha[i] = sycl::native::exp2(max_value[i] - base);
              rescale |= alpha[i] != 1.0f;
              scores[i] = sycl::native::exp2(s - base + 14.0f);  // P * 2^14, as in prefill
              normalizer[i] = normalizer[i] * alpha[i] + scores[i];
              max_value[i] = next_max;
            }
            if (rescale) {
#pragma unroll
              for (int t = 0; t < kKSteps; ++t)
#pragma unroll
                for (int i = 0; i < kGroup; ++i)
                  acc[t][i] *= alpha[i];
            }

            v4u pa;
            {
              const bool upper = lane >= 8;
              const int src = 2 * (lane % 8);
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint32_t pair = pack_half(scores[2 * j], scores[2 * j + 1]);
                const uint32_t a = sycl::select_from_group(sg, pair, src);
                const uint32_t b = sycl::select_from_group(sg, pair, src + 1);
                const uint32_t lo = upper ? (a >> 16) : (a & 0xFFFFu);
                const uint32_t hi = upper ? (b >> 16) : (b & 0xFFFFu);
                pa[j] = lo | (hi << 16);
              }
            }

            uint32_t vlo[kBlockN], vhi[kBlockN];
            uint32_t vsc[kBlockN];
#pragma unroll
            for (int tok = 0; tok < kBlockN; ++tok) {
              const int64_t s_tok = sycl::select_from_group(sg, slot, tok);
              const auto codes = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(v_base + s_tok * p.sv_n + 8 * lane);
              vlo[tok] = codes[0];
              vhi[tok] = codes[1];
              vsc[tok] = ue8m0_half_bits(vs_base[s_tok * p.ss_n + lane / 2]);
            }
            uint32_t pair_scale[8];
#pragma unroll
            for (int pr = 0; pr < 8; ++pr)
              pair_scale[pr] = vsc[2 * pr] | (vsc[2 * pr + 1] << 16);
            pv_tiles<0>(acc, pa, vlo, vhi, pair_scale);
          }

          // ---- normalized partial output (head i, dims 16 lane + t) and its log2-sum-exp
          const int64_t head0 = static_cast<int64_t>(group) * kGroup;
#pragma unroll
          for (int i = 0; i < kGroup; ++i) {
            const float total = sycl::reduce_over_group(sg, normalizer[i], sycl::plus<float>());
            const float inverse = total > 0.0f ? 16384.0f / total : 0.0f;
            const int64_t entry = (row * p.num_kv_heads * kGroup + head0 + i) * p.num_splits + split;
            sycl::vec<float, kKSteps> values;
#pragma unroll
            for (int t = 0; t < kKSteps; ++t)
              values[t] = acc[t][i] * inverse;
            *reinterpret_cast<sycl::vec<float, kKSteps>*>(p.part_out + entry * kHeadDim + 16 * lane) = values;
            if (lane == 0) p.part_lse[entry] = total > 0.0f ? max_value[i] + sycl::log2(total) - 14.0f : -INFINITY;
          }
        });
  });
}

class QSADecodeMxfp4CombineKernel;
constexpr int kCombineSubgroups = 4;  // sub-groups per work-group of the combine

// out[row, head] = sum_s 2^(lse_s - max) * part_s / sum_s 2^(lse_s - max): one sub-group
// per (row, head), lane n owns dims 16n .. 16n + 15.
void launch_mxfp4_decode_combine(
    sycl::queue& queue,
    const float* part_out,
    const float* part_lse,
    uint16_t* out,
    int64_t entries,
    int num_splits,
    int heads,
    int64_t so_m,
    int64_t so_h) {
  const size_t groups = (entries + kCombineSubgroups - 1) / kCombineSubgroups;
  queue.submit([&](sycl::handler& cgh) {
    syclex::properties props{syclex::sub_group_size<16>};
    cgh.parallel_for<QSADecodeMxfp4CombineKernel>(
        sycl::nd_range<1>(groups * kCombineSubgroups * 16, kCombineSubgroups * 16), props, [=](sycl::nd_item<1> it) {
          auto sg = it.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int64_t entry = static_cast<int64_t>(it.get_group(0)) * kCombineSubgroups + sg.get_group_linear_id();
          if (entry >= entries) return;
          const float* lse = part_lse + entry * num_splits;
          float top = -INFINITY;
          for (int s = lane; s < num_splits; s += 16)
            top = sycl::max(top, lse[s]);
          top = sycl::reduce_over_group(sg, top, sycl::maximum<float>());
          const float base = top == -INFINITY ? 0.0f : top;
          sycl::vec<float, kKSteps> sum(0.0f);
          float total = 0.0f;
          for (int s = 0; s < num_splits; ++s) {
            const float weight = sycl::native::exp2(lse[s] - base);
            total += weight;
            const auto part = *reinterpret_cast<const sycl::vec<float, kKSteps>*>(
                part_out + (entry * num_splits + s) * kHeadDim + 16 * lane);
            sum += part * weight;
          }
          const float inverse = total > 0.0f ? 1.0f / total : 0.0f;
          const int64_t row = entry / heads;
          const int64_t head = entry % heads;
          sycl::vec<uint32_t, 8> words;
#pragma unroll
          for (int t = 0; t < 8; ++t)
            words[t] = pack_bf16(sum[2 * t] * inverse, sum[2 * t + 1] * inverse);
          *reinterpret_cast<sycl::vec<uint32_t, 8>*>(out + row * so_m + head * so_h + 16 * lane) = words;
        });
  });
}

}  // namespace

SGL_KERNEL_EXPORT at::Tensor qsa_sparse_prefill_mxfp4(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& slots,
    const at::Tensor& cu_q,
    const at::Tensor& kv_lens,
    double softmax_scale,
    int64_t max_q) {
  CHECK_DEVICE(q);
  CHECK_DEVICE(k_cache);
  CHECK_DEVICE(v_cache);
  CHECK_DEVICE(k_scales);
  CHECK_DEVICE(v_scales);
  CHECK_DEVICE(slots);
  CHECK_DEVICE(cu_q);
  CHECK_DEVICE(kv_lens);
  TORCH_CHECK(q.dim() == 3 && q.scalar_type() == at::kBFloat16 && q.size(2) == kHeadDim, "q: [T, H, 256] bf16");
  TORCH_CHECK(k_cache.dim() == 3 && k_cache.scalar_type() == at::kByte && k_cache.size(2) == kCodes);
  TORCH_CHECK(v_cache.sizes() == k_cache.sizes() && v_cache.scalar_type() == at::kByte);
  TORCH_CHECK(k_scales.dim() == 3 && k_scales.size(2) == kScales && k_scales.element_size() == 1);
  TORCH_CHECK(v_scales.sizes() == k_scales.sizes() && v_scales.strides() == k_scales.strides());
  const int64_t kv_heads = k_cache.size(1);
  TORCH_CHECK(q.size(1) == kGroup * kv_heads, "QSA MXFP4 prefill needs 8 query heads per KV head");
  TORCH_CHECK(slots.dim() == 2 && slots.scalar_type() == at::kInt && slots.stride(1) == 1);
  TORCH_CHECK(q.stride(2) == 1 && k_cache.stride(2) == 1 && v_cache.stride(2) == 1 && k_scales.stride(2) == 1);
  // 4-byte Q words, 16-byte K and 8-byte V code loads, 8-byte scale rows
  TORCH_CHECK(q.stride(1) % 2 == 0 && q.stride(0) % 2 == 0, "q rows must be 4-byte aligned");
  TORCH_CHECK(
      k_cache.stride(0) % 16 == 0 && k_cache.stride(1) % 16 == 0 && v_cache.stride(0) % 8 == 0 &&
          v_cache.stride(1) % 8 == 0 && k_scales.stride(0) % 8 == 0 && k_scales.stride(1) % 8 == 0,
      "MXFP4 KV rows must be aligned");
  TORCH_CHECK(max_q >= 0);
  c10::DeviceGuard guard(q.device());
  auto out = at::empty_like(q);
  const int64_t num_entries = cu_q.numel() - 1;
  if (q.size(0) == 0 || num_entries <= 0 || max_q == 0) return out;
  TORCH_CHECK(slots.size(0) >= q.size(0), "slots needs a row per query");
  TORCH_CHECK(kv_lens.numel() >= num_entries, "kv_lens needs a length per cu_q entry");
  const auto cu = cu_q.to(at::kLong).contiguous();
  const auto lens = kv_lens.to(at::kInt).contiguous();

  Mxfp4PrefillParams p{
      reinterpret_cast<const uint16_t*>(q.data_ptr()),
      k_cache.data_ptr<uint8_t>(),
      v_cache.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t*>(k_scales.data_ptr()),
      reinterpret_cast<const uint8_t*>(v_scales.data_ptr()),
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      slots.data_ptr<int32_t>(),
      cu.data_ptr<int64_t>(),
      lens.data_ptr<int32_t>(),
      static_cast<float>(softmax_scale) * kLog2e,
      slots.size(1),
      q.stride(0),
      q.stride(1),
      k_cache.stride(0),
      k_cache.stride(1),
      v_cache.stride(0),
      v_cache.stride(1),
      k_scales.stride(0),
      k_scales.stride(1),
      out.stride(0),
      out.stride(1),
      slots.stride(0),
      static_cast<int>(kv_heads)};
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  launch_mxfp4_prefill<4>(queue, p, max_q, num_entries);
  return out;
}

SGL_KERNEL_EXPORT at::Tensor qsa_sparse_decode_mxfp4(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& req_to_token,
    const at::Tensor& row_req,
    const at::Tensor& indices,
    const at::Tensor& seq_lens,
    double softmax_scale,
    int64_t num_splits) {
  for (const auto* t : {&q, &k_cache, &v_cache, &k_scales, &v_scales, &req_to_token, &row_req, &indices, &seq_lens})
    TORCH_CHECK(t->is_xpu(), "QSA MXFP4 decode tensors must be on XPU");
  TORCH_CHECK(q.dim() == 3 && q.scalar_type() == at::kBFloat16 && q.size(2) == kHeadDim, "q: [rows, H, 256] bf16");
  TORCH_CHECK(k_cache.dim() == 3 && k_cache.scalar_type() == at::kByte && k_cache.size(2) == kCodes);
  TORCH_CHECK(v_cache.sizes() == k_cache.sizes() && v_cache.scalar_type() == at::kByte);
  TORCH_CHECK(k_scales.dim() == 3 && k_scales.size(2) == kScales && k_scales.element_size() == 1);
  TORCH_CHECK(v_scales.sizes() == k_scales.sizes() && v_scales.strides() == k_scales.strides());
  const int64_t kv_heads = k_cache.size(1);
  TORCH_CHECK(q.size(1) == kGroup * kv_heads, "QSA MXFP4 decode needs 8 query heads per KV head");
  TORCH_CHECK(q.stride(2) == 1 && k_cache.stride(2) == 1 && v_cache.stride(2) == 1 && k_scales.stride(2) == 1);
  TORCH_CHECK(q.stride(1) % 2 == 0 && q.stride(0) % 2 == 0, "q rows must be 4-byte aligned");
  TORCH_CHECK(
      k_cache.stride(0) % 16 == 0 && k_cache.stride(1) % 16 == 0 && v_cache.stride(0) % 8 == 0 &&
          v_cache.stride(1) % 8 == 0 && k_scales.stride(0) % 8 == 0 && k_scales.stride(1) % 8 == 0,
      "MXFP4 KV rows must be aligned");
  TORCH_CHECK(req_to_token.dim() == 2 && req_to_token.scalar_type() == at::kInt && req_to_token.stride(1) == 1);
  TORCH_CHECK(indices.dim() == 2 && indices.scalar_type() == at::kInt && indices.stride(1) == 1);
  const int64_t rows = q.size(0);
  TORCH_CHECK(indices.size(0) >= rows && row_req.numel() >= rows && seq_lens.numel() >= rows);
  TORCH_CHECK(num_splits >= 1);
  c10::DeviceGuard guard(q.device());
  auto out = at::empty_like(q);
  if (rows == 0) return out;
  const int64_t topk = indices.size(1);
  // whole 16-token blocks per split, and no split without a block
  const int64_t blocks = (topk + kBlockN - 1) / kBlockN;
  const int64_t blocks_per_split = (blocks + num_splits - 1) / num_splits;
  const int64_t splits = (blocks + blocks_per_split - 1) / blocks_per_split;
  TORCH_CHECK(
      (row_req.scalar_type() == at::kInt || row_req.scalar_type() == at::kLong) && row_req.dim() == 1 &&
          row_req.stride(0) == 1,
      "row_req: contiguous int32 or int64 [rows]");
  const auto lens = seq_lens.scalar_type() == at::kInt ? seq_lens.contiguous() : seq_lens.to(at::kInt);
  const int64_t heads = q.size(1);
  auto part_out = at::empty({rows, heads, splits, kHeadDim}, q.options().dtype(at::kFloat));
  auto part_lse = at::empty({rows, heads, splits}, q.options().dtype(at::kFloat));

  Mxfp4DecodeParams p{
      reinterpret_cast<const uint16_t*>(q.data_ptr()),
      k_cache.data_ptr<uint8_t>(),
      v_cache.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t*>(k_scales.data_ptr()),
      reinterpret_cast<const uint8_t*>(v_scales.data_ptr()),
      part_out.data_ptr<float>(),
      part_lse.data_ptr<float>(),
      req_to_token.data_ptr<int32_t>(),
      row_req.data_ptr(),
      row_req.scalar_type() == at::kLong,
      indices.data_ptr<int32_t>(),
      lens.data_ptr<int32_t>(),
      static_cast<float>(softmax_scale) * kLog2e,
      topk,
      blocks_per_split * kBlockN,
      rows,
      static_cast<int>(splits),
      static_cast<int>(kv_heads),
      q.stride(0),
      q.stride(1),
      k_cache.stride(0),
      k_cache.stride(1),
      v_cache.stride(0),
      v_cache.stride(1),
      k_scales.stride(0),
      k_scales.stride(1),
      req_to_token.stride(0),
      indices.stride(0)};
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  launch_mxfp4_decode<4>(queue, p);
  launch_mxfp4_decode_combine(
      queue,
      part_out.data_ptr<float>(),
      part_lse.data_ptr<float>(),
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      rows * heads,
      static_cast<int>(splits),
      static_cast<int>(heads),
      out.stride(0),
      out.stride(1));
  return out;
}
