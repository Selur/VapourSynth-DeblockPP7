// Lane operations for pp7_lanes.hpp: SSE4.1 (4 lanes) and, when compiled with AVX2, AVX2 (8 lanes).
#pragma once

#include <immintrin.h>

namespace {

struct OpsSse41 {
    using I = __m128i;
    struct W { __m128i lo, hi; };  // lanes 0-1 and 2-3 as 64 bit
    static constexpr int N = 4;
    static I load(const int * p) { return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p)); }
    static void store(int * p, I v) { _mm_storeu_si128(reinterpret_cast<__m128i *>(p), v); }
    static I set1(int v) { return _mm_set1_epi32(v); }
    static I add(I a, I b) { return _mm_add_epi32(a, b); }
    static I sub(I a, I b) { return _mm_sub_epi32(a, b); }
    static I mullo(I a, I b) { return _mm_mullo_epi32(a, b); }
    static I cmpgt(I a, I b) { return _mm_cmpgt_epi32(a, b); }
    static I cmpgtu(I a, I b) {
        const I bias = _mm_set1_epi32(static_cast<int>(0x80000000u));
        return _mm_cmpgt_epi32(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias));
    }
    static I andv(I m, I v) { return _mm_and_si128(m, v); }
    static I select(I m, I a, I b) { return _mm_blendv_epi8(b, a, m); }
    static I srai18(I v) { return _mm_srai_epi32(v, 18); }
    static I min(I a, I b) { return _mm_min_epi32(a, b); }
    static I max(I a, I b) { return _mm_max_epi32(a, b); }
    static W mul64(I c, int f) {
        const __m128i ff = _mm_set1_epi64x(f);
        return {_mm_mul_epi32(_mm_cvtepi32_epi64(c), ff), _mm_mul_epi32(_mm_cvtepi32_epi64(_mm_srli_si128(c, 8)), ff)};
    }
    static W add64(W a, W b) { return {_mm_add_epi64(a.lo, b.lo), _mm_add_epi64(a.hi, b.hi)}; }
    static void store64(long long * p, W w) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(p), w.lo);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(p + 2), w.hi);
    }
};

#if defined(__AVX2__)
struct OpsAvx2 {
    using I = __m256i;
    struct W { __m256i lo, hi; };  // lanes 0-3 and 4-7 as 64 bit
    static constexpr int N = 8;
    static I load(const int * p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)); }
    static void store(int * p, I v) { _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), v); }
    static I set1(int v) { return _mm256_set1_epi32(v); }
    static I add(I a, I b) { return _mm256_add_epi32(a, b); }
    static I sub(I a, I b) { return _mm256_sub_epi32(a, b); }
    static I mullo(I a, I b) { return _mm256_mullo_epi32(a, b); }
    static I cmpgt(I a, I b) { return _mm256_cmpgt_epi32(a, b); }
    static I cmpgtu(I a, I b) {
        const I bias = _mm256_set1_epi32(static_cast<int>(0x80000000u));
        return _mm256_cmpgt_epi32(_mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias));
    }
    static I andv(I m, I v) { return _mm256_and_si256(m, v); }
    static I select(I m, I a, I b) { return _mm256_blendv_epi8(b, a, m); }
    static I srai18(I v) { return _mm256_srai_epi32(v, 18); }
    static I min(I a, I b) { return _mm256_min_epi32(a, b); }
    static I max(I a, I b) { return _mm256_max_epi32(a, b); }
    static W mul64(I c, int f) {
        const __m256i ff = _mm256_set1_epi64x(f);
        return {_mm256_mul_epi32(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(c)), ff),
                _mm256_mul_epi32(_mm256_cvtepi32_epi64(_mm256_extracti128_si256(c, 1)), ff)};
    }
    static W add64(W a, W b) { return {_mm256_add_epi64(a.lo, b.lo), _mm256_add_epi64(a.hi, b.hi)}; }
    static void store64(long long * p, W w) {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), w.lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(p + 4), w.hi);
    }
};
#endif

}  // namespace
