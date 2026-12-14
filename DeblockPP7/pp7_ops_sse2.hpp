// Lane operations for pp7_lanes.hpp with SSE2 only: the SSE4.1 instructions it lacks are built from SSE2 ones.
#pragma once

#include <emmintrin.h>

namespace {

struct OpsSse2 {
    using I = __m128i;
    struct W { __m128i lo, hi; };  // lanes 0-1 and 2-3 as 64 bit
    static constexpr int N = 4;
    static I load(const int * p) { return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p)); }
    static void store(int * p, I v) { _mm_storeu_si128(reinterpret_cast<__m128i *>(p), v); }
    static I set1(int v) { return _mm_set1_epi32(v); }
    static I add(I a, I b) { return _mm_add_epi32(a, b); }
    static I sub(I a, I b) { return _mm_sub_epi32(a, b); }
    // low 32 bits of the products, the same for signed and unsigned operands
    static I mullo(I a, I b) {
        const I even = _mm_mul_epu32(a, b);
        const I odd = _mm_mul_epu32(_mm_srli_epi64(a, 32), _mm_srli_epi64(b, 32));
        return _mm_unpacklo_epi32(_mm_shuffle_epi32(even, _MM_SHUFFLE(0, 0, 2, 0)), _mm_shuffle_epi32(odd, _MM_SHUFFLE(0, 0, 2, 0)));
    }
    static I cmpgt(I a, I b) { return _mm_cmpgt_epi32(a, b); }
    static I cmpgtu(I a, I b) {
        const I bias = _mm_set1_epi32(static_cast<int>(0x80000000u));
        return _mm_cmpgt_epi32(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias));
    }
    static I andv(I m, I v) { return _mm_and_si128(m, v); }
    static I select(I m, I a, I b) { return _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b)); }
    static I srai18(I v) { return _mm_srai_epi32(v, 18); }
    static I min(I a, I b) { return select(_mm_cmpgt_epi32(a, b), b, a); }
    static I max(I a, I b) { return select(_mm_cmpgt_epi32(a, b), a, b); }
    // signed c times the positive factor f in 64 bits: the unsigned product less f * 2^32 where c is negative
    static W mul64(I c, int f) {
        const I ff = _mm_set1_epi64x(f);
        const I fhi = _mm_slli_epi64(ff, 32);
        const I sign = _mm_cmpgt_epi32(_mm_setzero_si128(), c);
        const I c01 = _mm_unpacklo_epi32(c, sign), c23 = _mm_unpackhi_epi32(c, sign);
        const I s01 = _mm_unpacklo_epi32(sign, sign), s23 = _mm_unpackhi_epi32(sign, sign);
        return {_mm_sub_epi64(_mm_mul_epu32(c01, ff), _mm_and_si128(s01, fhi)),
                _mm_sub_epi64(_mm_mul_epu32(c23, ff), _mm_and_si128(s23, fhi))};
    }
    static W add64(W a, W b) { return {_mm_add_epi64(a.lo, b.lo), _mm_add_epi64(a.hi, b.hi)}; }
    static void store64(long long * p, W w) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(p), w.lo);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(p + 2), w.hi);
    }
};

}  // namespace
