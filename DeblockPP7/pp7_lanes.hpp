// Integer filter with one output pixel per vector lane. The including file defines the operations struct O (N lanes
// of int32) in an anonymous namespace. All arithmetic is integer without overflow, so the result equals the C path.
#pragma once

#include <vector>

#include "DeblockPP7.hpp"

namespace {

// First DCT pass of one row: coefficient j of column c (x - 8 .. x - 2 feed pixel x) at a[j][c + 8], from the seven
// buffer rows y + 5 .. y + 11 at buffer column c + 13 (the dctA of the C path, every column once).
template<class O>
void pp7RowA(const int * p_src, const int stride, const int y, const int count, int * const a[4]) noexcept {
    using I = typename O::I;
    const int * base = p_src + stride * (y + 5) + 5;
    for (int i = 0; i < count; i += O::N) {
        const int * s = base + i;
        I s0 = O::add(O::load(s + 0 * stride), O::load(s + 6 * stride));
        I s1 = O::add(O::load(s + 1 * stride), O::load(s + 5 * stride));
        I s2 = O::add(O::load(s + 2 * stride), O::load(s + 4 * stride));
        I s3 = O::load(s + 3 * stride);
        I t = O::add(s3, s3);
        s3 = O::sub(t, s0);
        s0 = O::add(t, s0);
        t = O::add(s2, s1);
        s2 = O::sub(s2, s1);
        O::store(a[0] + i, O::add(s0, t));
        O::store(a[2] + i, O::sub(s0, t));
        O::store(a[1] + i, O::add(O::add(s3, s3), s2));
        O::store(a[3] + i, O::sub(s3, O::add(s2, s2)));
    }
}

// Coefficient i of the thresholded block, the value the C path multiplies by factor[i] (0 where it adds nothing).
template<class O, int mode>
inline typename O::I pp7Coef(const typename O::I b, const unsigned t1) noexcept {
    using I = typename O::I;
    const unsigned t2 = t1 * 2;
    const I m1 = O::cmpgtu(O::add(b, O::set1(static_cast<int>(t1))), O::set1(static_cast<int>(t2)));
    if (mode == 0)
        return O::andv(m1, b);
    const I pos = O::cmpgt(b, O::set1(0));
    const I shrunk = O::select(pos, O::sub(b, O::set1(static_cast<int>(t1))), O::add(b, O::set1(static_cast<int>(t1))));
    if (mode == 1)
        return O::andv(m1, shrunk);
    const I m2 = O::cmpgtu(O::add(b, O::set1(static_cast<int>(t2))), O::set1(static_cast<int>(t2 * 2)));
    return O::andv(m1, O::select(m2, b, O::add(shrunk, shrunk)));
}

template<class O, typename T, int mode>
void pp7PlaneLanes(const DeblockPP7Data * const VS_RESTRICT d, const T * srcp, T * VS_RESTRICT dstp, int * VS_RESTRICT buffer,
                   const int width, const int height, const int srcStride, const int stride) noexcept {
    using I = typename O::I;
    constexpr int N = O::N;
    int * VS_RESTRICT p_src = buffer + stride * 8;

    for (int y = 0; y < height; y++) {
        const int index = stride * (8 + y) + 8;
        std::copy_n(srcp + srcStride * y, width, p_src + index);
        for (int x = 0; x < 8; x++) {
            p_src[index - 1 - x] = p_src[index + x];
            p_src[index + width + x] = p_src[index + width - 1 - x];
        }
    }
    for (int y = 0; y < 8; y++) {
        memcpy(p_src + stride * (7 - y), p_src + stride * (8 + y), stride * sizeof(int));
        memcpy(p_src + stride * (height + 8 + y), p_src + stride * (height + 7 - y), stride * sizeof(int));
    }

    // a[j] holds the columns -8 .. width + N + 5 of the current row; lanes past the width are computed, never stored
    const int count = width + 6 + N;
    thread_local std::vector<int> storage;
    const size_t need = static_cast<size_t>(4) * (count + 2 * N) + 16;
    if (storage.size() < need)
        storage.resize(need);
    int * a[4];
    for (int j = 0; j < 4; j++)
        a[j] = storage.data() + j * (count + 2 * N);

    const bool narrow = sizeof(T) == 1;  // 8 bit: the whole sum fits in 32 bits
    alignas(64) int out[N];
    alignas(64) long long wide[N];

    for (int y = 0; y < height; y++) {
        pp7RowA<O>(p_src, stride, y, count, a);
        T * VS_RESTRICT drow = dstp + srcStride * y;

        for (int x0 = 0; x0 < width; x0 += N) {
            I block[16];
            for (int j = 0; j < 4; j++) {
                const int * c = a[j] + x0;
                I s0 = O::add(O::load(c + 0), O::load(c + 6));
                I s1 = O::add(O::load(c + 1), O::load(c + 5));
                I s2 = O::add(O::load(c + 2), O::load(c + 4));
                I s3 = O::load(c + 3);
                I t = O::add(s3, s3);
                s3 = O::sub(t, s0);
                s0 = O::add(t, s0);
                t = O::add(s2, s1);
                s2 = O::sub(s2, s1);
                block[0 * 4 + j] = O::add(s0, t);
                block[2 * 4 + j] = O::sub(s0, t);
                block[1 * 4 + j] = O::add(O::add(s3, s3), s2);
                block[3 * 4 + j] = O::sub(s3, O::add(s2, s2));
            }

            const int n = std::min(N, width - x0);
            if (narrow) {
                I v = O::mullo(block[0], O::set1(d->factor[0]));
                for (int i = 1; i < 16; i++)
                    v = O::add(v, O::mullo(pp7Coef<O, mode>(block[i], d->thresh[i]), O::set1(d->factor[i])));
                v = O::srai18(O::add(v, O::set1(1 << 17)));
                v = O::min(O::max(v, O::set1(0)), O::set1(static_cast<int>(d->peak)));
                O::store(out, v);
                for (int l = 0; l < n; l++)
                    drow[x0 + l] = static_cast<T>(out[l]);
            } else {
                typename O::W acc = O::mul64(block[0], d->factor[0]);
                for (int i = 1; i < 16; i++)
                    acc = O::add64(acc, O::mul64(pp7Coef<O, mode>(block[i], d->thresh[i]), d->factor[i]));
                O::store64(wide, acc);
                for (int l = 0; l < n; l++) {
                    long long v = (wide[l] + (1 << 17)) >> 18;
                    if (static_cast<unsigned>(v) > d->peak)
                        v = (v < 0) ? 0 : d->peak;
                    drow[x0 + l] = static_cast<T>(v);
                }
            }
        }
    }
}

// The lane kernel needs thresholds below 2^30 (every qp a clip can sensibly use); otherwise the caller keeps its own path.
inline bool pp7LanesFit(const DeblockPP7Data * const d) noexcept {
    for (int i = 0; i < 16; i++)
        if (d->thresh[i] >= (1u << 30))
            return false;
    return true;
}

template<class O, typename T>
void pp7FilterLanes(const VSFrame * src, VSFrame * dst, const DeblockPP7Data * const VS_RESTRICT d, int * VS_RESTRICT buffer, const VSAPI * vsapi) noexcept {
    for (int plane = 0; plane < d->vi->format.numPlanes; plane++) {
        if (!d->process[plane])
            continue;
        const int width = vsapi->getFrameWidth(src, plane);
        const int height = vsapi->getFrameHeight(src, plane);
        const int srcStride = static_cast<int>(vsapi->getStride(src, plane) / sizeof(T));
        const T * srcp = reinterpret_cast<const T *>(vsapi->getReadPtr(src, plane));
        T * dstp = reinterpret_cast<T *>(vsapi->getWritePtr(dst, plane));
        switch (d->mode) {
        case 0: pp7PlaneLanes<O, T, 0>(d, srcp, dstp, buffer, width, height, srcStride, d->stride[plane]); break;
        case 1: pp7PlaneLanes<O, T, 1>(d, srcp, dstp, buffer, width, height, srcStride, d->stride[plane]); break;
        default: pp7PlaneLanes<O, T, 2>(d, srcp, dstp, buffer, width, height, srcStride, d->stride[plane]); break;
        }
    }
}

}  // namespace
