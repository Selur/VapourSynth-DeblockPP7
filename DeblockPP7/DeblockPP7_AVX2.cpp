// AVX2 level: the integer lane kernel with 8 lanes; float input and very large thresholds take the SSE4.1 path.
#include "DeblockPP7.hpp"

#ifdef VS_TARGET_CPU_X86
#include "pp7_ops_x86.hpp"
#include "pp7_lanes.hpp"

template<typename T> extern void pp7Filter_sse4(const VSFrame *, VSFrame *, const DeblockPP7Data * const VS_RESTRICT, int * VS_RESTRICT, const VSAPI *) noexcept;

template<typename T>
void pp7Filter_avx2(const VSFrame * src, VSFrame * dst, const DeblockPP7Data * const VS_RESTRICT d, int * VS_RESTRICT buffer, const VSAPI * vsapi) noexcept {
    if (pp7LanesFit(d)) {
        pp7FilterLanes<OpsAvx2, T>(src, dst, d, buffer, vsapi);
        return;
    }
    pp7Filter_sse4<T>(src, dst, d, buffer, vsapi);
}

template void pp7Filter_avx2<uint8_t>(const VSFrame *, VSFrame *, const DeblockPP7Data * const VS_RESTRICT, int * VS_RESTRICT, const VSAPI *) noexcept;
template void pp7Filter_avx2<uint16_t>(const VSFrame *, VSFrame *, const DeblockPP7Data * const VS_RESTRICT, int * VS_RESTRICT, const VSAPI *) noexcept;
#endif
