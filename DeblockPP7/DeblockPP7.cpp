/*
 * VapourSynth port by HolyWu
 *
 * Copyright (C) 2005 Michael Niedermayer <michaelni@gmx.at>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <http://www.gnu.org/licenses/>.
 */

#include <memory>
#include <string>

#include "DeblockPP7.hpp"

#ifdef VS_TARGET_CPU_X86
template<typename T> extern void pp7Filter_sse2(const VSFrame *, VSFrame *, const DeblockPP7Data * const VS_RESTRICT, int * VS_RESTRICT, const VSAPI *) noexcept;
template<typename T> extern void pp7Filter_sse4(const VSFrame *, VSFrame *, const DeblockPP7Data * const VS_RESTRICT, int * VS_RESTRICT, const VSAPI *) noexcept;
template<typename T> extern void pp7Filter_avx2(const VSFrame *, VSFrame *, const DeblockPP7Data * const VS_RESTRICT, int * VS_RESTRICT, const VSAPI *) noexcept;
#endif
#ifdef VS_TARGET_CPU_ARM_NEON
template<typename T> extern void pp7Filter_neon(const VSFrame *, VSFrame *, const DeblockPP7Data * const VS_RESTRICT, int * VS_RESTRICT, const VSAPI *) noexcept;
#endif

template<typename T, int scale>
static inline void dctA(const T * srcp, T * VS_RESTRICT dstp, const int stride) noexcept {
    for (int i = 0; i < 4; i++) {
        T s0 = (srcp[0 * stride] + srcp[6 * stride]) * scale;
        T s1 = (srcp[1 * stride] + srcp[5 * stride]) * scale;
        T s2 = (srcp[2 * stride] + srcp[4 * stride]) * scale;
        T s3 = srcp[3 * stride] * scale;
        T s = s3 + s3;
        s3 = s - s0;
        s0 = s + s0;
        s = s2 + s1;
        s2 = s2 - s1;
        dstp[0] = s0 + s;
        dstp[2] = s0 - s;
        dstp[1] = 2 * s3 + s2;
        dstp[3] = s3 - 2 * s2;

        srcp++;
        dstp += 4;
    }
}

template<typename T>
static inline void dctB(const T * srcp, T * VS_RESTRICT dstp) noexcept {
    for (int i = 0; i < 4; i++) {
        T s0 = srcp[0 * 4] + srcp[6 * 4];
        T s1 = srcp[1 * 4] + srcp[5 * 4];
        T s2 = srcp[2 * 4] + srcp[4 * 4];
        T s3 = srcp[3 * 4];
        T s = s3 + s3;
        s3 = s - s0;
        s0 = s + s0;
        s = s2 + s1;
        s2 = s2 - s1;
        dstp[0 * 4] = s0 + s;
        dstp[2 * 4] = s0 - s;
        dstp[1 * 4] = 2 * s3 + s2;
        dstp[3 * 4] = s3 - 2 * s2;

        srcp++;
        dstp++;
    }
}

template<typename T>
static void pp7Filter_c(const VSFrame * src, VSFrame * dst, const DeblockPP7Data * const VS_RESTRICT d, int * VS_RESTRICT buffer, const VSAPI * vsapi) noexcept {
    for (int plane = 0; plane < d->vi->format.numPlanes; plane++) {
        if (d->process[plane]) {
            const int width = vsapi->getFrameWidth(src, plane);
            const int height = vsapi->getFrameHeight(src, plane);
            const int srcStride = static_cast<int>(vsapi->getStride(src, plane) / sizeof(T));
            const int stride = d->stride[plane];
            const T * srcp = reinterpret_cast<const T *>(vsapi->getReadPtr(src, plane));
            T * VS_RESTRICT dstp = reinterpret_cast<T *>(vsapi->getWritePtr(dst, plane));

            int * VS_RESTRICT p_src = buffer + stride * 8;
            int * VS_RESTRICT block = buffer;
            int * VS_RESTRICT temp = buffer + 16;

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

            for (int y = 0; y < height; y++) {
                for (int x = -8; x < 0; x += 4) {
                    const int index = (stride + 1) * (8 - 3) + stride * y + 8 + x;
                    int * VS_RESTRICT tp = temp + 4 * x;

                    dctA<int, 1>(p_src + index, tp + 4 * 8, stride);
                }

                for (int x = 0; x < width; x++) {
                    const int index = (stride + 1) * (8 - 3) + stride * y + 8 + x;
                    int * VS_RESTRICT tp = temp + 4 * x;

                    if (!(x & 3))
                        dctA<int, 1>(p_src + index, tp + 4 * 8, stride);
                    dctB(tp, block);

                    int64_t v = static_cast<int64_t>(block[0]) * d->factor[0];
                    if (d->mode == 0) {
                        for (int i = 1; i < 16; i++) {
                            const unsigned threshold1 = d->thresh[i];
                            const unsigned threshold2 = threshold1 * 2;
                            if (block[i] + threshold1 > threshold2)
                                v += static_cast<int64_t>(block[i]) * d->factor[i];
                        }
                    } else if (d->mode == 1) {
                        for (int i = 1; i < 16; i++) {
                            const unsigned threshold1 = d->thresh[i];
                            const unsigned threshold2 = threshold1 * 2;
                            if (block[i] + threshold1 > threshold2) {
                                if (block[i] > 0)
                                    v += (block[i] - static_cast<int64_t>(threshold1)) * d->factor[i];
                                else
                                    v += (block[i] + static_cast<int64_t>(threshold1)) * d->factor[i];
                            }
                        }
                    } else {
                        for (int i = 1; i < 16; i++) {
                            const unsigned threshold1 = d->thresh[i];
                            const unsigned threshold2 = threshold1 * 2;
                            if (block[i] + threshold1 > threshold2) {
                                if (block[i] + threshold2 > threshold2 * 2) {
                                    v += static_cast<int64_t>(block[i]) * d->factor[i];
                                } else {
                                    if (block[i] > 0)
                                        v += 2 * (block[i] - static_cast<int64_t>(threshold1)) * d->factor[i];
                                    else
                                        v += 2 * (block[i] + static_cast<int64_t>(threshold1)) * d->factor[i];
                                }
                            }
                        }
                    }
                    v = (v + (1 << 17)) >> 18;
                    if (static_cast<unsigned>(v) > d->peak)
                        v = (v < 0) ? 0 : d->peak;

                    dstp[srcStride * y + x] = static_cast<T>(v);
                }
            }
        }
    }
}

template<>
void pp7Filter_c<float>(const VSFrame * src, VSFrame * dst, const DeblockPP7Data * const VS_RESTRICT d, int * VS_RESTRICT intBuffer, const VSAPI * vsapi) noexcept {
    float * buffer = reinterpret_cast<float *>(intBuffer);

    for (int plane = 0; plane < d->vi->format.numPlanes; plane++) {
        if (d->process[plane]) {
            const int width = vsapi->getFrameWidth(src, plane);
            const int height = vsapi->getFrameHeight(src, plane);
            const int srcStride = static_cast<int>(vsapi->getStride(src, plane) / sizeof(float));
            const int stride = d->stride[plane];
            const float * srcp = reinterpret_cast<const float *>(vsapi->getReadPtr(src, plane));
            float * VS_RESTRICT dstp = reinterpret_cast<float *>(vsapi->getWritePtr(dst, plane));

            float * VS_RESTRICT p_src = buffer + stride * 8;
            float * VS_RESTRICT block = buffer;
            float * VS_RESTRICT temp = buffer + 16;

            for (int y = 0; y < height; y++) {
                const int index = stride * (8 + y) + 8;
                std::copy_n(srcp + srcStride * y, width, p_src + index);
                for (int x = 0; x < 8; x++) {
                    p_src[index - 1 - x] = p_src[index + x];
                    p_src[index + width + x] = p_src[index + width - 1 - x];
                }
            }
            for (int y = 0; y < 8; y++) {
                memcpy(p_src + stride * (7 - y), p_src + stride * (8 + y), stride * sizeof(float));
                memcpy(p_src + stride * (height + 8 + y), p_src + stride * (height + 7 - y), stride * sizeof(float));
            }

            for (int y = 0; y < height; y++) {
                for (int x = -8; x < 0; x += 4) {
                    const int index = (stride + 1) * (8 - 3) + stride * y + 8 + x;
                    float * VS_RESTRICT tp = temp + 4 * x;

                    dctA<float, 255>(p_src + index, tp + 4 * 8, stride);
                }

                for (int x = 0; x < width; x++) {
                    const int index = (stride + 1) * (8 - 3) + stride * y + 8 + x;
                    float * VS_RESTRICT tp = temp + 4 * x;

                    if (!(x & 3))
                        dctA<float, 255>(p_src + index, tp + 4 * 8, stride);
                    dctB(tp, block);

                    float v = block[0] * d->factor[0];
                    if (d->mode == 0) {
                        for (int i = 1; i < 16; i++) {
                            const unsigned threshold1 = d->thresh[i];
                            const unsigned threshold2 = threshold1 * 2;
                            if (static_cast<unsigned>(static_cast<int>(block[i])) + threshold1 > threshold2)
                                v += block[i] * d->factor[i];
                        }
                    } else if (d->mode == 1) {
                        for (int i = 1; i < 16; i++) {
                            const unsigned threshold1 = d->thresh[i];
                            const unsigned threshold2 = threshold1 * 2;
                            if (static_cast<unsigned>(static_cast<int>(block[i])) + threshold1 > threshold2) {
                                if (block[i] > 0.f)
                                    v += (block[i] - threshold1) * d->factor[i];
                                else
                                    v += (block[i] + threshold1) * d->factor[i];
                            }
                        }
                    } else {
                        for (int i = 1; i < 16; i++) {
                            const unsigned threshold1 = d->thresh[i];
                            const unsigned threshold2 = threshold1 * 2;
                            if (static_cast<unsigned>(static_cast<int>(block[i])) + threshold1 > threshold2) {
                                if (static_cast<unsigned>(static_cast<int>(block[i])) + threshold2 > threshold2 * 2) {
                                    v += block[i] * d->factor[i];
                                } else {
                                    if (block[i] > 0.f)
                                        v += 2.f * (block[i] - threshold1) * d->factor[i];
                                    else
                                        v += 2.f * (block[i] + threshold1) * d->factor[i];
                                }
                            }
                        }
                    }

                    dstp[srcStride * y + x] = v * ((1.f / (1 << 18)) * (1.f / 255.f));
                }
            }
        }
    }
}

static void selectFunctions(const unsigned opt, DeblockPP7Data * d) noexcept {
#ifdef VS_TARGET_CPU_X86
    const int iset = instrset_detect();
#endif

    if (d->vi->format.bytesPerSample == 1) {
        d->pp7Filter = pp7Filter_c<uint8_t>;

#ifdef VS_TARGET_CPU_X86
        if ((opt == 0 && iset >= 8) || opt == 4)
            d->pp7Filter = pp7Filter_avx2<uint8_t>;
        else if ((opt == 0 && iset >= 5) || opt == 3)
            d->pp7Filter = pp7Filter_sse4<uint8_t>;
        else if ((opt == 0 && iset >= 2) || opt == 2)
            d->pp7Filter = pp7Filter_sse2<uint8_t>;
#endif
#ifdef VS_TARGET_CPU_ARM_NEON
        if (opt != 1)
            d->pp7Filter = pp7Filter_neon<uint8_t>;
#endif
    } else if (d->vi->format.bytesPerSample == 2) {
        d->pp7Filter = pp7Filter_c<uint16_t>;

#ifdef VS_TARGET_CPU_X86
        if ((opt == 0 && iset >= 8) || opt == 4)
            d->pp7Filter = pp7Filter_avx2<uint16_t>;
        else if ((opt == 0 && iset >= 5) || opt == 3)
            d->pp7Filter = pp7Filter_sse4<uint16_t>;
        else if ((opt == 0 && iset >= 2) || opt == 2)
            d->pp7Filter = pp7Filter_sse2<uint16_t>;
#endif
#ifdef VS_TARGET_CPU_ARM_NEON
        if (opt != 1)
            d->pp7Filter = pp7Filter_neon<uint16_t>;
#endif
    } else {
        d->pp7Filter = pp7Filter_c<float>;

#ifdef VS_TARGET_CPU_X86
        if ((opt == 0 && iset >= 5) || opt == 3 || opt == 4)
            d->pp7Filter = pp7Filter_sse4<float>;
        else if ((opt == 0 && iset >= 2) || opt == 2)
            d->pp7Filter = pp7Filter_sse2<float>;
#endif
#ifdef VS_TARGET_CPU_ARM_NEON
        if (opt != 1)
            d->pp7Filter = pp7Filter_neon<float>;
#endif
    }
}

static const VSFrame *VS_CC pp7GetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    DeblockPP7Data * d = static_cast<DeblockPP7Data *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        int * buffer;

        try {
            const auto threadId = std::this_thread::get_id();
            std::lock_guard<std::mutex> lock(d->bufferMutex);

            auto iter = d->buffer.find(threadId);
            if (iter == d->buffer.end()) {
                buffer = vsh::vsh_aligned_malloc<int>(d->stride[0] * (d->vi->height + 16 + 8) * sizeof(int), 16);
                if (!buffer)
                    throw std::string{ "malloc failure (buffer)" };
                d->buffer.emplace(threadId, buffer);
            } else {
                buffer = iter->second;
            }
        } catch (const std::string & error) {
            vsapi->setFilterError(("DeblockPP7: " + error).c_str(), frameCtx);
            return nullptr;
        }

        const VSFrame * src = vsapi->getFrameFilter(n, d->node, frameCtx);
        const VSFrame * fr[] = { d->process[0] ? nullptr : src, d->process[1] ? nullptr : src, d->process[2] ? nullptr : src };
        const int pl[] = { 0, 1, 2 };
        VSFrame * dst = vsapi->newVideoFrame2(&d->vi->format, d->vi->width, d->vi->height, fr, pl, src, core);

        d->pp7Filter(src, dst, d, buffer, vsapi);

        vsapi->freeFrame(src);
        return dst;
    }

    return nullptr;
}

static void VS_CC pp7Free(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    DeblockPP7Data * d = static_cast<DeblockPP7Data *>(instanceData);

    vsapi->freeNode(d->node);

    for (auto & iter : d->buffer)
        vsh::vsh_aligned_free(iter.second);

    delete d;
}

static void VS_CC pp7Create(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    std::unique_ptr<DeblockPP7Data> d{ new DeblockPP7Data{} };
    int err;

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    const int padWidth = (d->vi->width & 15) ? 16 - d->vi->width % 16 : 0;
    const int padHeight = (d->vi->height & 15) ? 16 - d->vi->height % 16 : 0;

    try {
        if (!vsh::isConstantVideoFormat(d->vi) || (d->vi->format.sampleType == stInteger && d->vi->format.bitsPerSample > 16) ||
            (d->vi->format.sampleType == stFloat && d->vi->format.bitsPerSample != 32))
            throw std::string{ "only constant format 8-16 bit integer and 32 bit float input supported" };

        double qp = vsapi->mapGetFloat(in, "qp", 0, &err);
        if (err)
            qp = 2.;

        d->mode = vsh::int64ToIntS(vsapi->mapGetInt(in, "mode", 0, &err));

        const int opt = vsh::int64ToIntS(vsapi->mapGetInt(in, "opt", 0, &err));

        const int m = vsapi->mapNumElements(in, "planes");

        for (int i = 0; i < 3; i++)
            d->process[i] = (m <= 0);

        for (int i = 0; i < m; i++) {
            const int n = vsh::int64ToIntS(vsapi->mapGetInt(in, "planes", i, nullptr));

            if (n < 0 || n >= d->vi->format.numPlanes)
                throw std::string{ "plane index out of range" };

            if (d->process[n])
                throw std::string{ "plane specified twice" };

            d->process[n] = true;
        }

        if (qp < 1. || qp > 63.)
            throw std::string{ "qp must be between 1.0 and 63.0 (inclusive)" };

        if (d->mode < 0 || d->mode > 2)
            throw std::string{ "mode must be 0, 1 or 2" };

        if (opt < 0 || opt > 4)
            throw std::string{ "opt must be 0, 1, 2, 3 or 4" };
#ifdef VS_TARGET_CPU_X86
        if (opt == 4 && instrset_detect() < 8)
            throw std::string{ "opt=4 needs a CPU with AVX2" };
#endif

        if (padWidth || padHeight) {
            VSMap * args = vsapi->createMap();
            vsapi->mapSetNode(args, "clip", d->node, maReplace);
            vsapi->freeNode(d->node);
            d->node = nullptr;
            vsapi->mapSetInt(args, "width", d->vi->width + padWidth, maReplace);
            vsapi->mapSetInt(args, "height", d->vi->height + padHeight, maReplace);
            vsapi->mapSetFloat(args, "src_width", d->vi->width + padWidth, maReplace);
            vsapi->mapSetFloat(args, "src_height", d->vi->height + padHeight, maReplace);

            VSMap * ret = vsapi->invoke(vsapi->getPluginByID("com.vapoursynth.resize", core), "Point", args);
            if (vsapi->mapGetError(ret)) {
                vsapi->mapSetError(out, vsapi->mapGetError(ret));
                vsapi->freeMap(args);
                vsapi->freeMap(ret);
                return;
            }

            d->node = vsapi->mapGetNode(ret, "clip", 0, nullptr);
            d->vi = vsapi->getVideoInfo(d->node);
            vsapi->freeMap(args);
            vsapi->freeMap(ret);
        }

        selectFunctions(opt, d.get());

        VSCoreInfo info;
        vsapi->getCoreInfo(core, &info);
        d->buffer.reserve(info.numThreads);

        d->peak = (d->vi->format.sampleType == stInteger) ? (1 << d->vi->format.bitsPerSample) - 1 : 255;

        for (int plane = 0; plane < d->vi->format.numPlanes; plane++) {
            const int width = d->vi->width >> (plane ? d->vi->format.subSamplingW : 0);
            d->stride[plane] = (width + 16 + 15) & ~15;
        }

        for (int i = 0; i < 16; i++)
            d->thresh[i] = static_cast<unsigned>((((i & 1) ? SN2 : SN0) * ((i & 4) ? SN2 : SN0) * qp * (1 << 2) - 1) * d->peak / 255.);
    } catch (const std::string & error) {
        vsapi->mapSetError(out, ("DeblockPP7: " + error).c_str());
        vsapi->freeNode(d->node);
        return;
    }

    DeblockPP7Data * data = d.release();
    VSFilterDependency deps[] = { { data->node, rpStrictSpatial } };
    vsapi->createVideoFilter(out, "DeblockPP7", data->vi, pp7GetFrame, pp7Free, fmParallel, deps, 1, data, core);

    if (padWidth || padHeight) {
        VSNode * node = vsapi->mapGetNode(out, "clip", 0, nullptr);
        vsapi->clearMap(out);

        VSMap * args = vsapi->createMap();
        vsapi->mapSetNode(args, "clip", node, maReplace);
        vsapi->freeNode(node);
        vsapi->mapSetInt(args, "right", padWidth, maReplace);
        vsapi->mapSetInt(args, "bottom", padHeight, maReplace);

        VSMap * ret = vsapi->invoke(vsapi->getPluginByID("com.vapoursynth.std", core), "Crop", args);
        if (vsapi->mapGetError(ret)) {
            vsapi->mapSetError(out, vsapi->mapGetError(ret));
            vsapi->freeMap(args);
            vsapi->freeMap(ret);
            return;
        }

        node = vsapi->mapGetNode(ret, "clip", 0, nullptr);
        vsapi->freeMap(args);
        vsapi->freeMap(ret);
        vsapi->mapSetNode(out, "clip", node, maReplace);
        vsapi->freeNode(node);
    }
}

//////////////////////////////////////////
// Init

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    vspapi->configPlugin("com.holywu.pp7", "pp7", "Postprocess 7 from MPlayer", VS_MAKE_VERSION(5, 2), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction("DeblockPP7",
                             "clip:vnode;"
                             "qp:float:opt;"
                             "mode:int:opt;"
                             "opt:int:opt;"
                             "planes:int[]:opt;",
                             "clip:vnode;",
                             pp7Create, nullptr, plugin);
}
