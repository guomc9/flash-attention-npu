#pragma once
#include "fag_bwd_dispatch.hpp"

// Device implementations with a different per-task layout have distinct types.
#define FAG_COLUMN_SCHEDULE_KERNEL
#define FAGBlockInfo FAGColumnBlockInfo
#define FagPost FagColumnPost
#define FagPre FagColumnPre
#define FagSoftmaxGradFront FagColumnSoftmaxGradFront
#define MmadAscend950FagSdP MmadAscend950FagColumnSdP
#define MmadAscend950FagdQKV MmadAscend950FagColumndQKV
#define EpilogueAscend950FAGSubMul EpilogueAscend950FAGColumnSubMul
#define FlashAttentionScoreGrad950 FlashAttentionColumnScoreGrad950
#include "fag_kernel.cpp"
#undef FlashAttentionScoreGrad950
#undef EpilogueAscend950FAGSubMul
#undef MmadAscend950FagdQKV
#undef MmadAscend950FagSdP
#undef FagSoftmaxGradFront
#undef FagPre
#undef FagPost
#undef FAGBlockInfo
#undef FAG_COLUMN_SCHEDULE_KERNEL

namespace fag_bwd {
template <typename T, Layout L, bool Masked, bool Softcap = false, bool SingleVec = false, unsigned HeadDim = 0,
          unsigned Group = 0, bool Fold = false>
void LaunchColumnKernel(const LaunchArgs& a)
{
    FlashAttentionV3Bwd950<T, L, Masked, true, Softcap, SingleVec, false, true, HeadDim, Group, Fold>
        <<<a.launchBlockDim, nullptr, a.aclStream>>>(a.dout, a.q, a.k, a.v, a.out, a.mask, a.softmaxLse, a.cuSeqQ,
                                                     a.cuSeqKv, a.seqUsedQ, a.seqUsedKv, a.dq, a.dk, a.dv, a.workspace,
                                                     a.tiling);
}

template <typename T, Layout L>
void LaunchDetColumns(const LaunchArgs& a, bool singleVec)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        if (a.shortFoldGqa)
            return LaunchColumnKernel<T, L, true, false, false, 0, 0, true>(a);
        if (a.groupedDkInUb || a.fixedDetDim) {
            detail::WithBool(a.isCausal, [&](auto masked) {
                constexpr bool causal = decltype(masked)::value;
                if (a.groupedDkInUb) {
                    if (a.groupedHeadCount == 1)
                        LaunchColumnKernel<T, L, causal, false, false, 0, 1>(a);
                    else
                        LaunchColumnKernel<T, L, causal, false, false, 0, 4>(a);
                } else if (a.fixedDetDim == 128) {
                    LaunchColumnKernel<T, L, causal, false, false, 128>(a);
                } else {
                    LaunchColumnKernel<T, L, causal, false, false, 256>(a);
                }
            });
            return;
        }
    }
    detail::WithBool(singleVec, [&](auto sv) {
        detail::WithBool(a.isCausal, [&](auto masked) {
            detail::WithBool(a.isSoftcap, [&](auto softcap) {
                LaunchColumnKernel<T, L, decltype(masked)::value, decltype(softcap)::value, decltype(sv)::value>(a);
            });
        });
    });
}
} // namespace fag_bwd
