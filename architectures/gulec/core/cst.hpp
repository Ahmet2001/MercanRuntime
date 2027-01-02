#pragma once
#include "contracts.hpp"
#include <cmath>
#include <vector>

namespace gulec {
#if defined(__CUDACC__)
#define GULEC_HD __host__ __device__
#else
#define GULEC_HD
#endif
// Existing signed-CST profiles share positional morph weights, but not their
// complete numerical execution (encoder rounds the pooled morph to BF16).
GULEC_HD inline constexpr float position_weight(std::size_t i) {
    return 1.f + float(i)/16.f;
}
#undef GULEC_HD

// CPU vMTP profile: compact lexical IDs, signed roots, whitespace factor and
// ordered morph pooling. All tensor views and IDs must be validated by the
// model loader/caller. Norm is supplied by the backend to preserve its exact
// reduction and epsilon; no projection is invented for this checkpoint.
struct SignedCpuWeights {
    std::size_t width;
    const float* lexical;
    const float* morph;
    const float* space;
    const float* root_norm;
    const float* output_norm;
    const std::int32_t* signs;
    const std::int32_t* old_to_new;
    const std::int32_t* space_flags;
    const std::int32_t* spaced;
};

template<class UnitLike, class Norm>
std::vector<float> compose_signed_cpu(const UnitLike& u, const SignedCpuWeights& w, Norm norm) {
    const auto d=w.width;
    std::vector<float> r(d,0.f);
    float inv=1.f/std::sqrt(float(u.root_count)),sc=0;
    if(u.root_count==1) {
        auto id=u.roots[0]; auto k=w.old_to_new[id]; auto p=w.lexical+std::size_t(k)*d;
        float s=(float(w.space_flags[id])-.5f)*float(w.spaced[k]>=0);
        for(std::size_t j=0;j<d;++j)r[j]=p[j]+s*w.space[j];
    } else {
        for(std::size_t i=0;i<u.root_count;++i) {
            auto id=u.roots[i],k=w.old_to_new[id];
            auto p=w.lexical+std::size_t(k)*d; auto sg=w.signs+i*d;
            for(std::size_t j=0;j<d;++j)r[j]+=p[j]*sg[j];
            sc+=(float(w.space_flags[id])-.5f)*float(w.spaced[k]>=0)*position_weight(i)*inv;
        }
        for(std::size_t j=0;j<d;++j)r[j]=r[j]*inv+sc*w.space[j];
    }
    r=norm(r,w.root_norm);
    if(u.morph_count) {
        std::vector<float> m(d,0.f); float s=1.f/std::sqrt(float(u.morph_count));
        for(std::size_t i=0;i<u.morph_count;++i) {
            auto p=w.morph+std::size_t(u.morphs[i])*d; float a=position_weight(i)*s;
            for(std::size_t j=0;j<d;++j)m[j]+=p[j]*a;
        }
        for(std::size_t j=0;j<d;++j)r[j]+=m[j];
        r=norm(r,w.output_norm);
    }
    return r;
}
} // namespace gulec
