#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace segment {
// Uncertain take phase (same PS clock, microseconds). Short improvements can
// cross a take boundary even if they are much smaller than one physics step.
inline double phase_crossing(double early, double late, double lo, double hi, double step) {
    if (!(late>early && hi>lo && step>0.)) return 0.;
    if (late-early>=step) return 1.;
    double overlap=0.;
    const auto k0=std::floor((early-hi)/step);
    const auto k1=std::ceil((late-lo)/step);
    for (auto k=k0;k<=k1;++k) {
        const auto a=std::max(lo,early-k*step), b=std::min(hi,late-k*step);
        overlap+=std::max(0.,b-a);
    }
    return std::min(1.,overlap/(hi-lo));
}

struct PhaseChoice {bool insert; double gain;};
inline PhaseChoice phase_yield(bool in_prefix,bool original_fits,bool inserted_fits,bool suffix_fits,
                              double short_p,double long_p,double short_loss,double long_loss,
                              double resolution,bool physical_evidence) {
    const auto gain=short_p*short_loss-long_p*long_loss;
    return {in_prefix && inserted_fits && suffix_fits && (!original_fits ||
            (physical_evidence && gain>resolution)),gain};
}
}
