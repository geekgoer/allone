#pragma once
#include <algorithm>
#include <cmath>

namespace fleet48_feedback {
// Reference-progress and gate positions are seconds on the frozen route.
// Project in the actual gate's lateral coordinate; mirrored geometry is handled by its normal.
struct Observation {double eta2, eta3, projected, ey, slope; bool valid;};
inline bool choose(int edge, const Observation& s, double clearance, bool prior) {
    if (!s.valid) return edge==1 || edge==2; // original boundary slots
    const bool outward=std::abs(s.ey)>.03 && s.ey*s.slope>0. && std::abs(s.slope)>.08;
    const bool risk=outward || (s.eta3>0. && s.eta3<.8 && std::abs(s.projected)>clearance-.07);
    if (edge<2) return (s.eta2<= (prior ? .83 : .74) && s.eta3>0.) || risk;
    return s.eta3>= (prior ? -.38 : -.31) || (s.eta3>-.52 && risk);
}
}
