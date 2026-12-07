#pragma once

#include "joint_calendar.hpp"
#include <cmath>

namespace joint18 {
struct Candidate {
    std::string action;
    Plan plan;
    double gain=0.;
};

inline std::vector<Candidate> candidates(const Calendar& cal, const Job& current, unsigned peer,
                                         int model, Time model_api, Time model_service,
                                         Time step, Time at) {
    const auto first=cal.after(current.id);
    const auto second=first ? cal.after(first) : 0;
    if (!first || !second || !cal.after(second)) return {};
    auto j=cal.at(first), k=cal.at(second);
    auto x=j, y=k;
    x.release-=step;
    y.release-=2*step;
    if (step>0) {
        x.due=std::min(x.due,x.release+response);
        y.due=std::min(y.due,y.release+response);
    }
    auto m=j, n=k;
    for (auto* v:{&m,&n}) {
        v->model=model; v->api=model_api; v->service=model_service;
    }
    Edit shift{{first,x},{second,y}}, swap_model{{first,m},{second,n}};
    std::vector<Candidate> out;
    if (step) out.push_back({"T",cal.prepare(shift,at)});
    if (j.model!=model || k.model!=model) out.push_back({"c",cal.prepare(swap_model,at)});
    if (peer && cal.at(peer).vehicle!=j.vehicle && cal.at(peer).release==j.release) {
        auto other=cal.at(peer);
        auto earlier=j;
        std::swap(earlier.priority,other.priority);
        if (earlier.priority<j.priority)
            out.push_back({"sigma",cal.prepare({{first,earlier},{peer,other}},at)});
    }
    if (step && (j.model!=model || k.model!=model)) {
        m.release=x.release; m.due=x.due;
        n.release=y.release; n.due=y.due;
        out.push_back({"T+c",cal.prepare({{first,m},{second,n}},at)});
    }
    return out;
}
}  // namespace joint18
