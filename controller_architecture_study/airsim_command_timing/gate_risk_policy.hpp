#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace gate_risk {
struct Frame {
    std::array<double,3> center;
    double nx, ny, half_width, half_height, body;
};

struct Forecast {
    double tau, ey, ez, vy, vz, y, z, margin;
};

template<class Vector>
Forecast predict(const Frame& g, const Vector& p, const Vector& v, const Vector& route,
                 const Vector& route_v, double speed, const std::array<double,3>& cy,
                 const std::array<double,3>& cz, double pad) {
    const double normal=v[0]*g.nx+v[1]*g.ny;
    const double tau=normal>1. ? ((g.center[0]-p[0])*g.nx+(g.center[1]-p[1])*g.ny)/normal : -1.;
    const double ey=-(p[0]-route[0])*g.ny+(p[1]-route[1])*g.nx, ez=route[2]-p[2];
    const double vy=-(v[0]-route_v[0]*v[0]/speed)*g.ny+(v[1]-route_v[1]*v[0]/speed)*g.nx;
    const double vz=route_v[2]*v[0]/speed-v[2];
    const double y=cy[0]*ey+cy[1]*tau*vy+cy[2], z=cz[0]*ez+cz[1]*tau*vz+cz[2];
    return {tau,ey,ez,vy,vz,y,z,std::min(g.half_width-std::abs(y),g.half_height-std::abs(z))-g.body-pad};
}

struct Benefit {
    int action=0;
    double gain=0., tracking=0.;
    int cost=0;
    bool low=false;
};

inline double value(double gain, int cost) {
    return cost>0 ? 1000.*gain/cost : gain;
}

inline bool better(const Benefit& a, const Benefit& b) {
    if ((a.cost<=0)!=(b.cost<=0)) return a.cost<=0;
    if (value(a.gain,a.cost)!=value(b.gain,b.cost)) return value(a.gain,a.cost)>value(b.gain,b.cost);
    if (a.tracking!=b.tracking) return a.tracking>b.tracking;
    if (a.cost!=b.cost) return a.cost<b.cost;
    return a.action<b.action;
}

// At the dispatch point both jobs are already ready. The estimated adoption
// advance is useful only if it changes whether the second job can meet its cutoff.
inline bool useful_swap(std::int64_t at, int s_first, int s_next, std::int64_t first_due,
                        std::int64_t next_due, int delivery, int resolution) {
    return s_first>=resolution && at+s_first+s_next+delivery>=next_due &&
           at+s_next+delivery<next_due && at+s_first+s_next+delivery<first_due;
}
}
