#pragma once

#include "features.hpp"
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace falcon_telemetry {
struct Command {
    std::uint64_t id=0, previous=0, expires=0;
    std::array<float,4> rates{};
};

// One instance per simulated aircraft. Tick and RPC handler are different threads.
class Sensor {
    struct Route {
        psfeatures::Trajectory trajectory;
        std::uint64_t origin_ns;
        double reference_start;
        bool bootstrap;
    };
    std::mutex mutex_;
    std::shared_ptr<const Route> route_;
    psfeatures::State state_;
    std::uint64_t sample_ns_=0, adopted_=0, adopted_ns_=0;
    bool started_=false;
    Command pending_;
    struct Receipt {
        std::uint64_t id, previous, received, expires, taken=0, adopted=0;
        bool accepted;
    };
    std::vector<Receipt> receipts_;
    bool audit_=false;
public:
    void begin_audit() {
        std::lock_guard<std::mutex> lock(mutex_);
        receipts_.clear();
        receipts_.reserve(80);
        audit_=true;
    }
    void mark_adopted(std::uint64_t id, std::uint64_t now) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (audit_ && !receipts_.empty() && receipts_.back().id==id)
            receipts_.back().adopted=now;
    }
    std::string adoption_audit(const std::string& vehicle) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto rows=nlohmann::json::array();
        for (const auto& r:receipts_)
            rows.push_back({{"id",r.id},{"previous",r.previous},{"received_ns",r.received},
                {"expires_ns",r.expires},{"taken_ns",r.taken},{"adopted_ns",r.adopted},{"accepted",r.accepted}});
        return nlohmann::json({{"vehicle",vehicle},{"enabled",audit_},{"events",rows}}).dump();
    }
    void configure(const std::string& layout, std::uint64_t origin_ns, double reference_start,
                   bool bootstrap=false) {
        if (!std::isfinite(reference_start) || reference_start<0.)
            throw std::invalid_argument("Invalid reference start");
        auto route=std::make_shared<Route>(Route{psfeatures::Trajectory::from_layout(
            nlohmann::json::parse(layout)),origin_ns,reference_start,bootstrap});
        std::lock_guard<std::mutex> lock(mutex_);
        route_=route;
        adopted_=0;
        adopted_ns_=0;
        started_=false;
        sample_ns_=0;
        pending_={};
    }
    void capture(const psfeatures::State& state, std::uint64_t sample_ns, std::uint64_t adopted,
                 std::uint64_t adopted_ns) {
        std::lock_guard<std::mutex> lock(mutex_);
        state_=state;
        sample_ns_=sample_ns;
        adopted_=adopted;
        adopted_ns_=adopted_ns;
        started_=started_ || adopted!=0;
    }
    void invalidate() {
        std::lock_guard<std::mutex> lock(mutex_);
        adopted_=0;
        adopted_ns_=0;
        sample_ns_=0;
        pending_={};
    }
    bool put(const Command& command, std::uint64_t now) {
        if (!command.id || command.id<=command.previous || now>=command.expires ||
            command.rates[3]<0.f || command.rates[3]>1.f) return false;
        for (float x:command.rates) if (!std::isfinite(x)) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        const bool accepted=route_ && route_->bootstrap && sample_ns_ && (!started_ || adopted_) &&
            command.previous==adopted_ && !pending_.id;
        if (audit_) receipts_.push_back({command.id,command.previous,now,command.expires,0,0,accepted});
        if (accepted) pending_=command;
        return accepted;
    }
    Command take(std::uint64_t now) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto command=pending_;
        pending_={};
        if (audit_ && command.id && !receipts_.empty() && receipts_.back().id==command.id)
            receipts_.back().taken=now;
        return now<command.expires ? command : Command{};
    }
    std::string packet(const std::string& vehicle) {
        psfeatures::State state;
        std::shared_ptr<const Route> route;
        std::uint64_t sample,id,adopt_time;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!route_ || (!adopted_ && (!route_->bootstrap || started_)) ||
                !sample_ns_ || sample_ns_<route_->origin_ns) return "null";
            state=state_; route=route_; sample=sample_ns_; id=adopted_;
            adopt_time=adopted_ns_;
        }
        const double elapsed=route->reference_start+double(sample-route->origin_ns)*1e-9;
        const auto raw=psfeatures::encode(state,route->trajectory.window(elapsed));
        return nlohmann::json({{"vehicle",vehicle},{"applied_id",id},{"sample_ns",sample},
            {"adopted_ns",adopt_time},
            {"sim_ns",state.timestamp_ns},{"raw237",raw},{"position",state.position},
            {"velocity",state.velocity},{"acceleration",state.acceleration},
            {"quaternion",state.quaternion},{"angular_velocity",state.angular_velocity}}).dump();
    }
};

// RPC worker and aircraft tick obtain the same per-vehicle sensor. A rebuilt
// aircraft replaces its entry. No virtual method is added to prebuilt AirLib.
inline std::shared_ptr<Sensor> sensor(const std::string& name, bool create=false) {
    static std::mutex mutex;
    static std::map<std::string,std::weak_ptr<Sensor>> entries;
    std::lock_guard<std::mutex> lock(mutex);
    if (create) {
        auto value=std::make_shared<Sensor>();
        entries[name]=value;
        return value;
    }
    const auto it=entries.find(name);
    auto value=it==entries.end() ? nullptr : it->second.lock();
    if (!value) throw std::invalid_argument("No SimpleFlight telemetry for this vehicle");
    return value;
}
} // namespace falcon_telemetry
