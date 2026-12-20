// Three virtual aircraft, one physical DPU. A finite pilot for one local
// release/model change with protected outside reservations.
#include "features/features.hpp"
#include "joint_live.hpp"
#include "continuity_dispatch.hpp"
#include "admission_next2.hpp"
#include "deferred_recheck.hpp"
#ifdef FALCON_RESOURCE_PIPELINE
#include "joint_policy.hpp"
#include "gate_risk_policy.hpp"
#endif
#include "local_dpu.hpp"
#include <rpc/client.h>
#include <rpc/rpc_error.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <functional>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef FALCON_SEVEN_SEGMENTS
#include "seven_segment/split_dpu.hpp"
#include "seven_segment/yield_policy.hpp"
#include "seven_segment/phase_yield.hpp"
namespace segment {
#include "cut_specs.inc"
}
#endif
#ifdef FALCON_DUEL
#include <atomic>
#include <dnndk/dnndk.h>
#include <future>
#include "pool237_config.h"
#endif

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Ns = std::int64_t;
namespace f = psfeatures;
constexpr Ns ms=1000000;
constexpr Ns period=180*ms, max_hold=240*ms, freshness=36*ms;
constexpr Ns study_send_delay=20*ms, study_task_window=45*ms;
constexpr Ns rate_begin=2460, rate_end=5460, rate_last_release=6360;
constexpr std::size_t change_index=6;
const char* const standard_pool="main18_plain_mlp_h2_w128_seed0,main18_plain_mlp_h4_w1024_seed0";
const char* const study_pool="main18_plain_mlp_h2_w128_seed0,main18_plain_mlp_h4_w1024_seed0,main18_plain_mlp_h4_w512_seed0";

Ns now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }
void until(Ns time) { std::this_thread::sleep_until(Clock::time_point(std::chrono::nanoseconds(time))); }
void require(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }

// Bracket the Windows monotonic clock via RPC before flight. Keep an
// additional 0.5 ms drift allowance across this sub-two-second run.
struct LinkClock {
    Ns low, high; // Windows minus PS
    Ns earliest(Ns server) const { return server-high; }
    Ns latest(Ns server) const { return server-low; }
    Ns server_cutoff(Ns ps) const { return ps+low; }
};
LinkClock calibrate(rpc::client& rpc) {
    LinkClock result{0,0};
    for (int i=0;i<24;++i) {
        const Ns start=now();
        const Ns server=rpc.call("falconTraceClock").as<Ns>();
        const Ns end=now();
        result.low=i==0 ? server-end : std::max(result.low,server-end);
        result.high=i==0 ? server-start : std::min(result.high,server-start);
    }
    require(result.low<=result.high && result.high-result.low<2*ms,"clock bracket too wide");
    return {result.low-ms/2,result.high+ms/2};
}

struct Cell {
    int vehicle;
    Ns begin, release, end;
    int model;
};
struct Sample {
    std::uint64_t id;
    Ns stamp, adopted;
    f::Raw237 raw;
    f::Vec3 position, velocity;
    f::Quat quaternion;
};

struct SampleRead {
    enum Result {empty,timeout,other,matching};
    Result result=empty;
    std::uint64_t returned=0;
};

bool read_sample(rpc::client& rpc, const std::string& vehicle, std::uint64_t expected, Sample& sample,
                 std::uint64_t alternate=0, Json* observation=nullptr, SampleRead* diagnostic=nullptr) {
    const Ns started=now();
    auto log=[&](const char* status) {
        if (observation) {
            (*observation)["began_ps_ns"]=started;
            (*observation)["ended_ps_ns"]=now();
            (*observation)["expected"]=expected;
            (*observation)["outcome"]=status;
        }
    };
    Json packet;
    try {
        packet=Json::parse(rpc.call("falconFeatureRead",vehicle).as<std::string>());
    } catch (const rpc::timeout&) {
        if (diagnostic) diagnostic->result=SampleRead::timeout;
        log("rpc_timeout");
        return false; // Caller records an expired sample or missing adoption.
    }
    if (packet.is_null()) { log("empty"); return false; }
    const auto seen=packet.at("applied_id").get<std::uint64_t>();
    if (diagnostic) {diagnostic->returned=seen; diagnostic->result=SampleRead::other;}
    if (observation) {
        (*observation)["returned"]=seen;
        (*observation)["sample_server_ns"]=packet.at("sample_ns");
        (*observation)["adopted_server_ns"]=packet.at("adopted_ns");
    }
    if (seen!=expected && (!alternate || seen!=alternate)) { log("other_version"); return false; }
    require(packet.at("vehicle")==vehicle && packet.at("raw237").size()==237,"invalid RAW237 identity");
    sample.id=seen;
    sample.stamp=packet.at("sample_ns").get<Ns>();
    sample.adopted=packet.at("adopted_ns").get<Ns>();
    require(sample.stamp>=sample.adopted && (seen==0)==(sample.adopted==0),"invalid adoption stamp");
    const auto& features=packet.at("raw237");
    for (std::size_t i=0;i<sample.raw.size();++i) {
        sample.raw[i]=features.at(i).get<float>();
        require(std::isfinite(sample.raw[i]),"nonfinite RAW237");
    }
    for (std::size_t i=0;i<3;++i) {
        sample.position[i]=packet.at("position").at(i).get<double>();
        sample.velocity[i]=packet.at("velocity").at(i).get<double>();
    }
    for (std::size_t i=0;i<4;++i) sample.quaternion[i]=packet.at("quaternion").at(i).get<double>();
    log("matching_version");
    if (diagnostic) diagnostic->result=SampleRead::matching;
    return true;
}

#ifdef FALCON_DUEL
#include "joint_duel.hpp"
#endif
#ifdef FALCON_RESOURCE_PIPELINE
#include "fleet24_calendar.hpp"
#include "fleet48_feedback.hpp"
#include "hetero_window.hpp"
#include "recovery_slack.hpp"
#include "resource_pipeline.hpp"
#endif

// Decide with the two owners of the common reservation. The planner has
// neither a fleet snapshot nor a dependency on aircraft outside that time.
Json inspect_pair(rpc::client& rpc, bool adaptive, std::vector<Cell>& schedule,
                  const std::array<std::string,3>& names,
                  const std::array<std::uint64_t,3>& versions, const LinkClock& clock,
                  const Json& gate, Ns origin) {
    const Cell left=schedule[change_index], right=schedule[change_index+1];
    const auto offset=[&](Ns t){return t-origin;};
    until(left.begin-14*ms);
    const Ns entered=now();
    const double plane=gate.at("x_m").get<double>();
    const double center=gate.at("y_m").get<double>();
    const double budget=gate.at("projected_offset_trigger_m").get<double>();
    const Ns lookahead=gate.at("response_lead_ms").get<int>()*ms;
    std::array<Sample,2> evidence{};
    std::array<Ns,2> due{};
    std::array<double,2> risk{};
    bool valid=true;
    Json reads=Json::array(), assessments=Json::array();
    for (std::size_t i=0;i<evidence.size();++i) {
        const auto& name=names[i];
        reads.push_back(name);
        auto& sample=evidence[i];
        if (!read_sample(rpc,name,versions[i],sample) || !sample.id ||
            clock.latest(sample.stamp)>now() || now()-clock.earliest(sample.stamp)>freshness) {
            valid=false;
            continue;
        }
        const double dx=plane-sample.position[0];
        const double seconds=dx/std::max(.25,sample.velocity[0]);
        if (seconds>0. && seconds<=.55) {
            risk[i]=std::abs(sample.position[1]+seconds*sample.velocity[1]-center);
            due[i]=clock.earliest(sample.stamp)+Ns(seconds*1e9)-lookahead;
        }
        assessments.push_back({{"vehicle",name},{"applied_id",sample.id},{"position",sample.position},
            {"velocity",sample.velocity},{"forecast_offset_m",risk[i]},
            {"preview_due_ns",due[i] ? Json(offset(due[i])) : Json(nullptr)}});
    }
    const Ns checked=now();
    const int who=risk[1]>risk[0] ? 1 : 0;
    const bool called=valid && risk[who]>budget;
    bool installed=false;
    const char* reason=valid ? "below_trigger" : "missing_matching_packet";
    if (called) {
        reason=adaptive ? "timing_guard" : "fixed_policy";
        const bool swap=who==1;
        const Cell first{who,left.begin,left.begin+(swap ? 30 : 2)*ms,left.begin+56*ms,11};
        const Cell second{1-who,first.end,swap ? first.end+3*ms : right.release,right.end,5};
        const Ns first_bound=21*ms, second_bound=21*ms, successor_latency=15*ms;
        const std::size_t successor=change_index+names.size();
        const auto fits=[&](const Cell& job, Ns path) {
            const auto& next=schedule[successor+std::size_t(job.vehicle)];
            return job.release>=job.begin && job.release+path<=job.end &&
                job.release+path<=clock.earliest(evidence[job.vehicle].adopted)+max_hold &&
                next.release+successor_latency-job.release<=max_hold;
        };
        if (adaptive && checked<std::min(left.release,first.release) &&
            fits(first,first_bound) && fits(second,second_bound) &&
            first.release+first_bound<=due[who] && first.end<=second.begin &&
            second.end==right.end) {
            schedule[change_index]=first;
            schedule[change_index+1]=second;
            installed=true;
            reason="installed";
        }
    }
    return {{"installed",installed},{"triggered",called},{"reason",reason},
        {"state_reads",reads},{"assessments",assessments},{"target",called ? Json(names[who]) : Json(nullptr)},
        {"started_ns",offset(entered)},{"checked_ns",offset(checked)},
        {"finished_ns",offset(now())},{"original_order",{names[left.vehicle],names[right.vehicle]}},
        {"actual_order",{names[schedule[change_index].vehicle],names[schedule[change_index+1].vehicle]}}};
}

// Timing constants are experimental envelopes, in nanoseconds. The only
// candidate edits its own cell, so no outside reservation or version is read.
struct Edit {
    Cell base, alternative;
    Ns prepare_budget=12*ms, compute_budget=5*ms, post_budget=12*ms;
    Ns earliest_finish() const {
        return alternative.release+prepare_budget+compute_budget+post_budget;
    }
    bool static_fit() const {
        return alternative.vehicle==base.vehicle && alternative.begin==base.begin &&
            alternative.end==base.end && alternative.release>=base.begin &&
            earliest_finish()<=base.end;
    }
    bool install(Cell& live, const Sample& paired, std::uint64_t current, const LinkClock& clock,
                 Ns time) const {
        if (live.model!=base.model || live.release!=base.release || paired.id!=current || current==0 ||
            time>=std::min(base.release,alternative.release) ||
            clock.latest(paired.stamp)>time || time-clock.earliest(paired.stamp)>freshness ||
            earliest_finish()>clock.earliest(paired.adopted)+max_hold) return false;
        live=alternative;
        return true;
    }
};

// One extra small-model call in a 540 ms burst. Its middle release
// coincides with a peer release; move that peer one complete slot earlier.
// The third owner's existing reservations never move.
constexpr Ns burst_slot=21*ms;
constexpr int model5_reserve_us=160;
std::vector<Cell> burst_table(Ns origin, int target) {
    std::vector<Cell> table;
    const std::array<int,3> phase{{0,90,112}};
    auto add=[&](int i, Ns t) {table.push_back({i,t,t,t+burst_slot,5});};
    for (int i=0;i<3;++i) {
        const Ns start=origin+phase[i]*ms;
        for (int k=0;k<8;++k) {
            if (i==target && (k==2 || k==3)) continue;
            Ns t=start+k*period;
            if (i<2 && target>=0 && i!=target && t==origin+phase[target]*ms+450*ms)
                t-=burst_slot;
            add(i,t);
        }
        if (i==target) for (int k=1;k<=3;++k) add(i,start+period+k*135*ms);
    }
    std::sort(table.begin(),table.end(),[](const Cell& a,const Cell& b){return a.begin<b.begin;});
    // Reserve the largest usable receive window up to the 36 ms freshness cap.
    // Drone3 ends before the earliest next release in *either* edit, even if
    // that edit isn't selected. Its reservation is identical in all tables.
    for (std::size_t k=0;k<table.size();++k) {
        auto& cell=table[k];
        Ns room=k+1<table.size() ? table[k+1].begin-cell.begin : freshness;
        if (cell.vehicle==2) {
            const Ns at=cell.release-origin;
            room=(at==292*ms || at==652*ms) ? 23*ms : freshness;
        }
        cell.end=cell.begin+std::min(freshness,room);
    }
    return table;
}

Json select_burst(rpc::client& rpc, const Json& cfg, const LinkClock& clock, Ns origin,
                  const std::array<std::string,3>& names, const std::array<std::uint64_t,3>& versions,
                  const f::Trajectory& route, std::vector<Cell>& live) {
    const std::string policy=cfg.at("policy");
    require(policy=="static" || policy=="local" || policy=="global","unknown burst policy");
    const Ns start=now();
    Json reads=Json::array(), evidence=Json::array();
    std::array<Ns,3> previous{};
    std::array<Sample,3> samples{};
    int target=-1;
    double largest=-1;
    bool valid=true;
    for (int i=0;i<(policy=="static" ? 0 : policy=="global" ? 3 : 2);++i) {
        reads.push_back(names[i]);
        Sample& s=samples[i];
        const bool inject=cfg.value("reject_version",false) && i==0;
        if (!versions[i] || !read_sample(rpc,names[i],versions[i]+int(inject),s)) {
            valid=false;
            continue;
        }
        previous[i]=clock.earliest(s.adopted);
        if (i==2) continue;
        // This route has constant reference x velocity of 1.6 m/s.
        const double where=s.position[0]/1.6;
        const auto ref=route.evaluate(where);
        const double ey=s.position[1]-ref.position[1], vy=s.velocity[1]-ref.velocity[1];
        const double tau=(cfg.at("gate_x").at(i).get<double>()-s.position[0])/std::max(.25,s.velocity[0]);
        const double score=std::abs(ey+.25*vy);
        const bool eligible=where>=1.95 && where<=2.95 && tau>.16 && tau<1.05 &&
                            std::abs(ey)<=.18 && std::abs(vy)<=.55;
        evidence.push_back({{"vehicle",names[i]},{"version",s.id},{"route_s",where},{"gate_s",tau},
                            {"lateral_m",ey},{"lateral_mps",vy},{"eligible",eligible},{"score_m",score}});
        if (eligible && score>largest) {largest=score; target=i;}
    }
    if (policy=="static") target=cfg.at("static_target").get<int>();
    require(target>=-1 && target<2,"invalid burst target");
    const auto proposed=burst_table(origin,target);
    const Ns check=now();
    for (std::size_t i=0;i<reads.size();++i)
        valid=valid && clock.latest(samples[i].stamp)<=check && check-clock.earliest(samples[i].stamp)<=freshness;
    const char* reason=!valid ? "missing_matching_state" : target<0 ? "no_candidate" : "installed";
    bool install=valid && target>=0;
    if (install && int(proposed.size())*model5_reserve_us>cfg.at("budget_us").get<int>()) {
        install=false; reason="dpu_budget";
    }
    for (std::size_t k=3;install && k<proposed.size();++k) {
        const auto& cell=proposed[k];
        if (cell.begin<proposed[k-1].end || (previous[cell.vehicle] && cell.end-previous[cell.vehicle]>max_hold)) {
            install=false; reason="path_or_hold_budget";
        }
        previous[cell.vehicle]=cell.release;
    }
    if (install && now()>=live[3].release) {install=false; reason="commit_late";}
    if (install) live=proposed;
    return {{"installed",install},{"reason",reason},{"target",target},{"state_reads",reads},{"assessments",evidence},
            {"started_ns",start-origin},{"finished_ns",now()-origin}};
}

std::vector<Ns> study_releases(const Json& config) {
    const Ns anchor=config.value("anchor_ms",0)*ms;
    const auto period_ms=config.at("period_ms").get<int>();
    const auto model=config.at("model").get<int>();
    require(!anchor || (anchor>0 && anchor%period==0 && model==5 && period_ms!=216),
            "invalid anchored single-aircraft study");
    require((period_ms==135 || period_ms==180 || period_ms==216) && (model==5 || model==11),
            "invalid single-aircraft study arm");
    if (config.count("bend_period_ms")) {
        const auto rate=config.at("bend_period_ms").get<Ns>();
        require(anchor==3960*ms && period_ms==180 && model==5 && (rate==200 || rate==100 || rate==50) &&
                !config.count("insert_ms") && !config.count("target_model"),"invalid whole-bend study");
        std::vector<Ns> releases;
        for (Ns t=0;t<rate_begin;t+=period/ms) releases.push_back(t);
        for (Ns t=rate_begin;t<rate_end;t+=rate) releases.push_back(t);
        for (Ns t=rate_end;t<=rate_last_release;t+=period/ms) releases.push_back(t);
        return releases;
    }
    const auto insert=config.value("insert_ms",0);
    require(!config.count("insert_ms") || (anchor==3960*ms && period_ms==180 && model==5 &&
                                           (insert==0 || insert==3690)), "invalid single insert");
    std::vector<Ns> releases;
    for (Ns t=0;t<=anchor+1440*ms;t+=(anchor<=t && (t<anchor+540*ms || period_ms==216)
                                     ? period_ms*ms : period))
        releases.push_back(t/ms);
    if (insert)
        releases.insert(std::lower_bound(releases.begin(),releases.end(),insert),insert);
    return releases;
}

Json study_jobs(const Json& config) {
    const auto model=config.at("model").get<int>();
    const auto target=config.value("target_model",model);
    const auto window_model=config.value("window_model",model);
    const auto stage=config.value("stage_upgrade",Json(nullptr));
    if (!stage.is_null()) {
        require(config.value("bend_period_ms",0)==100 && !config.count("window_model") && !config.count("target_model") &&
                stage.at("model").get<int>()>=1 && stage.at("model").get<int>()<=18 &&
                stage.at("begin_ms").get<Ns>()>=0 && stage.at("end_ms").get<Ns>()<=rate_last_release+1 &&
                stage.at("begin_ms").get<Ns>()<stage.at("end_ms").get<Ns>(), "invalid stage model interval");
    }
    require(!config.count("window_model") || (config.value("bend_period_ms",0)==100 &&
            (window_model==5 || window_model==13 || window_model==11)), "invalid whole-turn model contrast");
    require(!config.count("target_model") || (config.at("anchor_ms")==3960 &&
            config.at("period_ms")==180 && model==5 && (target==5 || target==11) &&
            !config.count("insert_ms")), "invalid single model contrast");
    Json jobs=Json::array();
    for (const auto t:study_releases(config)) {
        const int selected=!stage.is_null() && stage.at("begin_ms").get<Ns>()<=t && t<stage.at("end_ms").get<Ns>() ?
            stage.at("model").get<int>() : rate_begin<=t && t<rate_end ? window_model : model;
        jobs.push_back({{"release_ms",t},{"model",config.count("target_model") && t==3780 ? target : selected}});
    }
    return jobs;
}

Json run(rpc::client& rpc, const Json& spec, psdpu::LocalDpu& dpu) {
    const auto clock=calibrate(rpc);
    const bool study=spec.count("single_study")!=0;
    const bool burst=spec.count("fleet_burst")!=0;
    const auto fleet=burst ? spec.at("fleet_burst") : Json(nullptr);
    const Ns origin=now()+((study || burst) ? 110 : 350)*ms;
    const auto calibration=f::Calibration::from_json(spec.at("calibration"));
    const bool adaptive=spec.at("adaptive").get<bool>();
    const bool joint=spec.count("preview_gate")!=0;
    const bool timing=spec.count("timing_intervention")!=0;
    require(!study || (!adaptive && !joint && !timing),"single study cannot change the fleet plan");
    const auto study_config=study ? spec.at("single_study") : Json(nullptr);
    const Ns anchor=study ? study_config.value("anchor_ms",0)*ms : 0;
    auto jobs=study ? study_jobs(study_config) : Json(nullptr);
    const bool single_insert=study && study_config.count("insert_ms");
    const bool model_contrast=study && study_config.count("target_model");
    const bool whole_bend=study && study_config.count("bend_period_ms");
    const auto intervention=timing ? spec.at("timing_intervention") : Json(nullptr);
    const int intervention_round=timing ? intervention.at("round").get<int>() : -1;
    const int delay_ms=timing ? intervention.at("delay_ms").get<int>() : 0;
    require(!timing || (!joint && !adaptive && (intervention_round==1 || intervention_round==2) &&
            (delay_ms==0 || delay_ms==40)),"invalid timing intervention");
    f::Raw237 fixed_input{};
    const bool freeze=timing && intervention.count("raw237");
    if (freeze) {
        const auto& input=intervention.at("raw237");
        require(input.is_array() && input.size()==fixed_input.size(),"invalid frozen RAW237");
        for (std::size_t i=0;i<fixed_input.size();++i) {
            fixed_input[i]=input.at(i).get<float>();
            require(std::isfinite(fixed_input[i]),"nonfinite frozen RAW237");
        }
    }
    const int rounds=joint || timing ? 7 : 4;
    const std::array<std::string,3> names{{"Drone1","Drone2","Drone3"}};
    for (std::size_t i=0;i<(study ? 1u : names.size());++i)
        require(rpc.call("falconFeatureInitialize",names[i],
                         (burst ? fleet.at("layout") : study ? study_config.at("layout") : spec.at("layout")).dump(),
                         std::uint64_t(clock.server_cutoff(study || burst ? origin : origin-200*ms)),
                         burst ? fleet.at("starts").at(i).get<double>() :
                         study ? study_config.at("reference_start_s").get<double>() : 0.).as<bool>(),
                "initialization failed");
    std::vector<Cell> schedule;
    if (burst) {
        require(!adaptive && !timing && !joint && !study,"use plain fixed spec with fleet burst");
        schedule=burst_table(origin,-1);
    } else if (study) {
        for (const auto& job:jobs) {
            const Ns release=origin+job.at("release_ms").get<Ns>()*ms;
            schedule.push_back({0,release,release,release+study_task_window,job.at("model").get<int>()});
        }
    } else for (int round=0;round<rounds;++round) for (int i=0;i<3;++i) {
        const Ns begin=origin+round*period+i*55*ms;
        if (round==intervention_round && i==1) {
            // Same extended reservation in both arms. Only the moment
            // of sending one already computed DPU result is randomized.
            schedule.push_back({i,begin,begin+2*ms,begin+67*ms,5});
        } else if (round==intervention_round && i==2) {
            schedule.push_back({i,begin+14*ms,begin+28*ms,begin+65*ms,5});
        } else {
            schedule.push_back({i,begin,begin+18*ms,begin+52*ms,5});
        }
    }
    const auto baseline=schedule;
    const Cell change=baseline[change_index];
    const Edit edit{change,{change.vehicle,change.begin,change.begin+2*ms,change.end,11}};
    require(burst || edit.static_fit(),"precomputed configuration does not fit its reservation");
    std::array<std::uint64_t,3> versions{};
    std::array<Ns,3> last_adoption{};
    Json decisions=Json::array(), requests=Json::array();
    auto relative=[&](Ns t){return t-origin;};
    const auto switchback=study ? study_config.value("state_switchback",Json(nullptr)) : Json(nullptr);
    require(switchback.is_null() || (whole_bend && study_config.count("stage_upgrade")), "invalid state switchback");
    bool switched_back=false;
    const auto route=burst ? f::Trajectory::from_layout(fleet.at("layout")) :
        switchback.is_null() ? f::Trajectory{} : f::Trajectory::from_layout(study_config.at("layout"));
    int spent_us=0;
    for (std::size_t index=0;index<schedule.size();++index) {
        if (burst && index==3) {
            until(origin+150*ms);
            decisions.push_back(select_burst(rpc,fleet,clock,origin,names,versions,route,schedule));
        }
        if (joint && index==change_index)
            decisions.push_back(inspect_pair(rpc,adaptive,schedule,names,versions,clock,
                                            spec.at("preview_gate"),origin));
        auto& cell=schedule[index];
        const auto& name=names[cell.vehicle];
        auto& version=versions[cell.vehicle];
        if (!joint && adaptive && index==change_index) {
            until(cell.begin-14*ms);
            const auto proposed=now();
            Sample paired{};
            const bool got=read_sample(rpc,name,version,paired);
            const auto verify_start=now();
            const bool installed=got && edit.install(cell,paired,version,clock,verify_start);
            const auto finished=now();
            decisions.push_back({{"installed",installed},{"version",version},{"matched",got},
                {"started_ns",relative(proposed)},{"verified_ns",relative(verify_start)},
                {"finished_ns",relative(finished)},{"verification_ns",finished-verify_start},
                {"new_release_ns",relative(cell.release)},{"new_model",cell.model},
                {"old_release_ns",relative(change.release)},{"sample_ns",paired.stamp}});
        }
        until(cell.release);
        const Ns actual_release=(single_insert || model_contrast || whole_bend) ? now() : 0;
        const Ns input_limit=std::min(cell.end-10*ms,cell.release+22*ms);
        const auto id=std::uint64_t(index+1);
        const auto& original=burst ? cell : baseline[study ? index : index/names.size()*names.size()+std::size_t(cell.vehicle)];
        const bool delayed_slot=timing && int(index/names.size())==intervention_round && cell.vehicle==1;
        Json row={{"index",index},{"vehicle",name},{"reserved_begin_ns",relative(cell.begin)},
                  {"reserved_end_ns",relative(cell.end)},{"release_ns",relative(cell.release)},
                  {"original_release_ns",relative(original.release)},{"model",cell.model},
                  {"tag",id},{"previous_tag",version}};
        if (actual_release) row["actual_release_ns"]=relative(actual_release);
        if (burst) row.erase("original_release_ns"); // Extra call has no baseline counterpart.
        Sample sample{};
        while (now()<input_limit) {
            if (read_sample(rpc,name,version,sample) && clock.earliest(sample.stamp)>=cell.release &&
                clock.latest(sample.stamp)<=now()) break;
            until(now()+ms);
        }
        const auto ready=now();
        if (ready>=input_limit || !sample.stamp || clock.earliest(sample.stamp)<cell.release ||
            clock.latest(sample.stamp)>ready) {
            row["status"]="missing_or_late_sample"; requests.push_back(row); break;
        }
        // Deadline covers the reserved cell, sample age and the command already
        // being held. max_hold is a pilot cap, not a plant certificate.
        const auto freshness_limit=delayed_slot ? 70*ms : freshness;
        const auto cutoff=std::min({cell.end,clock.earliest(sample.stamp)+freshness_limit,
            version ? clock.earliest(last_adoption[cell.vehicle])+max_hold : cell.end});
        row["ready_ns"]=relative(ready);
        row["sample_server_ns"]=sample.stamp;
        if (anchor) row["sample_adopted_id"]=sample.id;
        row["position"]=sample.position;
        row["velocity"]=sample.velocity;
        if (study || burst) row["quaternion"]=sample.quaternion;
        row["cutoff_ns"]=relative(cutoff);
        if (ready+8*ms>=cutoff) {
            row["status"]="late_before_dpu"; requests.push_back(row); break;
        }
        const auto& input=delayed_slot && freeze ? fixed_input : sample.raw;
        if (burst && spent_us+model5_reserve_us>fleet.at("budget_us").get<int>()) {
            row["status"]="dpu_budget_exhausted"; requests.push_back(row); break;
        }
        const auto dpu_started=(model_contrast || whole_bend) ? now() : ready;
        const auto output=dpu.infer(cell.model,input);
        if (model_contrast || whole_bend) row["inferred_model"]=cell.model;
        const auto dpu_done=now();
        row["dpu_start_ns"]=relative(dpu_started);
        row["dpu_done_ns"]=relative(dpu_done);
        row["dpu_reported_us"]=output.end_us-output.start_us;
        if (study || burst) row["dpu_run_us"]=output.run_end_us-output.run_start_us;
        if (whole_bend && study_config.count("window_model")) {
            row["dpu_switched"]=output.switched;
            if (output.run_start_us>=output.dispatch_us)
                row["dpu_dispatch_to_run_us"]=output.run_start_us-output.dispatch_us;
            row["dpu_call_us"]=output.end_us-output.start_us;
        }
        if (burst) spent_us+=int(output.run_end_us-output.run_start_us);
        row["dpu_status"]=output.status;
        if (delayed_slot)
            row["timing_intervention"]={{"delay_ms",delay_ms},{"raw237",input},{"frozen",freeze}};
        if (output.status!=0 || dpu_done>=cutoff) {
            row["rejected_channels"]=output.rejected_channels;
            row["status"]="inference_rejected_or_late"; requests.push_back(row); break;
        }
        f::Control physical;
        for (std::size_t k=0;k<physical.size();++k) physical[k]=output.output[k];
        const auto u=f::native_rpc_command(f::prepare_live_command(physical,calibration));
        row["physical_output"]=physical;
        row["command_wire"]={u.roll_rate,u.pitch_rate,u.yaw_rate,u.throttle};
        if (anchor) row["command_wire"]={static_cast<float>(u.roll_rate),static_cast<float>(u.pitch_rate),
                                         static_cast<float>(u.yaw_rate),static_cast<float>(u.throttle)};
        if (delayed_slot) until(dpu_done+delay_ms*ms);
        // Identical command-send target for both model sizes. Start looking
        // for a fresh input at the same release in both arms.
        if (study) until(cell.release+study_send_delay);
        if (burst) until(cell.release+8*ms);
        row["command_send_ns"]=relative(now());
        if (now()>=cutoff) {
            row["status"]="late_after_intervention"; requests.push_back(row); break;
        }
        bool accepted=false;
        try {
            accepted=rpc.call("falconFeatureCommand",name,id,version,
                std::uint64_t(clock.server_cutoff(cutoff)),static_cast<float>(u.roll_rate),
                static_cast<float>(u.pitch_rate),static_cast<float>(u.yaw_rate),
                static_cast<float>(u.throttle)).as<bool>();
        } catch (const rpc::timeout&) {
            if (!whole_bend) throw;
            row["command_rpc_return_ns"]=relative(now());
            row["status"]="command_rpc_timeout";
            requests.push_back(row);
            break;
        }
        row["receiver_accepted"]=accepted;
        if (whole_bend) row["command_rpc_return_ns"]=relative(now());
        Sample receipt{};
        unsigned polls=0;
        while (accepted && now()<cutoff) {
            if (whole_bend) ++polls;
            if (read_sample(rpc,name,id,receipt)) break;
            until(now()+ms);
        }
        if (whole_bend) {
            row["receipt_polls"]=polls;
            row["receipt_check_end_ns"]=relative(now());
        }
        if (anchor && receipt.adopted && receipt.adopted>=sample.stamp) {
            row["adopt_server_ns"]=receipt.adopted;
            row["adoption_upper_ns"]=relative(clock.latest(receipt.adopted));
            row["receipt_ns"]=relative(now());
        }
        if (!receipt.adopted || receipt.adopted<sample.stamp || clock.latest(receipt.adopted)>cutoff ||
            now()>cell.end) {
            if (!anchor) row["status"]="missing_or_late_adoption";
            else if (!accepted) row["status"]="receiver_rejected";
            else row["status"]=row.count("adopt_server_ns") ? "adopted_late" : "adoption_unconfirmed";
            requests.push_back(row); break;
        }
        last_adoption[cell.vehicle]=receipt.adopted;
        version=id;
        row["adopt_server_ns"]=receipt.adopted;
        row["adopt_position"]=receipt.position;
        row["adoption_upper_ns"]=relative(clock.latest(receipt.adopted));
        row["receipt_ns"]=relative(now());
        row["status"]="adopted";
        requests.push_back(row);
        if (!switchback.is_null() && !switched_back && cell.model==9 && index+1<schedule.size()) {
            const auto next_ms=relative(schedule[index+1].release)/ms;
            if (next_ms<switchback.at("earliest_ms").get<Ns>() || next_ms>=switchback.at("default_ms").get<Ns>())
                continue;
            const auto at=now();
            const double progress=receipt.position[0]/1.6;
            const auto ref=route.evaluate(progress);
            const double to_apex=switchback.at("reversal_s").get<double>()-progress;
            const double direction=switchback.at("direction").get<double>();
            const double vy=receipt.velocity[1]*direction;
            const bool match=receipt.id==id && version==id && clock.latest(receipt.stamp)<=at &&
                at-clock.earliest(receipt.stamp)<=freshness;
            const bool room=at+ms<schedule[index+1].release &&
                schedule[index+1].release+study_send_delay+6*ms<=clock.earliest(receipt.adopted)+max_hold;
            const bool trigger=to_apex>=0. && to_apex<=switchback.at("lookahead_s").get<double>() &&
                vy>=switchback.at("vy_min").get<double>();
            std::string outcome= !match ? "missing_matching_state" : !room ? "no_time" :
                !trigger ? "keep_until_next_check" : "installed";
            if (outcome=="installed") {
                for (auto j=index+1;j<schedule.size() && schedule[j].model==9;++j) {
                    schedule[j].model=5;
                    jobs[j]["model"]=5;
                }
                switched_back=true;
            }
            decisions.push_back({{"kind","switchback"},{"outcome",outcome},{"observed",receipt.id},
                {"last_adopted",version},{"sample_age_upper_ns",at-clock.earliest(receipt.stamp)},
                {"sample_server_ns",receipt.stamp},{"known_ns",relative(at)},
                {"finished_ns",relative(now())},
                {"future_release_ms",next_ms},{"x_m",receipt.position[0]},
                {"ey_m",receipt.position[1]-ref.position[1]},{"vy_mps",vy},{"reference_vy_mps",ref.velocity[1]*direction},
                {"distance_remaining_m",to_apex*1.6}});
        }
    }
    if (whole_bend) until(origin+rate_last_release*ms+study_task_window);
    else if (study || burst) until(origin+anchor+1440*ms);
    Json final_offset=nullptr;
    bool clocks_consistent=false;
    try {
        const auto final_clock=calibrate(rpc);
        final_offset={final_clock.low,final_clock.high};
        clocks_consistent=std::max(clock.low,final_clock.low)<=std::min(clock.high,final_clock.high);
    } catch (const std::exception&) {
        if (!whole_bend) throw;
    }
    Json result={{"adaptive",adaptive},{"joint",joint},{"timing",timing},{"clock_consistent",clocks_consistent},
        {"clock_offset_ns",{clock.low,clock.high}},{"final_clock_offset_ns",final_offset},
        {"requests",requests},{"decisions",decisions},{"dpu",dpu.identity()},
        {"server_origin_ns",clock.server_cutoff(origin)}};
    if (single_insert) result["planned_releases_ms"]=study_releases(study_config);
    if (model_contrast || whole_bend) result["planned_jobs"]=jobs;
    if (whole_bend) result["ps_origin_ns"]=origin;
    return result;
}
// Frozen A/B calendars share this release-ordered executor. Adoption receipts
// may arrive when collecting the next input for the same aircraft.
Json run_full_route(rpc::client& rpc, const Json& config, const Json& spec, psdpu::LocalDpu& dpu, bool joint18_mode=false) {
    const auto clock=calibrate(rpc);
    const Ns origin=now()+110*ms;
    const Ns horizon=config.at("duration_ms").get<Ns>()*ms;
    const Ns response=config.at("deadline_ms").get<Ns>()*ms;
    const int budget=config.at("budget_us"), reserve=config.at("cost_us");
    const auto calibration=f::Calibration::from_json(spec.at("calibration"));
    const std::array<std::string,3> vehicles{{"Drone1","Drone2","Drone3"}};
    auto calendar=config.at("jobs");
    const auto joint_cfg=config.value("joint18",Json(nullptr));
    const bool local=!joint_cfg.is_null();
    require(!local || joint18_mode,"joint route requires all-model runtime");
    const int order_probe=config.value("order_probe",0);
    constexpr Ns probe_release=17310*ms;
    require(order_probe>=0 && order_probe<=2,"invalid order probe");
    require(horizon==24000*ms && response==55*ms && budget>0 && reserve>0 &&
            !calendar.empty() && (local || calendar.size()<=std::size_t(budget/reserve)),"bad full-route budget or horizon");
    Ns previous_release=-1;
    int previous_priority=-1;
    const auto vehicle_index=[&](const Json& job) {
        const auto name=job.at("vehicle").get<std::string>();
        return int(std::find(vehicles.begin(),vehicles.end(),name)-vehicles.begin());
    };
    const auto window=config.value("period_window",Json(nullptr));
    Ns observe=config.value("observation_ms",0)*ms;
    if (!window.is_null()) {
        const auto anchor=window.at("anchor_ms").get<Ns>();
        const auto successor=window.at("successor_ms").get<Ns>();
        const auto observation_ms=window.at("observation_ms").get<Ns>();
        const auto target=window.at("target");
        const auto has_job=[&](Ns release) {
            return std::any_of(calendar.begin(),calendar.end(),[&](const Json& job) {
                return job.at("vehicle")==target && job.at("release_ms")==release && job.at("model")==5;
            });
        };
        require(target.is_string() && anchor>=0 && anchor<observation_ms && observation_ms<anchor+135 &&
                successor==anchor+720 && successor<horizon/ms && has_job(anchor) && has_job(successor),
                "invalid frozen period window");
        observe=observation_ms*ms;
    }
    require(!observe || (0<observe && observe<horizon && !order_probe),"unsupported period observation");
    require(!local || (!observe && !order_probe),"use separate experiments for joint mode and old probes");
    const auto costs=local ? joint_cfg.at("costs") : Json::object();
    auto unit_cost=[&](int m, const char* field) {
        return costs.at(std::to_string(m)).at(field).get<Ns>();
    };
    std::vector<joint18::Job> booked;
    for (const auto& job:calendar) {
        const auto release=job.at("release_ms").get<Ns>()*ms;
        const int priority=job.at("priority");
        const int model=job.at("model");
        require(priority>=0 && priority<3 && vehicle_index(job)<3 &&
                (local ? model>=1 && model<=18 : model==5) &&
                release>=0 && release<horizon && (release>previous_release ||
                (release==previous_release && priority>previous_priority)),"malformed release calendar");
        previous_release=release; previous_priority=priority;
        if (local) booked.push_back({unsigned(booked.size()+1),vehicle_index(job),model,priority,release/1000,0,
                                    (release+response)/1000,unit_cost(model,"api_us"),unit_cost(model,"service_us")});
    }
    joint18::Calendar agenda(booked);
    require(!local || agenda.remaining()<=budget,"joint base exceeds device budget");
    Json joint_decisions=Json::array();
    const bool delayed=local && joint_cfg.value("delayed_recheck",false);
    std::set<std::string> completed_actions;
    std::array<joint18::State,3> matched_state{};
    std::array<Sample,3> latest{};
    std::array<Ns,3> last_plan{{-horizon,-horizon,-horizon}};
    std::vector<f::Trajectory> guides;
    if (local) for (const auto& layout:config.at("layouts")) guides.push_back(f::Trajectory::from_layout(layout));
    const auto windows=local ? joint_cfg.at("windows") : Json::array();
    const std::string evaluation=local ? joint_cfg.at("mode").get<std::string>() : "legacy";
    require(!local || evaluation=="fixed" || evaluation=="shadow" || evaluation=="mechanism" || evaluation=="online",
            "invalid joint mode");
    for (std::size_t i=0;i<vehicles.size();++i)
        require(rpc.call("falconFeatureInitialize",vehicles[i],config.at("layouts").at(i).dump(),
                         std::uint64_t(clock.server_cutoff(origin)),0.).as<bool>(),"route initialization failed");

    rpc.set_timeout(12);
    std::array<std::uint64_t,3> version{}, pending{}, last_sent{};
    std::array<Ns,3> adopted{};
    Json rows=Json::array();
    int spent=0;
    auto rel=[&](Ns stamp){return stamp-origin;};
    auto reconcile=[&](int plane, const Sample& sample) {
        if (!pending[plane] || sample.id!=pending[plane]) return;
        auto& row=rows.at(sample.id-1);
        const Ns upper=rel(clock.latest(sample.adopted));
        row["adopt_server_ns"]=sample.adopted;
        row["adoption_upper_ns"]=upper;
        row["receipt_ns"]=rel(now());
        row["status"]=upper<=row.at("cutoff_ns").get<Ns>() ? "adopted" : "adopted_late";
        version[plane]=sample.id;
        adopted[plane]=sample.adopted;
        pending[plane]=0;
    };
    auto cache=[&](int plane, const Sample& sample) {
        latest[plane]=sample;
        matched_state[plane]={sample.id,version[plane],rel(clock.earliest(sample.stamp))/1000,
                             sample.id ? rel(clock.earliest(sample.adopted))/1000 : 0};
    };
    const auto get_input=[&](int plane,Ns release,Ns input_limit,Sample& sample) {
        const auto& name=vehicles[plane];
        while (now()<input_limit) {
            if (read_sample(rpc,name,version[plane],sample,pending[plane])) {
                reconcile(plane,sample);
                if (local) cache(plane,sample);
                if (clock.earliest(sample.stamp)>=release && clock.latest(sample.stamp)<=now() &&
                    now()<input_limit) {
                    if (pending[plane]) pending[plane]=0;
                    return true;
                }
            }
            until(now()+ms);
        }
        return false;
    };
    std::array<Sample,3> prepared{};
    std::array<Ns,3> prepared_ns{};
    Json probe=nullptr;
    Json observation=nullptr;
    Ns next_slot=0;
    struct Retained {
        joint18::Recheck probe;
        std::function<void(Ns,const std::string&)> finalize;
    };
    std::array<Retained,3> retained;
    const auto service_rechecks=[&](Ns ordinary) {
        if (!delayed) return;
        while (true) {
            int selected=-1;
            std::string action;
            Ns wake=ordinary;
            for (int i:{0,1,2}) {
                const auto& r=retained[i];
                if (!r.finalize) continue;
                const std::string next=r.probe.action(matched_state[i],last_sent[i],rel(now())/1000,ordinary);
                if (next!="wait" && next!="no_gap") {
                    selected=i; action=next; break;
                }
                if (next=="wait" && r.probe.not_before+3000<ordinary)
                    wake=std::min(wake,r.probe.not_before);
            }
            if (selected>=0) {
                auto finish=std::move(retained[selected].finalize);
                retained[selected].finalize={};
                finish(ordinary,action);
                // A preceding install can advance the first ordinary job.
                const auto next=agenda.next(next_slot);
                if (next) ordinary=std::min(ordinary,agenda.at(next).start);
            } else if (wake<ordinary) {
                // This is the executor's idle wait before the next release.
                // No command-send call waits for adoption.
                until(origin+wake*1000);
            } else return;
        }
    };
    for (std::size_t index=0;index<calendar.size();++index) {
        joint18::Job current{};
        Json scheduled=calendar[index];
        if (local) {
            const auto prior=agenda.next(next_slot);
            if (prior) service_rechecks(agenda.at(prior).start);
            const auto id=agenda.next(next_slot);
            require(id!=0,"joint agenda exhausted early");
            current=agenda.at(id);
            next_slot=current.start+1;
            scheduled={{"vehicle",vehicles[current.vehicle]},{"stable_job_id",current.id},
                       {"release_ms",current.release/1000},{"priority",current.priority},{"model",current.model},
                       {"reserved_start_us",current.start},{"slot_due_us",current.due}};
        }
        const Ns release=origin+scheduled.at("release_ms").get<Ns>()*ms;
        if (observe && observation.is_null() && release>origin+observe) {
            until(origin+observe);
            const Ns started=now();
            Json packets=Json::array();
            for (int i:{0,1,2}) {
                Sample seen{};
                if (now()+12*ms>=release || !read_sample(rpc,vehicles[i],version[i],seen,pending[i])) {
                    packets.push_back({{"vehicle",vehicles[i]},{"valid",false}});
                    continue;
                }
                reconcile(i,seen);
                packets.push_back({{"vehicle",vehicles[i]},{"valid",seen.id!=0},
                    {"version",seen.id},{"sample_server_ns",seen.stamp},{"adopted_server_ns",seen.adopted},
                    {"last_sent_version",last_sent[i]},
                    {"known_ns",rel(now())},{"position",seen.position},{"velocity",seen.velocity},
                    {"quaternion",seen.quaternion}});
            }
            observation={{"started_ns",rel(started)},{"finished_ns",rel(now())},{"packets",packets},{"window",window}};
        }
        until(local ? origin+current.start*1000 : release);
        if (local) agenda.publish(current.id);
        if (order_probe && probe.is_null() && release-origin==probe_release) {
            require(index+1<calendar.size() && calendar[index+1].at("release_ms")==calendar[index].at("release_ms") &&
                    vehicle_index(calendar[index])==0 && vehicle_index(calendar[index+1])==2,
                    "frozen probe pair is missing");
            const Ns began=now();
            for (int i:{0,2}) {
                if (get_input(i,release,release+17*ms,prepared[i]))
                    prepared_ns[i]=now();
            }
            const bool both=prepared_ns[0] && prepared_ns[2] &&
                now()+12*ms<std::min(clock.earliest(prepared[0].stamp),clock.earliest(prepared[2].stamp))+freshness;
            probe={{"release_ns",rel(release)},{"started_ns",rel(began)},{"decided_ns",rel(now())},
                   {"ready_drone1_ns",prepared_ns[0] ? Json(rel(prepared_ns[0])) : Json(nullptr)},
                   {"ready_drone3_ns",prepared_ns[2] ? Json(rel(prepared_ns[2])) : Json(nullptr)},
                   {"both_ready",both},{"swapped",both && order_probe==2},
                   {"reason",both ? "two_matching_inputs" : "input_or_path_budget"}};
            if (both && order_probe==2) std::swap(calendar[index],calendar[index+1]);
            scheduled=calendar[index];
        }
        const auto& job=scheduled;
        const int plane=vehicle_index(job);
        const auto tag=std::uint64_t(rows.size()+1);
        const auto& name=vehicles[plane];
        Json row=job;
        row["tag"]=tag;
        row["release_ns"]=rel(release);
        row["dispatch_ns"]=rel(now());
        Ns ready_ns=0;
        Sample sample{};
        if (release-origin==probe_release && prepared_ns[plane]) {
            sample=prepared[plane];
            ready_ns=prepared_ns[plane];
        } else if (get_input(plane,release,release+response-7*ms,sample)) {
            ready_ns=now();
        }
        row["previous_tag"]=version[plane];
        if (!ready_ns) {
            row["status"]="missing_or_late_sample";
            rows.push_back(row);
            continue;
        }
        Ns cutoff=std::min(local ? origin+current.due*1000 : release+response,clock.earliest(sample.stamp)+freshness);
        if (local && adopted[plane]) cutoff=std::min(cutoff,clock.earliest(adopted[plane])+250*ms);
        row["ready_ns"]=rel(ready_ns);
        row["sample_server_ns"]=sample.stamp;
        row["sample_adopted_id"]=sample.id;
        row["position"]=sample.position;
        row["velocity"]=sample.velocity;
        row["quaternion"]=sample.quaternion;
        row["cutoff_ns"]=rel(cutoff);
        if (adopted[plane] && clock.latest(sample.stamp)-clock.earliest(adopted[plane])>(local ? 250 : 400)*ms) {
            row["status"]="hold_expired";
            rows.push_back(row);
            continue;
        }
        const Ns reserved=local ? current.api : reserve;
        if (now()+5*ms>=cutoff || spent+reserved>budget) {
            row["status"]=spent+reserved>budget ? "dpu_budget_exhausted" : "late_before_dpu";
            rows.push_back(row);
            continue;
        }
        row["dpu_start_ns"]=rel(now());
        const auto output=dpu.infer(job.at("model").get<int>(),sample.raw);
        row["dpu_done_ns"]=rel(now());
        row["dpu_status"]=output.status;
        const auto run_us=output.run_end_us-output.run_start_us;
        spent+=int(run_us);
        row["dpu_run_us"]=run_us;
        if (local) {
            row["inferred_model"]=current.model;
            row["previous_adoption_server_ns"]=adopted[plane];
            row["api_reservation_exceeded"]=Ns(run_us)>current.api;
        }
        if (output.status!=0 || now()>=cutoff) {
            row["status"]=output.status ? "inference_rejected" : "late_after_dpu";
            row["rejected_channels"]=output.rejected_channels;
            rows.push_back(row);
            continue;
        }
        f::Control physical;
        std::copy_n(output.output.begin(),physical.size(),physical.begin());
        const auto u=f::native_rpc_command(f::prepare_live_command(physical,calibration));
        auto assess=[&,plane](const Sample& s) {
            const double t=std::max(0.,s.position[0]/1.6);
            const auto ref=guides[plane].evaluate(t);
            const double e=s.position[1]-ref.position[1];
            const double de=s.velocity[1]-ref.velocity[1]*s.velocity[0]/1.6;
            return std::array<double,3>{{t,e,e*de>0. ? std::abs(e+.12*de) : 0.}};
        };
        Json decision=nullptr;
        std::vector<joint18::Candidate> plans;
        joint18::Transition transition;
        Json trial_window;
        Ns planning_work=0;
        if (local && evaluation!="fixed") {
            const Ns began=now();
            const auto state=assess(sample);
            const auto control_next=agenda.next(next_slot);
            auto next_r=control_next ? agenda.at(control_next).start : horizon/1000;
            for (const auto& w:windows) {
                if (w.at("vehicle")!=name || state[0]<w.at("from_s").get<double>() ||
                    state[0]>=w.at("until_s").get<double>() || rel(began)-last_plan[plane]<w.value("cooldown_ms",800)*ms)
                    continue;
                const auto action=w.value("action_id",std::string{});
                if (!action.empty() && completed_actions.count(action)) continue;
                if (next_r<rel(began)/1000+3000 || cutoff-began<5*ms) break;
                const auto first=agenda.after(current.id);
                if (!first) break;
                const int model=w.at("model");
                const Ns T_step=w.at("step_ms").get<Ns>()*1000;
                const auto near=agenda.next(agenda.at(first).release);
                plans=joint18::candidates(agenda,current,near,model,unit_cost(model,"api_us"),
                    unit_cost(model,"service_us")+80,T_step,rel(began)/1000);
                if (plans.empty()) break;
                transition={first,sample.id,tag,rel(began)/1000,agenda.at(first).release};
                for (const auto& c:plans) if (c.plan.why.empty())
                    transition.expires=std::min(transition.expires,c.plan.expires);
                trial_window=w;
                decision={{"vehicle",name},{"prepared_ns",rel(began)},{"observed",sample.id},{"expected",tag},
                    {"edited_job",first},{"expires_us",transition.expires},{"preview_m",state[2]},
                    {"candidates",Json::array()},{"normal_release_ns",rel(release)}};
                last_plan[plane]=rel(began);
                break;
            }
            planning_work=now()-began;
        }
        row["command_send_ns"]=rel(now());
        last_sent[plane]=tag;
        bool accepted=false, unknown=false;
        try {
            accepted=rpc.call("falconFeatureCommand",name,tag,version[plane],
                std::uint64_t(clock.server_cutoff(cutoff)),static_cast<float>(u.roll_rate),
                static_cast<float>(u.pitch_rate),static_cast<float>(u.yaw_rate),
                static_cast<float>(u.throttle)).as<bool>();
        } catch (const rpc::timeout&) {unknown=true;}
        row["command_rpc_return_ns"]=rel(now());
        row["receiver_accepted"]=unknown ? Json(nullptr) : Json(accepted);
        row["status"]=accepted || unknown ? "adoption_unknown" : "command_rejected";
        rows.push_back(row);
        Json initial_recheck=nullptr;
        if (accepted || unknown) {
            pending[plane]=tag;
            // An immediate lightweight use of the existing snapshot RPC.
            // If it is too soon, the next matching input can resolve adoption.
            if (read_sample(rpc,name,tag,sample,0,decision.is_null() ? nullptr : &initial_recheck)) {
                reconcile(plane,sample);
                if (local) cache(plane,sample);
            }
        }
        if (!decision.is_null()) {
            decision["first_read"]=initial_recheck;
            decision["first_review_ns"]=rel(now());
            decision["first_matched"]=joint18::matches(matched_state[plane],tag,rel(now())/1000);
            decision["rpc_return_ns"]=row.at("command_rpc_return_ns");
            auto finish=[&,plane,tag,accepted,unknown,assess,planning_work,transition,
                         plans=std::move(plans),trial_window=std::move(trial_window),decision=std::move(decision)]
                         (Ns next_r,const std::string& source) mutable {
            const Ns recheck_begin=now();
            std::set<int> refreshed;
            int reads=0;
            decision["recheck_source"]=source;
            decision["read_attempts"]=Json::array();
            const auto time_for_rpc=[&]{
                return rel(now())/1000+3000<std::min(next_r,transition.expires);
            };
            auto refresh=[&](int owner,std::uint64_t expected) {
                if (!expected || !time_for_rpc() || !refreshed.insert(owner).second) return;
                rpc.set_timeout(2);
                Sample after{};
                Json observed;
                ++reads;
                if (read_sample(rpc,vehicles[owner],expected,after,0,&observed)) {
                    reconcile(owner,after);
                    cache(owner,after);
                }
                observed["vehicle"]=vehicles[owner];
                decision["read_attempts"].push_back(observed);
                rpc.set_timeout(12);
            };
            if ((source=="read" || source=="immediate") &&
                !joint18::matches(matched_state[plane],tag,rel(now())/1000) && (accepted || unknown))
                refresh(plane,tag);
            const auto preview=assess(latest[plane]);
            bool risk=preview[2]>=trial_window.value("threshold_m",.08);
            if (trial_window.count("switchback")) {
                const auto& cut=trial_window.at("switchback");
                const auto left=cut.at("reversal_s").get<double>()-preview[0];
                const auto vy=latest[plane].velocity[1]*cut.at("direction").get<double>();
                risk=left>=0. && left<=cut.at("lookahead_s").get<double>() && vy>=cut.at("vy_min").get<double>();
                decision["switchback"]={{"progress_s",preview[0]},{"vy_mps",vy},{"remaining_m",1.6*left}};
            }
            const bool need=evaluation=="mechanism" || risk;
            std::string qualifier=transition.check(matched_state[plane],rel(now())/1000,need);
            if (!(accepted || unknown)) qualifier="normal_submission_rejected";
            if (source=="expired" || source=="superseded") qualifier=source;
            decision["confirmed_ns"]=rel(now());
            decision["matched_after"]=matched_state[plane].command;
            decision["matching_sample_lower_us"]=matched_state[plane].sample;
            decision["adopted_lower_us"]=matched_state[plane].adopted;
            decision["recheck_preview_m"]=preview[2];
            decision["qualification"]=qualifier;
            const auto gains=trial_window.value("qualified",Json::object());
            auto evidence_gain=[&](const joint18::Candidate& c) {
                const auto it=gains.find(c.action);
                if (it==gains.end() || it->size()!=c.plan.owners.size()) return -1.e6;
                double total=0.;
                for (int owner:c.plan.owners) {
                    const auto value=it->find(vehicles[owner]);
                    if (value==it->end() || value->at("gain_cm").get<double>()< -1.30 ||
                        value->at("margin_delta_cm").get<double>()< -1.30 ||
                        value->at("margin_cm").get<double>()<=0.) return -1.e6;
                    total+=value->at("gain_cm").get<double>();
                }
                return total;
            };
            double best_gain=-1.e6;
            if (evaluation=="online")
                for (const auto& item:plans) if (item.plan.why.empty())
                    best_gain=std::max(best_gain,evidence_gain(item));
            std::stable_sort(plans.begin(),plans.end(),[&](const joint18::Candidate& a,const joint18::Candidate& b){
                if (evaluation=="online") {
                    const auto ga=evidence_gain(a),gb=evidence_gain(b);
                    const bool close_a=ga>=best_gain-1.,close_b=gb>=best_gain-1.;
                    if (close_a!=close_b) return close_a>close_b;
                    return close_a ? a.plan.extra_api<b.plan.extra_api : ga>gb;
                }
                return (a.action==trial_window.value("prefer",std::string("T+c")))>
                       (b.action==trial_window.value("prefer",std::string("T+c")));
            });
            bool installed=false;
            std::set<int> touched;
            for (const auto& item:plans) {
                Json detail={{"action",item.action},{"affected",item.plan.owners},{"extra_api_us",item.plan.extra_api},
                             {"patch",Json::array()}};
                auto why=item.plan.why;
                if (why.empty() && qualifier!="ready") why=qualifier;
                if (why.empty() && installed) why="one_install_per_observation";
                if (why.empty() && evaluation=="shadow") why="shadow";
                if (why.empty() && evaluation=="online") {
                    const double gain=evidence_gain(item);
                    if (gain<=-1.e6) why="no_matched_flight_evidence";
                    else if (!(gain>1. || (gain>=-1. && item.plan.extra_api<0))) why="gain_below_noise";
                    else detail["gain_cm"]=gain;
                }
                if (why.empty()) {
                    for (int owner:item.plan.owners) {
                        touched.insert(owner);
                        if (owner!=plane && !joint18::matches(matched_state[owner],last_sent[owner],rel(now())/1000))
                            refresh(owner,last_sent[owner]);
                    }
                    why=agenda.commit(item.plan,matched_state,last_sent,rel(now())/1000,budget-spent);
                    installed=why=="installed";
                    if (installed && trial_window.count("action_id"))
                        completed_actions.insert(trial_window.at("action_id").get<std::string>());
                }
                for (const auto& p:item.plan.patch) {
                    const auto& j=p.second;
                    detail["patch"].push_back({{"id",j.id},{"vehicle",vehicles[j.vehicle]},{"release_us",j.release},
                        {"start_us",j.start},{"due_us",j.due},{"model",j.model},{"priority",j.priority}});
                }
                detail["decision"]=why;
                decision["candidates"].push_back(detail);
            }
            decision["status"]=installed ? "installed" : "retained";
            decision["state_reads"]=touched;
            decision["extra_rpcs"]=reads;
            decision["finished_ns"]=rel(now());
            decision["prepare_work_ns"]=planning_work;
            decision["check_elapsed_ns"]=now()-recheck_begin;
            joint_decisions.push_back(decision);
            };
            const auto next=agenda.next(next_slot);
            const auto ordinary=next ? agenda.at(next).start : horizon/1000;
            if (retained[plane].finalize) {
                retained[plane].finalize(ordinary,"superseded");
                retained[plane].finalize={};
            }
            if (delayed && (accepted || unknown) && !joint18::matches(matched_state[plane],tag,rel(now())/1000))
                retained[plane]={{tag,std::max(rel(now())/1000,row.at("command_rpc_return_ns").get<Ns>()/1000+4000),
                                  transition.expires},std::move(finish)};
            else
                finish(ordinary,delayed ? "reuse" : "immediate");
        }
    }
    // There is no next release to carry the last receipt. Read those
    // proofs while SimpleFlight's 250 ms feature command is still active.
    // This happens after every planned control release.
    service_rechecks(horizon/1000);
    until(origin+horizon+20*ms);
    for (auto& r:retained) if (r.finalize) r.finalize(horizon/1000,"expired");
    for (int i=0;i<3;++i) if (pending[i]) {
        Sample receipt{};
        if (read_sample(rpc,vehicles[i],pending[i],receipt)) reconcile(i,receipt);
    }
    until(origin+horizon+100*ms);
    rpc.set_timeout(50);
    Json final_clock=nullptr;
    bool consistent=false;
    try {
        const auto last=calibrate(rpc);
        final_clock={last.low,last.high};
        consistent=std::max(clock.low,last.low)<=std::min(clock.high,last.high);
    } catch (const std::exception&) {
        // Keep the completed experiment raw events if the trailing probe fails.
    }
    return {{"clock_consistent",consistent},{"clock_offset_ns",{clock.low,clock.high}},
            {"final_clock_offset_ns",final_clock},{"server_origin_ns",clock.server_cutoff(origin)},
            {"requests",rows},{"dpu",dpu.identity()},{"dpu_us",spent},{"order_probe",probe},
            {"period_observation",observation},{"joint18_mode",evaluation},{"joint18_decisions",joint_decisions}};
}
#ifdef FALCON_SEVEN_MODELS
constexpr auto resident_wire_tag="6d2e8616f7f8bc1c";
#else
constexpr auto resident_wire_tag="9253dd1fc87f8d7f";
#endif
Json model_goldens(const std::string& directory, bool six_models=false, bool seven_models=false) {
    psdpu::LocalDpu dpu(six_models || seven_models ? "" : study_pool);
    const auto identity=dpu.identity();
    require(identity.at("wire_tag_hex")==resident_wire_tag,"wrong resident model release");
    require(!seven_models || (identity.at("models").size()==7 && identity.at("wire_tag_hex")=="6d2e8616f7f8bc1c"),
            "seven-model golden test needs the seven-model build");
    Json result=Json::array();
    for (const auto& model:identity.at("models")) {
        const auto name=model.at("model").get<std::string>();
        const int id=model.at("id").get<int>();
        if (six_models && id!=3 && id!=16 && id!=7 && id!=17 && id!=2 && id!=6) continue;
        std::ifstream file(directory+"/"+name+".txt");
        require(bool(file),"golden file unavailable");
        std::string line;
        Json rows=Json::array();
        while (std::getline(file,line)) {
            std::istringstream values(line);
            std::array<double,245> v;
            for (auto& x:v) require(bool(values>>x) && std::isfinite(x),"bad golden vector");
            std::string extra;
            require(!(values>>extra),"unexpected golden columns");
            psdpu::Input raw;
            std::copy_n(v.begin(),raw.size(),raw.begin());
            const auto r=dpu.infer(id,raw);
            Json expected=Json::array();
            for (std::size_t i=0;i<r.output.size();++i) expected.push_back(v[raw.size()+i]);
            rows.push_back({{"reference",expected},{"actual",r.output},{"status",r.status}});
        }
        require(rows.size()==32,"expected 32 golden vectors");
        result.push_back({{"identity",model},{"rows",rows}});
    }
    return {{"wire_tag_hex",identity.at("wire_tag_hex")},{"models",result}};
}
} // namespace

int main(int argc,char** argv) {
    try {
        if (argc==3 && std::string(argv[1])=="--whole-model-goldens") {
            std::cout<<model_goldens(argv[2]).dump()<<'\n';
            return 0;
        }
        if (argc==3 && std::string(argv[1])=="--six-model-goldens") {
            std::cout<<model_goldens(argv[2],true).dump()<<'\n';
            return 0;
        }
        if (argc==3 && std::string(argv[1])=="--seven-model-goldens") {
            std::cout<<model_goldens(argv[2],false,true).dump()<<'\n';
            return 0;
        }
        const bool model_tables=argc==2 && std::string(argv[1])=="--whole-model-calendars";
        if (model_tables || (argc==2 && std::string(argv[1])=="--whole-bend-calendars")) {
            Json cfg={{"anchor_ms",3960},{"period_ms",180},{"model",5}};
            Json tables;
            for (const auto arm:model_tables ? std::array<int,3>{{5,13,11}} : std::array<int,3>{{200,100,50}}) {
                cfg["bend_period_ms"]=model_tables ? 100 : arm;
                if (model_tables) cfg["window_model"]=arm;
                tables[std::to_string(arm)]=study_jobs(cfg);
            }
            std::cout << Json{{"calendars",tables},{"limits_ms",{{"send_floor",study_send_delay/ms},
                {"task",study_task_window/ms},{"freshness",freshness/ms},{"hold",max_hold/ms}}}}.dump() << '\n';
            return 0;
        }
        if (argc==2 && std::string(argv[1])=="--single-model-calendars") {
            Json cfg={{"anchor_ms",3960},{"period_ms",180},{"model",5},{"target_model",5}};
            const auto baseline=study_jobs(cfg);
            cfg["target_model"]=11;
            std::cout << Json{{"baseline",baseline},{"swap",study_jobs(cfg)}}.dump() << '\n';
            return 0;
        }
        if (argc==2 && std::string(argv[1])=="--single-insert-calendars") {
            Json cfg={{"anchor_ms",3960},{"period_ms",180},{"model",5},{"insert_ms",0}};
            const auto baseline=study_releases(cfg);
            cfg["insert_ms"]=3690;
            std::cout << Json{{"baseline",baseline},{"insert",study_releases(cfg)},{"model",5}}.dump() << '\n';
            return 0;
        }
        const bool model_study=argc==5 && std::string(argv[4])=="--whole-model-study";
        const bool joint18_mode=argc==5 && std::string(argv[4])=="--joint18";
        require(argc==4 || model_study || joint18_mode,"ps_central_admission HOST PORT SPEC [--whole-model-study|--joint18]");
        std::ifstream input(argv[3]);
        Json spec; input >> spec;
        const int port=std::stoi(argv[2]);
        require(port>1023 && port<=65535 && port!=41451,"use a dedicated Blocks endpoint");
        rpc::client rpc(argv[1],static_cast<std::uint16_t>(port));
        rpc.set_timeout(50);
        psdpu::LocalDpu dpu(joint18_mode ? "" : model_study ? study_pool : standard_pool);
        require(dpu.identity().at("wire_tag_hex")==resident_wire_tag,"wrong resident model release");
        std::cout << "{\"ready\":true}" << std::endl;
        std::string go;
        require(bool(std::getline(std::cin,go)) && (go=="GO" || go.compare(0,3,"GO ")==0),
                "missing GO from simulator driver");
#ifdef FALCON_DUEL
        if (go.compare(0,8,"GO DUEL ")==0) {
            require(joint18_mode,"duel requires release001 all-model runtime");
            std::cout<<run_duel(rpc,argv[1],port,Json::parse(go.substr(8)),spec,dpu).dump()<<std::endl;
            return 0;
        }
#endif
#ifdef FALCON_RESOURCE_PIPELINE
        if (go.compare(0,8,"GO PIPE ")==0) {
            require(joint18_mode,"parallel pipeline requires release001 all-model runtime");
            std::cout<<run_resource_pipeline(rpc,argv[1],port,Json::parse(go.substr(8)),spec,dpu).dump()<<std::endl;
            return 0;
        }
#endif
        if (go.compare(0,9,"GO ROUTE ")==0) {
            std::cout<<run_full_route(rpc,Json::parse(go.substr(9)),spec,dpu,joint18_mode).dump()<<std::endl;
            return 0;
        }
        if (go.compare(0,9,"GO BURST ")==0)
            spec["fleet_burst"]=Json::parse(go.substr(9));
        else if (go.compare(0,9,"GO STUDY ")==0) {
            spec["single_study"]=Json::parse(go.substr(9));
            require(joint18_mode || !spec["single_study"].count("stage_upgrade"),"stage upgrade requires all-model runtime");
        } else if (go.size()>3) spec["timing_intervention"]=Json::parse(go.substr(3));
        std::cout << run(rpc,spec,dpu).dump() << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CENTRAL_ADMISSION: " << error.what() << '\n';
        return 1;
    }
}
