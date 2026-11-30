// Native PS pilot for optional DPU corrections to the onboard AirSim loop.
#include "features/features.hpp"
#include "local_dpu.hpp"
#include "correction_calendar.hpp"
#include "state_correction.hpp"
#include "rpc/airsim_rpc.hpp"
#include <rpc/client.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace {
using namespace corrections;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace f = psfeatures;
constexpr int slot_ms = 180;
constexpr int max_age_ms = 55;
constexpr double speed = 1.65;

f::Raw237 make_input(const f::State& state, double amplitude) {
    std::array<f::Reference, 21> refs;
    for (std::size_t i = 0; i < refs.size(); ++i) {
        const double x = std::min(12., (std::max(0., state.position[0])/speed + i*.1)*speed);
        const double v = x < 12. ? speed : 0.;
        const double y = amplitude*std::sin(.6*x);
        const double ay = -.36*v*v*y;
        const double half_roll = .5*std::atan2(ay, 9.8066);
        refs[i].position = {{x, y, -3.}};
        refs[i].velocity = {{v, .6*v*amplitude*std::cos(.6*x), 0.}};
        refs[i].acceleration = {{0., ay, 0.}};
        refs[i].orientation = {{std::cos(half_roll), std::sin(half_roll), 0., 0.}};
    }
    return f::encode(state, refs);
}

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

const char* pilot_models(bool include_long) {
    return include_long ? "main18_plain_mlp_h2_w128_seed0,main18_plain_mlp_h4_w1024_seed0,main18_plain_mlp_h33_w1024_seed0"
                        : "main18_plain_mlp_h2_w128_seed0,main18_plain_mlp_h4_w1024_seed0";
}

Json verify_models(psdpu::LocalDpu& dpu, const std::string& package, std::vector<f::Raw237>& background_inputs,
                   std::vector<f::Raw237>* long_inputs = nullptr) {
    std::ifstream registry_file(package + "/dpu_model_registry.json");
    Json registry;
    registry_file >> registry;
    require(registry.at("wire_tag_hex") == "9253dd1fc87f8d7f", "wrong deployed 237D registry");
    Json checks = Json::object();
    for (const auto& model : registry.at("models")) {
        const int id = model.at("numeric_id");
        if (id != 5 && id != 11 && !(id == 6 && long_inputs)) continue;
        std::ifstream golden(package + "/" + model.at("golden_file").get<std::string>());
        double error = 0.;
        std::vector<f::Raw237> inputs;
        for (std::string line; std::getline(golden, line);) {
            if (line.empty() || line.front() == '#') continue;
            // The optional FP32 reference at the end of each line is separate.
            std::istringstream row(line);
            f::Raw237 input;
            std::array<float, 4> expected;
            for (auto& x : input) require(bool(row >> x), "missing golden input");
            for (auto& y : expected) require(bool(row >> y), "missing golden output");
            const auto result = dpu.infer(id, input);
            require(result.status == 0, "golden rejected");
            for (std::size_t j = 0; j < expected.size(); ++j)
                error = std::max(error, double(std::abs(expected[j]-result.output[j])));
            inputs.push_back(input);
        }
        require(inputs.size() == 32 && error <= .0001, "golden mismatch");
        for (std::size_t step = 0; step < 100; ++step)
            require(dpu.infer(id, inputs[step % inputs.size()]).status == 0, "warmup failed");
        if (id == 11) background_inputs = std::move(inputs);
        if (id == 6) *long_inputs = std::move(inputs);
        checks[std::to_string(id)] = error;
    }
    require(checks.size() == (long_inputs ? 3u : 2u), "required models missing");
    return checks;
}

struct Vehicle {
    std::string name;
    double amplitude, gate2_early, gate3_early, gate3_near;
    int last_slot = 0;
    std::uint64_t sample = 0;
    psairsim::State state;
};

// Critical opportunities are the historically measured upstream bands.
double window_end(const Vehicle& v) {
    for (const double center : {v.gate2_early, v.gate3_early, v.gate3_near})
        if (std::abs(v.state.position[0]-center) <= .25) return center+.25;
    return std::numeric_limits<double>::infinity();
}

double duration_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

auto clock_us(Clock::time_point time) {
    return std::chrono::duration_cast<std::chrono::microseconds>(time.time_since_epoch()).count();
}

Json run_background(psdpu::LocalDpu& dpu, std::mutex& device, const std::vector<f::Raw237>& inputs,
                    Clock::time_point origin, int period_us) {
    using Us = std::chrono::microseconds;
    const int horizon_us = 46*slot_ms*1000;
    Json jobs = Json::array();
    for (int offset = 0, index = 0; offset < horizon_us; offset += period_us, ++index) {
        const auto release = origin + Us(offset);
        std::this_thread::sleep_until(release);
        const auto requested = Clock::now();
        std::unique_lock<std::mutex> lock(device);
        const auto started = Clock::now();
        const auto result = dpu.infer(11, inputs[index % inputs.size()]);
        lock.unlock();
        const auto to_us = [](Clock::duration d) { return std::chrono::duration_cast<Us>(d).count(); };
        jobs.push_back({offset, to_us(requested-origin), to_us(started-requested),
                        result.run_start_us, result.run_end_us, result.status});
    }
    return {{"model_id",11}, {"period_us",period_us}, {"origin_us",clock_us(origin)}, {"horizon_us",horizon_us},
            {"fields",{"release_offset_us","requested_offset_us","wait_us","run_start_us","run_end_us","status"}},
            {"jobs",std::move(jobs)}};
}

Json state_record(const Vehicle& v) {
    return {{"position",v.state.position}, {"velocity",v.state.velocity},
            {"quaternion",v.state.orientation_wxyz}, {"sample_ns",v.sample}};
}

double projected_error(const Vehicle& v, double gate_x) {
    return std::abs(v.state.position[1] + .25*v.state.velocity[1] - v.amplitude*std::sin(.6*gate_x));
}

void append_background(psdpu::LocalDpu& dpu, const std::vector<f::Raw237>& inputs, int count, Json& intervals,
                       int offset = 0) {
    for (int i = offset; i < offset + count; ++i) {
        const auto r = dpu.infer(11, inputs[i % inputs.size()]);
        require(r.status == 0 && r.run_end_us > r.run_start_us, "background inference failed");
        intervals.push_back({r.run_start_us, r.run_end_us});
    }
}

constexpr double deadline_budget_ms = 30.;
constexpr int booked_ready_us = 22000;

using Us = std::chrono::microseconds;

std::array<long long, 4> timed_job(psdpu::LocalDpu& dpu, int model, const f::Raw237& input) {
    const auto begin = Clock::now();
    const auto result = dpu.infer(model, input);
    const auto end = Clock::now();
    require(result.status == 0 && result.run_start_us < result.run_end_us, "invalid device benchmark result");
    return {{clock_us(begin), clock_us(end), static_cast<long long>(result.run_start_us),
             static_cast<long long>(result.run_end_us)}};
}

bool before_booked_job(Clock::time_point now, Clock::time_point ready, int budget_us,
                       bool protect, Clock::time_point latest) {
    return now < ready && (!protect || now + Us(budget_us) <= latest);
}

Json run_booking_bench(const std::string& package) {
    psdpu::LocalDpu dpu(pilot_models(true));
    std::vector<f::Raw237> short_inputs, long_inputs;
    auto checks = verify_models(dpu, package, short_inputs, &long_inputs);
    Json costs = Json::object(), rows = Json::array();
    std::array<int, 2> budget{};
    const std::array<int, 2> models{{11, 6}};
    const auto& foreground = short_inputs.front();
    for (int kind = 0; kind < 2; ++kind) {
        const auto& inputs = kind == 0 ? short_inputs : long_inputs;
        std::vector<long long> measured;
        for (int i = 0; i < 96; ++i) {
            const auto job = timed_job(dpu, models[kind], inputs[i % inputs.size()]);
            measured.push_back(job[1]-job[0]);
        }
        budget[kind] = *std::max_element(measured.begin(), measured.end()) + 250;
        costs[std::to_string(models[kind])] = {{"samples_us", measured}, {"guard_us", budget[kind]}};
    }
    constexpr int deadline_us = 30000, post_budget_us = 2500;
    const int latest_us = deadline_us - post_budget_us - budget[0];
    for (int rep = 0; rep < 20; ++rep) {
        for (int kind = 0; kind < 2; ++kind) {
            const auto& inputs = kind == 0 ? short_inputs : long_inputs;
            for (int release_us : {4000, 10000, 12000, 14000, 18000, 20000, 24000}) {
                for (int arm = 0; arm < 3; ++arm) {
                    const int policy = (rep + arm) % 3;
                    const bool protect = policy != 0;
                    const auto origin = Clock::now(), ready = origin + Us(booked_ready_us);
                    const auto latest = policy == 2 ? origin + Us(latest_us) : ready;
                    const auto release = origin + Us(release_us);
                    bool ran_before = false;
                    std::array<long long, 4> background{};
                    const auto& input = inputs[rep % inputs.size()];
                    if (release < ready) {
                        std::this_thread::sleep_until(release);
                        ran_before = before_booked_job(Clock::now(), ready, budget[kind], protect, latest);
                        if (ran_before) background = timed_job(dpu, models[kind], input);
                    }
                    std::this_thread::sleep_until(ready);
                    const auto command = timed_job(dpu, 11, foreground);
                    if (!ran_before) {
                        std::this_thread::sleep_until(release);
                        background = timed_job(dpu, models[kind], input);
                    }
                    rows.push_back({{"rep",rep}, {"model",models[kind]}, {"protected",protect},
                                    {"arm", policy == 0 ? "boundary" : (policy == 1 ? "protected" : "latest")},
                                    {"origin_us",clock_us(origin)}, {"release_us",release_us}, {"ran_before",ran_before},
                                    {"protection_limit_us", clock_us(latest)},
                                    {"foreground",command}, {"background",background}});
                }
            }
        }
    }
    return {{"goldens",checks}, {"costs",costs}, {"ready_us",booked_ready_us},
            {"deadline_us",deadline_us}, {"post_budget_us",post_budget_us}, {"latest_start_us",latest_us},
            {"trials",std::move(rows)}};
}

Json deadline_update(const Vehicle& v, int slot, rpc::client& pilot_rpc, psdpu::LocalDpu& dpu,
                     const f::Calibration& calibration, Clock::time_point start, Clock::time_point window_start,
                     double reserve_ms, bool probe_late, const std::function<void()>& after_inference = {},
                     int model = 11) {
    const double before_ms = duration_ms(start);
    const double slack = deadline_budget_ms-duration_ms(window_start);
    Json row = {{"vehicle",v.name}, {"slot",slot}, {"sample_ns",v.sample}, {"before_ms",before_ms},
                {"slack_ms",slack}, {"accepted",false}, {"model_id",model}};
    if (!probe_late && reserve_ms > slack) {
        row["status"] = "insufficient_time";
        return row;
    }
    f::State state;
    state.position=v.state.position; state.velocity=v.state.velocity; state.quaternion=v.state.orientation_wxyz;
    state.acceleration=v.state.acceleration; state.angular_velocity=v.state.angular_velocity;
    const auto input = make_input(state, v.amplitude);
    row["encode_ms"] = duration_ms(start)-before_ms;
    const auto call_start = Clock::now();
    const auto r = dpu.infer(model, input);
    const auto call_us = clock_us(Clock::now()) - clock_us(call_start);
    if (after_inference) after_inference();
    row["device_call_us"] = call_us;
    row["dpu_run_us"] = r.run_end_us-r.run_start_us;
    row["dpu_interval_us"] = {r.run_start_us, r.run_end_us};
    row["status"] = "dpu_rejected";
    if (r.status == 0 && !r.saturation) {
        f::Control control;
        std::copy(r.output.begin(), r.output.end(), control.begin());
        const auto wire = f::native_rpc_command(f::prepare_live_command(control, calibration));
        row["submit_ms"] = duration_ms(start);
        if (!probe_late && duration_ms(window_start) >= deadline_budget_ms) {
            row["status"] = "expired_before_submit";
        } else {
            const bool accepted = pilot_rpc.call("falconPilotRates", v.name, std::uint64_t(slot), v.sample,
                wire.roll_rate, wire.pitch_rate, wire.yaw_rate, wire.throttle).as<bool>();
            row["accepted"] = accepted;
            row["status"] = accepted ? "submitted" : "rejected";
        }
    }
    row["return_ms"] = duration_ms(start);
    return row;
}

Json run_deadline_pair(const Json& spec, std::vector<Vehicle>& fleet, psairsim::Client& state_rpc,
                       rpc::client& pilot_rpc, psdpu::LocalDpu& dpu, const std::vector<f::Raw237>& inputs,
                       const f::Calibration& calibration) {
    const auto policy = spec.at("pair_policy").get<std::string>();
    const auto fixed = spec.at("pair_static").get<std::string>();
    const auto gate_x = spec.at("gate_x_m").get<double>();
    const int calls = spec.at("pair_background_calls");
    const double reserve_ms = spec.at("pair_reserve_ms");
    const bool overlap = spec.value("pair_overlap_sample", false);
    const int burst = spec.value("pair_recovery_commands", 1);
    require(fleet.size() == 2 && calls >= 0 && calls <= 25 && reserve_ms >= 0. && reserve_ms < deadline_budget_ms,
            "invalid deadline-pair config");
    require(policy == "local" || policy == "static" || policy == "online" || policy == "timing" ||
            policy == "recovery",
            "invalid deadline-pair policy");
    require(burst >= 1 && burst <= 3 && (policy == "recovery" || burst == 1), "invalid recovery burst");
    Json states = Json::object(), scores = Json::object(), background = Json::array(), requests = Json::array();
    std::array<double, 2> risks{};
    const auto start = Clock::now();
    double background_start_ms = 0., background_end_ms = 0.;
    auto batch = [&] {
        background_start_ms = duration_ms(start);
        append_background(dpu, inputs, calls, background);
        background_end_ms = duration_ms(start);
    };
    std::future<void> pending;
    for (std::size_t i = 0; i < fleet.size(); ++i) {
        auto& v = fleet[i];
        v.sample = pilot_rpc.call("falconTraceClock").as<std::uint64_t>();
        if (i == 0 && overlap) pending = std::async(std::launch::async, batch);
        v.state = state_rpc.get_state(v.name);
        states[v.name] = state_record(v);
        risks[i] = projected_error(v, gate_x);
        scores[v.name] = risks[i];
    }
    const auto sample_done_ms = duration_ms(start);
    // Finish the entire background batch before the foreground uses this DPU.
    if (pending.valid()) pending.get();
    else batch();
    const auto ready_ms = duration_ms(start);
    const bool second_first = policy == "online" ? risks[1] > risks[0] : fleet[1].name == fixed;
    const bool recovery = policy == "recovery";
    const std::size_t count = recovery ? burst : fleet.size();
    for (std::size_t i = 0; i < count && policy != "local"; ++i) {
        auto& v = fleet[recovery ? (second_first ? 1 : 0) : (second_first ? 1-i : i)];
        auto window_start = start;
        if (recovery && i > 0) {
            std::this_thread::sleep_until(start + std::chrono::milliseconds(75*i));
            window_start = Clock::now();
            v.sample = pilot_rpc.call("falconTraceClock").as<std::uint64_t>();
            v.state = state_rpc.get_state(v.name);
        }
        auto row = deadline_update(v, i+1, pilot_rpc, dpu, calibration, start, window_start, reserve_ms, policy == "timing");
        const bool exhausted = row.at("status") == "insufficient_time";
        requests.push_back(std::move(row));
        if (exhausted) break;
    }
    const auto start_ns = states.at(fleet.front().name).at("sample_ns");
    return {{"states",std::move(states)}, {"risk",std::move(scores)}, {"background",std::move(background)},
            {"requests",std::move(requests)}, {"background_done_ms",ready_ms}, {"budget_ms",deadline_budget_ms},
            {"sample_done_ms",sample_done_ms}, {"background_start_ms",background_start_ms},
            {"background_end_ms",background_end_ms}, {"overlap_sample",overlap},
            {"reserve_ms",reserve_ms}, {"start_ns",start_ns}};
}

constexpr int pair_windows = 4;
using PairSupply = std::array<bool, pair_windows>;
constexpr PairSupply all_pair_windows{{true, true, true, true}};

struct BookingLoad {
    int model;
    int guard_us;
    int release_us;
    int deadline_us;
};

struct QueueTrial {
    std::mutex mutex;
    std::condition_variable changed;
    int window = 0;
    bool busy = false;
    bool stopped = false;
    std::future<Json> worker;

    ~QueueTrial() {
        if (!worker.valid()) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopped = true;
        }
        changed.notify_all();
        worker.wait();
    }

    bool acquire(Clock::time_point cutoff) {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_until(lock, cutoff, [&] { return !busy; }) && Clock::now() < cutoff;
    }

    void advance() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++window;
        }
        changed.notify_all();
    }

    Json run(const std::vector<BookingLoad>& jobs, Clock::time_point origin, int windows, int spacing_ms,
             int latest_us, int correction_us, bool reserve, psdpu::LocalDpu& dpu,
             const std::vector<f::Raw237>& inputs, const std::vector<f::Raw237>& long_inputs) {
        Json trace = Json::array();
        std::vector<std::size_t> pending;
        std::size_t next = 0;
        std::unique_lock<std::mutex> lock(mutex);
        while (!stopped && trace.size() < jobs.size()) {
            const auto now = Clock::now();
            while (next < jobs.size() && origin + Us(jobs[next].release_us) <= now)
                pending.push_back(next++);
            const auto next_arrival = next == jobs.size() ? Clock::time_point::max() : origin + Us(jobs[next].release_us);
            if (pending.empty()) {
                changed.wait_until(lock, next_arrival);
                continue;
            }
            const auto phase = origin + std::chrono::milliseconds(window * spacing_ms);
            const auto ready = phase + Us(booked_ready_us);
            if (window < windows && now >= ready) {
                changed.wait(lock);
                continue;
            }
            std::sort(pending.begin(), pending.end(), [&](std::size_t a, std::size_t b) {
                return std::tie(jobs[a].deadline_us, a) < std::tie(jobs[b].deadline_us, b);
            });
            const auto id = pending.front();
            const auto& job = jobs[id];
            if (reserve && window < windows && now + Us(job.guard_us) > phase + Us(latest_us)) {
                // Check every already released job in EDF order after the foreground device handoff.
                auto finish = ready + Us(correction_us);
                bool queue_fits = true;
                for (auto i : pending) {
                    finish += Us(jobs[i].guard_us);
                    queue_fits &= finish <= origin + Us(jobs[i].deadline_us);
                }
                if (queue_fits) {
                    changed.wait_until(lock, std::min(ready, next_arrival));
                    continue;
                }
            }
            const auto queued = pending.size();
            pending.erase(pending.begin());
            busy = true;
            lock.unlock();
            const auto& pool = job.model == 6 ? long_inputs : inputs;
            const auto timing = timed_job(dpu, job.model, pool[id % pool.size()]);
            lock.lock();
            busy = false;
            trace.push_back({{"id",id}, {"model",job.model}, {"release_us",clock_us(origin)+job.release_us},
                             {"deadline_us",clock_us(origin)+job.deadline_us}, {"pending_at_dispatch",queued},
                             {"timing",timing}});
            changed.notify_all();
        }
        return trace;
    }
};

int pair_max_completions(int window, PairState state, bool mixed, const PairSupply& supply) {
    if (window == (mixed ? 3 : pair_windows))
        return std::count(state.begin(), state.begin() + (mixed ? 3 : 2), pair_finished);
    int best = pair_max_completions(window + 1, state, mixed, supply);
    if (!supply[window]) return best;
    for (int i = 0; i < (mixed ? 3 : 2); ++i) {
        if (pair_due(i, state[i], window, mixed) < 0) continue;
        auto next = state;
        pair_record(next, i, window);
        best = std::max(best, pair_max_completions(window + 1, next, mixed, supply));
    }
    return best;
}

int choose_pair(int window, const PairState& state, const std::string& policy, bool mixed,
                const PairSupply& supply = all_pair_windows) {
    int chosen = -1, best_value = -1;
    for (int i = 0; i < (mixed ? 3 : 2); ++i) {
        const int due = pair_due(i, state[i], window, mixed);
        if (due < 0) continue;
        auto next = state;
        pair_record(next, i, window);
        const int value = policy == "complete" ? pair_max_completions(window + 1, next, mixed, supply) :
                          int(policy == "finish_first" && state[i] >= 0);
        const auto order = std::make_tuple(due, state[i] == pair_unstarted, i);
        if (chosen < 0 || value > best_value ||
                (value == best_value && order < std::make_tuple(pair_due(chosen, state[chosen], window, mixed),
                                                              state[chosen] == pair_unstarted, chosen))) {
            chosen = i;
            best_value = value;
        }
    }
    // A missed pair may still receive best-effort commands at the same request budget.
    if (chosen < 0 && !mixed)
        for (int i = 0; i < 2; ++i)
            if (state[i] != pair_finished) return i;
    return chosen;
}

Json run_recovery_schedule(const Json& settings, std::vector<Vehicle>& fleet, psairsim::Client& state_rpc,
                           rpc::client& pilot_rpc, psdpu::LocalDpu& dpu, const std::vector<f::Raw237>& inputs,
                           const f::Calibration& calibration, const std::vector<f::Raw237>& long_inputs) {
    const int windows = settings.at("windows");
    const int calls = settings.at("background_calls");
    const double gate_x = settings.at("gate_x_m");
    const double reserve_ms = settings.at("reserve_ms");
    const std::string policy = settings.at("policy");
    const auto healthy = settings.at("healthy_error_m");
    const auto recipients = settings.value("fixed_recipients", std::vector<std::string>{});
    const int spacing_ms = settings.value("spacing_ms", 75);
    const auto offsets = settings.value("window_offsets_ms", std::vector<int>{});
    const bool shared_windows = !offsets.empty();
    const bool yield = policy == "yield";
    const bool deadline = policy == "deadline";
    const int second_batch = settings.value("second_background_calls", calls);
    const bool protect = settings.value("protect_followup", false);
    const auto test = settings.value("capacity_policy", std::string{});
    const bool compare_capacity = !test.empty();
    const auto pair_policy = settings.value("pair_choice", std::string{});
    const bool compare_pairs = !pair_policy.empty();
    const bool mixed = settings.value("mixed_recovery", false);
    const auto booking = settings.value("device_booking", Json::object());
    const bool test_booking = !booking.empty();
    const bool integrated_booking = booking.count("window_loads") != 0;
    const bool live_arrivals = booking.value("live_arrivals", false);
    const auto queued_json = settings.value("queued_jobs", Json::array());
    const bool continuous = !queued_json.empty();
    const auto arm = settings.value("correction_arm", std::string{});
    const auto state_policy = settings.value("state_policy", std::string{});
    const bool compare_states = !state_policy.empty();
    const int state_version = settings.value("state_feature_version", 1);
    const bool compare_joint = !arm.empty();
    const bool local_only = arm == "local" || state_policy == "local";
    const Costs costs{settings.value("small_guard_us", 0), settings.value("standard_guard_us", 0),
                      settings.value("foreground_cap_us", 0)};
    Table nominal{};
    PairState next_release{};
    int charged_us = 0;
    std::vector<state_correction::Profile> profiles;
    state_correction::Options state_options{};
    state_correction::Slots state_delivered{}, state_table{{-1,-1,-1}};
    if (compare_states) {
        require((state_version == 1 || state_version == 2) &&
                !compare_joint && continuous && mixed && pair_policy == "complete" &&
                settings.at("reserve_queue") == true &&
                (state_policy == "table" || state_policy == "group" || state_policy == "edf" ||
                 state_policy == "finish_first" || local_only) &&
                costs.standard > 0 && costs.standard <= 2100 &&
                costs.cap >= costs.standard && costs.cap <= 3*costs.standard,
                "invalid state-based correction experiment");
        const auto& rows = settings.at("state_profiles");
        require(rows.is_array() && !rows.empty() && rows.size() <= 64, "invalid number of state profiles");
        for (const auto& row : rows) {
            const auto& values = row.at("features");
            require(values.is_array() && values.size() == 3, "invalid state feature count");
            state_correction::Profile profile{{{values.at(0), values.at(1), values.at(2)}}, row.at("options")};
            require((profile.options == 0 || state_correction::dose(profile.options) >= 0) &&
                    std::all_of(profile.features.begin(), profile.features.end(), [](double x) { return std::isfinite(x); }),
                    "invalid state profile");
            profiles.push_back(profile);
        }
    }
    if (compare_joint) {
        require(continuous && mixed && pair_policy == "complete" && settings.at("reserve_queue") == true &&
                (arm == "static" || arm == "order" || arm == "order11" || arm == "order5" ||
                 arm == "joint" || arm == "lock_T" || local_only) &&
                costs.small > 0 && costs.small < costs.standard && costs.standard <= 2100 &&
                costs.cap >= 2*costs.standard + costs.small && costs.cap <= 3*costs.standard,
                "invalid joint correction experiment");
        // Freeze the table from nominal demand, without using this flight's state or load tape.
        nominal = plan(0, {{-1,-1,-1}}, next_release, costs.cap, costs);
    }
    const double demand_speed = settings.value("demand_speed_mps", booking.value("demand_speed_mps", 0.));
    const int deferral_budget_us = booking.value("deferral_budget_us", int(reserve_ms*1000));
    const BookingLoad default_load{booking.value("model", 11), booking.value("guard_us", 0),
                                   booking.value("release_us", 20000), 0};
    const bool protect_booking = booking.value("protect", false);
    const bool latest_booking = booking.value("latest_start", false);
    std::vector<BookingLoad> loads;
    for (const auto& row : booking.value("window_loads", Json::array()))
        loads.push_back({row.at("model"), row.at("guard_us"), row.at("release_us"), row.value("deadline_us", 0)});
    const auto valid_load = [&](const BookingLoad& load) {
        return (load.model == 11 || (load.model == 6 && !long_inputs.empty())) &&
               (live_arrivals ? (load.release_us >= 4000 && load.release_us < booked_ready_us &&
                                  load.deadline_us >= 30000 && load.deadline_us <= 60000 &&
                                  load.release_us + load.guard_us <= load.deadline_us)
                              : (load.release_us == 12000 || load.release_us == 20000)) &&
               load.guard_us > 0 && load.guard_us < 25000;
    };
    const int latest_start_us = int((deadline_budget_ms - reserve_ms) * 1000);
    std::vector<BookingLoad> jobs;
    for (const auto& row : queued_json) {
        const BookingLoad job{row.at("model"), row.at("guard_us"), row.at("release_us"), row.at("deadline_us")};
        require((job.model == 11 || (job.model == 6 && !long_inputs.empty())) && job.guard_us > 0 &&
                job.release_us >= 0 && (jobs.empty() || job.release_us >= jobs.back().release_us) &&
                job.deadline_us >= job.release_us + job.guard_us && job.deadline_us <= 650000,
                "invalid queued background job");
        jobs.push_back(job);
    }
    auto supply = all_pair_windows;
    require((fleet.size() == 2 || (mixed && fleet.size() == 3)) && windows >= 2 &&
            (windows <= 3 || (windows == 4 && policy == "fixed")) && calls == 17 &&
            reserve_ms >= 0. && reserve_ms < deadline_budget_ms, "invalid schedule settings");
    require(!live_arrivals || (integrated_booking && demand_speed > 0. && deferral_budget_us > 0 &&
                                  deferral_budget_us <= int(reserve_ms*1000)), "invalid live arrival settings");
    require(!continuous || (!test_booking && mixed && jobs.size() <= 128 && demand_speed > 0. &&
                latest_start_us >= booked_ready_us), "invalid continuous background queue settings");
    if (integrated_booking) {
        require(mixed && loads.size() == 3 && latest_start_us >= booked_ready_us &&
                (!protect_booking || latest_booking) && std::all_of(loads.begin(), loads.end(), valid_load),
                "invalid mixed device booking");
        // Announce only windows that fit the known background job or can be reserved.
        if (!live_arrivals)
            for (std::size_t w = 0; w < loads.size(); ++w)
                supply[w] = protect_booking || loads[w].release_us + loads[w].guard_us <= latest_start_us;
    } else if (test_booking)
        require(policy == "fixed" && windows == 2 && spacing_ms == 75 && !shared_windows &&
                !mixed && !compare_pairs && !compare_capacity && !protect && second_batch == calls &&
                recipients == std::vector<std::string>{"Drone2","Drone2"} &&
                valid_load(default_load) && (!latest_booking || protect_booking), "invalid device booking comparison");
    if (mixed)
        require(policy == "fixed" && fleet.size() == 3 && windows == 3 && spacing_ms == 125 && !shared_windows &&
                fleet[0].name == "Drone1" && fleet[1].name == "Drone2" && fleet[2].name == "Drone3" &&
                !compare_capacity && !protect && second_batch == calls, "invalid mixed correction comparison");
    if (compare_pairs)
        require(policy == "fixed" && windows == (mixed ? 3 : pair_windows) && spacing_ms == 125 && !shared_windows &&
                !compare_capacity && !protect && second_batch == calls &&
                fleet[0].name == "Drone1" && fleet[1].name == "Drone2" &&
                (pair_policy == "edf" || pair_policy == "finish_first" || pair_policy == "complete"),
                "invalid paired correction comparison");
    require(policy == "observe" || policy == "queue" || policy == "risk" || policy == "reserve" ||
            policy == "fixed" || yield || deadline,
            "invalid schedule policy");
    if (policy == "fixed") {
        require(compare_pairs || recipients.size() == std::size_t(windows), "wrong number of fixed windows");
        require(spacing_ms >= 75 && spacing_ms <= 800, "invalid fixed window spacing");
        for (const auto& recipient : recipients)
            require(recipient.empty() || std::any_of(fleet.begin(), fleet.end(), [&](const Vehicle& v) {
                return recipient == v.name;
            }), "unknown fixed recipient");
    }
    require(policy == "fixed" || spacing_ms == 75, "custom spacing requires fixed dispatch");
    if (shared_windows)
        require(windows == 3 && offsets == std::vector<int>{0, 75, 300} &&
                fleet[0].name == "Drone1" && fleet[1].name == "Drone2" &&
                (policy == "fixed" || policy == "risk" || yield || deadline), "invalid shared windows");
    require(!(yield || deadline) || shared_windows, "policy requires shared windows");
    if (compare_capacity)
        require(policy == "fixed" && windows == 2 && spacing_ms == 75 && !protect &&
                (second_batch == 14 || second_batch == 17 || second_batch == 19) &&
                recipients == std::vector<std::string>{"Drone2", "Drone2"} && fleet[1].name == "Drone2" &&
                (test == "boundary" || test == "fixed_reserve" || test == "on_demand"), "invalid capacity comparison");
    else if (second_batch != calls || protect)
        require(policy == "fixed" && windows == 2 && spacing_ms == 75 && second_batch == 19 &&
                recipients == std::vector<std::string>{"Drone2", "Drone2"} && fleet[1].name == "Drone2",
                "invalid follow-up capacity test");
    const double peer_trigger_m = (yield || deadline) ? settings.at("peer_trigger_m").get<double>() : 0.;

    PairState last_sent{{-1, -1, -1}};
    PairState pair_state{{pair_unstarted, pair_unstarted, mixed ? pair_unstarted : pair_finished}};
    Json demand;
    int reserved = -1;
    bool followup_owed = false;
    bool need_followup = false;
    Json all_states, requests = Json::array(), phases = Json::array(), background = Json::array();
    const auto start = Clock::now();
    QueueTrial queue;
    if (continuous)
        queue.worker = std::async(std::launch::async, [&] {
            return queue.run(jobs, start, local_only ? 0 : windows, spacing_ms, latest_start_us, 2100,
                             settings.value("reserve_queue", false), dpu, inputs, long_inputs);
        });
    for (int w = 0; w < windows; ++w) {
        std::this_thread::sleep_until(start + std::chrono::milliseconds(shared_windows ? offsets[w] : spacing_ms*w));
        const auto window_start = Clock::now();
        Json batch = Json::array(), states = Json::object(), risks = Json::object();
        std::array<double, 3> score{};
        std::future<void> pending;
        const bool compare = compare_capacity && w == 1;
        const bool booked = integrated_booking || (test_booking && w == 1);
        const auto& load = integrated_booking ? loads[w] : default_load;
        const int total = continuous ? 0 : (booked ? 1 : (w == 1 ? second_batch : calls));
        const bool cap = compare && (test == "fixed_reserve" || (test == "on_demand" && need_followup));
        const bool interrupt_on_ready = compare && test == "boundary" && need_followup;
        const bool old_reserve = protect && w == 1 && last_sent[1] == 0;
        const int limit = cap || old_reserve ? std::min(calls, total) : total;
        std::atomic<bool> sampled{false};
        for (int i = 0; i < int(fleet.size()); ++i) {
            auto& v = fleet[i];
            v.sample = pilot_rpc.call("falconTraceClock").as<std::uint64_t>();
            if (i == 0 && !booked && !continuous) pending = std::async(std::launch::async, [&] {
                if (!interrupt_on_ready) {
                    append_background(dpu, inputs, limit, batch);
                    return;
                }
                for (int k = 0; k < limit && !sampled.load(); ++k)
                    append_background(dpu, inputs, 1, batch, k);
            });
            v.state = state_rpc.get_state(v.name);
            states[v.name] = state_record(v);
            score[i] = projected_error(v, gate_x);
            risks[v.name] = score[i];
        }
        const auto sample_ms = duration_ms(window_start);
        sampled.store(true);
        if (pending.valid()) pending.get();
        if ((live_arrivals || continuous) && !compare_states && w == 0) {
            for (int i = 0; i < int(fleet.size()); ++i) {
                const auto& v = fleet[i];
                const auto& p = v.state.position;
                const double outward = (p[1] < v.amplitude*std::sin(.6*p[0]) ? -1. : 1.)*v.state.velocity[1];
                const bool active = outward >= demand_speed;
                demand[v.name] = {{"outward_mps", outward}, {"active", active}};
                if (!active) pair_state[i] = pair_finished;
            }
        }
        int pair_candidate = -1;
        int model = 11, period = 1;
        double choose_us = 0.;
        if (compare_pairs) {
            const auto begin = Clock::now();
            if (compare_states) {
                const int budget = std::max(0, (costs.cap - charged_us) / costs.standard);
                if (w == 0) {
                    for (int i = 0; i < int(fleet.size()); ++i) {
                        const auto& v = fleet[i];
                        const auto& p = v.state.position;
                        const auto& vel = v.state.velocity;
                        const auto observed = state_correction::observe(p[0], p[1], vel[0], vel[1], gate_x,
                                                                        v.amplitude*std::sin(.6*gate_x),
                                                                        state_version == 2);
                        const auto& tolerance = state_version == 2 ? state_correction::aligned_radius :
                                                                    state_correction::radius;
                        state_options[i] = state_correction::classify(observed, profiles, tolerance);
                        demand[v.name] = {{"features",observed}, {"options",state_options[i]},
                                          {"dose",state_correction::dose(state_options[i])}};
                    }
                    if (state_policy == "table")
                        state_table = state_correction::plan(state_options, state_delivered, 0, budget).recipients;
                }
                if (budget > 0 && !local_only) {
                    if (state_policy == "table") pair_candidate = state_table[w];
                    else if (state_policy == "group")
                        pair_candidate = state_correction::plan(state_options, state_delivered, w, budget).recipients[w];
                    else pair_candidate = state_correction::greedy(state_options, state_delivered, w, budget,
                                                                   state_policy == "finish_first");
                }
            } else if (compare_joint) {
                const auto decision = decide(arm, w, pair_state, next_release, charged_us, costs, nominal);
                pair_candidate = decision.action.vehicle;
                model = decision.action.model;
                period = decision.period;
            } else pair_candidate = choose_pair(w, pair_state, pair_policy, mixed, supply);
            choose_us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
        }
        const auto carried_release = window_start + Us(load.release_us);
        const auto held = window_start + Us(booked_ready_us);
        const auto protect_until = latest_booking ? window_start + Us(latest_start_us) : held;
        const bool booking_claimed = booked && protect_booking && (integrated_booking
            ? (compare_pairs ? pair_candidate >= 0 : !recipients[w].empty()) : last_sent[1] == 0);
        const auto decided_at = Clock::now();
        long long arrived_us = 0;
        bool background_first_required = false;
        std::array<long long, 4> booked_work{};
        auto run_booked_background = [&](Json& target) {
            const auto& input_pool = load.model == 6 ? long_inputs : inputs;
            booked_work = timed_job(dpu, load.model, input_pool.front());
            target.push_back({booked_work[2], booked_work[3]});
        };
        if (booked) {
            std::this_thread::sleep_until(carried_release);
            const auto arrived = Clock::now();
            arrived_us = clock_us(arrived);
            // The arrival producer reveals this job after the current tentative selection.
            // The background can resume after inference, while deadline_update still budgets command delivery.
            background_first_required = live_arrivals && booking_claimed &&
                std::max(arrived, held) + Us(deferral_budget_us + load.guard_us) > window_start + Us(load.deadline_us);
            if (background_first_required ||
                before_booked_job(arrived, held, load.guard_us, booking_claimed, protect_until))
                run_booked_background(batch);
            std::this_thread::sleep_until(held);
        }
        const int prefix = int(batch.size());
        const int deferred = total - prefix;
        Json tail = Json::array();
        std::future<void> tail_pending;
        auto resume_background = [&] {
            tail_pending = std::async(std::launch::async, [&] {
                if (booked) run_booked_background(tail);
                else append_background(dpu, inputs, deferred, tail, prefix);
            });
        };
        const std::function<void()> resume_on_return = (compare || booked) && deferred
            ? std::function<void()>(resume_background) : std::function<void()>{};
        const auto ready_ms = duration_ms(window_start);
        background.insert(background.end(), batch.begin(), batch.end());

        bool released = false;
        const int by_risk = score[1] > score[0] ? 1 : 0;
        const int by_wait = last_sent[1] < last_sent[0] ? 1 : 0;
        if (reserved >= 0 && score[reserved] <= healthy.at(w).at(fleet[reserved].name).get<double>()) {
            released = true;
            reserved = -1;
        }
        int first = w == 0 || policy == "risk" ? by_risk : (reserved >= 0 ? reserved : by_wait);
        if (compare_pairs) first = pair_candidate;
        else if (policy == "fixed") {
            const auto target = std::find_if(fleet.begin(), fleet.end(),
                                             [&](const Vehicle& v) { return recipients[w] == v.name; });
            first = target == fleet.end() ? -1 : int(target - fleet.begin());
        }
        else if (shared_windows) {
            if (w == 0) first = 1;
            if (yield && w == 1) {
                followup_owed = last_sent[1] == 0 && score[0] > peer_trigger_m;
                first = followup_owed ? 0 : 1;
            }
            if (yield && w == 2) first = followup_owed ? 1 : 0;
            if (deadline && w > 0) {
                // A job that would finish past its deadline leaves the mandatory queue.
                // Use the other aircraft for a best-effort update if this queue is empty.
                const int finish_ms = offsets[w] + static_cast<int>(deadline_budget_ms);
                const int peer_deadline_ms = 105;
                const int followup_deadline_ms = 330;
                const bool peer_due = score[0] > peer_trigger_m && last_sent[0] < 0 &&
                                      finish_ms <= peer_deadline_ms;
                const bool followup_due = last_sent[1] == 0 && finish_ms <= followup_deadline_ms;
                first = peer_due && (!followup_due || peer_deadline_ms < followup_deadline_ms) ? 0 :
                        (followup_due ? 1 : (last_sent[1] != 0 ? 0 : by_risk));
            }
        }
        if (w == 0) all_states = states;
        phases.push_back({{"window",w}, {"start_ns",fleet.front().sample}, {"states",std::move(states)},
            {"risk",std::move(risks)}, {"sample_ms",sample_ms}, {"ready_ms",ready_ms},
            {"first_candidate",first < 0 ? "" : fleet[first].name}, {"released",released},
            {"background",std::move(batch)}});
        if (yield) phases.back()["followup_owed"] = followup_owed;
        if (compare_pairs) {
            phases.back()["pair_state_before"] = pair_state;
            phases.back()["pair_choose_us"] = choose_us;
        }
        if (compare_joint) {
            phases.back()["model_id"] = first < 0 ? 0 : model;
            phases.back()["period_ms"] = first < 0 ? 0 : period*spacing_ms;
            phases.back()["next_release_window"] = next_release;
            phases.back()["charged_before_us"] = charged_us;
            if (first >= 0) next_release[first] = w + period;
        }
        if (compare_states) {
            phases.back()["charged_before_us"] = charged_us;
            phases.back()["receipts_before"] = state_delivered;
        }
        if (compare) {
            phases.back()["followup_required"] = need_followup;
            phases.back()["background_deadline_us"] = clock_us(window_start) + 30000;
        }
        const int count = policy == "observe" || first < 0 ? 0 : (policy == "fixed" || shared_windows ? 1 : 2);
        bool queue_released = false;
        const auto release_queue = [&] {
            queue_released = true;
            queue.advance();
        };
        for (int option = 0; option < count; ++option) {
            const int i = option == 0 ? first : 1-first;
            if (continuous) {
                const auto phase = start + std::chrono::milliseconds(spacing_ms*w);
                std::this_thread::sleep_until(phase + Us(booked_ready_us));
                if (!queue.acquire(phase + Us(latest_start_us))) {
                    requests.push_back({{"window",w}, {"window_start_ns",fleet.front().sample},
                        {"slot",requests.size()+1}, {"vehicle",fleet[i].name}, {"sample_ns",fleet[i].sample},
                        {"accepted",false}, {"model_id",model}, {"status","queue_blocked"}});
                    break;
                }
            }
            auto row = deadline_update(fleet[i], int(requests.size())+1, pilot_rpc, dpu, calibration,
                                       start, window_start, reserve_ms, false, continuous
                                           ? std::function<void()>(release_queue) : resume_on_return, model);
            if ((compare_joint || compare_states) && row.count("device_call_us"))
                charged_us += std::max(costs.guard(model), row.at("device_call_us").get<int>());
            row["window"] = w;
            row["window_start_ns"] = fleet.front().sample;
            if (row.at("accepted").get<bool>()) {
                last_sent[i] = w;
                if (compare_states) state_delivered[i] |= 1 << w;
                else if (compare_pairs && (!compare_joint || pair_due(i, pair_state[i], w, mixed) >= 0))
                    pair_record(pair_state, i, w);
                if (w == 0 && i == first && policy == "reserve") reserved = i;
                if (w == 0 && compare_capacity)
                    need_followup = score[i] > settings.at("capacity_trigger_m").get<double>();
            }
            const bool exhausted = row.at("status") == "insufficient_time";
            requests.push_back(std::move(row));
            if (exhausted) break;
        }
        if (continuous && !queue_released) queue.advance();
        if (deferred) {
            if (tail_pending.valid()) tail_pending.get();
            else if (booked) run_booked_background(tail);
            else append_background(dpu, inputs, deferred, tail, prefix);
            background.insert(background.end(), tail.begin(), tail.end());
            auto& phase_background = phases.back().at("background");
            phase_background.insert(phase_background.end(), tail.begin(), tail.end());
        }
        if (booked)
            phases.back()["device_booking"] = {{"claimed",booking_claimed}, {"ready_target_us",clock_us(held)},
                {"release_us",clock_us(carried_release)}, {"protection_limit_us",clock_us(protect_until)},
                {"background_model",load.model},
                {"background",booked_work}, {"ran_before",prefix != 0}};
        if (integrated_booking) phases.back()["announced_windows"] = supply;
        if (live_arrivals) {
            auto& log = phases.back()["device_booking"];
            log["decided_ps_us"] = clock_us(decided_at);
            log["arrived_ps_us"] = arrived_us;
            log["deadline_us"] = clock_us(window_start) + load.deadline_us;
            log["background_first_required"] = background_first_required;
            log["deferral_budget_us"] = deferral_budget_us;
        }
        if (second_batch != calls || compare) phases.back()["deferred_background_calls"] = deferred;
    }
    Json queue_trace;
    if (continuous) {
        queue_trace = queue.worker.get();
        for (const auto& job : queue_trace) background.push_back({job["timing"][2], job["timing"][3]});
    }
    const auto start_ns = all_states.at(fleet.front().name).at("sample_ns");
    Json result = {{"states",std::move(all_states)}, {"requests",std::move(requests)}, {"windows",std::move(phases)},
                   {"background",std::move(background)}, {"start_ns",start_ns}};
    if (live_arrivals || continuous) result["recovery_demand"] = std::move(demand);
    if (continuous) result["background_queue"] = std::move(queue_trace);
    if (compare_joint) {
        result["correction_arm"] = arm;
        result["foreground_cap_us"] = costs.cap;
        result["charged_us"] = charged_us;
        result["nominal_table"] = Json::array();
        for (const auto& a : nominal) result["nominal_table"].push_back({a.vehicle,a.model});
    }
    if (compare_states) {
        result["state_policy"] = state_policy;
        result["state_feature_version"] = state_version;
        result["foreground_cap_us"] = costs.cap;
        result["charged_us"] = charged_us;
        result["state_table"] = state_table;
    }
    return result;
}

Json run(const Json& spec, const std::string& host, const std::string& package) {
    const std::string policy = spec.at("policy");
    if (policy == "booking_bench") return run_booking_bench(package);
    const bool use_table = policy == "route_table";
    const bool adaptive = policy == "adaptive" || policy == "lock_T" ||
                          policy == "lock_c" || policy == "lock_order";
    const bool adapt_period = adaptive && policy != "lock_T";
    const bool adapt_model = adaptive && policy != "lock_c";
    const bool adapt_order = adaptive && policy != "lock_order";
    const bool probe = policy == "probe";
    require(adaptive || use_table || probe || policy == "fixed" || policy == "deadline_pair", "invalid policy");
    const auto table = spec.value("route_table", Json::object());
    const int fixed_period = spec.at("fixed_period_slots");
    const int fixed_model = spec.at("fixed_model");
    const int cap = spec.at("request_budget");
    const int background_period_us = spec.value("background_period_us", 0);
    require(background_period_us == 0 || background_period_us >= 2000, "background period is too short");
    std::vector<Vehicle> fleet;
    for (const auto& row : spec.at("fleet")) {
        const auto& probes = spec.at("probes");
        fleet.push_back({row.at("vehicle"), row.at("amplitude"), probes.at("g2_early"),
                         probes.at("g3_early"), probes.at("g3_near"), 0, 0, {}});
    }
    require(!fleet.empty() && fleet.size() <= 6 && cap > 0 && cap <= 46 &&
            fixed_period >= 1 && (fixed_model == 5 || fixed_model == 11), "invalid experiment bounds");
    const int port = spec.at("port");
    const auto calibration = f::Calibration::from_json(spec.at("calibration"));
    psairsim::Client state_rpc(host, port, 100);
    rpc::client pilot_rpc(host, port);
    pilot_rpc.set_timeout(100);
    const auto schedule = spec.value("recovery_schedule", Json::object());
    const auto booking = schedule.value("device_booking", Json::object());
    const auto loads = booking.value("window_loads", Json::array());
    const auto queued = schedule.value("queued_jobs", Json::array());
    const bool needs_long = booking.value("model", 11) == 6 || std::any_of(loads.begin(), loads.end(),
        [](const Json& load) { return load.at("model") == 6; }) || std::any_of(queued.begin(), queued.end(),
        [](const Json& load) { return load.at("model") == 6; });
    psdpu::LocalDpu dpu(pilot_models(needs_long));
    std::vector<f::Raw237> background_inputs, long_inputs;
    const auto checks = verify_models(dpu, package, background_inputs, needs_long ? &long_inputs : nullptr);
    std::cout << Json{{"ready", true}, {"goldens", checks}, {"joint_queue_version",1},
                      {"state_correction_version",2}}.dump() << std::endl;
    std::string start;
    require(bool(std::getline(std::cin, start)) && start == "GO", "start signal missing");
    if (spec.count("recovery_schedule"))
        return run_recovery_schedule(spec.at("recovery_schedule"), fleet, state_rpc, pilot_rpc, dpu,
                                     background_inputs, calibration, long_inputs);
    if (policy == "deadline_pair")
        return run_deadline_pair(spec, fleet, state_rpc, pilot_rpc, dpu, background_inputs, calibration);
    const auto origin = Clock::now() + std::chrono::milliseconds(450);
    std::mutex device;
    std::future<Json> background;
    if (background_period_us)
        background = std::async(std::launch::async, run_background, std::ref(dpu), std::ref(device),
                                std::cref(background_inputs), origin, background_period_us);
    Json requests = Json::array(), slots = Json::array();
    int attempts = 0;
    for (const int slot : spec.at("slots")) {
        const auto release = origin + std::chrono::milliseconds((slot-1)*slot_ms);
        std::this_thread::sleep_until(release);
        if (attempts == cap) break;
        const auto begin = Clock::now();
        Json decision = {{"slot",slot}, {"start_lateness_ms",std::chrono::duration<double,std::milli>(begin-release).count()}};
        try {
            const auto planned = table.find(std::to_string(slot));
            const std::string recipient = planned != table.end() ? planned->at("vehicle").get<std::string>() : "";
            Vehicle* selected = nullptr;
            auto best = std::make_tuple(std::numeric_limits<double>::infinity(), 0, std::string());
            Json candidates = Json::array();
            for (auto& v : fleet) {
                if (use_table && v.name != recipient) continue;
                v.sample = pilot_rpc.call("falconTraceClock").as<std::uint64_t>();
                v.state = state_rpc.get_state(v.name);
                const double end = window_end(v);
                const bool critical = std::isfinite(end);
                const int period = use_table ? planned->at("period_slots").get<int>()
                                             : (adapt_period ? (critical ? 1 : 4) : fixed_period);
                const bool eligible = (!probe || &v == &fleet.front()) &&
                    (!v.last_slot || slot-v.last_slot >= period) && v.state.position[0] < 9.95;
                candidates.push_back({{"vehicle",v.name}, {"x_m",v.state.position[0]}, {"T_ms",period*slot_ms},
                                      {"critical",critical}, {"eligible",eligible}});
                if (!eligible) continue;
                const auto key = std::make_tuple(adapt_order ? (end-v.state.position[0])/std::max(.2,v.state.velocity[0])
                                                          : std::numeric_limits<double>::infinity(),
                                                 v.last_slot, v.name);
                if (!selected || key < best) { selected = &v; best = key; }
            }
            decision["candidates"] = candidates;
            const auto selected_at = Clock::now();
            decision["sample_and_select_ms"] = duration_ms(begin);
            if (selected) {
                auto& v = *selected;
                const bool critical = std::isfinite(window_end(v));
                const int model = use_table ? planned->at("model").get<int>()
                                            : (adapt_model ? (critical ? 11 : 5) : fixed_model);
                v.last_slot = slot;
                ++attempts;
                Json row = {{"slot",slot}, {"sample_ns",v.sample}, {"vehicle",v.name}, {"model_id",model},
                            {"critical",critical}, {"x_m",v.state.position[0]}, {"status","error"}, {"accepted",false}};
                try {
                    f::State state;
                    state.position=v.state.position; state.velocity=v.state.velocity;
                    state.quaternion=v.state.orientation_wxyz;
                    state.acceleration=v.state.acceleration; state.angular_velocity=v.state.angular_velocity;
                    auto input = make_input(state, v.amplitude);
                    row["encode_ms"] = duration_ms(selected_at);
                    const auto queued_at = Clock::now();
                    row["device_requested_us"] = clock_us(queued_at);
                    std::unique_lock<std::mutex> lock(device);
                    const auto lock_at = Clock::now();
                    row["device_acquired_us"] = clock_us(lock_at);
                    row["device_wait_ms"] = std::chrono::duration<double,std::milli>(lock_at-queued_at).count();
                    const auto result = dpu.infer(model,input);
                    lock.unlock();
                    row["dpu_run_start_us"] = result.run_start_us;
                    row["dpu_run_end_us"] = result.run_end_us;
                    row["dpu_run_us"] = result.run_end_us-result.run_start_us;
                    row["board_service_us"] = result.end_us-result.start_us;
                    row["dpu_status"] = result.status;
                    if (result.status == 0 && !result.saturation) {
                        f::Control control;
                        std::copy(result.output.begin(), result.output.end(), control.begin());
                        const auto wire = f::native_rpc_command(f::prepare_live_command(control, calibration));
                        const auto submit_at = Clock::now();
                        // AirSim validates its own sample stamp at submission and adoption.
                        if (submit_at < release + std::chrono::milliseconds(max_age_ms)) {
                            row["accepted"] = pilot_rpc.call("falconPilotRates", v.name, std::uint64_t(slot), v.sample,
                                                             wire.roll_rate, wire.pitch_rate, wire.yaw_rate, wire.throttle).as<bool>();
                            row["status"] = row.at("accepted").get<bool>() ? "submitted" : "rejected_at_airsim";
                            row["submit_rpc_ms"] = duration_ms(submit_at);
                        } else {
                            row["status"] = "expired_before_submit";
                        }
                    } else {
                        row["status"] = "inference_rejected";
                    }
                } catch (const std::exception& e) { row["error"] = e.what(); }
                row["release_to_return_ms"] = duration_ms(release);
                requests.push_back(std::move(row));
            }
        } catch (const std::exception& e) { decision["error"] = e.what(); }
        decision["elapsed_ms"] = duration_ms(begin);
        slots.push_back(std::move(decision));
    }
    Json report = {{"requests", std::move(requests)}, {"slots", std::move(slots)}};
    if (background.valid()) report["background"] = background.get();
    return report;
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--encode") {
            Json input;
            std::cin >> input;
            auto state = f::State::from_json(input.at("state"));
            std::cout << Json(make_input(state, input.at("amplitude"))).dump() << '\n';
            return 0;
        }
        require(argc == 3, "usage: ps_onboard WINDOWS_HOST MODEL_PACKAGE");
        std::string line;
        require(bool(std::getline(std::cin, line)), "trial spec missing");
        std::cout << run(Json::parse(line), argv[1], argv[2]).dump() << std::endl;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
