"""Create an isolated Blocks copy with per-aircraft, tagged RAW237 telemetry."""

import argparse
import json
from pathlib import Path
import shutil

from .prepare_blocks import prepare, replace_once


def build(blocks, output, settings, port, listen='127.0.0.1'):
    prepare(blocks, output, settings, port)
    plugin = output / 'Plugins/AirSim/Source'
    lib = plugin / 'AirLib/include'
    src = Path(__file__).resolve().parent
    frozen = src.parent / 'ps_board_source/20261117_executor_trace/features'
    # Use the same encoder as the PS. Resolve its external json.hpp against
    # AirLib's bundled nlohmann header in this generated copy.
    dest = lib / 'common/falcon_features'
    dest.mkdir()
    header = (frozen / 'features.hpp').read_text(encoding='utf-8')
    (dest / 'features.hpp').write_text(replace_once(header, '"json.hpp"',
        '"common/common_utils/json.hpp"'), encoding='utf-8')
    source = (frozen / 'features.cpp').read_text(encoding='utf-8')
    (plugin / 'FalconFeatures.cpp').write_text(replace_once(source, '"features.hpp"',
        '"common/falcon_features/features.hpp"'), encoding='utf-8')
    shutil.copyfile(src / 'feature_telemetry.hpp', dest / 'feature_telemetry.hpp')

    api = lib / 'vehicles/multirotor/firmwares/simple_flight/SimpleFlightApi.hpp'
    s = api.read_text(encoding='utf-8')
    s = replace_once(s, '#include "common/tagged_trace.hpp"',
                     '#include "common/tagged_trace.hpp"\n#include "common/falcon_features/feature_telemetry.hpp"')
    s = replace_once(s, ': vehicle_params_(vehicle_params)',
                     ': feature_sensor_(falcon_telemetry::sensor(vehicle_setting->vehicle_name,true)), vehicle_params_(vehicle_params)')
    s = replace_once(s, '            readSettings(*vehicle_setting);',
                     '            readSettings(*vehicle_setting);\n            stock_goal_timeout_=params_.api_goal_timeout;')
    # All three lifecycle hooks in prepare_blocks clear pending goals.
    for signature in ('virtual void resetImplementation() override',
                      'virtual void enableApiControl(bool is_enabled) override',
                      'virtual bool armDisarm(bool arm) override'):
        anchor = signature + '\n        {\n            std::lock_guard<std::mutex> lock(trace_goal_mutex_);'
        s = replace_once(s, anchor, anchor+'\n            params_.api_goal_timeout=stock_goal_timeout_;'
                         '\n            applied_id_=0; adopted_ns_=0; feature_sensor_->invalidate();')
    s = replace_once(s, '            trace_pending_ = id;',
        '            applied_id_=0; adopted_ns_=0; feature_sensor_->invalidate();\n            trace_pending_ = id;')
    s = replace_once(s, '            if (trace_pending_ == 0) {', '''            const auto incoming=feature_sensor_->take(falcon_trace::now_ns());
            if (incoming.id && incoming.previous==applied_id_ && trace_pending_==0 &&
                firmware_->offboardApi().hasApiControl()) {
                // Execute the one received setpoint on this vehicle's own tick.
                // All four setpoint values come from the remote DPU.
                using Kind=simple_flight::GoalModeType;
                const simple_flight::GoalMode mode(Kind::AngleRate,Kind::AngleRate,Kind::AngleRate,Kind::Passthrough);
                const auto& u=incoming.rates;
                const simple_flight::Axis4r goal(u[0],u[1],u[2],u[3]);
                std::string message;
                if (falcon_trace::now_ns()<incoming.expires &&
                    firmware_->offboardApi().setGoalAndMode(&goal,&mode,message)) {
                    // Dedicated pilot uses a 180 ms update period and a 240 ms
                    // PS hold cap. Keep the simulator watchdog just beyond it.
                    params_.api_goal_timeout=250;
                    firmware_->update();
                    const auto ended=falcon_trace::now_ns();
                    if (firmware_->offboardApi().getGoalValue().equals4(goal) &&
                        firmware_->offboardApi().getGoalMode().equals4(mode)) {
                        applied_id_=incoming.id;
                        adopted_ns_=ended;
                        trace_goal_=goal;
                        trace_mode_=mode;
                    }
                    sampleApplied();
                    return;
                }
            }
            if (trace_pending_ == 0) {''')
    s = replace_once(s, '                firmware_->update();\n                return;',
        '                firmware_->update();\n                sampleApplied();\n                return;')
    s = replace_once(s, '                falcon_trace::mark_firmware(trace_pending_, started, ended);',
        '''            {
                applied_id_ = trace_pending_;
                adopted_ns_ = ended;
                falcon_trace::mark_firmware(trace_pending_, started, ended);
            }
            sampleApplied();''')
    s = replace_once(s, '        std::mutex trace_goal_mutex_;', '''        std::shared_ptr<falcon_telemetry::Sensor> feature_sensor_;
        uint64_t applied_id_=0, adopted_ns_=0;
        uint64_t stock_goal_timeout_=60;
        void sampleApplied() {
            auto& offboard=firmware_->offboardApi();
            if (!offboard.hasApiControl() || (applied_id_ &&
                (!offboard.getGoalValue().equals4(trace_goal_) || !offboard.getGoalMode().equals4(trace_mode_)))) {
                applied_id_=0; adopted_ns_=0; feature_sensor_->invalidate(); return;
            }
            const auto sample=falcon_trace::now_ns();
            const auto k=getKinematicsEstimated();
            const auto vec=[](const Vector3r& v)->psfeatures::Vec3 { return {{v.x(),v.y(),v.z()}}; };
            psfeatures::State state;
            state.position=vec(k.pose.position); state.velocity=vec(k.twist.linear);
            state.angular_velocity=vec(k.twist.angular); state.acceleration=vec(k.accelerations.linear);
            const auto& q=k.pose.orientation;
            state.quaternion={{q.w(),q.x(),q.y(),q.z()}};
            state.timestamp_ns=clock()->nowNanos();
            feature_sensor_->capture(state,sample,applied_id_,adopted_ns_);
        }
        std::mutex trace_goal_mutex_;''')
    api.write_text(s, encoding='utf-8')
    server = plugin / 'Vehicles/Multirotor/tagged_multirotor_server.hpp'
    s = server.read_text(encoding='utf-8')
    s = replace_once(s, '#include "common/tagged_trace.hpp"',
                     '#include "common/tagged_trace.hpp"\n#include "common/falcon_features/feature_telemetry.hpp"')
    anchor = '        rpc_server->bind("falconTraceClock", [] { return now_ns(); });'
    s = replace_once(s, anchor, anchor+'''
        rpc_server->bind("falconFeatureRoute", [](const std::string& name, const std::string& layout,
                                                      uint64_t origin, double ref) {
            falcon_telemetry::sensor(name)->configure(layout,origin,ref);
            return true;
        });
        rpc_server->bind("falconFeatureRead", [](const std::string& name) {
            return falcon_telemetry::sensor(name)->packet(name);
        });
        rpc_server->bind("falconFeatureInitialize", [](const std::string& name, const std::string& layout,
                                                            uint64_t origin, double ref) {
            falcon_telemetry::sensor(name)->configure(layout,origin,ref,true);
            return true;
        });
        rpc_server->bind("falconFeatureCommand", [](const std::string& name, uint64_t id, uint64_t previous,
                                                         uint64_t expires, float wx, float wy, float wz, float throttle) {
            return falcon_telemetry::sensor(name)->put({id,previous,expires,{{wx,wy,wz,throttle}}}, now_ns());
        });''')
    server.write_text(s, encoding='utf-8')
    path = output / 'diagnostic_settings.json'
    config = json.loads(path.read_text(encoding='utf-8'))
    config['LocalHostIp'] = listen
    path.write_text(json.dumps(config,indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--blocks', type=Path, required=True)
    p.add_argument('--settings', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=41593)
    p.add_argument('--listen', default='127.0.0.1', help='Windows interface reachable by the PS')
    args = p.parse_args()
    build(args.blocks, args.output, args.settings, args.port, args.listen)
