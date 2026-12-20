"""Build a source-checked tracing patch for a private Blocks copy (no build by default)."""
import argparse
import difflib
import hashlib
import json
import shutil
from pathlib import Path

RESULTS = Path("controller_architecture_study/results")
SOURCE = RESULTS / "central_speed_ac_20261210_001/Blocks_speed"
DEST = RESULTS / "central_48_parallel_20261219_001/segment"
PREFIX = "Plugins/AirSim/Source/"
INC = PREFIX + "AirLib/include/"
DLL = "Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll"
EXPECTED_DLL = "d4712d388a7725e6f6e77013f499e942d706f10bf7efbdbb12f9151fab30d7a9"
HEADER = INC + "common/parallel48_segment_trace.hpp"
PRIVATE_MARKER = ".parallel48_segment_source.json"
PROJECT_DIRS = ("Config", "Content", "Source", "Plugins/AirSim/Content", "Plugins/AirSim/Source")
PROJECT_FILES = ("Blocks.uproject", "Plugins/AirSim/AirSim.uplugin")

# No changes to class layouts, virtual tables, simulation clocks or controller values.
TRACE = r"""#pragma once
#include "common/tagged_trace.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace parallel48_trace {
using U = std::uint64_t;
constexpr std::size_t capacity=750000; // 3 quadrotors, 38s at nominal 3ms, plus headroom
constexpr std::size_t chunk_limit=4096;
struct Row {
    U frame, wall_ns, body, sensor, id, previous, sample_ns, expires_ns;
    const char* stage;
    unsigned rotor;
    std::array<double,8> values;
};
struct Buffer {
    std::mutex mutex;
    std::vector<Row> rows;
    std::atomic<bool> enabled{false};
    U lost=0, origin=0, delay_id=0, delay_sensor=0, last_defer_frame=0;
    unsigned delay_remaining=0;
};
inline Buffer& buffer() { static Buffer b; return b; }
inline std::atomic<U>& sequence() { static std::atomic<U> s{0}; return s; }
inline U& frame() { static thread_local U f=0; return f; }
inline U& body() { static thread_local U b=0; return b; }
inline U ptr(const void* p) { return reinterpret_cast<std::uintptr_t>(p); }
struct BodyScope {
    U old;
    explicit BodyScope(const void* p) : old(body()) { body()=ptr(p); }
    ~BodyScope() { body()=old; }
    BodyScope(const BodyScope&)=delete;
    BodyScope& operator=(const BodyScope&)=delete;
};
inline bool active() { return buffer().enabled.load(std::memory_order_relaxed); }
inline void begin(U origin) {
    auto& b=buffer();
    std::lock_guard<std::mutex> lock(b.mutex);
    if (b.enabled) throw std::runtime_error("trace already active");
    b.rows.clear(); b.rows.reserve(capacity); b.lost=0; b.origin=origin;
    b.delay_id=0; b.delay_sensor=0; b.delay_remaining=0; b.last_defer_frame=0;
    b.enabled=true;
}
inline void set_origin(U origin) {
    auto& b=buffer();
    std::lock_guard<std::mutex> lock(b.mutex);
    if (!b.enabled || !origin || (b.origin && b.origin!=origin))
        throw std::runtime_error("trace origin mismatch");
    b.origin=origin;
}
inline void add(const char* stage, U sensor=0, U id=0, U prev=0, U sample=0,
                U expires=0, unsigned rotor=0, std::initializer_list<double> values={}) {
    if (!active()) return;
    const auto wall=falcon_trace::now_ns();
    auto& b=buffer();
    std::lock_guard<std::mutex> lock(b.mutex);
    if (!b.enabled) return;
    if (b.rows.size()>=capacity || values.size()>8) { ++b.lost; return; }
    Row r{frame(),wall,body(),sensor,id,prev,sample,expires,stage,rotor,{}};
    std::copy(values.begin(),values.end(),r.values.begin());
    b.rows.push_back(r);
}
inline void delay(U sensor, U id, unsigned steps) {
    auto& b=buffer();
    std::lock_guard<std::mutex> lock(b.mutex);
    if (!b.enabled || !sensor || !id || steps>2 || b.delay_id)
        throw std::runtime_error("one diagnostic command; only 0-2 steps");
    b.delay_sensor=sensor; b.delay_id=id; b.delay_remaining=steps;
}
inline bool defer(U sensor, U id) {
    if (!active() || !id || !frame() || !body()) return false;
    auto& b=buffer();
    std::lock_guard<std::mutex> lock(b.mutex);
    if (!b.enabled || id!=b.delay_id || sensor!=b.delay_sensor) return false;
    if (b.last_defer_frame==frame()) return true;
    if (!b.delay_remaining) return false;
    --b.delay_remaining;
    b.last_defer_frame=frame();
    return true;
}
// The executor may be restarted; the counter never depends on a thread's lifetime.
// RPC and rendering threads have frame=0. A failed World::update has no end marker.
struct WorldScope {
    explicit WorldScope(U sim_ns) {
        frame()=sequence().fetch_add(1,std::memory_order_relaxed)+1;
        body()=0;
        add("world_step",0,0,0,sim_ns);
    }
    void complete() { add("world_step_end"); }
    ~WorldScope() { body()=0; frame()=0; }
    WorldScope(const WorldScope&)=delete;
    WorldScope& operator=(const WorldScope&)=delete;
};
inline std::vector<U> stop() {
    auto& b=buffer();
    std::lock_guard<std::mutex> lock(b.mutex);
    b.enabled=false;
    return {b.origin,b.lost,static_cast<U>(b.rows.size()),capacity,
            b.delay_id,b.delay_remaining,static_cast<U>(sizeof(Row))};
}
inline std::string read_chunk(U offset, U count) {
    auto& b=buffer();
    std::lock_guard<std::mutex> lock(b.mutex);
    if (b.enabled || offset>b.rows.size() || !count || count>chunk_limit ||
        count>b.rows.size()-offset) throw std::runtime_error("invalid stopped trace range");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision((std::numeric_limits<double>::max_digits10));
    for (U i=offset;i<offset+count;++i) {
        const auto& r=b.rows[static_cast<std::size_t>(i)];
        out<<r.frame<<','<<r.wall_ns<<','<<r.body<<','<<r.sensor<<','<<r.id<<','<<r.previous
           <<','<<r.sample_ns<<','<<r.expires_ns<<','<<r.stage<<','<<r.rotor;
        for(double x:r.values) out<<','<<x;
        out<<'\n';
    }
    return out.str();
}
}"""

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def changes(source):
    files = {}
    def edit(rel, old, new):
        path = source / rel
        data = files.get(rel, path.read_text(encoding="utf-8"))
        if data.count(old) != 1:
            raise ValueError(f"source anchor not unique: {rel}: {old}")
        files[rel] = data.replace(old, new)
    def inc(rel, anchor):
        edit(rel, anchor, anchor + '\n#include "common/parallel48_segment_trace.hpp"')
    world = INC+"physics/World.hpp"
    inc(world, '#include "common/ClockFactory.hpp"')
    edit(world, "            ClockFactory::get()->step();", "            const auto sim_ns=ClockFactory::get()->step();\n            parallel48_trace::WorldScope trace_world(sim_ns);")
    edit(world, "                physics_engine_->update();", "                physics_engine_->update();\n            trace_world.complete();")
    edit(world, "            UpdatableContainer::resetImplementation();", "            parallel48_trace::add(\"world_reset\");\n            UpdatableContainer::resetImplementation();")
    edit(world, "                physics_engine_->clear();\n            UpdatableContainer::clear();", "                physics_engine_->clear();\n            parallel48_trace::add(\"world_clear\");\n            UpdatableContainer::clear();")
    edit(world, "            UpdatableContainer::insert(member);", """            if (parallel48_trace::active() && member->getPhysicsBody()!=nullptr) {
                parallel48_trace::BodyScope trace_body(static_cast<PhysicsBody*>(member->getPhysicsBody()));
                parallel48_trace::add("body_insert");
            }
            UpdatableContainer::insert(member);""")
    edit(world, "            UpdatableContainer::erase_remove(member);", """            if (parallel48_trace::active() && member->getPhysicsBody()!=nullptr) {
                parallel48_trace::BodyScope trace_body(static_cast<PhysicsBody*>(member->getPhysicsBody()));
                parallel48_trace::add("body_remove");
            }
            UpdatableContainer::erase_remove(member);""")
    rotor = INC+"vehicles/multirotor/RotorActuator.hpp"
    inc(rotor, '#include "RotorParams.hpp"')
    edit(rotor, "            control_signal_filter_.setInput(Utils::clip(control_signal, 0.0f, 1.0f));",
         """            control_signal_filter_.setInput(Utils::clip(control_signal, 0.0f, 1.0f));
            parallel48_trace::add("rotor_input",0,0,0,0,0,id_,{control_signal_filter_.getInput()});""")
    edit(rotor, "            PhysicsBodyVertex::update();",
         """            PhysicsBodyVertex::update();
            if (parallel48_trace::active()) {
                const auto w=PhysicsBodyVertex::getWrench();
                parallel48_trace::add("rotor_wrench",0,0,0,0,0,id_,
                    {output_.control_signal_filtered,output_.thrust,w.force.x(),w.force.y(),w.force.z(),
                     w.torque.x(),w.torque.y(),w.torque.z()});
            }""")
    edit(rotor, "            control_signal_filter_.update();",
         """            const auto trace_before=control_signal_filter_.getOutput();
            control_signal_filter_.update();
            parallel48_trace::add("rotor_filter",0,0,0,0,0,id_,
                {output_.control_signal_input,trace_before,control_signal_filter_.getOutput(),
                 output_.control_signal_filtered,output_.thrust});""")
    body = INC+"vehicles/multirotor/MultiRotorPhysicsBody.hpp"
    inc(body, '#include "physics/PhysicsBody.hpp"')
    edit(body, "            PhysicsBody::update();",
         "            parallel48_trace::BodyScope trace_body(static_cast<PhysicsBody*>(this));\n            PhysicsBody::update();")
    edit(body, "            PhysicsBody::resetImplementation();",
         "            parallel48_trace::BodyScope trace_body(static_cast<PhysicsBody*>(this));\n            parallel48_trace::add(\"body_reset\");\n            PhysicsBody::resetImplementation();")
    edit(body, "            updateSensors(*params_, getKinematics(), getEnvironment());",
         "            parallel48_trace::BodyScope trace_body(static_cast<PhysicsBody*>(this));\n            updateSensors(*params_, getKinematics(), getEnvironment());")
    engine = INC+"physics/FastPhysicsEngine.hpp"
    edit(engine, "            body.lock();",
         """            body.lock();
            parallel48_trace::BodyScope trace_body(&body);""")
    # The include is explicit rather than relying on World include order.
    edit(engine, "            body.setWrench(next_wrench);",
         """            parallel48_trace::add("integration",0,0,0,0,0,0,
                {dt,next_wrench.force.x(),next_wrench.force.y(),next_wrench.force.z(),
                 next_wrench.torque.x(),next_wrench.torque.y(),next_wrench.torque.z(),double(body.isGrounded() || collision_info.has_collided)});
            body.setWrench(next_wrench);""")
    # Also distinguish free-flight integration from collision-ground override.
    edit(engine, "            getNextKinematicsNoCollision(dt, body, current, next, next_wrench, wind_);",
         """            getNextKinematicsNoCollision(dt, body, current, next, next_wrench, wind_);
            parallel48_trace::add("free_integration",0,0,0,0,0,0,
                {dt,next_wrench.force.x(),next_wrench.force.y(),next_wrench.force.z(),
                 next_wrench.torque.x(),next_wrench.torque.y(),next_wrench.torque.z(),double(body.isGrounded())});""")
    inc(engine, next(line for line in files[engine].splitlines() if line.startswith("#define ")))
    tele = INC+"common/falcon_features/feature_telemetry.hpp"
    inc(tele, '#include "features.hpp"')
    edit(tele, "        if (accepted) pending_=command;",
         """        if (accepted) pending_=command;
        parallel48_trace::add(accepted?"queued":"rejected",parallel48_trace::ptr(this),
            command.id,command.previous,sample_ns_,command.expires,0,{});
        if (accepted) parallel48_trace::add("receive_stamp",parallel48_trace::ptr(this),
            command.id,command.previous,now,command.expires);""")
    # Capture original RPC receipt even when rejected before the mutex.
    edit(tele, "        if (!command.id || command.id<=command.previous || now>=command.expires ||",
         """        parallel48_trace::add("rpc_receive",parallel48_trace::ptr(this),
            command.id,command.previous,now,command.expires);
        if (!command.id || command.id<=command.previous || now>=command.expires ||""")
    edit(tele,"        const auto command=pending_;","""        const auto command=pending_;
        parallel48_trace::add("take_poll",parallel48_trace::ptr(this),
            command.id,command.previous,now,command.expires);
        if (now<command.expires && parallel48_trace::defer(parallel48_trace::ptr(this),command.id)) {
            parallel48_trace::add("diagnostic_defer",parallel48_trace::ptr(this),command.id);
            return Command{};
        }""")
    edit(tele,"        return now<command.expires ? command : Command{};",
         """        if (command.id) parallel48_trace::add(
            now<command.expires?"take_remove":"expired_remove",parallel48_trace::ptr(this),
            command.id,command.previous,now,command.expires);
        return now<command.expires ? command : Command{};""")
    edit(tele,"        state_=state;","""        parallel48_trace::add("sample",parallel48_trace::ptr(this),adopted,0,sample_ns);
        state_=state;""")
    api = INC+"vehicles/multirotor/firmwares/simple_flight/SimpleFlightApi.hpp"
    edit(api,"                    params_.api_goal_timeout=250;","""                    parallel48_trace::add("goal_written",parallel48_trace::ptr(feature_sensor_.get()),
                        incoming.id,incoming.previous,0,incoming.expires,0,{u[0],u[1],u[2],u[3]});
                    params_.api_goal_timeout=250;""")
    edit(api,"                        feature_sensor_->mark_adopted(incoming.id,ended);","""                        feature_sensor_->mark_adopted(incoming.id,ended);
                        parallel48_trace::add("adopt",parallel48_trace::ptr(feature_sensor_.get()),
                            incoming.id,incoming.previous,ended,incoming.expires);""")
    edit(api,"                applied_id_=0; adopted_ns_=0; feature_sensor_->invalidate(); return;",
         """                applied_id_=0; adopted_ns_=0; feature_sensor_->invalidate();
                parallel48_trace::add("control_invalid",parallel48_trace::ptr(feature_sensor_.get()));
                return;""")
    server = PREFIX+"Vehicles/Multirotor/tagged_multirotor_server.hpp"
    edit(server, '        rpc_server->bind("falconTraceClock", [] { return now_ns(); });',
         '''        rpc_server->bind("falconTraceClock", [] { return now_ns(); });
        rpc_server->bind("parallel48TraceBegin", [](uint64_t origin) { parallel48_trace::begin(origin); return true; });
        rpc_server->bind("parallel48TraceOrigin", [](uint64_t origin) { parallel48_trace::set_origin(origin); return true; });
        rpc_server->bind("parallel48TraceStop", [] { return parallel48_trace::stop(); });
        rpc_server->bind("parallel48TraceRead", [](uint64_t offset, uint64_t count) { return parallel48_trace::read_chunk(offset,count); });
        rpc_server->bind("parallel48TraceDelay", [](const std::string& name, uint64_t id, unsigned steps) {
            parallel48_trace::delay(parallel48_trace::ptr(falcon_telemetry::sensor(name).get()),id,steps);
            return true;
        });
        rpc_server->bind("parallel48TraceSensor", [](const std::string& name) {
            return parallel48_trace::ptr(falcon_telemetry::sensor(name).get());
        });''')
    files[HEADER] = TRACE + "\n"
    return files

def patch(source, files):
    lines=[]
    for name,new in sorted(files.items()):
        path=source/name
        old=path.read_text(encoding="utf-8").splitlines(True) if path.exists() else []
        lines.extend(difflib.unified_diff(old,new.splitlines(True),fromfile="a/"+name if old else "/dev/null",tofile="b/"+name))
    return "".join(lines)

def manifest_for(source, files):
    return {n: {"before": sha(source/n) if (source/n).exists() else None,
                "after": hashlib.sha256(v.encode()).hexdigest()} for n,v in files.items()}

def prepare(source, target, files, manifest):
    """Populate project inputs once; only update our previously verified patch files.

    Generated build directories and dependency .lib files inside Source have different
    purposes. Preserve the latter; leave any subsequently built DLL untouched.
    """
    source, target = source.resolve(), target.resolve()
    if target==source or source in target.parents or target in source.parents:
        raise ValueError("private target must be separate from the baseline")
    marker=target/PRIVATE_MARKER
    if target.exists():
        if not marker.is_file():
            raise FileExistsError(f"unowned private directory: {target}")
        old=json.loads(marker.read_text(encoding="utf-8"))
        if old["source"]!=str(source) or old["dll"]!=EXPECTED_DLL or old["state"]!="ready":
            raise ValueError("private copy does not have the expected completed source identity")
        if set(old["files"])-set(manifest):
            raise ValueError("patch removed a previously managed file; use a fresh private copy")
        for n,v in manifest.items():
            permitted={v["before"],v["after"]}
            if n in old["files"]: permitted.add(old["files"][n]["after"])
            actual=sha(target/n) if (target/n).is_file() else None
            if actual not in permitted:
                raise ValueError(f"local source change in private copy: {n}")
        for n in (*PROJECT_DIRS,*PROJECT_FILES):
            if not (target/n).exists(): raise FileNotFoundError(target/n)
    else:
        target.mkdir()
        marker.write_text(json.dumps({"source":str(source),"dll":EXPECTED_DLL,"state":"copying"}))
        for n in PROJECT_DIRS:
            shutil.copytree(source/n,target/n)
        for n in PROJECT_FILES:
            (target/n).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source/n,target/n)
    for n,v in files.items():
        path=target/n
        if not path.is_file() or sha(path)!=manifest[n]["after"]:
            path.write_bytes(v.encode())
    state={"source":str(source),"dll":EXPECTED_DLL,"state":"ready","files":manifest,
           "build_command": build_command(target)}
    if (target/DLL).is_file():
        state["existing_private_dll_sha256"]=sha(target/DLL)
        state["existing_private_dll_rebuild_required"]=True
    marker.write_text(json.dumps(state,indent=2),encoding="utf-8")
    return state

def build_command(target):
    return ['E:/epicGamesStrg/UE_4.27/Engine/Build/BatchFiles/Build.bat',
            'BlocksEditor','Win64','Development',str((target/'Blocks.uproject').resolve()),
            '-WaitMutex','-MaxParallelActions=1']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--target",type=Path,default=DEST/"Blocks_trace")
    args=p.parse_args()
    if sha(SOURCE/DLL)!=EXPECTED_DLL: raise ValueError("source baseline DLL mismatch")
    DEST.mkdir(parents=True,exist_ok=True)
    files=changes(SOURCE)
    generated=patch(SOURCE,files)
    checked=Path(__file__).with_suffix(".patch")
    if checked.read_text(encoding="utf-8")!=generated:
        raise ValueError("checked-in patch differs from verified source")
    manifest=manifest_for(SOURCE,files)
    (DEST/"source_manifest.json").write_text(json.dumps({"dll":EXPECTED_DLL,"files":manifest},indent=2))
    if args.prepare:
        print(json.dumps(prepare(SOURCE,args.target,files,manifest),indent=2))
    else:
        print(json.dumps({"source_verified":True,"build_command":build_command(args.target)},indent=2))

if __name__=="__main__":
    main()
