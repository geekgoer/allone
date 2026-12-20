"""Postflight trace collection helpers and conservative provenance reconstruction."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


HEADER="frame,wall_ns,body,sensor,id,previous,sample_ns,expires_ns,stage,rotor,v0,v1,v2,v3,v4,v5,v6,v7"
CHUNK=4096

def begin(client, origin_ns, vehicles, delay_wire_id=None, delay_steps=0, delay_vehicle=None):
    """Call while paused before GO; origin=0 is allowed until the handshake."""
    vehicles=list(vehicles)
    if not 1<=len(vehicles)<=3 or len(set(vehicles))!=len(vehicles):
        raise ValueError("trace capacity is for one to three distinct aircraft")
    if not 0<=delay_steps<=2 or (delay_wire_id is None and delay_steps):
        raise ValueError("a delay needs exactly one command, with 0–2 steps")
    if delay_wire_id is not None:
        delay_vehicle=delay_vehicle or (vehicles[0] if len(vehicles)==1 else None)
        if delay_vehicle not in vehicles or not 0<int(delay_wire_id)<2**53:
            raise ValueError("invalid diagnostic vehicle or wire ID")
    rpc=client.client if hasattr(client,"client") else client
    sensors={str(rpc.call("parallel48TraceSensor",v)):v for v in vehicles}
    if len(sensors)!=len(vehicles) or "0" in sensors:
        raise ValueError("ambiguous trace sensor identity")
    rpc.call("parallel48TraceBegin",int(origin_ns))
    if delay_wire_id is not None:
        try:
            rpc.call("parallel48TraceDelay",delay_vehicle,int(delay_wire_id),int(delay_steps))
        except Exception:
            rpc.call("parallel48TraceStop")
            raise
    return sensors


def begin_route(client, cfg, vehicles, delay_vehicle=None, delay_tag=None, delay_steps=0):
    """Validate PS tag=table index+1 and use the trial's actual wire namespace."""
    wire=None
    if delay_tag is not None:
        if not 1<=delay_tag<=len(cfg["jobs"]):
            raise ValueError("delay tag outside frozen calendar")
        if cfg["jobs"][delay_tag-1]["vehicle"]!=delay_vehicle:
            raise ValueError("diagnostic target differs from the frozen job owner")
        base=cfg.get("trial_command_base",0)
        if not base:
            raise ValueError("delay diagnosis requires an isolated nonzero command base")
        wire=base+delay_tag
    return begin(client,0,vehicles,wire,delay_steps,delay_vehicle)


def finish(client, sensors, path, origin_ns=None):
    """After simPause(True), stop once and fetch immutable chunks; no flight-time RPC."""
    rpc=client.client if hasattr(client,"client") else client
    path=Path(path)
    if path.exists() or path.with_suffix(".sensors.json").exists():
        raise FileExistsError(path)
    origin_error=None
    if origin_ns:
        try:
            rpc.call("parallel48TraceOrigin",int(origin_ns))
        except Exception as exc:
            origin_error=exc
    origin,lost,count,capacity,delay_id,remaining,row_bytes=rpc.call("parallel48TraceStop")
    with path.with_suffix(".sensors.json").open("x",encoding="utf-8") as f:
        json.dump(sensors,f,indent=2)
    with path.open("x",encoding="utf-8") as f:
        f.write(f"origin_ns,{origin},lost,{lost},count,{count},capacity,{capacity},"
                f"delay_id,{delay_id},delay_remaining,{remaining},row_bytes,{row_bytes}\n")
        f.write(HEADER+"\n")
        for start in range(0,count,CHUNK):
            size=min(CHUNK,count-start)
            chunk=rpc.call("parallel48TraceRead",start,size)
            if not isinstance(chunk,str) or chunk.count("\n")!=size:
                raise ValueError(f"trace chunk incomplete at {start}")
            f.write(chunk)
    if origin_error is not None:
        raise origin_error


def decode(path, sensors):
    """Version provenance from actual stage order. Numerical deltas are temporal,
    not differences against a counterfactual trajectory. Missing values are None.
    """
    commands={}
    states=defaultdict(dict)
    current={}
    frames=[]
    ended=[]
    lifecycle=[]
    sensor_bodies=defaultdict(set)
    body_sensors=defaultdict(set)
    row_count=0
    off_world_events=0
    with Path(path).open(encoding="utf-8") as f:
        meta=next(csv.reader([f.readline()]))
        if meta[0]!="origin_ns" or meta[2]!="lost": raise ValueError("trace header")
        origin, lost=int(meta[1]),int(meta[3])
        metadata=dict(zip(meta[::2],map(int,meta[1::2])))
        for row in csv.DictReader(f):
            row_count+=1
            stage=row["stage"]; frame=int(row["frame"]); body=int(row["body"])
            sensor=row["sensor"]; ident=int(row["id"]); rotor=int(row["rotor"])
            v=[float(row[f"v{i}"]) for i in range(8)]
            if not frame and stage in ("take_poll","take_remove","expired_remove","diagnostic_defer",
                    "goal_written","adopt","sample","control_invalid","rotor_input","rotor_filter",
                    "rotor_wrench","free_integration","integration"):
                off_world_events+=1
            if stage=="world_step":
                frames.append((frame,int(row["sample_ns"]),int(row["wall_ns"])))
            elif stage=="world_step_end":
                ended.append(frame)
            elif stage in ("body_insert","body_remove","body_reset","world_reset","world_clear"):
                lifecycle.append(dict(stage=stage,frame=frame,body=body))
                if body:
                    states.pop(body,None); current.pop(body,None)
                else:
                    states.clear(); current.clear()
            if frame and body and sensor in sensors:
                sensor_bodies[sensor].add(body)
                body_sensors[body].add(sensor)
            if ident and sensor!="0" and sensor in sensors and stage!="sample":
                key=(sensor,ident)
                cmd=commands.setdefault(key,dict(vehicle=sensors[sensor],id=ident,
                    previous=int(row["previous"]),received_ns=None,queued_ns=None,taken_frame=None,
                    taken_ns=None,adopted_frame=None,adopted_ns=None,goal=None,first_rotor_input_frame=None,
                    first_changed_input_frame=None,first_filter_read_frame=None,first_changed_filter_frame=None,
                    first_cache_frame=None,first_wrench_frame=None,first_integration_frame=None,
                    first_filter_changed_integrated_frame=None,deferred_frames=[],expired_frame=None))
                if stage=="rpc_receive": cmd["received_ns"]=int(row["sample_ns"])
                if stage=="queued": cmd["queued_ns"]=int(row["wall_ns"]); cmd["sample_ns"]=int(row["sample_ns"])
                if stage=="take_remove": cmd["taken_frame"]=frame; cmd["taken_ns"]=int(row["sample_ns"])
                if stage=="expired_remove": cmd["expired_frame"]=frame
                if stage=="diagnostic_defer" and frame not in cmd["deferred_frames"]:
                    cmd["deferred_frames"].append(frame)
                if stage=="goal_written": cmd["goal"]=v[:4]
                if stage=="adopt":
                    cmd["adopted_frame"]=frame;cmd["adopted_ns"]=int(row["sample_ns"])
                    current[body]=key
            if stage=="sample" and body:
                # A cleared applied ID invalidates attribution after watchdog/reset.
                current[body]=(sensor,ident) if (sensor,ident) in commands else None
            if stage=="control_invalid" and body: current[body]=None
            if not body or not frame: continue
            state=states[body].setdefault(rotor,{})
            def mark(key, field):
                if key in commands and commands[key][field] is None: commands[key][field]=frame
            if stage=="rotor_input":
                key=current.get(body)
                mark(key,"first_rotor_input_frame")
                if "input" in state and v[0]!=state["input"]: mark(key,"first_changed_input_frame")
                state.update(input=v[0],input_key=key)
            elif stage=="rotor_filter":
                # setOutput consumed previous filter output before first-order update.
                state["cache_key"]=state.get("filter_key")
                state["cache_changed_key"]=state.get("filter_changed_key")
                mark(state["cache_key"],"first_cache_frame")
                key=state.get("input_key")
                mark(key,"first_filter_read_frame")
                state["filter_key"]=key
                state["filter_changed_key"]=key if v[1]!=v[2] else None
                if v[1]!=v[2]: mark(key,"first_changed_filter_frame")
            elif stage=="rotor_wrench":
                state["wrench_key"]=state.get("cache_key")
                state["wrench_changed_key"]=state.get("cache_changed_key")
                mark(state["wrench_key"],"first_wrench_frame")
            elif stage=="integration" and v[0]>0 and not v[7]:
                for rs in states[body].values():
                    mark(rs.get("wrench_key"),"first_integration_frame")
                    mark(rs.get("wrench_changed_key"),"first_filter_changed_integrated_frame")
    for cmd in commands.values():
        if cmd["goal"] is None: cmd["status"]="not_adopted_or_missing"
        elif cmd["first_integration_frame"] is None: cmd["status"]="no_observed_integral_provenance"
        else: cmd["status"]="version_read_in_integration_chain"
    monotonic=len(frames)>1 and all(b[0]==a[0]+1 and b[1]>a[1] for a,b in zip(frames,frames[1:]))
    complete=ended==[r[0] for r in frames]
    count_matches=metadata.get("count")==row_count
    identity_ok=(set(sensor_bodies)==set(sensors) and
                 all(len(v)==1 for v in sensor_bodies.values()) and
                 all(len(v)==1 for v in body_sensors.values()))
    return dict(origin_ns=origin,lost=lost,world_frames=len(frames),metadata=metadata,
        actual_rows=row_count,complete_world_frames=complete,monotonic_world_frames=monotonic,
        lifecycle=lifecycle,body_identity_ok=identity_ok,off_world_events=off_world_events,
        wall_step_us=[(b[2]-a[2])/1000 for a,b in zip(frames,frames[1:])],
        commands=list(commands.values()),physical_comparison_allowed=bool(
            origin and lost==0 and count_matches and monotonic and complete and identity_ok and
            not lifecycle and not off_world_events))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    sensors=json.loads(a.trace.with_suffix(".sensors.json").read_text())
    with a.output.open("x",encoding="utf-8") as f: json.dump(decode(a.trace,sensors),f,indent=2)
