"""Recompute §4 from old raw records; all candidate times are PS-relative microseconds."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path("controller_architecture_study/results")
OLD = ROOT/"central_model_segment_3_20261219_001"
DEST = ROOT/"central_48_parallel_20261219_001/segment"

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def save(p, value):
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def arrival(ready, start, end):
    if ready <= start:
        return "already_ready"
    if ready <= end:
        return "during_api"
    return "after_api"

def phase_probability(gain, step=3000):
    return min(1,max(0,gain/step))

def take_crossing(gain, waited, step=3000):
    """Conditional nominal step estimate; neither phase nor propagation is measured."""
    return gain >= step-waited if gain>0 else False

def option(release, whole, front, tail, short, handoff=80, cap=1200):
    result=dict(whole=(whole,max(whole+handoff,release)+short),
                split=(front+tail,max(front+tail+handoff,release)+short))
    if release<=cap:
        s=max(0,release)+short
        result["oracle_capped_wait"]=(s+handoff+whole,s)
    if 0<release<=front:
        s=front+handoff+short
        result["yield"]=(s+handoff+tail,s)
    return result

def bounded_wait(release, whole, short, prediction, handoff=80, cap=1200):
    """Wait only when a previously recorded prediction is within cap."""
    if release<=0:
        return short+handoff+whole,short
    if prediction is None or not 0<prediction<=cap:
        return whole,max(whole+handoff,release)+short
    if release<=cap:
        return release+short+handoff+whole,release+short
    finish=cap+whole
    return finish,max(finish+handoff,release)+short


def replay(jobs, finish, costs, origin, overrides):
    """Offline EDF over the entire remaining observed stream; original versions preserved.
    Missing visibility or deadline is explicitly unknown. No substitution of actual ACKs.
    """
    pending=[]
    for j in jobs:
        if j.get("visible_ns") is None or j.get("cutoff_ns") is None or j.get("sample_server_ns") is None:
            return None
        model=j["model"]
        if model not in costs: return None
        due=min(j["cutoff_ns"],j["sample_server_ns"]-origin+36_000_000,j["release_ns"]+55_000_000)/1000-6000
        pending.append((j["visible_ns"]/1000,due,j["tag"],costs[model]))
    pending.sort()
    import heapq
    heap=[]
    margins={}
    n=0
    while heap or n<len(pending):
        if not heap: finish=max(finish,pending[n][0])
        while n<len(pending) and pending[n][0]<=finish:
            ready,due,tag,cost=pending[n]; n+=1
            heapq.heappush(heap,(due,tag,cost))
        due,tag,cost=heapq.heappop(heap)
        finish+=overrides.get(tag,cost)
        margins[tag]=due-finish
    return margins

def run(dest, reuse_fleet=False):
    dest.mkdir(parents=True,exist_ok=True)
    rows=read(OLD/"analysis/segment-development_opportunities.json")
    profile=read(OLD/"runtime/seven_profile.json")
    from .model_segment_trials import estimated_cut
    costs={int(k):v["service_us"]+80 for k,v in profile["costs"].items()}
    raw={}
    out=[]
    for row in rows:
        name=row["id"]
        if name not in raw: raw[name]=read(OLD/"segment-development"/name/"result.json")
        trial=raw[name]; lead=row["long_evidence"]; peer=row["short_evidence"]
        start=lead.get("dpu_start_ns"); visible=peer.get("visible_ns")
        if start is None or visible is None:
            out.append(dict(block=row["block"],source=name,missing=True)); continue
        rel=(visible-start)/1000
        front=row.get("front") or {}
        actual=arrival(visible,front["api_start_ns"],front["api_end_ns"]) if front else "not_started"
        following=[j for j in trial["requests"] if j["tag"] not in (lead["tag"],peer["tag"])
                   and j.get("dpu_start_ns",0)>=start]
        successors={j["tag"] for lane in row["later"].values() for j in lane}
        probe=row.get("probe") or {}
        prediction=(probe["predicted_ns"]-start)/1000 if probe.get("prediction") and probe.get("predicted_ns") is not None else None
        observed_guard=all(j.get("on_time") is True for lane in row["later"].values() for j in lane)
        old_short=row.get("short_risk") or {}
        old_long=row.get("long_risk") or {}
        old_urgent=bool(old_short.get("inside") and old_short.get("outward") and
                        abs(old_short.get("projected_ey_m",0))>=abs(old_long.get("projected_ey_m",0))+.03)
        entry=dict(source=name,block=row["block"],long=lead["tag"],short=peer["tag"],
                   observed_two_each_on_time=observed_guard,old_offline_urgent=old_urgent,
                   old_offline_frame_gate=False,prediction_relative_us=prediction,
                   phase_ms=row["phase_ms"],gap_ms=row["gap_ms"],actual_api=actual,original_arrival_class=row["arrival"],relative_us=rel,
                   actual_cut=row["cut"],actual_yield=row["actual_yield"],old_score=(row.get("check") or {}).get("benefit_us"),
                   opposite_trend=row["opposite_trend"],physical_frame=None,
                   nominal_prior_take_needed_us=3000-(peer["taken_relative_ns"]-peer["received_relative_ns"])/1000,
                   options={})
        for cut in (4,5):
            spec=estimated_cut(cut)
            choices=option(rel,costs[22],spec["front_us"],spec["resumed_us"],costs[19])
            choices["all19"] = option(rel,costs[19],spec["front_us"],spec["resumed_us"],costs[19])["whole"]
            choices["recorded_prediction_wait"]=bounded_wait(rel,costs[22],costs[19],prediction)
            for mode,(l,s) in choices.items():
                ldue=min(lead["cutoff_ns"],lead["sample_relative_ns"]+36e6,lead["release_ns"]+55e6)/1000-start/1000-6000
                sdue=min(peer["cutoff_ns"],peer["sample_relative_ns"]+36e6,peer["release_ns"]+55e6)/1000-start/1000-6000
                suffix=replay(following,start/1000+max(l,s),costs,trial["server_origin_ns"],{})
                entry["options"][f"{cut}_{mode}"]=dict(long_end_us=l,short_end_us=s,
                    pair_slack_us=min(ldue-l,sdue-s),suffix_min_slack_us=min(suffix.values()) if suffix else None,
                    two_each_min_slack_us=min((suffix[t] for t in successors),default=None) if suffix and successors.issubset(suffix) else None,
                    suffix_jobs=len(following),gain_vs_whole_us=choices["whole"][1]-s,
                    nominal_uniform_cross_probability=phase_probability(choices["whole"][1]-s),
                    nominal_prior_take_cross=take_crossing(choices["whole"][1]-s,3000-entry["nominal_prior_take_needed_us"]))
        out.append(entry)
    save(dest/"parallel48_segment_windows.json",out)
    opportunity=Counter()
    for w in out:
        if w.get("actual_api")!="during_api": continue
        opportunity["actual_pairs"]+=1
        for cut in (4,5):
            modes={k.split("_",1)[1]:v for k,v in w["options"].items() if k.startswith(f"{cut}_")}
            y=modes.get("yield")
            if not y: continue
            opportunity[f"cut{cut}_modelled_yield"]+=1
            def fits(x):
                return x["pair_slack_us"]>0 and x["suffix_min_slack_us"] is not None and x["suffix_min_slack_us"]>0
            if fits(y):
                opportunity[f"cut{cut}_pair_suffix_fits"]+=1
                if not fits(modes["whole"]) and not fits(modes["recorded_prediction_wait"]):
                    opportunity[f"cut{cut}_hard_rescue_screen"]+=1
                if y["short_end_us"]<modes["recorded_prediction_wait"]["short_end_us"]:
                    opportunity[f"cut{cut}_beating_predicted_wait"]+=1
                if y["nominal_prior_take_cross"]:
                    opportunity[f"cut{cut}_nominal_prior_take_cross"]+=1
    replay_rows=list(csv.DictReader((ROOT/"central_model_segment_review_20261219_001/replay_insertions.csv").open(encoding="utf-8-sig")))
    inserted={(r["source"],r["long"],r["short"]) for r in replay_rows}
    wait_better={(r["source"],r["long"],r["short"]) for r in replay_rows if float(r["short_vs_capped_ref_us"])>0}
    by_phase={}
    for phase in (0,1,2,4):
        for cut in (4,5):
            front=estimated_cut(cut)["front_us"]
            projected=[o["relative_us"]+1000*(phase-o["phase_ms"]) for o in out if "relative_us" in o]
            by_phase[f"{phase}/{cut}"]=dict(n=len(projected),inside=sum(0<t<=front for t in projected),
                early=sum(t<=0 for t in projected),late=sum(t>front for t in projected))
    # Whole-fleet adjacent first-visible arrivals while actual API is busy. Mixed model and
    # hypothetical replacement of homogeneous 19 service are distinct categories.
    front_cost={c:estimated_cut(c)['front_us'] for c in (4,5)}
    fleets=read(dest/"parallel48_segment_summary.json")["fleet_arrival_screen"] if reuse_fleet else {}
    for label,folder in (
        ("45_base19_development",ROOT/"central_45_base19_risk_segment_20261216_001"/"development"),
        ("45_real_mixed",ROOT/"central_45_seven_segment_20261216_001"/"development"),
        ("48_60_historic",ROOT/"central_local53_fleet_20261218_001"),
        ("60_next2",ROOT/"central_60_admission_next2_20261219_001"/"formal")):
        if reuse_fleet and label in fleets and label!="45_real_mixed": continue
        stats=Counter()
        for p in sorted(folder.rglob("result.json")):
            d=read(p)
            if "requests" not in d: continue
            jobs=d["requests"]
            eligible=[j for j in jobs if j.get("visible_ns") is not None]
            ordered=sorted(eligible,key=lambda j:j["visible_ns"])
            import bisect
            times=[j["visible_ns"] for j in ordered]
            stats["trials"]+=1; stats["requests"]+=len(jobs)
            for j in jobs:
                t=j.get("dpu_api_start_ns")
                if t is None: continue
                for cut in (4,5):
                    key="real22" if j.get("inferred_model")==22 else "hypothesis19" if j.get("inferred_model")==19 else None
                    if key is None: continue
                    end=t+1000*front_cost[cut]
                    start_index=bisect.bisect_right(times,t)
                    end_index=bisect.bisect_right(times,end)
                    stats[f"{key}_starts_cut{cut}"]+=1
                    peers=[x for x in ordered[start_index:end_index] if x["vehicle"]!=j["vehicle"] and x.get("inferred_model")==19]
                    if peers: stats[f"{key}_windows_cut{cut}"]+=1
                    stats[f"{key}_pairs_cut{cut}"]+=len(peers)
        fleets[label]=dict(stats)
    summary=dict(actual=Counter(o.get("actual_api","missing") for o in out),
        original_arrival_class=Counter(o.get("original_arrival_class","missing") for o in out),
        true_yields=sum(o.get("actual_yield",False) for o in out),opportunity=opportunity, unique_device_insertions=len(inserted),
        device_insertions=len(replay_rows),unique_beating_capped_oracle=len(wait_better),
        phase_projection=by_phase,fleet_arrival_screen=fleets,
        uniform_phase_probability_by_cut={str(c):median(phase_probability(float(r["short_gain_us"])) for r in replay_rows if int(r["cut"])==c) for c in (4,5)},
        limitations=["No observed integration frames; nominal prior-take estimates assume 3 ms and all device gain transfers.",
                     "EDF suffix is retrospective, includes later observed third-aircraft jobs; future versions/hold remain unverified.",
                     "Fleet screen is prospective prefix length applied to old API starts, not measured segmentation.",
                     "Capped wait uses known actual arrival; upper-bound oracle only."])
    save(dest/"parallel48_segment_summary.json",summary)
    # Freeze only existing legal envelope; select by coverage, before outcomes.
    # Rank positive phase candidates: ensure two independent phase/cut settings and one low coverage.
    ranked=sorted(((v["inside"],int(k.split("/")[0]),int(k.split("/")[1])) for k,v in by_phase.items()),reverse=True)
    first=ranked[0]; second=next(x for x in ranked if x[1]!=first[1])
    low=min(ranked)
    choices=[(400,first[1],first[2]),(200,second[1],second[2]),(600,low[1],low[2])]
    from .model_segment_trials import segment_rows
    specs=list(segment_rows("segment-development",choices))
    save(dest/"parallel48_segment_development.json",dict(choices=choices,rows=specs,
        rule="Rank phase/cut by projected first-visible coverage only; legal old phase grid; no outcome selection.",
        required_before_run="Verify model/board hashes, calendar and plugin; long22 prescribed mechanism load; trace disabled/enabled same binary.",
        holdout_gate="Two distinct actual overlap groups plus original deadline rescue or verified effective cross-step; otherwise no holdout."))
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",type=Path,default=DEST)
    p.add_argument("--reuse-fleet",action="store_true",help="Reuse prior fleet scan, recompute three-aircraft and mixed sources")
    args=p.parse_args()
    run(args.dest,args.reuse_fleet)
