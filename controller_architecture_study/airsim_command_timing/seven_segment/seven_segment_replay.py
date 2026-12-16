"""Replay old PS-monotonic timestamps. Segment overheads and cuts are hypothetical."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .seven_state_study import OLD, HERE, digest, load, quantiles, write_csv, write_json


@dataclass(frozen=True)
class Job:
    tag: int
    vehicle: str
    model: int
    q: int
    start: int
    api_start: int
    api_end: int
    done: int
    due: int
    gate: bool
    gap: int

    @property
    def service(self):
        return self.done - self.start


def timeline(jobs, start_index, finish, guard):
    """Replay original suffix and stop once the altered finish rejoins actual history."""
    if start_index >= len(jobs) or finish <= jobs[start_index-1].done:
        return True, None
    for j in jobs[start_index:]:
        start = max(j.q, finish) + j.gap
        finish = start + j.service
        if finish + guard >= j.due:
            return False, j.tag
        if finish <= j.done:
            return True, None
    return True, None


def unpack(result, cfg):
    rows = result["requests"]
    dispatch = lead = None
    all_jobs = []
    for r in sorted((j for j in rows if "dpu_api_start_ns" in j), key=lambda j: j["dpu_api_start_ns"]):
        start, end, q, api0, api1 = (r[k] for k in ("dpu_start_ns", "dpu_done_ns", "visible_ns",
                                                   "dpu_api_start_ns", "dpu_api_end_ns"))
        assert q <= r["dispatch_ns"] <= start <= api0 < api1 <= end
        assert api1-api0 == 1000*r["dpu_run_us"]
        assert dispatch is None or start >= dispatch
        dispatch = end
        due = r["cutoff_ns"] - 5_000_000  # previous restricted pipeline was not joint
        assert not ("joint" in cfg["joint18"])
        if r["status"] == "adopted":
            assert r["command_send_ns"] >= end
        gap = start - max(q, lead.done if lead else q)
        assert gap >= 0
        lead = Job(r["tag"], r["vehicle"], r["inferred_model"], q, start, api0, api1,
                   end, due, bool(r["serving_gates"]), gap)
        all_jobs.append(lead)
    assert sum((j.api_end-j.api_start)//1000 for j in all_jobs) == result["dpu_us"]
    return all_jobs


def real_overlap(all_jobs, arrivals):
    starts = [j.api_start for j in all_jobs]
    output = []
    for r in arrivals:
        k = bisect_right(starts, r["visible_ns"]) - 1
        if k < 0:
            continue
        leader = all_jobs[k]
        if r["vehicle"] != leader.vehicle and leader.api_start < r["visible_ns"] < leader.api_end:
            output.append((r, k, leader.api_end-r["visible_ns"]))
    return output


def input_counts(jobs, arrivals, overlap):
    # Were the following observed requests ready before service, before API, or
    # did the PS first see them during/after the leading API call?
    pairs = [(a, b) for a, b in zip(jobs, jobs[1:]) if a.vehicle != b.vehicle]
    return dict(visible=len(arrivals), api_jobs=len(jobs), overlaps=len(overlap),
                unique_busy_api=len({k for r, k, rem in overlap}),
                adjacent_other=len(pairs),
                adjacent_already_before_service=sum(b.q <= a.start for a, b in pairs),
                adjacent_during_service_before_api=sum(a.start < b.q <= a.api_start for a, b in pairs),
                adjacent_during_api=sum(a.api_start < b.q < a.api_end for a, b in pairs),
                adjacent_after_api=sum(b.q >= a.api_end for a, b in pairs))


def screen_trials(history, out):
    fractions = [
        (r["visible_ns"] - jobs[k].api_start) / (jobs[k].api_end - jobs[k].api_start)
        for section, name, cfg, jobs, arrivals, recovered, _ in history if section == "development"
        for r, k, rem in recovered if k+1 < len(jobs) and jobs[k+1].tag == r["tag"]
        and jobs[k].model == 16
    ]
    dev_q75 = quantiles(fractions, (.75,))[0]
    cuts = {"half_3_of_6": .5, "late_4_of_6": 4/6, "dev_q75_time": dev_q75}
    rows, totals, examples = [], [], []
    for section, run, cfg, jobs, arrivals, overlap, r in history:
        overlaps_by_j = {a["tag"]: k for a, k, rem in overlap}
        # A job already visible when L began should be handled by whole-net order.
        visible = sorted((a["visible_ns"], a["tag"]) for a in arrivals)
        ready_times = [t for t, tag in visible]
        completion_order = {j.tag: index for index, j in enumerate(jobs)}
        for name, fraction in cuts.items():
            for overhead_us in (0, 100, 250):
                overhead = overhead_us*1000
                for guard_us in (0, 250):
                    guard = guard_us*1000
                    cnt = Counter({key: 0 for key in ("adjacent_new", "ready_queue_block",
                                   "before_boundary", "after_boundary", "pass_suffix",
                                   "reject_pair", "reject_suffix", "gatepass", "raw_300us",
                                   "wait_whole_fits", "beats_best_whole_300us", "saves_deadline",
                                   "gate_beats_best_whole_300us", "can_run_split_no_yield")})
                    gains, slacks = [], []
                    for i, (l, j) in enumerate(zip(jobs, jobs[1:])):
                        if l.model != 16:
                            continue
                        # Universal split overhead if everyone were split, including no-yield calls.
                        cnt["can_run_split_no_yield"] += l.done + overhead + guard < l.due
                        if overlaps_by_j.get(j.tag) != i:
                            continue
                        cnt["adjacent_new"] += 1
                        # Other requests visible by L start, or by the hypothetical boundary.
                        # A small backwards query is exact because a feasible request's visible
                        # wait cannot exceed the original 55 ms release-to-adoption window.
                        boundary = l.api_start + round(fraction*(l.api_end-l.api_start)) + overhead//2
                        if j.q > boundary:
                            cnt["after_boundary"] += 1
                            continue
                        cnt["before_boundary"] += 1
                        candidate_pool = visible[bisect_right(ready_times, l.start-55_000_000):
                                                 bisect_right(ready_times, boundary)]
                        if any(tag not in (l.tag, j.tag) and completion_order.get(tag, len(jobs)) > i
                               for _, tag in candidate_pool):
                            cnt["ready_queue_block"] += 1
                            continue
                        j_cut = boundary + j.gap + j.service
                        rest = l.done - l.api_start - round(fraction*(l.api_end-l.api_start))
                        l_cut = j_cut + rest + overhead - overhead//2
                        if j_cut + guard >= j.due or l_cut + guard >= l.due:
                            cnt["reject_pair"] += 1
                            continue
                        suffix_ok, fail = timeline(jobs, i+2, l_cut, guard)
                        if not suffix_ok:
                            cnt["reject_suffix"] += 1
                            continue
                        cnt["pass_suffix"] += 1
                        cnt["gatepass"] += j.gate
                        gains.append((j.done-j_cut)/1000)
                        slacks.append((l.due-l_cut)/1000)
                        cnt["raw_300us"] += j_cut + 300_000 <= j.done
                        # Oracle bounded-wait comparator uses exactly J's observed visibility.
                        # One same empirical dispatch gap per hand-off in both permutations.
                        j_wait = j.q + j.gap + j.service
                        l_wait = j_wait + j.gap + l.service
                        wait_ok = (j_wait + guard < j.due and l_wait + guard < l.due
                                   and timeline(jobs, i+2, l_wait, guard)[0])
                        cnt["wait_whole_fits"] += wait_ok
                        immediate_ok = l.done + guard < l.due and j.done + guard < j.due
                        whole = ([j.done] if immediate_ok else []) + ([j_wait] if wait_ok else [])
                        # Deadline rescue requires both modeled whole-net paths to miss an
                        # unguarded device deadline. A margin-only disagreement is tracked apart.
                        rescue = (not whole and (l.done >= l.due or j.done >= j.due)
                                  and (l_wait >= l.due or j_wait >= j.due))
                        beats = bool(whole and j_cut + 300_000 <= min(whole))
                        cnt["saves_deadline"] += rescue
                        cnt["beats_best_whole_300us"] += beats
                        cnt["gate_beats_best_whole_300us"] += j.gate and beats
                        if overhead_us == 100 and guard_us == 250 and (beats or rescue) and name == "dev_q75_time":
                            examples.append(dict(section=section, run=run, long_tag=l.tag, peer_tag=j.tag,
                                                 long_vehicle=l.vehicle, peer_vehicle=j.vehicle,
                                                 peer_gate=j.gate, long_start_ns=l.start, peer_visible_ns=j.q,
                                                 boundary_ns=boundary, peer_finish_ns=j_cut, long_finish_ns=l_cut,
                                                 long_due_ns=l.due, peer_due_ns=j.due, peer_observed_done_ns=j.done,
                                                 long_observed_done_ns=l.done, long_wait_finish_ns=l_wait,
                                                 peer_wait_finish_ns=j_wait, unguarded_slack_us=slacks[-1],
                                                 improvement_against_best_whole_us=(min(whole)-j_cut)/1000 if whole else None))
                    med, p95 = quantiles(gains, (.5, .95))
                    summary = dict(section=section, run=run, cut=name, fraction=fraction, overhead_us=overhead_us,
                                   guard_us=guard_us, **dict(cnt), gain_p50_us=med, gain_p95_us=p95,
                                   min_paused_slack_us=min(slacks, default=None))
                    rows.append(summary)
    for section in ("development", "completed_formal_C", "unfinished_formal_C"):
        settings = {(x["cut"], x["overhead_us"], x["guard_us"]) for x in rows if x["section"] == section}
        for cut, overhead, guard in sorted(settings):
            subset = [x for x in rows if (x["section"], x["cut"], x["overhead_us"], x["guard_us"])
                      == (section, cut, overhead, guard)]
            total = dict(section=section, cut=cut, fraction=cuts[cut], overhead_us=overhead, guard_us=guard)
            total.update({k: sum(x[k] for x in subset) for k in cnt})
            totals.append(total)
    write_csv(out, "segment_trials.csv", rows)
    write_csv(out, "segment_totals.csv", totals)
    write_csv(out, "segment_examples.csv", examples)
    return dev_q75, totals


def replay(out, read_csv, flight_study):
    history, overlaps, runs, flight_rows = [], [], [], []
    for stage in ("development", "formal"):
        run_catalog = OLD / "analysis" / stage / "runs.csv"
        with run_catalog.open(newline="") as handle:
            entries = [r for r in read_csv(handle) if r["arm"] == "C"]
        for entry in sorted(entries, key=lambda r: r["id"]):
            folder = OLD / stage / entry["id"]
            p = folder / "result.json"
            result, cfg = load(p), load(folder / "config.json")
            isolate = load(folder / "adoption_isolation.json")
            assert result["trial_id"] == cfg["trial_id"] == isolate["trial_id"]
            assert cfg["trial_command_base"] == isolate["command_base"]
            assert result["clock_consistent"] and not isolate["issues"]
            ids = set()
            for row in result["requests"]:
                assert row["wire_id"] == isolate["command_base"] + row["tag"] and row["tag"] not in ids
                ids.add(row["tag"])
            if stage == "development":
                section = stage
                flight_rows.extend(flight_study(entry["id"], result, cfg))
            else:
                section = "completed_formal_C" if entry["finished"] == "True" else "unfinished_formal_C"
            jobs = unpack(result, cfg)
            arrivals = [{k: r[k] for k in ("tag", "vehicle", "status", "visible_ns", "ready_ns")}
                        for r in result["requests"] if "visible_ns" in r]
            overlap = real_overlap(jobs, arrivals)
            history.append((section, entry["id"], None, jobs, arrivals, overlap, None))
            section_counts = input_counts(jobs, arrivals, overlap)
            residual = [rem/1000 for r, k, rem in overlap]
            runs.append(dict(section=section, run=entry["id"], trial_id=result["trial_id"],
                             raw_sha256=digest(p), log_rows=len(result["requests"]), **section_counts,
                             api_wall_us=result["dpu_us"], adopted=sum(r["status"] == "adopted" for r in arrivals),
                             residue_p50_us=quantiles(residual, (.5,))[0]))
            for r, i, rem in overlap:
                j = jobs[i]
                overlaps.append(dict(section=section, run=entry["id"], peer_tag=r["tag"], peer_vehicle=r["vehicle"],
                                     peer_status=r["status"], visible_ns=r["visible_ns"], ready_ns=r["ready_ns"],
                                     long_tag=j.tag, long_vehicle=j.vehicle, long_model=j.model,
                                     api_start_ns=j.api_start, api_end_ns=j.api_end, remaining_us=rem/1000,
                                     long_is_nearest_predecessor=i+1 < len(jobs) and jobs[i+1].tag == r["tag"]))
    write_csv(out, "api_overlap.csv", overlaps)
    write_csv(out, "overlap_runs.csv", runs)
    write_csv(out, "flight_state_check.csv", flight_rows)
    dev_q75, totals = screen_trials(history, out)
    section_summary = {}
    for section in ("development", "completed_formal_C", "unfinished_formal_C"):
        subset = [r for r in runs if r["section"] == section]
        v = [r["remaining_us"] for r in overlaps if r["section"] == section]
        section_summary[section] = dict(runs=len(subset), **{k: sum(r[k] for r in subset) for k in
            ("api_jobs", "api_wall_us", "visible", "adopted", "overlaps", "unique_busy_api",
             "adjacent_other", "adjacent_already_before_service", "adjacent_during_service_before_api",
             "adjacent_during_api", "adjacent_after_api")}, remaining_us_p05_p50_p95_p99=quantiles(v, (.05,.5,.95,.99)),
            remaining_le_100us=sum(u <= 100 for u in v), remaining_le_300us=sum(u <= 300 for u in v))
    write_json(out, "overlap_summary.json", dict(sections=section_summary, dev_adjacent_fraction_q75=dev_q75,
        result_paths=[str(OLD / ("development" if r["section"] == "development" else "formal") /
                          r["run"] / "result.json") for r in runs]))
    return overlaps, section_summary, totals, flight_rows


def measured_screen(out, experiment, use_new=False):
    """Use observed arrivals with measured per-cut board times, holding other jobs fixed."""
    cuts={}
    measurements=load(experiment/'segmentation/probe_summary.json')
    for r in measurements:
        if r['source']!='probe_development' or r['method']!='insert19' or r['matching']!=r['count']:
            continue
        t=r['timing']
        cuts[r['model'],r['cut']]={
            q:(round(t['front_service_us'][q]*1000),round(t['tail_service_us'][q]*1000))
            for q in ('p50','p99')}
    totals=Counter()
    examples=[]
    if use_new:
        formal=load(experiment/'formal/gate3_freeze.json')['rows']
        inputs=[experiment/'formal'/r['id']/'result.json' for r in formal if r['arm']=='C']
    else:
        inputs=load(out/'overlap_summary.json')['result_paths']
    for index in inputs:
        folder=Path(index).parent
        if folder.parent.name!='formal' or not Path(index).exists():
            continue
        case,cfg=load(folder/'result.json'),load(folder/'config.json')
        jobs=unpack(case,cfg)
        arrivals=[{k:r[k] for k in ('tag','vehicle','status','visible_ns','ready_ns')}
                  for r in case['requests'] if 'visible_ns' in r]
        for arrival,k,_ in real_overlap(jobs,arrivals):
            if k+1>=len(jobs) or jobs[k+1].tag!=arrival['tag']:
                continue
            head,peer=jobs[k:k+2]
            for (model,cut),estimates in cuts.items():
                if head.model!=model:
                    continue
                for mode,(front,tail) in estimates.items():
                    title=(model,cut,mode)
                    totals[(*title,'adjacent_new')]+=1
                    boundary=head.start+front
                    if not head.api_start<peer.q<=boundary:
                        continue
                    totals[(*title,'ready_at_boundary')]+=1
                    split_peer=boundary+peer.gap+peer.service
                    split_head=split_peer+tail
                    reserved=350_000
                    if (split_peer+reserved>=peer.due or split_head+reserved>=head.due or
                            not timeline(jobs,k+2,split_head,reserved)[0]):
                        continue
                    totals[(*title,'guarded_split')]+=1
                    wait_peer=peer.q+peer.gap+peer.service
                    wait_head=wait_peer+head.gap+head.service
                    alternatives=[]
                    if head.done+reserved<head.due and peer.done+reserved<peer.due:
                        alternatives.append(peer.done)
                    if (wait_peer+reserved<peer.due and wait_head+reserved<head.due and
                            timeline(jobs,k+2,wait_head,reserved)[0]):
                        alternatives.append(wait_peer)
                    if not alternatives:
                        totals[(*title,'rescued_timing')]+=1
                    elif min(alternatives)-split_peer>=300_000:
                        totals[(*title,'beats_best_whole_300us')]+=1
                        examples.append(dict(run=folder.name,model=model,cut=cut,estimate=mode,head=head.tag,
                                             peer=peer.tag,guard_us=350,peer_ready_ns=peer.q,
                                             boundary_ns=boundary,split_finish_ns=split_peer,
                                             whole_best_finish_ns=min(alternatives),head_due_ns=head.due))
    prefix='formal_seven_segment' if use_new else 'measured_segment'
    write_csv(out,f'{prefix}_counterfactual.csv',[
        dict(model=m,cut=c,estimate=q,**{metrics:totals[m,c,q,metrics] for metrics in
             ('adjacent_new','ready_at_boundary','guarded_split','rescued_timing','beats_best_whole_300us')})
        for (m,c),v in sorted(cuts.items()) for q in v])
    write_csv(out,f'{prefix}_examples.csv',examples)


if __name__ == "__main__":
    import argparse
    import csv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--measured", type=Path, help="existing seven-model experiment with board segment timings")
    parser.add_argument("--new-flight", action="store_true", help="use the new formal C logs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.measured:
        measured_screen(args.out,args.measured,args.new_flight)
    else:
        replay(args.out, csv.DictReader, lambda name, result, config: [])
