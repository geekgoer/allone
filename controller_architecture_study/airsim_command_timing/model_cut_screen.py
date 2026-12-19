"""Read-only development screen: measured INT8 error and two-job cut feasibility.

No flight is simulated. The same-route allocation control is an expectation,
not a scheduler. Release and cutoff times come from the logged PS clock.
Run as a module from the repository root, with --output pointing to a new folder.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from .seven_segment.seven_state_study import group_state, signals


RESULTS = Path(__file__).resolve().parents[1] / "results"
SEVEN = RESULTS / "central_45_seven_segment_20261216_001"
MIXED = ("development_1_calm_A0", "development_2_plus_A0", "development_3_minus_A0")
TECH = (
    "central_local53_fleet_20261218_001/technical_01/tech_01_48_A",
    "central_local53_fleet_20261218_001/technical-restored_02/tech_02_60_A",
    "central_60_admission_next2_20261219_001/technical/slot_01/technical_01_LQ",
    "central_60_admission_next2_20261219_001/technical/slot_02/technical_02_EQ",
)
MODELS = (19, 20, 16, 21, 22, 24, 23)
TIE = 1e-12


def model_tables(rows, costs):
    """Compare identical inputs. Control spends the same k upgrades per route."""
    groups = defaultdict(list)
    routes = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
        routes[r["environment"], r["route"]].append(r)
    quality, allocation = [], []
    for m in MODELS:
        def gain(r):
            return r["mse_19"] - r[f"mse_{m}"]

        for group, subset in sorted(groups.items()):
            diff = list(map(gain, subset))
            env = defaultdict(float)
            for row, delta in zip(subset, diff):
                env[row["environment"]] += delta
            base = mean(r["mse_19"] for r in subset)
            quality.append(dict(group=group, model=m, samples=len(diff),
                                mixed_service_p50_us=costs[m], mse=base-mean(diff),
                                reduction_vs19_pct=100*mean(diff)/base,
                                wins=sum(x > TIE for x in diff), ties=sum(abs(x) <= TIE for x in diff),
                                losses=sum(x < -TIE for x in diff), median_gain=median(diff),
                                winning_envs=sum(v > TIE for v in env.values()), envs=len(env)))
        if m == 19:
            continue
        delta = []
        for route in routes.values():
            targeted = [gain(r) for r in route if r["group"] == "multi_out"]
            # Expected sum under uniform sampling without replacement within route.
            delta.append(sum(targeted) - len(targeted) * mean(map(gain, route)))
        n = len(groups["multi_out"])
        base_sum = sum(r["mse_19"] for r in rows)
        target_sum = base_sum - sum(map(gain, groups["multi_out"]))
        blind_sum = target_sum + sum(delta)
        allocation.append(dict(model=m, upgrades=n, samples=len(rows),
                               predicted_service_increase_vs19_pct=100*n*(costs[m]/costs[19]-1)/len(rows),
                               targeted_mse=target_sum/len(rows), uniform_expected_mse=blind_sum/len(rows),
                               reduction_vs_uniform_pct=100*sum(delta)/blind_sum,
                               winning_routes=sum(v > TIE for v in delta),
                               losing_routes=sum(v < -TIE for v in delta), routes=len(delta)))
    return quality, allocation


def compare_orders(arrival, long_due, peer_due, whole, front, tail, short):
    """Microseconds from long start. Optimistic with zero scheduler overhead."""
    if not 0 < arrival <= front:
        return None
    direct = whole < long_due and whole + short < peer_due
    wait = arrival + short < peer_due and arrival + short + whole < long_due
    split = front + short < peer_due and front + short + tail < long_due
    return dict(whole_ok=direct, wait_ok=wait, split_ok=split,
                split_only=split and not direct and not wait,
                peer_budget_us=peer_due-arrival, whole_peer_slack_us=peer_due-whole-short,
                potential_advance_us=whole-front, long_delay_us=front+short+tail-whole)


def cut_profiles(probes):
    development = {(r["model"], r["cut"], r["method"]): r["timing"]
                   for r in probes if r["source"] == "probe_development"
                   and r["count"] == r["matching"] > 0}
    for (model, cut, method), values in development.items():
        if method != "insert19":
            continue
        original = development[model, cut, "whole"]["front_service_us"]
        for q in ("p50", "p99"):
            yield (model, cut, q, original[q], values["front_service_us"][q],
                   values["tail_service_us"][q], values["peer_service_us"][q])


def trace_rows(run, jobs, cfg, profiles, states):
    """Count adjacent real 22->19 arrivals, then test each hypothetical cut."""
    gates = dict(zip(cfg["case"]["vehicles"], cfg["case"]["gate_times"]))
    ordered = sorted((j for j in jobs if "dpu_start_ns" in j), key=lambda j: j["dpu_start_ns"])
    for a, b in zip(ordered, ordered[1:]):
        if a["inferred_model"] != 22 or b["inferred_model"] != 19 or a["vehicle"] == b["vehicle"]:
            continue
        if not a["dpu_api_start_ns"] < b["visible_ns"] <= a["dpu_api_end_ns"]:
            continue
        start = a["dpu_start_ns"]
        arrival = (b["visible_ns"] - start)/1000
        # Archived A0 EDF path reserves 5 ms, subtracted exactly once.
        da = (a["cutoff_ns"] - start)/1000 - 5000
        db = (b["cutoff_ns"] - start)/1000 - 5000
        lead = gates[b["vehicle"]][2]*1000 - b["release_ms"]
        for model, cut, quantile, *times in profiles:
            if model != a["inferred_model"]:
                continue
            verdict = compare_orders(arrival, da, db, *times)
            yield dict(run=run, long_tag=a["tag"], peer_tag=b["tag"], cut=cut, quantile=quantile,
                       long_group=states[a["tag"]], peer_group=states[b["tag"]],
                       arrival_us=arrival, long_due_us=da, peer_due_us=db, planned_gate3_lead_ms=lead,
                       in_prefix=verdict is not None, **(verdict or {}))


def flight_groups(run, jobs, cfg, limits, coverage):
    """Use only the input available for that job. Nominal lead is for offline bins."""
    gates = dict(zip(cfg["case"]["vehicles"], cfg["case"]["gate_times"]))
    seen = [j for j in jobs if "visible_ns" in j and "raw237" in j]
    groups = group_state(signals(np.asarray([j["raw237"] for j in seen])), limits)
    counts = Counter()
    states = {}
    for j, group in zip(seen, groups, strict=True):
        states[j["tag"]] = group
        lead = gates[j["vehicle"]][2]*1000 - j["release_ms"]
        for lo, hi in ((-400, 0), (0, 360), (360, 1050), (1050, 1500)):
            if lo < lead <= hi:
                counts[lo, hi, group] += 1
    for (lo, hi, group), count in sorted(counts.items()):
        coverage.append(dict(run=run, fleet=len(gates), lead_gt_ms=lo, lead_le_ms=hi,
                             group=group, visible_inputs=count))
    return states


def save_csv(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def training_table(handoff, hashes, labels):
    """Keep historical FP32, board INT8 and the output-only grid floor distinct."""
    def source(name):
        path = handoff / name
        hashes[f"handoff/{name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    norm = json.loads(source("board/normalization.json").read_bytes())
    with np.load(source("golden/validation.npz")) as v:
        np.testing.assert_array_equal(v["row_id"], [int(r["row_id"]) for r in labels])
        target = (v["U"] - norm["u_mean"]) / norm["u_std"]
    with source("models.csv").open(encoding="utf-8-sig") as f:
        models = {int(r["logical_id"]): r for r in csv.DictReader(f)}
    with source("fp32_and_frozen_int8_validation.csv").open(encoding="utf-8-sig") as f:
        metrics = {int(r["model_id"]): r for r in csv.DictReader(f)}
    legacy = json.loads(source("models/16/main18_freeze.json").read_bytes())
    legacy_pair = {(r["source_checkpoint_sha256"], r["deployment_checkpoint_sha256"])
                   for r in legacy["models"]}
    for m in MODELS:
        model, stats = models[m], metrics[m]
        # Model 16 was repackaged before joining the six new deployments.
        pair = stats["checkpoint_sha256"], model["checkpoint_sha256"]
        if pair[0] != pair[1] and not (m == 16 and pair in legacy_pair):
            raise ValueError(f"Mismatched checkpoint for {m}")
        step = float(model["output_scale_actual"])
        nearest = np.clip(np.rint(target / step), -128, 127) * step
        board = mean(r[f"mse_{m}"] for r in labels)
        np.testing.assert_allclose(board, float(stats["int8_mse"]), rtol=1e-6)
        yield dict(model=m, shape=stats["shape"], parameters=stats["parameters"],
                   preference=model["training_preference"], fp32=float(stats["validation_mse"]),
                   board=board, step=step, ideal_grid_mse=np.mean((target-nearest)**2))


def main(out, handoff=None):
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[path.relative_to(RESULTS).as_posix()] = hashlib.sha256(raw).hexdigest()
        if path.suffix == ".csv":
            return list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
        return json.loads(raw)

    labels = read(SEVEN / "offline/validation_rows.csv")
    if len({r["row_id"] for r in labels}) != len(labels) or len(labels) != 9600:
        raise ValueError("Expected 9600 distinct development inputs")
    limits = read(SEVEN / "offline/state_freeze_candidate.json")["thresholds"]
    features = {key: np.array([float(r[key]) for r in labels]) for key in limits}
    features["valid"] = np.array([r["group"] != "unknown" for r in labels])
    changes = Counter()
    for r, group in zip(labels, group_state(features, limits), strict=True):
        changes[r["group"], group] += 1
        r["group"] = group
        for m in MODELS:
            r[f"mse_{m}"] = float(r[f"mse_{m}"])
    costs = {int(r["model"]): float(r["service_p50_us"])
             for r in read(SEVEN / "offline/model_timing.csv") if r["phase"] == "mixed"}
    quality, allocation = model_tables(labels, costs)
    profiles = list(cut_profiles(read(SEVEN / "segmentation/probe_summary.json")))
    if len(profiles) != 8:
        raise ValueError("Expected four measured cuts at two quantiles")
    pairs, budgets, coverage = [], [], []
    for folder in [SEVEN / "development" / name for name in MIXED] + [RESULTS / name for name in TECH]:
        cfg, flight = read(folder/"config.json"), read(folder/"result.json")
        if cfg["trial_id"] != flight["trial_id"]:
            raise ValueError(f"Wrong flight in {folder}")
        jobs = flight["requests"]
        states = flight_groups(folder.name, jobs, cfg, limits, coverage)
        if folder.name in MIXED:
            if cfg["joint18"]["ready_policy"] != "edf":
                raise ValueError("Expected historical A0 EDF")
            pairs.extend(trace_rows(folder.name, jobs, cfg, profiles, states))
        visible = [(j["cutoff_ns"]-j["visible_ns"])/1000 for j in jobs
                   if "visible_ns" in j and "cutoff_ns" in j]
        budgets.append(dict(run=folder.name, requests=len(jobs), visible_with_cutoff=len(visible),
                            min_remaining_us=min(visible), median_remaining_us=median(visible),
                            under_10ms=sum(t < 10000 for t in visible)))
    training = list(training_table(handoff, hashes, labels)) if handoff else []
    out.mkdir(parents=True, exist_ok=False)
    if training:
        save_csv(out/"models.csv", training)
    save_csv(out/"group_audit.csv", [dict(archived=a, corrected=b, samples=count)
                                     for (a, b), count in sorted(changes.items())])
    for name, rows in [("state", quality), ("allocation", allocation), ("arrivals", budgets),
                       ("coverage", coverage), ("cut_pairs", pairs)]:
        save_csv(out / f"{name}.csv", rows)
    (out/"inputs.json").write_text(json.dumps(hashes, indent=2, sort_keys=True), encoding="utf-8")
    for m, cut, q, *_ in profiles:
        if m == 22:
            seen = [p for p in pairs if p["cut"] == cut and p["quantile"] == q]
            hit = [p for p in seen if p["in_prefix"]]
            print(m, cut, q, "overlap", len(seen), "prefix", len(hit),
                  "third gate (0-360 ms)", sum(0 < p["planned_gate3_lead_ms"] <= 360 for p in hit),
                  "split only", sum(p["split_only"] for p in hit))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--handoff", type=Path, help="Optional frozen medium6 handoff for FP32 and INT8 comparison")
    args = cli.parse_args()
    main(args.output, args.handoff)
