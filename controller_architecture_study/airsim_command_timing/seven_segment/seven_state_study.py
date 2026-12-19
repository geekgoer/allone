"""Offline Route B seven-model audit. Run from the repository root with python -B."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "controller_architecture_study/results"
HERE = RESULTS / "central_45_seven_segment_20261216_001/offline"
DEFAULT_HANDOFF = ROOT.with_name("airsim_control_models") / (
    "controller_architecture_study/results/medium6_board_20261216_001/handoff"
)
TRAIN_ROOT = RESULTS / "decision_convex_recovery_v1/datasets/features_recovery"
OLD = RESULTS / "central_45_time_joint_20261215_001"
MANIFEST_SHA = "1e0fa1a20fb7983dc6db4bd3c2859dde1fc349160d269e791247dacdef22ff94"
MODELS = (16, 19, 20, 21, 22, 23, 24)
FAMILIES = ("startup", "tracking", "transition", "braking", "position_recovery",
            "velocity_recovery", "attitude_recovery", "combined_recovery")
AXES = ("thrust", "wx", "wy", "wz")
GROUPS = ("track", "single_out", "single_in", "single_neutral", "multi_out",
          "multi_in", "multi_neutral", "unknown")
TIE = 1.e-12
OUTPUT_FIELDS = [f"u{i}" for i in range(4)]
CODE_FIELDS = [f"q{i}" for i in range(4)]
REPLAY_GUARD_US = (0, 250)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write_json(out, name, value):
    (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
                            + "\n", encoding="utf-8")


def write_csv(out, name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as handle:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values, levels=(.50, .95, .99)):
    return [float(x) for x in np.quantile(values, levels)] if len(values) else [None] * len(levels)


def check_hash(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 {path}: {actual} != {expected}")
    return actual


def verify_package(handoff):
    check_hash(handoff / "manifest.json", MANIFEST_SHA)
    manifest = load(handoff / "manifest.json")
    files = {}
    for line in (handoff / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
        sha, name = line.split("  ", 1)
        assert name not in files and (handoff / name).resolve().is_relative_to(handoff)
        files[name] = check_hash(handoff / name, sha)
    assert len(files) == 252 and set(files) == set(manifest["files"]) - {"SHA256SUMS.txt"}
    assert tuple(manifest["resident_model_ids"]) == MODELS
    assert files["board/normalization.json"] == manifest["normalization_sha256"]
    assert files["golden/validation.npz"] == manifest["validation_sha256"]
    kernel_files = (handoff / "board/kernel_files.txt").read_text().split()
    definitions = manifest["models"]
    assert len(kernel_files) == len(definitions) == len(MODELS)
    for model, kernel_file in zip(definitions, kernel_files):
        assert model["logical_id"] == model["package_id"]
        assert Path(kernel_file).name == Path(model["elf"]).name
        assert files[model["elf"]] == model["elf_sha256"]
        assert files[model["checkpoint"]] == model["checkpoint_sha256"]
        with (handoff / model["elf"]).open("rb") as handle:
            header = handle.read(20)
        assert header[:6] == b"\x7fELF\x02\x01" and int.from_bytes(header[18:20], "little") == 183

    raw = handoff / "raw/medium6_20261216_001_verified"
    with np.load(handoff / "golden/validation.npz") as data:
        val = {key: data[key] for key in ("X", "U", "row_id", "route_id", "environment_id", "family_id")}
    norm = load(handoff / "board/normalization.json")
    mean, std = (np.array(norm[k], dtype=np.float32) for k in ("u_mean", "u_std"))
    hashes = {}
    preds, codes, probes = {}, {}, {}
    for model in definitions:
        m = model["logical_id"]
        with np.load(handoff / f"golden/fixed_{m}.npz") as fixed:
            np.testing.assert_array_equal(fixed["row_id"], val["row_id"])
            assert np.all(fixed["valid"])
            pred = fixed["pred"]
            q = pred / np.float32(model["output_scale_actual"])
            assert np.all(q == q.astype(np.int8))
            codes[m] = q.astype(np.int8)
            preds[m] = pred * std + mean
            probes[m] = set(fixed["probe"])
        hashes[m] = model["elf_sha256"]

    outputs = np.full((len(val["X"]), len(MODELS), 4), np.nan)
    times, seen, counts, golden = defaultdict(list), set(), Counter(), defaultdict(set)
    max_gap = 0.
    for kind, schedule in (("golden", "golden"), ("requests", "formal")):
        expected = (handoff / f"board/{schedule}.schedule").read_text().splitlines()
        with (raw / f"{kind}.csv").open(newline="") as handle:
            for request, (record, spec) in enumerate(zip(csv.DictReader(handle), expected, strict=True)):
                m, index, row = map(int, (record["model_id"], record["input_index"], record["row_id"]))
                phase = record["phase"]
                status, saturation = int(record["status"]), int(record["saturation"])
                assert spec.split() == [phase, str(m), str(index)] and request == int(record["request"])
                assert val["row_id"][index] == row and status == 0 and saturation == 0
                u = np.array([float(record[k]) for k in OUTPUT_FIELDS])
                q = np.array([int(record[k]) for k in CODE_FIELDS])
                assert np.array_equal(q, codes[m][index])
                max_gap = max(max_gap, float(np.max(abs(u - preds[m][index]))))
                counts[phase] += 1
                if phase == "golden":
                    golden[m].add(index)
                if phase == "validation":
                    assert (m, row) not in seen
                    seen.add((m, row))
                    outputs[index, MODELS.index(m)] = u
                if phase in ("mixed", "same"):
                    times[phase, m].append(tuple(int(record[k]) for k in ("api_us", "service_us")))
    assert dict(golden) == probes and max_gap < 1.e-6
    assert sum(counts.values()) == 96724 and counts["validation"] == 67200 and np.isfinite(outputs).all()
    delta = outputs - val["U"][:, None]
    errors = ((delta / std) ** 2).mean(axis=-1)
    with (handoff / "quality_by_phase.csv").open(newline="") as handle:
        reported = {int(r["model_id"]): float(r["teacher_nmse"]) for r in csv.DictReader(handle)
                    if r["cohort"] == "validation"}
    np.testing.assert_allclose(errors.mean(axis=0), [reported[m] for m in MODELS], rtol=1.e-12)
    timing = []
    for (phase, model), rows in sorted(times.items()):
        assert len(rows) == 1000
        entry = dict(phase=phase, model=model, n=len(rows))
        for name, values in zip(("api", "service"), np.asarray(rows).T):
            entry.update({f"{name}_{q}_us": v for q, v in
                          zip(("p50", "p95", "p99", "max"), quantiles(values, (.5, .95, .99, 1.)))})
        timing.append(entry)
    info = dict(manifest_sha256=MANIFEST_SHA, checked_files=len(files), model_elf_sha256=hashes,
                phase_counts=dict(counts), exact_int8_rows=sum(counts.values()),
                goldens={m: len(golden[m]) for m in MODELS}, max_physical_abs_gap=max_gap,
                validation_nmse=reported, output_std=std.tolist())
    return manifest, val, outputs, errors, info, timing


def signals(raw):
    """Same-progress local approximation from the PS-visible encoder contract, FLU."""
    x = np.asarray(raw, dtype=np.float64)
    # Zero-based indices: current q [0:4], v [4:7]; ref0 p [7:10], dv [14:17];
    # ref1 dv [24:27]. The reference spacing is 100 ms.
    vref0 = x[:, 4:7] + x[:, 14:17]
    speed = np.linalg.norm(vref0[:, :2], axis=1)
    tangent0 = vref0[:, :2] / np.maximum(speed[:, None], 1.e-12)
    shift = -np.sum(x[:, 7:9] * tangent0, axis=1) / np.maximum(speed, 1.e-12)
    accel = (x[:, 24:27] - x[:, 14:17]) / .1
    step = np.clip(shift, -.18, .18)[:, None]
    vref = vref0 + step * accel
    pos = x[:, 7:10] + step * vref0 + .5 * step**2 * accel
    vxy = vref[:, :2]
    tangent = vxy / np.maximum(np.linalg.norm(vxy, axis=1, keepdims=True), 1.e-12)
    normal = tangent[:, [1, 0]] * [-1., 1.]
    ey = -np.sum(pos[:, :2] * normal, axis=1)
    vy = np.sum((x[:, 4:6] - vxy) * normal, axis=1)
    a_nominal = accel + [0, 0, 9.8066]
    a_norm = np.linalg.norm(a_nominal, axis=1)
    qnorm = np.linalg.norm(x[:, :4], axis=1)
    w, qx, qy, qz = (x[:, :4] / np.maximum(qnorm[:, None], 1.e-12)).T
    body_up = np.column_stack((2*(qx*qz + w*qy), 2*(qy*qz - w*qx), 1 - 2*(qx*qx + qy*qy)))
    cosine = np.sum(body_up * a_nominal, axis=1) / np.maximum(a_norm, 1.e-12)
    tilt = np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))
    lateral_accel = np.sum(accel[:, :2] * normal, axis=1)
    valid = (np.isfinite(x).all(axis=1) & (speed >= 2.) & (abs(shift) <= .18)
             & (np.linalg.norm(vxy, axis=1) >= 2.) & (a_norm >= 1.) & (abs(qnorm - 1.) < .01))
    return dict(ey=ey, vy=vy, tilt=tilt, speed=speed, lat_accel=lateral_accel, shift=shift, valid=valid)


def group_state(s, limits):
    count = np.sum(np.column_stack([abs(s[k]) >= limits[k] for k in ("ey", "vy", "tilt")]), axis=1)
    trend = np.sign(s["ey"] * s["vy"]).astype(int)
    trend[(abs(s["ey"]) < .03) | (abs(s["vy"]) < .08)] = 0
    direction = np.where(trend > 0, "out", np.where(trend < 0, "in", "neutral"))
    group = np.char.add(np.where(count == 1, "single_", "multi_"), direction)
    group[count == 0] = "track"
    group[~s["valid"]] = "unknown"
    return group


def row_stats(mask, outputs, errors, label, dimensions):
    n = int(mask.sum())
    if not n:
        return []
    baseline = errors[mask, 0]
    tail_order = np.argsort(-baseline, kind="stable")
    top5 = tail_order[:max(1, (n + 19) // 20)]
    top1 = tail_order[:max(1, (n + 99) // 100)]
    rows = []
    for i, m in enumerate(MODELS):
        err = errors[mask, i]
        change = err - baseline
        med, p95, p99 = quantiles(err)
        du = outputs[mask, i] - outputs[mask, 0]
        match = (abs(change) <= TIE)
        rec = dict(dimensions, group=label, model=m, n=n, mean=float(err.mean()), p50=med,
                   p95=p95, p99=p99, max=float(err.max()), delta16=float(change.mean()),
                   win16=int(sum(change < -TIE)), tie16=int(sum(match)), loss16=int(sum(change > TIE)),
                   baseline_top5_mean=float(err[top5].mean()), baseline_top1_mean=float(err[top1].mean()),
                   baseline_top1_n=len(top1), wins_top1=int(sum(change[top1] < -TIE)))
        for j, k in enumerate(AXES):
            rec[f"delta16_{k}_mean"] = float(du[:, j].mean())
            rec[f"delta16_{k}_abs_p95"] = quantiles(abs(du[:, j]), (.95,))[0]
            rec[f"delta16_{k}_rmse"] = float(np.sqrt((du[:, j]**2).mean()))
        rows.append(rec)
    return rows


def matched_rows(val, signals_val, groups, errors, timing):
    # Keep entire validation routes in one group. Match context, leaving the
    # severity/trend contrast intact. Each validation row is used once per contrast.
    costs = {r["model"]: r for r in timing if r["phase"] == "mixed"}
    all_pairs, summaries = [], []
    strata = defaultdict(lambda: defaultdict(list))
    for i, name in enumerate(groups):
        if name in ("track", "multi_out", "multi_in", "multi_neutral"):
            key = (int(val["route_id"][i]), int(signals_val["speed"][i]),
                   int(abs(signals_val["lat_accel"][i]) >= 1.))
            strata[key][name].append(i)
    for target in ("multi_out", "multi_in", "multi_neutral"):
        pairs = []
        for (route, speed_bin, accel_bin), candidates in sorted(strata.items()):
            def order(rows):
                return sorted(rows, key=lambda i: (signals_val["speed"][i], val["row_id"][i]))

            for a, b in zip(order(candidates["track"]), order(candidates[target])):
                pairs.append((a, b, route, speed_bin, accel_bin))
        if not pairs:
            continue
        for lo, hi in ((19, 22), (19, 16), (16, 22), (19, 20)):
            l, h = MODELS.index(lo), MODELS.index(hi)
            gains = []
            for a, b, route, speed_bin, accel_bin in pairs:
                reverse = errors[a, h] + errors[b, l]
                direct = errors[a, l] + errors[b, h]
                gain = reverse - direct
                gains.append((gain, direct, reverse, int(val["environment_id"][a])))
                all_pairs.append(dict(target=target, cheap=lo, dear=hi, route=route,
                                      env=int(val["environment_id"][a]), speed_bin=speed_bin, accel_bin=accel_bin,
                                      track_row=int(val["row_id"][a]), target_row=int(val["row_id"][b]),
                                      gain_sum=float(gain), direct_mean=float(direct/2), reverse_mean=float(reverse/2)))
            gain, direct, reverse, env = np.asarray(gains).T
            summaries.append(dict(target=target, cheap=lo, dear=hi, n=len(gains),
                                  routes=len({x[2] for x in pairs}), envs=len(set(env)),
                                  api_p50_us=costs[lo]["api_p50_us"] + costs[hi]["api_p50_us"],
                                  service_p50_us=costs[lo]["service_p50_us"] + costs[hi]["service_p50_us"],
                                  direct_mean=float(direct.mean()/2), reverse_mean=float(reverse.mean()/2),
                                  improvement_pct=float(100*gain.mean()/reverse.mean()),
                                  win=int(sum(gain > TIE)), tie=int(sum(abs(gain) <= TIE)), loss=int(sum(gain < -TIE)),
                                  gain_p05=quantiles(gain, (.05,))[0],
                                  gain_p50=quantiles(gain, (.5,))[0], gain_p95=quantiles(gain, (.95,))[0],
                                  env_positive=int(sum(gain[env == x].mean() > TIE for x in set(env)))))
    return all_pairs, summaries


def validation_study(out, manifest, handoff, train, val, outputs, errors, timing):
    ds_config = load(handoff / "models/19/config.json")["dataset_file_sha256"]
    train_hash = check_hash(train, ds_config["train.npz"])
    with np.load(train) as data:
        s_train = signals(data["X"])
        train_routes = set(data["route_id"])
        train_env = set(data["environment_id"])
    assert not (train_routes & set(val["route_id"]) or train_env & set(val["environment_id"]))
    s_val = signals(val["X"])
    limits = {key: float(np.quantile(abs(s_train[key][s_train["valid"]]), .75))
              for key in ("ey", "vy", "tilt")}
    groups = group_state(s_val, limits)
    mirror = val["X"].copy()
    mirror[:, [1, 3, 5]] *= -1
    for offset in range(7, 217, 10):
        mirror[:, [offset+1, offset+4, offset+6, offset+8]] *= -1
    mirrored = signals(mirror)
    np.testing.assert_array_equal(groups, group_state(mirrored, limits))
    for name in ("ey", "vy", "lat_accel"):
        np.testing.assert_allclose(s_val[name], -mirrored[name], atol=1.e-12)
    np.testing.assert_array_equal(groups, group_state({k: v[::-1] for k, v in s_val.items()}, limits)[::-1])
    freeze = dict(
        source="TRAIN_ONLY; pooled Q75 of eligible absolute signals, no U/family/route fields used for thresholds",
        train_sha256=train_hash, manifest_sha256=MANIFEST_SHA, train_n=len(s_train["valid"]),
        train_usable=int(sum(s_train["valid"])), train_routes=len(train_routes), train_environments=len(train_env),
        development_n=len(groups), development_routes=len(set(val["route_id"])),
        development_environments=sorted(map(int, set(val["environment_id"]))),
        thresholds=limits, deadbands=dict(ey=.03, vy=.08), elapsed_projection_limit_s=.18,
        min_reference_speed_mps=2., tie_abs_normalized_mse=TIE,
        mirror_and_order_checked=len(groups), reeval_threshold_scales=[.8, 1., 1.2],
        applicability="Latest fresh matched RAW237 snapshot at decision time. Unknown defaults to incumbent.",
        state_evidence="MODEL_SELECTION_DEVELOPMENT_ONLY; require independent matched flight blocks before freeze",
        minimum_development_gate=dict(paired_n=100, paired_routes=20, positive_environments_of_six=4,
                                      minimum_mean_gain_pct=5.),
        input_contract=manifest["input_contract"])
    write_json(out, "state_freeze_candidate.json", freeze)
    rows, cross = [], []
    for label, mask in itertools.chain([("all", np.ones(len(groups), bool))],
                                      ((name, val["family_id"] == j) for j, name in enumerate(FAMILIES))):
        rows += row_stats(mask, outputs, errors, label, dict(cohort="label_audit", environment="all", scale=1.))
    for scale in (.8, 1., 1.2):
        states = group_state(s_val, {k: v*scale for k, v in limits.items()})
        envs = [("all", np.ones(len(groups), bool))]
        if scale == 1.:
            envs += [(int(e), val["environment_id"] == e) for e in np.unique(val["environment_id"])]
        for name in GROUPS:
            for env, use in envs:
                sel = (states == name) & use
                rows += row_stats(sel, outputs, errors, name,
                                  dict(cohort="visible", environment=env, scale=scale))
                if scale == 1.:
                    for j, family in enumerate(FAMILIES):
                        cross.append(dict(environment=env, state=name, audit_family=family,
                                          n=int(sum(sel & (val["family_id"] == j)))))
    write_csv(out, "state_error.csv", rows)
    mixed = {r["model"]: (r["api_p99_us"], r["service_p99_us"]) for r in timing if r["phase"] == "mixed"}
    frontier = []
    for group in GROUPS:
        peers = [r for r in rows if r["cohort"] == "visible" and r["environment"] == "all"
                 and r["scale"] == 1. and r["group"] == group]
        metrics = {r["model"]: (r["mean"], r["p99"], *mixed[r["model"]]) for r in peers}
        for r in peers:
            values = metrics[r["model"]]
            stronger = [m for m, other in metrics.items() if other != values
                        and all(a <= b for a, b in zip(other, values))]
            frontier.append(dict(group=group, model=r["model"], n=r["n"], mean=r["mean"],
                                 p99=r["p99"], api_p99_us=values[2], service_p99_us=values[3],
                                 dominated_by=" ".join(map(str, stronger))))
    write_csv(out, "model_frontier.csv", frontier)
    write_csv(out, "state_label_crosswalk.csv", cross)
    pairs, match = matched_rows(val, s_val, groups, errors, timing)
    write_csv(out, "matched_pairs.csv", pairs)
    write_csv(out, "matched_summary.csv", match)
    write_csv(out, "validation_rows.csv", [
        dict(row_id=int(val["row_id"][i]), route=int(val["route_id"][i]),
             environment=int(val["environment_id"][i]), group=groups[i], audit_family=FAMILIES[val["family_id"][i]],
             **{k: float(s_val[k][i]) for k in ("ey", "vy", "tilt", "speed", "lat_accel", "shift")},
             **{f"mse_{m}": float(errors[i, j]) for j, m in enumerate(MODELS)})
        for i in range(len(groups))])
    return limits, rows, match


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, default=DEFAULT_HANDOFF)
    parser.add_argument("--train", type=Path, default=TRAIN_ROOT / "train.npz")
    # Do not overwrite the archived table that used the old in/neutral mapping.
    parser.add_argument("--out", type=Path, default=RESULTS / "central_seven_state_v2")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(RESULTS):
        parser.error("--out must be inside the experiment results tree")
    out.mkdir(parents=True, exist_ok=True)
    handoff = args.handoff.resolve()
    manifest, val, outputs, errors, info, timing = verify_package(handoff)
    write_json(out, "package_validation.json", info)
    write_csv(out, "model_timing.csv", timing)
    validation_study(out, manifest, handoff, args.train, val, outputs, errors, timing)


if __name__ == "__main__":
    main()
