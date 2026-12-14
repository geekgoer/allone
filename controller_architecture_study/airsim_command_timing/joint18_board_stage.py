"""Freeze, measure and score phase-specific RAW237 on the release001 IP37 service."""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import socket
import subprocess
from time import monotonic, sleep

import numpy as np

from .joint18_catalog import BINS, BUNDLE, RESULTS, pareto
from .run_fullroute import read
from .run_single_period_contrast import digest

SOURCE = RESULTS / 'central_joint18_offline_20261207_001'
MODELS = range(1, 19)
GOLDEN_TOLERANCE = 1e-4


def frozen_files():
    return [SOURCE / 'development_predictions.npz', SOURCE / 'development_rows.json',
            BUNDLE / 'dpu_model_registry.json', BUNDLE / 'normalization.json', BUNDLE / 'pool237_runner',
            BUNDLE / 'windows/pool237_udp.py']


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    registry = read(BUNDLE / 'dpu_model_registry.json')
    rows = read(SOURCE / 'development_rows.json')
    assert len(rows) == 846 and Counter(r['split'] for r in rows) == {'development': 423, 'heldout': 423}
    files = frozen_files() + [BUNDLE / 'golden' / (r['id'] + '.txt') for r in registry['models']]
    with (out / 'phase_freeze.json').open('x', encoding='utf-8') as f:
        json.dump(dict(revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                       source_sha256={p.as_posix(): digest(p) for p in files},
                       requests=len(rows)*len(MODELS), order='model ID then historical row; accepted first runs retained',
                       wire_tag_hex=registry['wire_tag_hex'], normalized=False, golden_rows_per_model=32), f, indent=2)


def capture(out, host, port):
    identity = read(out / 'phase_freeze.json')
    for p, expected in identity['source_sha256'].items():
        if digest(Path(p)) != expected:
            raise ValueError('frozen input changed: ' + p)
    spec = spec_from_file_location('release001_wire', BUNDLE / 'windows/pool237_udp.py')
    codec = module_from_spec(spec)
    spec.loader.exec_module(codec)
    registry = read(BUNDLE / 'dpu_model_registry.json')
    client = codec.Client(host, port, int(identity['wire_tag_hex'], 16), timeout_ms=110)
    raw = np.load(SOURCE / 'development_predictions.npz')['raw237']

    def measure(model, vector):
        try:
            response = client.infer(model, vector)
            return dict(outcome='reply', **response)
        except (OSError, ValueError) as e:
            return dict(outcome='timeout' if isinstance(e, socket.timeout) else 'fault',
                        error=str(e), sequence=client.sequence)

    def record(path, plan, refs=None):
        have = set()
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                prior = json.loads(line)
                key = (prior['model'], prior['row'])
                if key in have:
                    raise ValueError('repeated first attempt: ' + str(key))
                have.add(key)
                if refs is not None and not prior['pass']:
                    raise RuntimeError('previous golden failure kept in ' + str(path))
        with path.open('a', encoding='utf-8', buffering=1) as file:
            for m, i, x in plan:
                if (m, i) in have:
                    continue
                row = dict(model=m, row=i, **measure(m, x))
                if refs is not None:
                    row['expected'] = refs[m][i]
                    row['pass'] = row.get('status') == 0 and max(
                        abs(a-b) for a, b in zip(row['expected'], row['U_raw_physical'])) <= GOLDEN_TOLERANCE
                file.write(json.dumps(row, allow_nan=False) + '\n')
                if refs is not None and not row['pass']:
                    raise RuntimeError(f'golden model {m} row {i} failed')

    try:
        gold = {m['numeric_id']: np.loadtxt(BUNDLE / 'golden' / (m['id'] + '.txt')) for m in registry['models']}
        assert all(data.shape == (32, 245) for data in gold.values())
        record(out / 'board_goldens.jsonl',
               ((m, i, x[:237]) for m in MODELS for i, x in enumerate(gold[m])),
               {m: data[:, 237:241].tolist() for m, data in gold.items()})
        record(out / 'phase_requests.jsonl', ((m, i, x) for m in MODELS for i, x in enumerate(raw)))
        # Repeat a frozen 5 -> alternate -> 5 sequence at the same 12 inputs for each candidate.
        same_inputs = np.linspace(0, len(raw)-1, 12, dtype=int)
        order = [m for alt in (9, 12, 13, 11) for _ in same_inputs for m in (5, 5, alt, alt, 5)]
        indexes = [(i, raw[x]) for i, x in enumerate(np.tile(np.repeat(same_inputs, 5), 4))]
        record(out / 'switch_requests.jsonl', ((m, i, x) for m, (i, x) in zip(order, indexes)))
    finally:
        client.close()


def nz(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


def run_board(out, host, port, capture_requests=capture, finish=None, ssh_options=(),
              *, private_directory='tcs_joint18_stage2'):
    import shlex

    def command(script):
        board = shlex.join(['ssh', '-o', 'BatchMode=yes', 'axu3egb', script])
        return ['ssh', '-o', 'BatchMode=yes', *ssh_options, 'vitis-vm', board]

    def remote(script):
        return subprocess.check_output(command(script), text=True)

    base = '/home/root/board_package_requant18_release001'
    pattern = ('pool237_runner', 'ps_central_admission', 'ps_onboard', 'ps_adaptive',
               'ps_obligation', 'tail_recovery', 'benchmark_segments')
    snapshots = remote('ps; netstat -anu')
    if any(p in snapshots for p in pattern) or f':{port} ' in snapshots:
        raise RuntimeError('board or dedicated port busy')
    verification = remote(f'sha256sum {base}/pool237_runner {base}/normalization.json {base}/dpu_model_registry.json')
    artifacts = verification.splitlines()
    files = ('pool237_runner', 'normalization.json', 'dpu_model_registry.json')
    prefix = len(list(out.glob('board_service_*.txt')))
    (out / f'board_checks_{prefix}.log').write_text(snapshots+verification, encoding='utf-8')
    if len(artifacts) != 3 or any(row.split()[0]!=digest(BUNDLE/f)
                                  for row, f in zip(artifacts, files)):
        raise RuntimeError('resident board release checksums differ')
    if private_directory not in ('tcs_joint18_stage2','route_b_sched_bench'):
        raise ValueError('unexpected board work directory prefix')
    work = remote(f'mktemp -d /home/root/{private_directory}_XXXXXX').strip()
    (out / f'board_service_{prefix}.txt').write_text(work+'\n', encoding='utf-8')
    script = (f'cd {shlex.quote(work)} || exit 1; {base}/pool237_runner serve --port {port} '
              f'--inputs {base}/inputs_raw.txt --warmup 100 --out phase & '
              'worker=$!; trap \'kill -TERM "$worker" 2>/dev/null || :\' EXIT; read ignored; '
              'kill -TERM "$worker" 2>/dev/null || :; wait "$worker"')
    log = out / f'model_server_{prefix}.log'
    with log.open('xb') as stream, subprocess.Popen(command(script), stdin=subprocess.PIPE,
             stdout=stream, stderr=subprocess.STDOUT) as srv:
        try:
            limit = monotonic()+30
            while 'READY family=independent237' not in log.read_text(encoding='utf-8', errors='replace'):
                if srv.poll() is not None or monotonic()>limit:
                    raise RuntimeError('board server failed to start: '+str(log))
                sleep(.2)
            capture_requests(out, host, port)
        finally:
            srv.stdin.close()
            if srv.poll() is None:
                srv.wait(timeout=12)
            (finish or summary)(out)


def summary(out):
    data = np.load(SOURCE / 'development_predictions.npz')
    tags = read(SOURCE / 'development_rows.json')
    scale = np.asarray(read(BUNDLE / 'normalization.json')['u_std'], dtype=np.float32)
    requests = nz(out / 'phase_requests.jsonl')
    good = {m: [] for m in MODELS}
    by_model = {m: [] for m in MODELS}
    for row in requests:
        by_model[row['model']].append(row)
        if row.get('status') == 0:
            good[row['model']].append(row)
    result = dict(requests_expected=18*len(tags), first_attempts=len(requests),
                  golden_pass=sum(r['pass'] for r in nz(out / 'board_goldens.jsonl')),
                  switches=nz(out / 'switch_requests.jsonl'), stages={}, models={})
    for m in MODELS:
        valid = good[m]
        report = dict(first_attempts=len(by_model[m]), successes=len(valid),
                      outcomes=dict(Counter(r.get('status', r['outcome']) for r in by_model[m])),
                      saturation_rows=sum(r.get('saturated_input_channels', 0)>0 for r in by_model[m]),
                      costs={}, groups={})
        for field in ('run_api_wall_us', 'board_service_us', 'rtt_us'):
            values = [r[field] for r in valid]
            report['costs'][field] = dict(p50=float(np.percentile(values,50)), p99=float(np.percentile(values,99)),
                                           max=max(values)) if values else None
        for split in ('development', 'heldout'):
            groups = report['groups'][split] = {}
            for group in BINS:
                bucket = [r for r in valid if tags[r['row']]['split']==split and tags[r['row']]['group']==group]
                ids = [r['row'] for r in bucket]
                if not ids:
                    continue
                delta = np.array([r['U_raw_physical'] for r in bucket])-data['teacher'][ids]
                fp = (data[f'model_{m}'][ids]-data['teacher'][ids])/scale
                err = (delta/scale)**2
                per_flight = {i: float(np.mean(err[[tags[j]['flight']==i for j in ids]]))
                              for i in sorted({tags[j]['flight'] for j in ids})}
                groups[group] = dict(rows=len(ids), int8_mse=float(np.mean(err)), fp32_mse=float(np.mean(fp**2)),
                                     int8_channel_rmse=np.sqrt(np.mean(delta**2, axis=0)).tolist(), flights=per_flight)
        result['models'][str(m)] = report
    for stage in BINS:
        result['stages'][stage] = pareto([
            (r['costs']['run_api_wall_us']['p99'], r['groups']['development'][stage]['int8_mse'], int(m))
            for m, r in result['models'].items()
            if r['successes']==len(tags) and stage in r['groups']['development']])
    (out / 'phase_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'capture', 'summary', 'run-board'))
    parser.add_argument('out', type=Path)
    parser.add_argument('--host', default='192.168.77.2')
    parser.add_argument('--port', type=int, default=5243)
    args=parser.parse_args()
    if args.mode in ('capture', 'run-board'):
        (capture if args.mode=='capture' else run_board)(args.out, args.host, args.port)
    else:
        (freeze if args.mode == 'freeze' else summary)(args.out)
