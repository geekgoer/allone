"""Pair fixed and single-window adaptive trials on isolated AirSim and Zynq."""

import argparse
from pathlib import Path
import json
from math import dist
import shlex
import subprocess
from time import sleep

from .probe_blocks import LocalRpc


VEHICLES = ('Drone1', 'Drone2', 'Drone3')
PREVIEW_GATE = dict(x_m=1.05, y_m=.15, projected_offset_trigger_m=.24,
                    response_lead_ms=395)


def write_specs(output, joint, timing=False):
    calibration = Path(__file__).resolve().parents[2] / 'configs/thrust_calibration.json'
    layout = dict(duration=5, segments=[dict(start_time=0, duration=5,
        coefficients=[[0, 1.4, 0, 0, 0, 0], [0,0,.27,0,0,0] if joint or timing else [0]*6, [-3]+[0]*5],
        heading_orientation=[1, 0, 0, 0])])
    for file, adaptive in (('fixed.json', False), ('adaptive.json', True)):
        spec = dict(layout=layout, calibration=json.loads(calibration.read_text(encoding='utf-8')),
                    adaptive=adaptive)
        if joint:
            spec['preview_gate'] = PREVIEW_GATE
        (output/file).write_text(json.dumps(spec)+'\n', encoding='utf-8')


def remote_shell(args, command):
    board = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', args.board, command]
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',*getattr(args,'jump_options',()),
            args.jump, shlex.join(board)] if args.jump else board


def remote(args, spec):
    extra = ['--whole-model-study'] if getattr(args,'whole_model_study',False) else []
    if getattr(args,'joint18',False):
        extra = ['--joint18']
    command=shlex.join(['exec', args.binary, args.sim_host, str(args.port), spec,*extra])
    if getattr(args,'stage',None) in ('six-elastic','six-gust45') or getattr(args,'isolated_trial',False):
        command='printf "FALCON_BOARD_PID=%s\\n" "$$" >&2; '+command
    return remote_shell(args,command)


def verify(result, joint=False, timing=None):
    requests = result['requests']
    if (len(requests) != (21 if joint or timing else 12) or not result['clock_consistent'] or
            not all(result['receiver_guards'].values())):
        return False
    for index, row in enumerate(requests):
        if (row['index'] != index or row['status'] != 'adopted' or
                not row['reserved_begin_ns'] <= row['release_ns'] <= row['ready_ns']
                <= row['dpu_start_ns'] <= row['dpu_done_ns'] <= row['adoption_upper_ns']
                <= row['cutoff_ns'] <= row['reserved_end_ns'] or
                row['receipt_ns'] > row['reserved_end_ns']):
            return False
    if any(a['reserved_end_ns'] > b['reserved_begin_ns'] for a, b in zip(requests, requests[1:])):
        return False
    if timing:
        key = requests[timing['round']*3+1]
        treatment = key.get('timing_intervention', {})
        return (result['timing'] and not result['decisions'] and key['vehicle']=='Drone2' and
                all(r['model']==5 for r in requests) and treatment.get('delay_ms')==timing['delay_ms'] and
                treatment.get('frozen')==('raw237' in timing) and
                key['command_send_ns']-key['dpu_done_ns']>=timing['delay_ms']*1_000_000)
    if joint:
        if len(result['decisions']) != 1:
            return False
        decision, = result['decisions']
        jointly_edited = requests[6:8]
        if (decision['state_reads'] != list(VEHICLES[:2]) or
            [row['vehicle'] for row in jointly_edited] != decision['actual_order'] or
            any(r['model'] != 5 or r['release_ns'] != r['original_release_ns']
                for r in requests if r not in jointly_edited)):
            return False
        if not decision['installed']:
            return all(r['model'] == 5 and r['release_ns'] == r['original_release_ns']
                       for r in jointly_edited)
        target = jointly_edited[0]
        return (result['adaptive'] and decision['triggered'] and target['model'] == 11 and
                target['vehicle'] == decision['target'] and jointly_edited[1]['model'] == 5 and
                decision['finished_ns'] < target['release_ns'] < target['original_release_ns'])
    change = requests[6]
    if any(row['model'] != 5 or row['release_ns'] != row['original_release_ns']
           for row in requests if row['index'] != 6):
        return False
    if not result['adaptive']:
        return not result['decisions'] and change['model'] == 5 and (
            change['release_ns'] == change['original_release_ns'])
    decisions = result['decisions']
    if len(decisions) != 1:
        return False
    decision = decisions[0]
    return (decision['installed'] and decision['matched'] and
            decision['version'] == change['previous_tag'] and change['model'] == 11 and
            decision['finished_ns'] < change['release_ns'] < change['original_release_ns'] and
            decision['new_release_ns'] == change['release_ns'])


def passage_metrics(requests, gate):
    """Compare lateral error on the same geometric plane; sample at control updates."""
    result = {}
    for v in VEHICLES:
        samples = [row['position'] for row in requests if row['vehicle'] == v and 'position' in row]
        offsets = [abs(y-.27*(x/1.4)**2) for x, y, _ in samples if x >= .65]
        at_plane = None
        for a,b in zip(samples, samples[1:]):
            if a[0] <= gate['x_m'] < b[0]:
                fraction = (gate['x_m']-a[0])/(b[0]-a[0])
                at_plane = abs(a[1]+fraction*(b[1]-a[1])-gate['y_m'])
                break
        result[v] = dict(abs_lateral_at_plane_m=at_plane, maximum_tracking_offset_after_x_065_m=
                         max(offsets, default=None), sampled_positions=len(samples))
    return result


def trial(args, client, adaptive, name, intervention=None):
    import airsim

    spec = args.remote_dir.rstrip('/') + ('/adaptive.json' if adaptive else '/fixed.json')
    with (args.output / f'{name}.log').open('w', encoding='utf-8') as stderr:
        with subprocess.Popen(remote(args, spec), encoding='utf-8', stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=stderr) as ps:
            try:
                ps.stdin.reconfigure(newline='\n')
                for line in ps.stdout:
                    if line.lstrip().startswith('{"ready":true}'):
                        break
                else:
                    raise RuntimeError(f'PS failed to start. See {name}.log')
                client.reset()
                client.simPause(False)
                for v in VEHICLES:
                    client.enableApiControl(True, vehicle_name=v)
                    if not client.armDisarm(True, vehicle_name=v):
                        raise RuntimeError(f'arming failed for {v}')
                for takeoff in [client.takeoffAsync(timeout_sec=6, vehicle_name=v) for v in VEHICLES]:
                    takeoff.join()
                client.simPause(True)
                for v in VEHICLES:
                    initial = airsim.KinematicsState()
                    offset, lateral = (-.34,-.78) if (args.joint or intervention) and v==args.offset_vehicle else (0.,0.)
                    initial.position = airsim.Vector3r(0, offset, -3)
                    initial.linear_velocity = airsim.Vector3r(1.4, lateral, 0)
                    client.simSetKinematics(initial, True, vehicle_name=v)
                client.simPause(False)
                go = 'GO' if intervention is None else 'GO '+json.dumps(intervention)
                stdout, _ = ps.communicate(input=go+'\n', timeout=9)
                if ps.returncode:
                    raise RuntimeError(f'PS run failed. See {name}.log')
                result = json.loads(stdout.splitlines()[-1])
                with LocalRpc(args.port, args.sim_host) as rpc:
                    result['last_packets'] = {v: json.loads(rpc.call('falconFeatureRead', v))
                                              for v in VEHICLES}
                    server_now = rpc.call('falconTraceClock')
                    last = result['last_packets']['Drone1']
                    tag = last['applied_id'] if last else 0
                    # Both attempts must be rejected at the receiver. Neither
                    # injects a valid setpoint or changes the scheduling trace.
                    result['receiver_guards'] = {
                        'expired_rejected': not rpc.call('falconFeatureCommand', 'Drone1', 1000, tag,
                                                        server_now, 0., 0., 0., .6),
                        'wrong_version_rejected': not rpc.call('falconFeatureCommand', 'Drone1', 1000, tag+1,
                                                              server_now+30_000_000, 0., 0., 0., .6),
                    }
                result['collisions'] = {v: bool(client.simGetCollisionInfo(vehicle_name=v).has_collided)
                                        for v in VEHICLES}
                if args.joint or intervention:
                    result['passage_metrics'] = passage_metrics(result['requests'], PREVIEW_GATE)
                    if result['decisions']:
                        decision = result['decisions'][0]
                        deadline = next((a['preview_due_ns'] for a in decision['assessments']
                                         if a['vehicle'] == decision['target']), None)
                        command = next((r for r in result['requests'][6:8]
                                        if r['vehicle'] == decision['target']), {})
                        result['preview_slack_ms'] = ((deadline-command['adoption_upper_ns'])/1e6
                            if deadline is not None and 'adoption_upper_ns' in command else None)
                result['passed'] = verify(result, args.joint, intervention)
                if args.joint and result['passed']:
                    decision = result['decisions'][0]
                    expected_target = args.offset_vehicle if args.offset_vehicle in VEHICLES[:2] else None
                    expected_install = adaptive and expected_target is not None
                    if expected_install and expected_target == 'Drone1':
                        # Independent oracle for the already-first aircraft:
                        # its new release is 362 ms and reserve is 21 ms.
                        due = next(a['preview_due_ns'] for a in decision['assessments']
                                   if a['vehicle'] == expected_target)
                        expected_install = due is not None and due >= 383_000_000
                    result['passed'] = (decision['target'] == expected_target and
                                        decision['installed'] == expected_install)
                (args.output/f'{name}.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
                return result
            finally:
                client.simPause(True)
                if ps.poll() is None:
                    ps.kill()


def paired_timing(args, client):
    comparisons = []
    for phase, cycle in (('approach',1),('correction',2)):
        config = dict(round=cycle, delay_ms=0)
        capture = trial(args, client, False, f'{phase}_capture', config)
        if not capture['passed']:
            raise RuntimeError(f'{phase} input capture did not complete')
        slot = cycle*3+1
        raw = capture['requests'][slot]['timing_intervention']['raw237']
        for pair, order in enumerate(((0,40),(40,0),(0,40)), start=1):
            pair_runs = {delay: trial(args, client, False, f'{phase}_{pair}_{delay}',
                         dict(config,delay_ms=delay,raw237=raw)) for delay in order}
            early, late = pair_runs[0], pair_runs[40]
            a = early['requests'][slot] if early['passed'] else {}
            b = late['requests'][slot] if late['passed'] else {}
            item = dict(phase=phase, pair=pair, order=order, matched=False)
            if a and b:
                sample_pos_delta = dist(a['position'],b['position'])
                sample_velocity_delta = dist(a['velocity'],b['velocity'])
                age = lambda r: (r['adopt_server_ns']-r['sample_server_ns'])/1e6
                delay = age(b)-age(a)
                e = early['passage_metrics']['Drone2']['abs_lateral_at_plane_m']
                l = late['passage_metrics']['Drone2']['abs_lateral_at_plane_m']
                same_command = (a['timing_intervention']['raw237']==b['timing_intervention']['raw237']==raw and
                                a['physical_output']==b['physical_output'] and a['command_wire']==b['command_wire'])
                item.update(delay_observed_ms=delay, sample_pos_delta_m=sample_pos_delta,
                            sample_velocity_delta_mps=sample_velocity_delta, identical_command=same_command,
                            early_offset_m=e, late_offset_m=l,
                            early_clearance_gain_m=l-e if e is not None and l is not None else None,
                            matched=(same_command and sample_pos_delta<=.025 and sample_velocity_delta<=.12
                                     and 32<=delay<=48 and e is not None and l is not None))
            comparisons.append(item)
            print(item,flush=True)
    (args.output/'timing_summary.json').write_text(json.dumps(comparisons,indent=2)+'\n',encoding='utf-8')
    return 0 if all(p['matched'] for p in comparisons) else 2


def main():
    import airsim

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sim-host', default='192.168.77.1')
    p.add_argument('--port', type=int, default=41593)
    p.add_argument('--jump', default='vitis-vm')
    p.add_argument('--board', default='axu3egb')
    p.add_argument('--remote-dir')
    p.add_argument('--binary')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--single-pair', action='store_true')
    p.add_argument('--specs-only', action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--joint', action='store_true', help='use the shared two-aircraft reservation and curved reference')
    mode.add_argument('--timing', action='store_true', help='replay identical DPU commands with a single delivery delay')
    p.add_argument('--offset-vehicle', choices=(*VEHICLES, 'none'), default='Drone2')
    args = p.parse_args()
    if args.timing and args.offset_vehicle!='Drone2':
        p.error('timing pair uses the disturbed Drone2')
    if not args.specs_only and (not args.remote_dir or not args.binary):
        p.error('board runtime requires --remote-dir and --binary')
    args.output.mkdir(parents=True)
    if args.specs_only:
        write_specs(args.output, args.joint, args.timing)
        return 0
    client = airsim.MultirotorClient(ip=args.sim_host, port=args.port, timeout_value=10)
    if not client.ping():
        raise RuntimeError('isolated Blocks unavailable')
    if args.timing:
        return paired_timing(args,client)
    order = (False, True) if args.single_pair else (False, True, True, False)
    results = []
    for i, adaptive in enumerate(order, start=1):
        name = f'{i:02d}_{"adaptive" if adaptive else "fixed"}'
        result = trial(args, client, adaptive, name)
        results.append(dict(name=name, passed=result['passed'], requests=len(result['requests']),
                            adopted=sum(row['status']=='adopted' for row in result['requests']),
                            offset_vehicle=args.offset_vehicle, collisions=result['collisions'],
                            decisions=result['decisions']))
        print(results[-1], flush=True)
        sleep(.2)
    (args.output/'summary.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
    return 0 if all(r['passed'] for r in results) else 2


if __name__ == '__main__':
    raise SystemExit(main())
