"""Verify the frozen AirSim build and recompute device-to-flight-controller receipts offline."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


RESULTS = Path('controller_architecture_study/results')
TRIALS = RESULTS/'central_segment_live_preflight_20261208_001'
BUILD = RESULTS/'central_turn_score_20261206_001'
EXPECTED_DLL = '9c09ed6582879edf8abe2557566b4bded0f8ec6189aa8fb3dee77bc57a7cba66'
DLL = 'Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
SOURCE = BUILD/'Blocks_audit/Plugins/AirSim/Source'
INCLUDE = SOURCE/'AirLib/include'
CHAIN = (
    SOURCE/'Vehicles/Multirotor/tagged_multirotor_server.hpp',
    INCLUDE/'common/falcon_features/feature_telemetry.hpp',
    INCLUDE/'common/AirSimSettings.hpp', INCLUDE/'common/SteppableClock.hpp',
    SOURCE/'SimMode/SimModeWorldBase.h', SOURCE/'SimMode/SimModeWorldBase.cpp',
    SOURCE/'Vehicles/Multirotor/SimModeWorldMultiRotor.cpp', SOURCE/'Vehicles/Multirotor/MultirotorPawnSimApi.cpp',
    INCLUDE/'physics/World.hpp', INCLUDE/'physics/PhysicsBody.hpp', INCLUDE/'physics/PhysicsBodyVertex.hpp',
    INCLUDE/'vehicles/multirotor/MultiRotorPhysicsBody.hpp', INCLUDE/'vehicles/multirotor/RotorActuator.hpp',
    INCLUDE/'common/FirstOrderFilter.hpp', INCLUDE/'physics/FastPhysicsEngine.hpp',
    INCLUDE/'vehicles/multirotor/firmwares/simple_flight/SimpleFlightApi.hpp',
)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summary(n, values):
    out = {'planned': n, 'matched': len(values)}
    if values:
        fields = ('receive_to_take_ms', 'take_to_adopt_ms', 'receive_to_adopt_ms', 'sample_to_adopt_ms')
        for key in fields:
            series = [r[key] for r in values]
            out[key] = {'min': min(series), 'median': median(series), 'max': max(series)}
        out['all_on_time'] = all(v['on_time'] for v in values) and len(values)==n
    return out


def audit():
    old = read(TRIALS/'preflight_audit.json')
    for name, expected in old['evidence'].items():
        if digest(TRIALS/name) != expected:
            raise ValueError(f'old evidence changed: {name}')
    assets = [BUILD/'Blocks_audit'/DLL, RESULTS/'central_turn_models_20261207_001/Blocks_audit'/DLL,
              TRIALS/'Blocks_joint18'/DLL]
    dlls = {p.as_posix():digest(p) for p in assets}
    if set(dlls.values()) != {EXPECTED_DLL} or read(TRIALS/'duel_freeze.json')['sim_sha'] != EXPECTED_DLL:
        raise ValueError('source snapshot and flown plugin are not the frozen build')
    settings = read(TRIALS/'Blocks_joint18/diagnostic_settings.json')
    if settings['SimMode']!='Multirotor' or any(settings['Vehicles'][v]['VehicleType']!='SimpleFlight' for v in ('Drone1','Drone2')):
        raise ValueError('unexpected flight mode')
    if (settings.get('ClockType','SteppableClock')!='SteppableClock' or settings.get('ClockSpeed',1)!=1 or
            settings.get('PhysicsEngineName','FastPhysicsEngine')!='FastPhysicsEngine'):
        raise ValueError('unexpected physics or clock mode')
    rows = []
    counts = Counter()
    invalid = []
    for spec in read(TRIALS/'duel_freeze.json')['trials']:
        name = spec['name']
        path = TRIALS/'duel'/name
        raw,journals = read(path/'result.json'),read(path/'adoption_audit.json')
        probe = {j['tag'] for j in raw['duel']['requests']}
        if len(probe)!=2:
            raise ValueError(f'{name}: two planned probe records required')
        events = defaultdict(list)
        for v, j in journals.items():
            if j['vehicle'] != v or not j['enabled']:
                raise ValueError(f'{name}: invalid journal for {v}')
            for event in j['events']:
                events[v,event['id']].append(event)
        for r in raw['requests']:
            v,tag = r['vehicle'],r['tag']
            category = 'probe' if tag in probe else 'regular'
            counts[v,category]+=1
            rec=dict(trial=name,vehicle=v,tag=tag,kind=category,model=r['model'],release_ns=r['release_ns'],
                     origin_ns=raw['server_origin_ns'],previous=r['sample_adopted_id'])
            candidates = [e for e in events[v,tag] if e['accepted'] and e['previous']==rec['previous'] and
                          e['expires_ns']==raw['server_origin_ns']+r['cutoff_ns'] and
                          0<r['sample_server_ns']<=e['received_ns']<=e['taken_ns']<=e['adopted_ns']]
            if len(candidates)!=1:
                invalid.append(dict(rec,matching_journal_entries=len(candidates)))
                continue
            e = candidates[0]
            rows.append(dict(rec,sample_ns=r['sample_server_ns'],received_ns=e['received_ns'],taken_ns=e['taken_ns'],
                             adopted_ns=e['adopted_ns'],on_time=e['adopted_ns']<=e['expires_ns'],
                             receive_to_take_ms=(e['taken_ns']-e['received_ns'])/1e6,
                             take_to_adopt_ms=(e['adopted_ns']-e['taken_ns'])/1e6,
                             receive_to_adopt_ms=(e['adopted_ns']-e['received_ns'])/1e6,
                             sample_to_adopt_ms=(e['adopted_ns']-r['sample_server_ns'])/1e6))
    summaries = {v:{k:summary(counts[v,k], [r for r in rows if r['vehicle']==v and r['kind']==k])
                    for k in ('probe','regular')} for v in ('Drone1','Drone2')}
    return dict(dll_sha256=dlls, source_sha256={p.as_posix():digest(p) for p in CHAIN},
                build_log_sha256=digest(BUILD/'blocks_build.log'), old_evidence_sha256=digest(TRIALS/'preflight_audit.json'),
                old_files_verified=len(old['evidence']), timing=summaries, unmatched=invalid, commands=rows,
                unobserved=['physics_step_index','rotor_input','filtered_output','rotor_wrench','integration_wrench'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    data=audit()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(data['timing'],indent=2))
