"""Audit the separately gated real-time switch hook, including refusal paths."""
import argparse
from pathlib import Path

from .complement_plan import freeze
from .constrained_flight import OUT,frozen_rows
from .pilot_runtime import read,write
from ..airsim_command_timing.admission_trial_identity import reconcile
from ..airsim_command_timing.gate_risk_audit import emit

STAGE='live_switch_check'


def prepare(folder):
    rows=frozen_rows('tech_fixed')
    a=rows[0]
    h=next(r for r in rows if r['arm']=='H')
    test=[]
    for i,(mode,arm) in enumerate((('allow',a),('stale',a),('existing_mid',h)),1):
        c=dict(arm['case'],recovery=dict(arm['case']['recovery'],
            constrained_technical=dict(mode=mode,release_ns=int(arm['begin']*1e6))))
        test.append(dict(arm,id='probe_'+mode,case=c,arm=mode,batch=STAGE,order=i))
    freeze(folder,STAGE,test)


def audit(folder,dest):
    evidence=[]
    for q in read(folder/'freeze'/f'{STAGE}.json'):
        p=folder/STAGE/q['id']
        m=folder/STAGE/'positions'/f"{q['id']}.json"
        if not (p/'result.json').exists():
            evidence.append(dict(mode=q['arm'],valid=False,reason=read(m).get('reason') if m.exists() else 'not_run'))
            continue
        d=read(p/'result.json')
        c=read(p/'config.json')
        wire,problems=reconcile(d,read(p/'adoption_wire.json'),read(m)['nonce'],
            d['server_origin_ns'],c['trial_command_base'])
        jobs={j['release_ms']:j for j in d['requests']}
        j=jobs[q['begin']]
        branch=j.get('constrained_technical',{})
        actual=j.get('inferred_model')
        evt={e['id']:e for e in wire[j['vehicle']]['events']}
        def on_time(x):
            e=evt.get(x['tag'],{})
            return bool(e and x.get('cutoff_ns') is not None and
                        e['adopted_ns']<=d['server_origin_ns']+x['cutoff_ns'])
        trail=[jobs[t] for t in (q['begin']+106,q['begin']+212)]
        followed=all(y.get('inferred_model')==25 and on_time(y) for y in trail)
        works=(not problems and bool(branch) and on_time(j) and followed and
               j['model']==25 and actual==(26 if q['arm']=='allow' else 25) and
               branch.get('committed')==(q['arm']=='allow') and
               (q['arm']!='existing_mid' or branch.get('mid_already_reserved')) and
               (q['arm']!='stale' or not branch.get('matching_version')))
        evidence.append(dict(mode=q['arm'],valid=bool(works),record=read(m)['state'],model=actual,planned=j['model'],tag=j['tag'],
            release_ms=q['begin'],decision=branch,adopt_ms=(evt[j['tag']]['adopted_ns']-d['server_origin_ns'])/1e6
                if j['tag'] in evt else None,successor_tags=[y['tag'] for y in trail],successor_models=[y.get(
                'inferred_model') for y in trail],successors_ok=followed,identity_errors=problems))
    dest.mkdir(exist_ok=True,parents=True)
    emit(dest/'live_technical.csv',evidence)
    write(dest/'live_technical.json',evidence)
    print('technical switch',[(x['mode'],x['valid'],x.get('model')) for x in evidence],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','audit'))
    p.add_argument('folder',type=Path)
    p.add_argument('--dest',type=Path,default=OUT/'policy')
    a=p.parse_args()
    if a.mode=='freeze':prepare(a.folder)
    else:audit(a.folder,a.dest)
