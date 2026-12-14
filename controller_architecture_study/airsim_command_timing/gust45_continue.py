"""Resume the fixed 36-position gust experiment without an initial-pairing launch gate."""
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

import numpy as np

from .collision_study import TECHNICAL_LOG
from .gust45 import (FIXED, RESULTS, admitted, entry, fixed, job_key, logged_proposals,
                     materialize_trial, route_jobs, run, shape_key, state_signal, thresholds,
                     wind_measure, wind_spec, without_replacing)
from .run_fullroute import read
from .run_single_period_contrast import digest


WAKE_MS=22
PREVIOUS=RESULTS/'central_45_route_gust_20261214_001'
EXPECTED_ARM='f057140086cebca27a55b17a86067533ae18117627869e585a0c66dcb90f9aa4'
ARM_PATH='arm_resources/ps_central_admission'
RUNTIME_FILES=(ARM_PATH,'goldens_board.json','plugin_hash.txt')
CONTROL_SOURCES=('gust45.py','gust45_continue.py','large_pool_flight.py','run_fullroute.py',
                 'run_central_admission.py','resource_pipeline.hpp','fleet24_calendar.hpp')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def atomic(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)


def registered_run(out,row,execute):
    registry=out/'positions'
    registry.mkdir(exist_ok=True)
    name=row['id'];folder=out/name;marker=registry/(name+'.json');saved=folder/'measurement.json'
    if marker.exists() or folder.exists():
        rec=read(marker) if marker.exists() else dict(id=name,nonce=None,batch=row.get('batch','development'))
        if rec.get('state') not in ('complete','failed','not_admitted','interrupted'):
            rec.update(state='interrupted',resumed_utc=stamp(),reason='preserved first attempt')
            atomic(marker,rec)
        return read(saved) if saved.exists() else dict(finished=False,reason=rec.get('reason',rec['state']))
    rec=dict(id=name,nonce=uuid4().hex,batch=row.get('batch','development'),order=row.get('order'),
             state='started',started_utc=stamp())
    atomic(marker,rec)
    try:
        result=execute(rec['nonce'])
    except Exception as exc:
        rec.update(state='failed',ended_utc=stamp(),reason=repr(exc))
        atomic(marker,rec)
        raise
    rec.update(state='not_admitted' if result.get('not_admitted') else 'complete' if result.get('finished') else 'failed',
               ended_utc=stamp(),reason=result.get('error') or result.get('reason'),timing=result.get('timing'))
    atomic(marker,rec)
    return result


def execute_rows(out,args,client,profile,rows,bounds=None):
    scores={}; blocked=out/'branch_stops.json'
    for row in rows:
        arm=row['arm'];stops=read(blocked) if blocked.exists() else {}
        if arm in stops:
            scores[row['id']]=dict(finished=False,reason=stops[arm]);continue

        def execute(nonce):
            args.trial_nonce=nonce
            score=run(out,args,client,profile,row,bounds)
            folder=out/row['id'];raw_path=folder/'result.json'
            if raw_path.exists():
                raw=read(raw_path)
                if raw.get('trial_id')!=nonce:
                    raise ValueError('board result belongs to a different trial')
                if any(j.get('inferred_model',16)!=16 for j in raw['requests']):
                    raise ValueError('board ran a different model')
                if arm in ('B','C2'):
                    _,grid,_=materialize_trial(row,profile,bounds)
                    if [job_key(j) for j in raw['requests']]!=[job_key(j) for j in grid]:
                        raise ValueError('board changed the reserved release grid')
                    if any(j['status']=='unused_opportunity' for j,g in zip(raw['requests'],grid) if not g.get('optional')):
                        raise ValueError('board dropped a mandatory reservation from the plan')
            wind=folder/'wind.json'
            if wind.exists() and read(wind).get('error'):
                # Reset and probe zero before a later trial uses the environment.
                import airsim
                client.simSetWind(airsim.Vector3r())
                atomic(folder/'wind_recovery.json',dict(zero_reset_utc=stamp()))
            return score

        try:
            scores[row['id']]=registered_run(out,row,execute)
        except (ConnectionError,TimeoutError,OSError):
            raise
        except ValueError as exc:
            if arm not in ('B','C2'):raise
            stops[arm]=dict(id=row['id'],error=repr(exc))
            atomic(blocked,stops)
            scores[row['id']]=dict(finished=False,reason=repr(exc))
    return scores


def calm_noise(prior):
    pairs=[]; pools=defaultdict(list)
    for file in sorted(prior.glob('technical_*_freeze.json')):
        rows=read(file)['rows']
        for a,b in zip(rows[::2],rows[1::2]):
            def values(row):
                return {(j['vehicle'],j['rate_gate'],j['release_ms']):p for j,p in logged_proposals(prior/row['id'])}
            aa=values(a);bb=values(b)
            ds=[(abs(aa[k]['ey_m']-bb[k]['ey_m']),abs(aa[k]['velocity'][1]-bb[k]['velocity'][1]))
                for k in aa.keys()&bb.keys()]
            shape=shape_key(a['case']);pools[shape].extend(ds)
            pairs.append(dict(ids=[a['id'],b['id']],shape=shape,paired=len(ds)))
    report={}
    for shape,s in pools.items():
        report[shape]=dict(n=len(s),y_m=np.percentile([x[0] for x in s],[50,95]).tolist(),
                           vy_mps=np.percentile([x[1] for x in s],[50,95]).tolist()) if s else dict(n=0)
        report[shape]['floor_m']=max(.01,report[shape]['y_m'][1]) if len(s)>=30 else None
    return dict(pairs=pairs,noise=report)


def formal_rows(design,profile,ranking,eq,bounds,lead,k):
    core=[];cost=[];checks=[]
    for i,r in enumerate(design['holdout'],1):
        c=dict(r['case'],resume_lead_ms=WAKE_MS)
        label=next((p for p in ranking if fixed(c,p,profile)[2]['feasible']),None)
        arms=('A','B','C2');shift=(i-1)%3
        calm=arms[shift:]+arms[:shift]
        route=route_jobs(c,bounds)
        checks.append(dict(block=i,A=label,baseline=admitted(route,profile),
                           eligible=sum(j.get('rate_gate') in (2,3) for j in route),
                           scoreable=sum(j.get('rate_bound_m',-1)>=0 for j in route)))
        conds=('gust','calm') if r['gust_first'] else ('calm','gust')
        def slot(arm,cond,batch):
            wave=wind_spec(c,r['band'],r['sign'] if cond=='gust' else 0,lead+r['shift'])
            name=f'formal_{i:02d}_{cond}_{arm.replace("+","plus")}'
            return entry(c,name,arm,i,wave,condition=cond,batch=batch,fixed=label if arm=='A' else eq,k=k)
        for cond in conds:
            core.extend(slot(a,cond,'core') for a in (calm if cond=='calm' else reversed(calm)))
            if eq is not None:cost.append(slot('Aeq',cond,'cost'))
            if cond=='gust' and k:cost.append(slot('B+',cond,'cost'))
    rows=core+cost
    assert len(core)==len({r['id'] for r in core})==36
    return [dict(row,order=i) for i,row in enumerate(rows,1)],checks


def runtime_evidence(out,prior):
    runtime={n:digest(out/'runtime'/n) for n in RUNTIME_FILES}
    if runtime[ARM_PATH]!=EXPECTED_ARM or runtime['plugin_hash.txt']!=digest(prior/'runtime/plugin_hash.txt'):
        raise ValueError('unverified ARM binary or simulator plugin')
    gallery=read(out/'runtime/goldens_board.json')['models']
    if len(gallery)!=6 or any(len(m['rows'])!=32 or any(r['status'] or
           max(abs(a-b) for a,b in zip(r['actual'],r['reference']))>1e-6 for r in m['rows']) for m in gallery):
        raise ValueError('board golden vectors do not match deployed models')
    if not read(prior/TECHNICAL_LOG)['passed']:raise ValueError('matching plug-in has no qualified contact calibration')
    return dict(runtime=runtime,contact_sha=digest(prior/TECHNICAL_LOG),
                source={n:digest(Path(__file__).with_name(n)) for n in CONTROL_SOURCES})


def declarations(out,rows,profile,bounds):
    target=out/'formal_release_tables.json.gz'
    if target.exists():return digest(target)
    temp=target.with_suffix('.tmp')
    with gzip.open(temp,'wt',encoding='utf-8') as f:
        for r in rows:
            c,jobs,_=materialize_trial(r,profile,bounds)
            f.write(json.dumps(dict(id=r['id'],phases=c['initial_phase_ms'],jobs=jobs),separators=(',',':'))+'\n')
    temp.replace(target)
    return digest(target)


def campaign(out,args,client,profile):
    prior=PREVIOUS
    source=read(prior/'design.json')
    if source['profile_sha']!=digest(out/'profile/profile.json') or set(client.listVehicles())!=set(source['cases'][0]['vehicles']):
        raise ValueError('wrong profile or aircraft for frozen layouts')
    evidence=runtime_evidence(out,prior)
    without_replacing(out,'preflight.json',dict(evidence,design_sha=digest(prior/'design.json'),resume_lead_ms=WAKE_MS,
        strict_start_launch_gate=False,prior_fail_gate_sha=digest(prior/'formal_gate.json')))
    frozen=out/'formal_freeze.json'
    if frozen.exists():
        f=read(frozen)
        if any(f[k]!=v for k,v in evidence.items()) or f['tables_sha256']!=digest(out/'formal_release_tables.json.gz'):
            raise ValueError('frozen deployment, source or release tables changed')
        execute_rows(out,args,client,profile,f['rows'],f['thresholds'])
        return

    cases=[dict(c,resume_lead_ms=WAKE_MS) for c in source['cases']]
    calm=[];static=[]
    for i,c in enumerate(cases,1):
        wave=wind_spec(c,(i-1)%3,0,1800)
        calm.append(entry(c,f'dev_{i}_calm_B','B',i,wave))
        for label in FIXED[i-1:]+FIXED[:i-1]:static.append(entry(c,f'dev_{i}_fixed_{label}','A',i,wave,fixed=label))
    without_replacing(out,'dev_static_freeze.json',dict(rows=calm+static,checks=source['fixed_development']))
    calm_scores=execute_rows(out,args,client,profile,calm)
    bounds,lofo=thresholds(out,calm)
    if not any('bound_m' in d for d in bounds.values()):raise ValueError('all calm scoring bins are empty')
    without_replacing(out,'calm_thresholds.json',dict(thresholds=bounds,leave_one_out=lofo))
    scores=execute_rows(out,args,client,profile,static)

    def rank(label):
        valid=[scores[r['id']] for r in static if r['fixed']==label and scores[r['id']].get('finished') and
               scores[r['id']].get('timing') and scores[r['id']].get('contact') is False]
        def metric(k,sign):
            return sign*median(vals) if (vals:=[s[k] for s in valid if s.get(k) is not None]) else -1.e9
        return len(valid),metric('min_cm',1),metric('bend_cm',-1),metric('dpu_us',-1)

    ranking=sorted(FIXED,key=rank,reverse=True)
    aims=[s for s in calm_scores.values() if s.get('finished')]
    if not aims or not rank(ranking[0])[0]:raise ValueError('no complete B or fixed development record')
    target=mean(s['dpu_us'] for s in aims);per=mean(s['dpu_us']/s['planned'] for s in aims)
    estimates={}
    for t in range(156,181):
        s=[fixed(c,str(t),profile)[2] for c in cases]
        if all(x['feasible'] for x in s):estimates[str(t)]=per*mean(x['calls'] for x in s)
    A=[scores[r['id']]['dpu_us'] for r in static if r['fixed']==ranking[0] and scores[r['id']].get('finished')]
    eq=None if abs(mean(A)/target-1)<=.03 else min(estimates,key=lambda t:(abs(estimates[t]-target),int(t)))
    without_replacing(out,'fixed_selection.json',dict(ranking=ranking,score={p:list(rank(p)) for p in FIXED},
         B_us=target,chosen_A_us=mean(A),api_per_call_us=per,estimated_us=estimates,aeq=eq))

    noise=calm_noise(prior)
    without_replacing(out,'calm_noise.json',noise)
    for lead in (1800,2100):
        gust=[entry(c,f'dev_{i}_gust{lead}_B','B',i,wind_spec(c,(i-1)%3,1 if i%2 else -1,lead))
              for i,c in enumerate(cases,1)]
        mirror=calm if lead==1800 else [entry(c,f'dev_{i}_calm{lead}_B','B',i,wind_spec(c,(i-1)%3,0,lead))
                                        for i,c in enumerate(cases,1)]
        runs=gust if lead==1800 else mirror+gust
        without_replacing(out,f'dev_gust{lead}_freeze.json',dict(rows=runs))
        execute_rows(out,args,client,profile,runs,bounds)
        signals=[]
        for a,b in zip(gust,mirror):
            bound=noise['noise'][shape_key(a['case'])]['floor_m']
            x=state_signal(out,a,b,bound if bound is not None else float('inf'))
            if bound is None:x.update(noise_floor_m=None,measured=None)
            signals.append(x)
        atomic(out/f'dev_gust{lead}_signal.json',signals)
        needs_earlier=sum(s['wind_gap_ms'] is not None and s['wind_gap_ms']<=20 and s['observed']<8 for s in signals)>=3
        if not needs_earlier:break
    wave_ok=any(wind_measure(out/r['id'],r).get('valid') for r in gust)
    online=[dict(r,id=r['id'][:-1]+'C2',arm='C2') for r in gust+[mirror[0],mirror[2]]]
    without_replacing(out,'dev_online_freeze.json',dict(rows=online))
    scores=execute_rows(out,args,client,profile,online,bounds)
    counts=[sum(j.get('rate_selection')=='installed' for j in read(out/r['id']/'result.json')['requests'])
            for r in online[:4] if scores[r['id']].get('finished')]
    k=int(median(counts)+.5) if counts else 0
    rows,checks=formal_rows(source,profile,ranking,eq,bounds,lead,k)
    manifest=dict(evidence,rows=rows,ranking=ranking,aeq=eq,k=k,lead_ms=lead,strength=4,thresholds=bounds,
         require_growth=True,checked=checks,design_sha=digest(prior/'design.json'),dev_installed=counts,
         dev_wind_verified=wave_ok,tables_sha256=declarations(out,rows,profile,bounds))
    atomic(frozen,manifest)
    atomic(out/'formal_gate.json',dict(allowed=True,core=36,cost=len(rows)-36,strict_launch_gate=False,
                                       trial_order=[r['id'] for r in rows]))
    execute_rows(out,args,client,profile,rows,bounds)
