"""Freeze development and independent paired 48-aircraft configurations."""
import argparse
import csv
import itertools
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random
from shutil import copyfile

from . import parallel48_fleet as fleet
from . import parallel48_search as search
from .gate_risk_audit import emit

OUT=fleet.ROOT.parent/'central_48_contact_dispatch_20261221_001'
DEV=((92101,1,-1,3),(92102,-1,1,5))
DESIGN=((1,-1,2,'ATCF'),(-1,1,5,'CAT'),(1,1,4,'TCA'),(-1,-1,3,'FCTA'),
        (1,-1,6,'CAT'),(-1,1,4,'TAFC'),(1,1,2,'FTAC'),(-1,-1,6,'ACT'),
        (1,-1,3,'AC'),(-1,1,2,'CA'),(1,1,5,'CA'),(-1,-1,4,'AC'),
        (1,0,2,'CA'),(-1,0,4,'AC'),(-1,0,6,'CA'),(1,0,3,'AC'))
ORDER=(1,2,13,3,4,14,5,6,15,7,8,16,9,10,11,12)


def profile():
    return fleet.read(fleet.ROOT/'runtime/seven_profile.json')


def grid(z):
    return [x._asdict() for x in z]


def extend(out):
    p=out/'freeze'
    p.mkdir(parents=True,exist_ok=True)
    if (p/'search.json').exists():
        raise FileExistsError(p/'search.json')
    old=fleet.ROOT/'fleet48'
    old_source=old/'search/candidates.jsonl'
    old_tables={tuple(search.Fixed(*k) for k in q['configuration'])
                for q in map(json.loads,old_source.open(encoding='utf-8'))}
    old_selected=fleet.read(old/'selected.json')
    mixed=fleet.read(old/'candidates.json')['tables']['M']
    write=fleet.write_json
    known=[tuple(search.Fixed(**x) for x in z) for z in
           (mixed,old_selected['main'],old_selected['equal'])]
    write(p/'design.json',dict(development=DEV,formal=DESIGN,order=ORDER,
        source_commit='84fb207',seed_collision=0,confirmed_seeds=list(range(92201,92217)),
        named_contact_primary='paired aircraft with at least one named rod contact',
        physical_setting=dict(vehicles=48,width_m=1.62,speed_mps=5,horizon_ms=22140),
        search_seed=481221))
    c,shifts,_=fleet.scene(48,DEV[0])
    lanes=c['lane_sources']
    original_order=[lanes.index(i) for i in range(48)]
    c['gate_times']=[c['gate_times'][i] for i in original_order]
    s=search.Search(c,[shifts[i] for i in original_order],profile(),search.evidence(profile()))
    rng=Random(481221)
    trials={}
    trace=[]
    def score(t):
        if t in trials:return trials[t]
        quote=sum(len(s.releases(f))*s.costs[str(f.model)]['api_us'] for f in t)
        est=sum(len(s.releases(f))*s.ev['actual_api'][f.model] for f in t)
        nominal,counts,busy,peak,proxy=None,{},None,{},None
        if quote>fleet.BUDGET:
            reason='contract_api_budget'
        else:
            nominal,_,counts,*_=s.calendar(t)
            if nominal<=0:
                reason='nominal_calendar'
            else:
                busy,peak,_,delay,l,rel=s.calendar(t,True)
                reason='feasible'
                proxy=s.control_proxy(t,delay,l,rel)
        q=dict(ordinal=len(trials)+1,seen_old=t in old_tables,reason=reason,
               api_quote_us=quote,expected_api_us=est,nominal_margin_us=nominal,busy_margin_us=busy,
               peak_samples=counts,peak_busy_us=peak,exceeds_old_peak=any(
                   counts[w]>s.ev['sample_limits'][w] for w in counts),
               proxy=proxy,table=t)
        trials[t]=q
        return q
    def rank(t):
        q=score(t)
        return (q['reason']!='feasible',q['busy_margin_us'] is None or q['busy_margin_us']<=0,
                *(q['proxy'] or (1000,1000)),q['expected_api_us'])
    menu={f'{m}/{period}':s.uniform(m,period) for m,period in itertools.product(search.MODELS,search.PERIODS)}
    for t in [*menu.values(),*known]:score(t)
    walks=[known[0],s.uniform(19,95),s.uniform(19,90)]
    target=4000
    seen=0
    attempts=0
    for n in itertools.count():
        k=n%len(walks)
        base=walks[k]
        t,_=search.mutation(s,base,rng,n//len(walks)+k)
        attempts+=1
        if t in trials or t in old_tables:continue
        seen+=1
        if rank(t)<rank(base):walks[k]=t
        if seen in (1000,2000,3000,target):
            best=min(trials,key=rank)
            trace.append(dict(unique_new=seen,attempts=attempts,**score(best)))
            print('fixed search',seen,rank(best),flush=True)
        if seen>=target:break
    best=min((t for t in trials if t!=known[0] and score(t)['reason']=='feasible'),key=rank)
    with (p/'fixed_search.jsonl').open('x',encoding='utf-8') as f:
        for q in trials.values():f.write(json.dumps(q,allow_nan=False)+'\n')
    write(p/'search.json',dict(old_candidates=len(old_tables),unique_new=seen,
        old_sha256=fleet.digest(old_source),old_tables=dict(mixed=mixed,main=old_selected['main'],
        equal=old_selected['equal'],F99=fleet.uniform(48,19,99)),old_timing_warning=s.ev['sample_limits'],
        counts=dict(Counter(q['reason'] for q in trials.values())),curve=trace,menu={m:score(t) for m,t in menu.items()},
        tables=dict(M=mixed,S=grid(best)),challenger=score(best),calibration=s.ev))


def prepare(out,stage,rows,dispatch):
    p=out/stage
    rt=out/'runtime'
    binary=rt/'arm_resources/ps_central_admission'
    if (p/'gate3_freeze.json').exists():raise FileExistsError(p)
    for r in rows:
        r['planned_dispatch']=dispatch
    fleet.freeze_layout(p,rows,stage,53,profile_path=rt/'seven_profile.json',binary_sha256=fleet.digest(binary),
        model_elf_sha256=fleet.model_hashes(),plugin_sha256=fleet.digest(fleet.PLUGIN),budget_us=fleet.BUDGET,
        plan_source_sha256=fleet.digest(Path(__file__)),frozen_dispatch=dispatch)
    sim=fleet.read(fleet.ROOT.parent/'central_local53_overload_20261218_001/slot_01/sim_model16.json')
    template=sim['Vehicles']['Drone1']
    c=rows[0]['case']
    sim['Vehicles']={v:dict(template,**dict(zip('XYZ',xyz))) for v,xyz in zip(c['vehicles'],c['offsets'])}
    fleet.write_json(p/'sim_model16.json',sim)
    (p/'runtime/arm_resources').mkdir(parents=True)
    copyfile(binary,p/'runtime/arm_resources/ps_central_admission')
    for f in ('board_binary.txt','goldens_board.json'):copyfile(rt/f,p/'runtime'/f)
    emit(out/'freeze'/f'{stage}_positions.csv',[dict(id=r['id'],block=r['block'],arm=r['arm'],seed=r['layout_seed'],
          wind=r['wind_direction'],direction=r['direction'],batch=r['gust_batch'],requests=len(r['jobs']),
          slack_us=r['strict_admission']['min_slack_us']) for r in rows])
    print(stage,len(rows),[(r['id'],len(r['jobs'])) for r in rows],flush=True)


def development(out):
    tab=fleet.read(out/'freeze/search.json')['tables']
    rows=[]
    for b,s in enumerate(DEV,1):
        for a in ('MSC' if b==1 else 'CSM'):
            rows.append(fleet.row(profile(),'development',s,b,a,len(rows)+1,tab.get(a)))
    prepare(out,'development',rows,'ready_edf')


def formal(out):
    tables=fleet.read(out/'freeze/search.json')['tables']
    audits=list(csv.DictReader((out/'analysis/development/development_trials.csv').open(encoding='utf-8-sig')))
    def merit(a):
        rows=[x for x in audits if x['arm']==a and x.get('contact')]
        full=[x for x in rows if x['all_clean']=='True']
        sums=lambda k:sum(int(x[k]) for x in rows)
        return (-len(full),-sums('clean'),sums('contact'),sums('gaps_over250'),
                -sum(x['all_on_time']=='True' for x in full),
                -min((float(x['min_observed_cm']) for x in rows if x['min_observed_cm']),default=-1e9),
                sums('api_us'),json.dumps(tables[a]))
    if any(sum(x['arm']==a and bool(x.get('contact')) for x in audits)<2 for a in tables):
        raise RuntimeError('fixed development competitors need the same two measured positions')
    a=min(tables,key=merit)
    gate=fleet.read(out/'audit_old/dispatch_screen.json')
    if not gate['eligible_for_live']:
        frozen_dispatch='ready_edf'
    else:
        raise RuntimeError('Replay found a candidate; verify its switch in hardware before freezing')
    forms=[]
    for b in ORDER:
        direction,sign,batch,arms=DESIGN[b-1]
        spec=(92200+b,direction,sign,batch)
        for arm in arms:
            if arm=='T':continue
            table=tables[a] if arm=='A' else fleet.uniform(48,19,99) if arm=='F' else None
            if arm=='F' and table==tables[a]:continue
            forms.append(fleet.row(profile(),'formal',spec,b,arm,len(forms)+1,deepcopy(table)))
    fleet.write_json(out/'freeze/selection.json',dict(arm=a,merit={n:merit(n)[:-1] for n in tables},
        A=tables[a],F=fleet.uniform(48,19,99),C_dispatch=frozen_dispatch,T_alias='C',formal_positions=len(forms),
        selection_source_sha256=fleet.digest(out/'analysis/development/development_trials.csv')))
    prepare(out,'formal',forms,frozen_dispatch)


def recovery(out):
    """Keep first-run failures fixed; retry only a demonstrable setup failure."""
    from .frozen_schedule import open_schedule
    _,frozen=open_schedule(out/'formal/gate3_freeze.json')
    retry=[]
    for row in frozen:
        name=row['id']
        p=out/'formal'/name
        marker=p.parent/'positions'/f'{name}.json'
        failure=p/'failure.json'
        if not marker.exists() or not failure.exists() or (p/'result.json').exists():continue
        why=fleet.read(failure).get('error','')
        if not any(x in why for x in ('board did not report the synchronized start','simDestroyObject','RPC connection')):
            continue
        retry.append(dict(row,id='recovery_'+name,first_id=name,first_error=why,
                          batch='recovery',order=len(retry)+1))
    if retry:prepare(out,'recovery',retry,'ready_edf')
    else:print('No preserved startup failures eligible for recovery',flush=True)


def matched_phases(out):
    """Keep the original F ledger and isolate a lane-phase-matched period comparison."""
    f=out/'freeze/formal_positions.csv'
    with f.open(encoding='utf-8') as stream:
        sources=[r for r in csv.DictReader(stream) if r['arm']=='F']
    rows=[]
    for r in sources:
        spec=tuple(int(r[k]) for k in ('seed','direction','wind','batch'))
        seed=spec[0]
        case,_,_=fleet.scene(48,spec)
        table=[None]*48
        for i,source in enumerate(case['lane_sources']):
            # Same lane's fractional phase and tie-break priority as C.
            table[source]=dict(model=19,period=99,phase=((source+seed%48)%48)*99//48,priority=i)
        row=fleet.row(profile(),'phase_matched',spec,int(r['block']),'F',len(rows)+1,table)
        row['first_F_id']=r['id']
        rows.append(row)
    if rows:
        fleet.write_json(out/'freeze/phase_match_reason.json',dict(
            scope='all four frozen F layouts',reason='original F used unrotated uniform rank by source lane, C rotated it',
            approval='isolated supplement; original F and all A/C positions unchanged',
            main_positions=len(list((out/'formal/positions').glob('*.json')))))
        prepare(out,'phase_matched',rows,'ready_edf')


def phase_recovery(out):
    from .frozen_schedule import open_schedule
    parent=out/'phase_matched'
    _,frozen=open_schedule(parent/'gate3_freeze.json')
    rows=[]
    for row in frozen:
        name=row['id']
        marker=parent/'positions'/f'{name}.json'
        if marker.exists() and fleet.read(marker)['state']=='interrupted' and not (parent/name/'result.json').exists():
            rows.append(dict(row,id='phase_recovery_'+name,order=len(rows)+1,batch='phase_recovery',
                             interrupted_id=name))
    if rows:
        prepare(out,'phase_recovery',rows,'ready_edf')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('search','development','formal','recovery','phase_matched','phase_recovery'))
    p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    dict(search=extend,development=development,formal=formal,recovery=recovery,
         phase_matched=matched_phases,phase_recovery=phase_recovery)[a.mode](a.out)
