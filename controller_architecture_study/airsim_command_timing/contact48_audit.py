"""Independent per-flight evidence, paired summaries and resource timing."""
import argparse
from collections import Counter, defaultdict
import csv
from math import comb
from pathlib import Path
from statistics import mean
import traceback

import numpy as np

from . import parallel48_audit as legacy
from .contact48_plan import OUT
from .gate_risk_audit import emit

MS=1_000_000


def approach(track,gate,origin,anchor):
    """Interpolate pose and velocity at the last common approach distances."""
    from .phase_capacity_screen import aligned
    from ..tier3_review.complement_audit import rotation
    basis=rotation(gate.orientation)
    position=np.asarray([p['position'] for p in track])-np.asarray(gate.center) if track else np.empty((0,3))
    along=position@basis[:,0]
    side=position@basis[:,1]
    out=[]
    for remaining in (2.,1.,.8,.5):
        crossed=np.flatnonzero((along[:-1]<-remaining)&(along[1:]>=-remaining))
        if not crossed.size:continue
        i=int(crossed[0])
        f=(-remaining-along[i])/(along[i+1]-along[i])
        t=round(track[i]['host_ns']+f*(track[i+1]['host_ns']-track[i]['host_ns']))
        state=aligned(track,t)
        if state:
            out.append(dict(remaining_m=remaining,t_ms=(t-origin)/MS,before_first=t<origin+anchor*MS,
                right_m=float(side[i]+f*(side[i+1]-side[i])),lateral_velocity=float(basis[:,1]@state['velocity']),
                quaternion=state['quaternion']))
    return out


def resource(raw,case):
    jobs=raw['requests']
    facts=Counter()
    blocked=[]
    waiting=[]; sample=[]; ready_to_adopt=[]; handoff=[]
    freqs=set()
    busy=[]
    pauses=[]
    for j in jobs:
        v=j['vehicle']
        if 'input_begin_ns' in j:
            facts['published']+=1
        if j['status']=='fleet48_not_committed':facts['withdrawn']+=1
        if 'input_end_ns' in j:sample.append((j['input_end_ns']-j['input_begin_ns'])/MS)
        if j.get('adopt_server_ns') and 'visible_ns' in j:
            ready_to_adopt.append((j['adopt_server_ns']-raw['server_origin_ns']-j['visible_ns'])/MS)
            freqs.add(v)
        if 'dpu_start_ns' in j:
            busy.append(j)
            waiting.append((j['dpu_start_ns']-j['visible_ns'])/MS)
            facts['two_ready']+=j.get('ready_count',0)>=2
            facts['three_ready']+=j.get('ready_count',0)>=3
            facts['non_edf']+=j.get('edf_first_tag',j['tag'])!=j['tag']
        if 'command_send_ns' in j and 'dpu_done_ns' in j:
            handoff.append((j['command_send_ns']-j['dpu_done_ns'])/MS)
        if j.get('status') not in ('adopted','fleet48_not_committed'):
            blocked.append(dict(tag=j['tag'],wire_id=j['wire_id'],vehicle=v,release_ms=j['release_ms'],
                mode=j['study_role'],status=j['status'],misses_since_adoption=j.get('misses_since_adoption'),
                ready_ns=j.get('visible_ns'),start_ns=j.get('dpu_start_ns'),adopted_ns=j.get('adopt_server_ns')))
    busy.sort(key=lambda j:j['dpu_start_ns'])
    for a,b in zip(busy,busy[1:]):
        start=max(a['dpu_done_ns'],b['visible_ns'])
        if start<b['dpu_start_ns']:
            pauses.append((b['dpu_start_ns']-start)/MS)
    z=legacy.quantiles
    queue=z(waiting)
    raw_cont=raw.get('continuity',{}).get('events',[])
    update=defaultdict(list)
    for j in jobs:
        if j['study_role']=='base': update[j['vehicle']].append(j)
    result=dict(facts,started=len(busy),stages_mode=raw.get('continuity',{}).get('mode'),
        active_aircraft=len(freqs),ready_to_start_ms=queue,release_input_ms=z(sample),ready_to_adopt_ms=z(ready_to_adopt),
        sending_handoff_ms=z(handoff),next_selected_ready_idle_ms=sum(pauses),selected_ready_idle=z(pauses),
        dispatch_cpu_ns=z(e[2] for e in raw_cont if e[5]),
        dispatch_lock_ns=z(e[1] for e in raw_cont if e[5]),
        end_after_last_base_over250=sum(
            rows and (case['duration_ms']*MS+raw['server_origin_ns']-max(
                (x.get('adopt_server_ns',0) for x in jobs if x['vehicle']==v),default=0))>250*MS
            for v,rows in update.items()),
        queue_over3_count=sum(x>3 for x in waiting),api_busy_ratio=raw['dpu_us']/(case['duration_ms']*1000))
    return result,blocked


def inspect(folder,row,dest):
    item,air=legacy.trial(folder,row,dest/'per_trial')
    if not air:return item,air,[],[]
    p=folder/row['id']
    r=legacy.read(p/'result.json')
    q,misses=resource(r,row['case'])
    item.update(q)
    item['all_timed_clean']=item['all_clean'] and item['all_on_time']
    item['finished_aircraft']=sum(x['finished'] is True for x in air)
    item['third_contact']=sum(x['third_contact'] for x in air)
    item['two_consecutive_misses']=sum(x['max_miss_streak']>=2 for x in air)
    item['gate3_window_aircraft']=sum(x['gate3_ms'] is not None for x in air)
    tracks=legacy.read(p/'tracks.json')
    evidence=[]
    # Keep raw chronology and calculate end-of-approach counts against actual
    # collision lower bound when available, otherwise actual gate crossing.
    from .admission_trial_identity import reconcile
    o=r['server_origin_ns']
    cfg=legacy.read(p/'config.json')
    wire,_=reconcile(r,legacy.read(p/'adoption_wire.json'),r['trial_id'],o,cfg['trial_command_base'])
    for i,a in enumerate(air):
        v=a['vehicle']
        events=wire[v]['events']
        anchor=a['contact_lo_ms'] if a['contact_lo_ms'] is not None else a['gate3_ms']
        actual=[(e['adopted_ns']-o)/MS for e in events]
        a['adopted_360']=sum(anchor-360<=s<=anchor for s in actual) if anchor is not None else None
        a['adopted_720']=sum(anchor-720<=s<=anchor for s in actual) if anchor is not None else None
        a['terminal_gap_ms']=row['case']['duration_ms']-max(actual) if actual else None
        a['raw_path']=str(p.resolve())
        a['position_seed']=row['layout_seed']
        a['lane_source']=row['case']['lane_sources'][i]
        # Small distance summaries are created for all lanes so an asymmetric
        # pair can be inspected without searching for a favorable case.
        g=list(legacy.gates(row['case'],i))[2]
        valid=[t for t in tracks.get(v,[]) if anchor is not None and (t['host_ns']-o)/MS<=anchor]
        distances=approach(valid,g,o,anchor) if anchor is not None else []
        evidence.extend(dict(x,id=row['id'],vehicle=v,anchor_ms=anchor) for x in distances)
    return item,air,evidence,[dict(x,id=row['id']) for x in misses]

def paired(meta,air):
    result=[]; contacts=[]; comparisons=defaultdict(dict)
    by=defaultdict(dict)
    for r in meta:comparisons[r['block']][r['arm']]=r
    for q in air:by[q['id']][q['vehicle']]=q
    for k,z in sorted(comparisons.items()):
        for a,b,name in (('A','C','main'),('F','C','period')):
            if a not in z or b not in z:continue
            x,y=z[a],z[b]
            complete='contact' in x and 'contact' in y and x['unknown']==y['unknown']==0
            p=dict(block=k,comparison=name,condition=x['condition'],direction=x['direction'],
                   A=x['id'],C=y['id'],complete=complete,known_A='contact' in x,known_C='contact' in y,
                   A_state=x['state'],C_state=y['state'],A_unknown=x.get('unknown',48),C_unknown=y.get('unknown',48))
            p['collision_delta_lower']=y.get('contact',0)-x.get('contact',0)-p['A_unknown']
            p['collision_delta_upper']=y.get('contact',0)+p['C_unknown']-x.get('contact',0)
            for metric in ('contact','third_contact','clean','finished_aircraft','all_clean','all_timed_clean',
                           'gaps_over250','api_us','on_time','committed','min_observed_cm','min_cm','bend_cm','peak106',
                           'end_after_last_base_over250','two_consecutive_misses'):
                v,w=x.get(metric),y.get(metric)
                p['A_'+metric]=v
                p['C_'+metric]=w
                p['delta_'+metric]=w-v if v is not None and w is not None else None
            p['pct_api']=(y['api_us']/x['api_us']-1)*100 if x.get('api_us') and y.get('api_us') else None
            p['near_api']=abs(p['pct_api'])<=3 if p['pct_api'] is not None else None
            p['fourfold']='unknown'
            n=0; total=0
            if complete:
                p['fourfold']='both' if x['contact'] and y['contact'] else 'A' if x['contact'] else 'C' if y['contact'] else 'neither'
            for v in sorted(by[x['id']].keys()&by[y['id']].keys()):
                r,s=by[x['id']][v],by[y['id']][v]
                fit=legacy.match(r['initial'],s['initial'])
                n+=bool(fit['passed'])
                total+=1
                if (r['contact'] or s['contact'] or r['clean_finish'] is False or s['clean_finish'] is False or
                    (r['max_gap_ms'] or 0)>250 or (s['max_gap_ms'] or 0)>250):
                    contacts.append(dict(comparison=name,block=k,condition=p['condition'],vehicle=v,first=x['id'],
                        second=y['id'],initial_match=fit,
                        **{f'{a}_{key}':r.get(key) for key in ('contact','first_rod','contact_lo_ms','contact_hi_ms',
                            'gate3_ms','adopted_360','adopted_720','third_cm','precontact_miss_tag','max_gap_ms','clean_finish')},
                        **{f'{b}_{key}':s.get(key) for key in ('contact','first_rod','contact_lo_ms','contact_hi_ms',
                            'gate3_ms','adopted_360','adopted_720','third_cm','precontact_miss_tag','max_gap_ms','clean_finish')}))
            p['initial_matched_aircraft']=n
            p['initial_matched_all']=total==48 and n==48
            result.append(p)
    return result,contacts


def attribution(folder,dest,adverse):
    """Index the true adopted commands and known misses around each adverse pair."""
    requests=defaultdict(set)
    for q in adverse:
        requests[q['first']].add(q['vehicle'])
        requests[q['second']].add(q['vehicle'])
    classified={}
    for name,lanes in requests.items():
        p=folder/name
        source=dest/'per_trial'/f'{name}_commands.csv'
        if not source.exists():continue
        cfg=legacy.read(p/'config.json')
        configured={i:j for i,j in enumerate(cfg['jobs'],1) if j['vehicle'] in lanes}
        with source.open(encoding='utf-8') as f:
            for x in csv.DictReader(f):
                tag=int(x['tag'])
                if tag not in configured:continue
                j=configured[tag]
                x['published_model']=j['model']
                x['boundary']=j.get('feedback_edge')
                x['table_role']='feedback' if 'feedback_edge' in j else j['study_role']
                classified.setdefault((name,x['vehicle']),[]).append(x)
    events=[]; windows=[]
    for q in adverse:
        left='A' if q['comparison']=='main' else 'F'
        for arm,column in ((left,'first'),('C','second')):
            cutoff=q.get(arm+'_contact_lo_ms')
            if cutoff is None:cutoff=q.get(arm+'_gate3_ms')
            if cutoff is None:continue
            name=q[column]
            present=classified.get((name,q['vehicle']),[])
            scope=[x for x in present if x['adopt_ms'] and cutoff-720<=float(x['adopt_ms'])<=cutoff]
            marks=[x for x in scope if float(x['adopt_ms'])>=cutoff-360]
            extras=[x for x in marks if x['table_role']!='base']
            def details(z):
                if not z:return None
                x=z[0]
                return {k:x[k] for k in ('tag','wire_id','release_ms','received_ms','adopt_ms','model','table_role')}
            windows.append(dict(comparison=q['comparison'],block=q['block'],arm=arm,trial=name,vehicle=q['vehicle'],
                anchor_ms=cutoff,anchor='named_contact_lower' if q.get(arm+'_contact_lo_ms') is not None else 'gate_cross',
                adopted_720=len(scope),adopted_360=len(marks),extra_360=len(extras),first_in_360=details(marks),
                first_extra_360=details(extras),last_in_360=details(marks[-1:]),api_360_us=sum(int(x['api_us']) for x in marks),
                feedback_360=sum(x['table_role']=='feedback' for x in marks),
                missed_in_720=[x['tag'] for x in present if x['on_time']!='True' and cutoff-720<=float(x['due_ms'])<=cutoff]))
            events.extend(dict(x,comparison=q['comparison'],block=q['block'],arm=arm,trial=name,
                anchor_ms=cutoff,prior_gate_or_contact_ms=cutoff-float(x['adopt_ms'])) for x in scope)
    emit(dest/'adverse_command_windows.csv',windows)
    emit(dest/'adverse_adopted_commands.csv',events)


def aggregate(pairs):
    groups={}
    for comp,which in (('main','gust'),('main','calm'),('main','all'),('period','gust')):
        all_=[x for x in pairs if x['comparison']==comp and (
            which=='all' or (x['condition']=='calm')==(which=='calm'))]
        z=[x for x in all_ if x['complete']]
        series=[r['delta_contact'] for r in z]
        non=sum(x!=0 for x in series)
        fewer=sum(x<0 for x in series)
        more=sum(x>0 for x in series)
        ci=np.percentile(np.random.default_rng(92200).choice(series,(20000,len(series))).mean(axis=1),[2.5,97.5]
                        ).tolist() if z else None
        total={arm:{k:sum(x[f'{arm}_{k}'] for x in z) for k in ('contact','clean','finished_aircraft',
               'all_clean','all_timed_clean','gaps_over250','end_after_last_base_over250','on_time','committed',
               'two_consecutive_misses')} for arm in ('A','C')}
        means={k:mean(t) if (t:=[x['delta_'+k] for x in z if x.get('delta_'+k) is not None]) else None
               for k in ('api_us','min_observed_cm','min_cm','bend_cm','contact')}
        strongest=max(z,key=lambda x:(abs(x['delta_contact']),-x['block']),default=None)
        sensitivity={
            'wind_by_direction':{f'{sign}/{direction}':{
                'n':len(v),'contact_delta':sum(x['delta_contact'] for x in v)}
                for sign in ('wind-','wind+','calm') for direction in (-1,1)
                if (v:=[x for x in z if x['condition']==sign and x['direction']==direction])},
            'initial_all_delta':[x['delta_contact'] for x in z if x['initial_matched_all']],
            'drop_one_largest_block':strongest['block'] if strongest else None,
            'drop_one_largest_delta':sum(x['delta_contact'] for x in z if x is not strongest),
            'unknown_delta_lower':sum(x['collision_delta_lower'] for x in all_),
            'unknown_delta_upper':sum(x['collision_delta_upper'] for x in all_),
        }
        groups[comp+'/'+which]=dict(intended=len(all_),known_pairs=len(z),total=total,mean_change=means,
            initial_all=sum(x['initial_matched_all'] for x in z),near_api=sum(x['near_api'] is True for x in z),
            paired_interval_95=ci,fewer=fewer,more=more,ties=len(z)-non,
            sign_test_exact=(min(1.,2*sum(comb(non,i) for i in range(min(fewer,more)+1))/2**non) if non else 1.),
            fourfold=dict(Counter(x['fourfold'] for x in all_)),sensitivity=sensitivity)
    return groups


def run(out,stage,dest,formal_analysis=None):
    folder=out/stage
    _,rows=legacy.open_schedule(folder/'gate3_freeze.json')
    dest.mkdir(parents=True,exist_ok=True)
    meta=[]; aircraft=[]; distances=[]; missed=[]
    for row in rows:
        try:
            m,a,d,e=inspect(folder,row,dest)
        except (AssertionError,KeyError,ValueError,RuntimeError) as ex:
            m=dict(id=row['id'],block=row['block'],arm=row['arm'],condition=row['condition'],
                direction=row['direction'],state='audit_error',n=row['n'],unknown=row['n'],error=repr(ex))
            a,d,e=[],[],[]
            (dest/(row['id']+'_audit_error.txt')).write_text(traceback.format_exc(),encoding='utf-8')
        meta.append(m); aircraft.extend(a); distances.extend(d); missed.extend(e)
        print(m['id'],m['state'],m.get('contact'),m.get('on_time'),m.get('error'),flush=True)
    emit(dest/f'{stage}_trials.csv',meta)
    emit(dest/f'{stage}_aircraft.csv',aircraft)
    emit(dest/f'{stage}_distances.csv',distances)
    emit(dest/f'{stage}_missed.csv',missed)
    if stage=='formal':
        rows,affected=paired(meta,aircraft)
        emit(dest/'formal_pairs.csv',rows)
        emit(dest/'formal_adverse_aircraft.csv',affected)
        attribution(folder,dest,affected)
        legacy.write_json(dest/'summary.json',aggregate(rows))
    elif stage in ('phase_matched','phase_recovery'):
        # The corresponding C flights are fixed first runs. F supplements
        # never replace the originally frozen F rows.
        p=formal_analysis or out/'analysis/formal'
        with (p/'formal_trials.csv').open(encoding='utf-8') as f:
            formal=[x for x in csv.DictReader(f) if x['arm']=='C']
        wanted={x['block'] for x in meta}
        meta+= [dict(id=x['id'],arm='C',state=x['state'],condition=x['condition'],block=int(x['block']),
                      direction=int(x['direction']),unknown=int(x['unknown']),
                      **{k:(float(x[k]) if x.get(k) else None) for k in
                         ('contact','third_contact','clean','finished_aircraft','gaps_over250','api_us',
                          'on_time','committed','min_observed_cm','min_cm','bend_cm','peak106',
                          'end_after_last_base_over250','two_consecutive_misses')},
                      all_clean=x.get('all_clean')=='True',all_timed_clean=x.get('all_timed_clean')=='True')
                for x in formal if int(x['block']) in wanted and x.get('contact')]
        rows,_=paired(meta,[])
        own=defaultdict(dict)
        for x in aircraft:own[x['id']][x['vehicle']]=x['initial']
        for q in rows:
            p=out/'formal'/q['C']
            if not own[q['A']] or not (p/'tracks.json').exists():continue
            origin=legacy.read(p/'start_clock.json')['release_origin_ns']
            z=legacy.read(p/'tracks.json')
            matches=[legacy.match(a,legacy.aligned(z.get(v,[]),origin))
                     for v,a in own[q['A']].items()]
            q['initial_matched_aircraft']=sum(x['passed'] for x in matches)
            q['initial_matched_all']=q['initial_matched_aircraft']==48
        emit(dest/f'{stage}_pairs.csv',rows)
        legacy.write_json(dest/f'{stage}_summary.json',aggregate(rows)['period/gust'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('development','formal','recovery','phase_matched','phase_recovery'))
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run(a.out,a.stage,a.dest or a.out/'analysis'/a.stage)
