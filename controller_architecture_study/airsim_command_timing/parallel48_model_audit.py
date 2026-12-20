"""Same-aircraft crossover audit; one block is one observation unit."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .parallel48_model_stage import DEFAULT, STAGE, ROLES, stage_rows
from .frozen_schedule import open_schedule
from .gate_rescue19 import inspect, spatial_sample, gate_frame
from .local53_fleet_audit import match
from .phase_capacity_screen import aligned
from .run_fullroute import read
from .seven_segment.seven_state_study import write_csv, write_json


def observed_state(j, frame):
    if not all(k in j for k in ('position','velocity','quaternion')):
        return None
    center,normal,right,*_ = frame
    p,v,q = [np.asarray(j[k]) for k in ('position','velocity','quaternion')]
    return dict(position=p.tolist(),velocity=v.tolist(),quaternion=q.tolist(),
                along_m=float((p-center)@normal),right_m=float((p-center)@right),right_mps=float(v@right),
                risk_side='right' if (p-center)@right>0 else 'left',outward=bool(((p-center)@right)*(v@right)>0))


def observation(row, v, plane, commands, paths, raw, context, ledger):
    anchor=row['anchor']; frame=gate_frame(row['case'],row['case']['vehicles'].index(v),3)
    jobs={j['release_ms']:j for j in raw['requests'] if j['vehicle']==v}
    cmds={j['release_ms']:j for j in commands if j['aircraft']==v}
    path=[p for p in paths if p['aircraft']==v]
    def snapshot(t):
        j=jobs.get(t,{}); c=cmds.get(t,{})
        previous=next((x for x in jobs.values() if x['tag']==j.get('sample_adopted_id')), {})
        hold=(j['sample_server_ns']-previous['adopt_server_ns'])/1e6 if j.get('sample_server_ns') and previous.get('adopt_server_ns') else None
        return dict(state=observed_state(j,frame),hold_age_ms=hold,command=c,physical_output=j.get('dnn_output'),
                    io_timing={k:j.get(k) for k in ('input_begin_ns','input_end_ns','input_rpc_count','command_send_ns','command_rpc_return_ns','receipt_end_ns','ps_dpu_service_us')})
    windows={str(t):snapshot(t) for t in (anchor-106,anchor,anchor+53,anchor+106,anchor+212) if t in jobs}
    spatial={str(d):spatial_sample(path,d) for d in (-2.,-1.,-.5)}
    for point in spatial.values():
        if point:
            point['pose']=aligned(context['tracks'][v],context['origin']+round(point['t_ms']*1e6))
    return dict(**plane,trial=row['id'],block=row['block'],anchor=anchor,windows=windows,spatial=spatial,path=path,
                wind_returns_ms=ledger['wind_returns_ms'])


def pair_observations(a,b):
    row=dict(block=a['block'],aircraft=a['aircraft'],reference=a['role'],candidate=b['role'],
             reference_trial=a['trial'],candidate_trial=b['trial'],known=bool(a['known'] and b['known']))
    if not row['known']:
        return row
    anchor=a['anchor']; assert anchor==b['anchor']
    def get(obs,t): return obs['windows'].get(str(t),{})
    for label,t in [('last_common',anchor-106),('pre_action',anchor)]:
        x,y=get(a,t),get(b,t); xs,ys=x.get('state'),y.get('state')
        row[label+'_match']=match(xs,ys)
        for k in ('right_m','right_mps','along_m'):
            row[label+'_delta_'+k]=ys[k]-xs[k] if xs is not None and ys is not None else None
        for prefix,s in [('ref',x),('cand',y)]:
            row[f'{label}_{prefix}_hold_ms']=s.get('hold_age_ms')
            row[f'{label}_{prefix}_adopt_ms']=s.get('command',{}).get('adopted_ms')
            row[f'{label}_{prefix}_risk_side']=s.get('state',{}).get('risk_side') if s.get('state') else None
    for d in ('-2.0','-1.0','-0.5'):
        x,y=a['spatial'][d],b['spatial'][d]
        for k in ('right_m','right_mps','roll_deg','t_ms'):
            row[f'{d}_delta_{k}']=y[k]-x[k] if x and y else None
        if d=='-2.0':
            row['2m_pre_action']=bool(x and y and max(x['t_ms'],y['t_ms'])<anchor)
            row['2m_match']=match(x.get('pose') if x else None,y.get('pose') if y else None)
    difference=[]
    for t in (anchor,anchor+53,anchor+106,anchor+212):
        x,y=get(a,t),get(b,t)
        # Distinguish scheduled intervention from actual differing numeric output.
        xc,yc=x.get('command',{}),y.get('command',{})
        if x.get('physical_output')!=y.get('physical_output') and (xc.get('valid') or yc.get('valid')):
            difference.append(dict(release_ms=t,ref_output=x.get('physical_output'),cand_output=y.get('physical_output'),
                                   ref_adopt_ms=xc.get('adopted_ms'),cand_adopt_ms=yc.get('adopted_ms')))
    row['first_different_output_after_anchor']=difference[0] if difference else None
    both_clean=bool(a['clean_finish'] and b['clean_finish'])
    for prefix,obs in [('ref',a),('cand',b)]:
        for key in ('first_rod','clean_finish','admitted_valid','third_plane_ms','contact_ms_lo','contact_ms_hi','gate_times_ms',
                    'window_dpu_us','window_service_us','max_adopt_gap_ms','third_cm','bend_cm'):
            row[f'{prefix}_{key}']=obs.get(key)
        required=(anchor,anchor+53,anchor+106,anchor+212) if obs['role']=='twice19' else (anchor,anchor+106,anchor+212)
        row[f'{prefix}_action_and_next2_valid']=all(get(obs,t).get('command',{}).get('valid') for t in required)
    wx,wy=([float(t) for t in x['wind_returns_ms'].split(';') if t] for x in (a,b))
    row['wind_pair_max_delta_ms']=max((abs(x-y) for x,y in zip(wx,wy)),default=0.) if len(wx)==len(wy) else None
    row['strict']=bool(row['2m_pre_action'] and row['2m_match'].get('passed') and row['wind_pair_max_delta_ms'] is not None and row['wind_pair_max_delta_ms']<=30 and row['last_common_match'].get('passed') and row['pre_action_match'].get('passed') and
                      a['wind_valid'] and b['wind_valid'] and row['ref_action_and_next2_valid'] and row['cand_action_and_next2_valid'])
    for k in ('third_cm','bend_cm'):
        row['delta_'+k]=b[k]-a[k] if both_clean and a[k] is not None and b[k] is not None else None
    return row


def plot(dest, observations):
    import matplotlib.pyplot as plt
    from .gate_rescue19_figures import setup
    setup()
    names={'once19':'一次19','once22':'一次22','twice19':'两次19'}
    for block in range(1,4):
        if not any(x['block']==block and x['known'] for x in observations): continue
        fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True,layout='constrained')
        for ax,v in zip(axes,('Drone1','Drone2','Drone3')):
            for obs in observations:
                if obs['block']!=block or obs['aircraft']!=v or not obs['known']: continue
                p=obs['path']; line,=ax.plot([r['t_ms'] for r in p],[r['right_m']*100 for r in p],label=names[obs['role']])
                ax.axvline(obs['anchor'],color='black',linestyle=':',alpha=.4)
                w=obs['windows'].get(str(obs['anchor']),{}).get('command',{}).get('adopted_ms')
                if w is not None: ax.axvline(w,color=line.get_color(),linestyle='--',alpha=.6)
                end=obs.get('contact_ms_hi') or obs.get('third_plane_ms')
                if end is not None: ax.axvline(end,color=line.get_color(),linestyle='-.',alpha=.6)
            ax.set_ylabel(f'{v} 右向横偏（cm）'); ax.legend()
        axes[-1].set_xlabel('从航程起点经过的时间（ms）')
        fig.suptitle(f'工况 {block} 同机换模与加频\n点线为共同发布，虚线为采用，点划线为触杆或穿门')
        fig.savefig(dest/f'rotation_{block}_trajectories.png',dpi=220)
        fig.savefig(dest/f'rotation_{block}_trajectories.pdf'); plt.close(fig)


def run(out,dest):
    folder=out/STAGE; freeze=folder/'gate3_freeze.json'
    dest.mkdir(parents=True,exist_ok=True)
    rows=list(open_schedule(freeze)[1]) if freeze.is_file() else list(stage_rows())
    observations=[]; ledgers=[]
    for row in rows:
        if not freeze.is_file():
            ledger=dict(trial=row['id'],state='not_frozen')
            planes=[]; commands=[]; paths=[]
        else:
            try:
                ledger,planes,commands,paths,context=inspect(out,folder,row,plane_only=True)
            except (AssertionError,KeyError,ValueError,TypeError,IndexError) as exc:
                ledger=dict(trial=row['id'],state='audit_failed',error=repr(exc)); planes=[]; commands=[]; paths=[]
        ledgers.append(ledger | dict(block=row['block'],rotation=row['rotation']))
        data=read(folder/row['id']/'result.json') if commands else None
        for v,role in row['roles'].items():
            plane=next((p for p in planes if p['aircraft']==v),{})
            observations.append(observation(row,v,plane,commands,paths,data,context,ledger) if plane.get('known') else
                dict(trial=row['id'],block=row['block'],aircraft=v,role=role,known=False))
    by=defaultdict(dict)
    for obs in observations:
        by[obs['block'],obs['aircraft']][obs['role']]=obs
    pairs=[pair_observations(group[a],group[b]) for group in by.values() for a,b in combinations(ROLES,2)]
    write_csv(dest,'rotation_ledger.csv',ledgers); write_csv(dest,'same_aircraft_pairs.csv',pairs)
    write_json(dest,'rotation_observations.json',observations)
    summary=[]
    for block in range(1,4):
        for a,b in combinations(ROLES,2):
            cohort=[r for r in pairs if r['block']==block and r['reference']==a and r['candidate']==b]
            known=[r for r in cohort if r['known']]
            summary.append(dict(block=block,reference=a,candidate=b,planned=len(cohort),known=len(known),strict=sum(r['strict'] for r in known),
                reference_contact=sum(bool(r['ref_first_rod']) for r in known),candidate_contact=sum(bool(r['cand_first_rod']) for r in known),
                reference_clean=sum(r['ref_clean_finish'] for r in known),candidate_clean=sum(r['cand_clean_finish'] for r in known)))
    write_csv(dest,'condition_summary.csv',summary)
    plot(dest,observations)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=DEFAULT); p.add_argument('--dest',type=Path)
    a=p.parse_args(); run(a.out,a.dest or a.out/'rotation_audit')
