"""Frozen 48-aircraft fixed/feedback campaign using the admitted midpoint envelope."""
import argparse
from copy import deepcopy
from pathlib import Path
from random import Random
from shutil import copyfile

from .base19_trials import PLUGIN, model_hashes, configure
from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate3_timing import freeze as freeze_layout
from .gate_rescue19 import ANCHOR, WINDOW
from .gate_risk import gate_frame
from .local53_fleet_plan import fleet_scene
from .run_fullroute import read
from .run_single_period_contrast import digest


ROOT=Path('controller_architecture_study/results/central_48_parallel_20261219_001')
BUDGET=22_140_000
FORMAL=[(8271,1,-1,2),(8272,-1,1,5),(8273,1,1,4),
        (8274,-1,-1,3),(8275,1,-1,6),(8276,-1,1,4)]
DEV=[(8181,1,0,3),(8182,-1,-1,5)]
STAGES=('technical','development','formal','supplement')


def scene(n,spec):
    seed,direction,sign,batch=spec
    r=Random(seed); c,shifts=fleet_scene(n,0,106)
    lanes=list(range(n)); r.shuffle(lanes)
    for name in ('layouts','bends','gate_times','score_spans_m','initial_offsets'):
        c[name]=[c[name][i] for i in lanes]
    shifts=[shifts[i] for i in lanes]
    for i,layout in enumerate(c['layouts']):
        for seg in layout['segments']: seg['coefficients'][1]=[direction*y for y in seg['coefficients'][1]]
        off=c['initial_offsets'][i]
        c['initial_offsets'][i]=[off[0]+r.uniform(-.009,.009),direction*(off[1]+r.uniform(-.014,.014))]
    c.update(lane_sources=lanes,isolated_trial=True,phase_rotation=seed%n,layout_seed=seed,direction=direction)
    frames=[]
    for i in range(n):
        row=[]
        for k in (2,3):
            center,normal,*_=gate_frame(c,i,k)
            row.append([float(center[0]),float(center[1]),float(normal[0]),float(normal[1])])
        frames.append(row)
    c['fleet48_gates']=frames
    anchor=(batch-4)*1650+r.randint(-110,110)
    wave=[[int(t+anchor),[0.,sign*abs(v[1]),0.]] for t,v in read(ANCHOR/'wind.json')['schedule']]
    return c,shifts,wave


def uniform(n,model,period):
    return [dict(model=model,period=period,phase=i*period//n,priority=i) for i in range(n)]


def fixed_rows(c,grid):
    jobs=[]; bounds={}
    for i,v in enumerate(c['vehicles']):
        x=grid[c['lane_sources'][i]]; p=int(x['period']); phi=int(x['phase']); m=int(x['model'])
        c['initial_phase_ms'][i]=phi
        for t in range(phi,c['duration_ms'],p):
            jobs.append(record(c,i,t,m,p,int(x.get('priority',i)),'base'))
        a,b=c['gate_times'][i][1:3]
        bounds[v]=[round(a*1000)-720,round(b*1000)+360]
    return sorted(jobs,key=lambda j:(j['release_ms'],j['priority'],j['vehicle'])),bounds


def record(c,i,t,m,p,priority,role):
    bends=c['bends'][i]
    segment=2*sum(t>=b*1000 for _,b in bends)+int(any(a*1000<=t<b*1000 for a,b in bends))
    return dict(vehicle=c['vehicles'][i],priority=priority,release_ms=t,original_release_ms=t,
                period_ms=p,model=m,segment=segment,study_role=role,optional=False,recovery_role='base')


def route_rows(c,shifts,online,edge_span=1,rotation=0):
    jobs=[]; bounds={}; n=len(shifts)
    for i,(v,shift) in enumerate(zip(c['vehicles'],shifts)):
        phase=((c['lane_sources'][i]+rotation)%n)*106//n
        c['initial_phase_ms'][i]=phase
        base=list(range(phase,c['duration_ms'],106))
        a=max(t for t in base if t<=WINDOW[0]+shift)
        b=min(t for t in base if t>WINDOW[1]+shift)
        bounds[v]=[a,b]
        mid=list(range(a+53,b,106))
        extras={t:None for t in mid}
        if online:
            extras[mid[0]]=1; extras[mid[-1]]=2
            if edge_span:
                extras[mid[0]-106]=0; extras[mid[-1]+106]=3
        ts=sorted(set(base)|extras.keys())
        for k,t in enumerate(ts):
            step=ts[k+1]-t if k+1<len(ts) else 106
            row=record(c,i,t,19,step,i,'inserted' if t in extras else 'base')
            if extras.get(t) is not None: row['feedback_edge']=extras[t]
            jobs.append(row)
    return sorted(jobs,key=lambda j:(j['release_ms'],j['priority'])),bounds


def row(profile,stage,spec,block,arm,order,grid=None,n=48):
    c,shifts,wave=scene(n,spec)
    seed,direction,sign,batch=spec
    if arm in ('C','B'):
        # Same base phases in both; test whole possible envelope before a flight.
        jobs,bounds=route_rows(c,shifts,arm=='C',1,seed%n)
        check=check_calendar(jobs,profile,BUDGET)
        if not check['feasible'] and arm=='C':
            jobs,bounds=route_rows(c,shifts,True,0,seed%n)
        mode='online' if arm=='C' else 'route'
    else:
        jobs,bounds=fixed_rows(c,grid or uniform(n,19,99)); mode='fixed'
    c=configure(c,jobs,65)
    c.update(fleet48_mode=mode,fleet48_dispatch='D',api_budget_us=BUDGET)
    c['recovery'].update(hetero_grid=True,half_width_m=.81-c['body_plus_margin_m'],edited_api_cap_us=BUDGET)
    check=check_calendar(jobs,profile,BUDGET)
    if not check['feasible']: raise ValueError((stage,block,arm,check['reason'],check['first_failed']))
    wind='calm' if sign==0 else 'wind+' if sign>0 else 'wind-'
    return dict(id=f'{stage}_{order:02d}_{arm}',block=block,order=order,arm=arm,batch=stage,case=c,jobs=jobs,
                condition=wind,wind_direction=sign,direction=direction,wind=wave,layout_seed=seed,gust_batch=batch,
                n=n,rotation=seed%n,raw_demand=len(jobs),strict_admission={k:v for k,v in check.items() if k!='rows'},
                bounds=bounds,shifts_ms=shifts,targets=c['vehicles'])


def prepare_stage(root,stage,rows):
    rt=root/'runtime'; path=root/'fleet48'/stage
    binary=rt/'arm_resources/ps_central_admission'; profile=rt/'seven_profile.json'
    if (path/'gate3_freeze.json').exists(): raise FileExistsError(path)
    freeze_layout(path,rows,stage,53,profile_path=profile,binary_sha256=digest(binary),
        model_elf_sha256=model_hashes(),plugin_sha256=digest(PLUGIN),budget_us=BUDGET,plan_source_sha256=digest(Path(__file__)))
    sim=read(root.parent/'central_local53_overload_20261218_001/slot_01/sim_model16.json')
    template=sim['Vehicles']['Drone1']
    c=rows[0]['case']; sim['Vehicles']={v:dict(template,**dict(zip('XYZ',xyz))) for v,xyz in zip(c['vehicles'],c['offsets'])}
    write_json(path/'sim_model16.json',sim)
    (path/'runtime/arm_resources').mkdir(parents=True,exist_ok=True)
    copyfile(binary,path/'runtime/arm_resources/ps_central_admission')
    for f in ('board_binary.txt','goldens_board.json'): copyfile(rt/f,path/'runtime'/f)
    print(stage,len(rows),[(r['arm'],len(r['jobs']),r['strict_admission']['min_slack_us']) for r in rows],flush=True)


def stage_rows(root,stage,selection=None):
    profile=read(root/'runtime/seven_profile.json'); out=[]
    if stage=='technical':
        g=[dict(model=m,period=p,phase=phi,priority=i) for i,(m,p,phi) in enumerate(((19,99,5),(20,130,24),(22,160,48))) ]
        return [row(profile,stage,DEV[0],1,'M',1,g,3)]
    if stage=='development':
        assert selection and 'tables' in selection
        tables=selection['tables']; arms=list(tables)+['C']
        for block,spec in enumerate(DEV,1):
            for arm in arms if block==1 else reversed(arms):
                out.append(row(profile,stage,spec,block,arm,len(out)+1,tables.get(arm)))
    else:
        assert selection and 'main' in selection and 'equal' in selection
        main=selection['main']; equal=selection['equal']
        for block,definition in enumerate(FORMAL,1):
            if stage=='supplement' and block not in (1,4,5):continue
            for sign in (0,definition[2]):
                spec=(*definition[:2],sign,definition[3]); online_first=(block in (2,3,6))!=(sign!=0)
                arms=(['C','A'] if online_first else ['A','C']) if stage=='formal' else ['B']+(['E'] if main!=equal else [])
                for arm in arms:
                    out.append(row(profile,stage,spec,block,arm,len(out)+1,main if arm=='A' else equal if arm=='E' else None))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=STAGES); p.add_argument('root',type=Path,nargs='?',default=ROOT)
    p.add_argument('--selection',type=Path)
    args=p.parse_args(); rows=stage_rows(args.root,args.stage,read(args.selection) if args.selection else None)
    prepare_stage(args.root,args.stage,rows)
