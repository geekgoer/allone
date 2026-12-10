"""Wider-geometry reference precheck and same-state INT8 teacher residuals."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median

import numpy as np

from .fullroute_plan import gates, reference, write_json
from .gate_duration_teacher import native_window, raw
from .joint18_board_stage import GOLDEN_TOLERANCE, run_board
from .joint18_catalog import BUNDLE
from .run_fullroute import read
from ..fast_convex_preprocess import encode


def query_client(host,port):
    registry=read(BUNDLE/'dpu_model_registry.json')
    spec=spec_from_file_location('speed_wire',BUNDLE/'windows/pool237_udp.py')
    codec=module_from_spec(spec); spec.loader.exec_module(codec)
    return codec.Client(host,port,int(registry['wire_tag_hex'],16),timeout_ms=160)


def gentle_layout(speed):
    """Same geometry at two speeds, with a frozen gentle lane-change bend."""
    goal=float(speed); lead=13.; span=6.; final=23.
    # At top speed the bend's peak lateral acceleration stays below 3 m/s².
    # Use room in x by centering the straight/curve within the empty map.
    x0=-lead*goal
    coeff=[(0.,lead,[0.,0.,0.,0.,0.,0.]),(lead,span,[0.,0.,0.,80/span**3,-120/span**4,48/span**5]),
           (lead+span,final-lead-span,[8.,0.,0.,0.,0.,0.])]
    return dict(duration=final,segments=[dict(start_time=t,duration=dt,heading_orientation=[1.,0.,0.,0.],
               coefficients=[[x0+t*goal,goal,0.,0.,0.,0.],y,[-3.,0.,0.,0.,0.,0.]]) for t,dt,y in coeff])


def retimed(layout,speed,base):
    k=speed/base
    return dict(duration=layout['duration']/k,segments=[dict(r,start_time=r['start_time']/k,duration=r['duration']/k,
                     coefficients=(np.asarray(r['coefficients'])*k**np.arange(6)).tolist()) for r in layout['segments']])


def freeze(out):
    cards={}
    for v in (8.,16.):
        base=gentle_layout(v)
        for speed in (1.6,v):
            layout=retimed(base,speed,v)
            time=np.linspace(0,layout['duration'],1500)
            accel=np.array([reference(layout,t,2) for t in time]); gain=9.80665
            curvature=np.array([abs(np.cross(reference(layout,t,1),reference(layout,t,2))[2])/
                                np.linalg.norm(reference(layout,t,1))**3 for t in time])
            max_a=float(np.max(np.linalg.norm(accel[:,:2],axis=1)))
            gate_source=[10.,15.45,18.5,20.5]
            gate_times=[t*v/speed for t in gate_source]
            card=dict(target_mps=v,speed_mps=speed,layout=layout,peak_xy_mps2=max_a,
                      min_curvature_radius_m=float(1/max(curvature)),peak_tilt_deg=float(np.rad2deg(np.arctan(max_a/gain))),
                      peak_thrust=float(np.hypot(max_a,gain)),gate_times_s=gate_times,
                      window_m=[float(reference(layout,0.)[0]),float(reference(layout,layout['duration'])[0])],
                      final_straight_after_gate_m=(layout['duration']-gate_times[-1])*speed,
                      min_braking_distance_at_3mps2_m=speed**2/6,
                      source='pre-specified alternative geometry; high-speed route feasibility screen')
            cards[f'{v:g}_{speed:g}']=card
    write_json(out/'highspeed_geometry.json',cards)


def airsim_baseline(out,ports):
    from concurrent.futures import ThreadPoolExecutor
    from .q7_update_flight import fly
    from .q7_update_plan import scaled_layout, fixed
    from ..convex_teacher import ConvexTeacher

    shapes=read(out/'highspeed_geometry.json'); cards={}; trials=[]
    for target in (8.,16.):
        base=shapes[f'{target:g}_{target:g}']
        for speed in (4.,target):
            key=f'{target:g}_{speed:g}'
            k=speed/target; layout=retimed(base['layout'],speed,target); times=[t/k for t in base['gate_times_s']]
            case=dict(gate_times=[times],layouts=[layout]); ss=scaled_layout(layout,1.)
            starts=[5.,13.,16.]; stops=[9.,16.,19.]
            cards[key]=dict(layout=ss,original=layout,offset=[0.,-54.,0.],gates=[
                dict(index=g.index,center=g.center.tolist(),quaternion=g.orientation.tolist(),width=2.2,height=2.6,thickness=.15)
                for g in gates(case,0)],score_spans_m=[[float(reference(layout,t/k)[0]) for t in (a,b)] for a,b in zip(starts,stops)],
                horizon_ms=layout['duration']*1000.,observation_end_ms=layout['duration']*1000.+960.,wind=[],
                speed=speed,design_speed=target)
            for i,offset in enumerate((0.,.03),1):
                for period in ((80,160) if i==1 else (160,80)):
                    trials.append(dict(id=f'high_{key}_{i}_{period}',layout=key,offset=offset,wind=0,
                                       table=fixed(cards[key]['horizon_ms'],period),period=period,initial=i))
    fr=out/'highspeed_airsim_freeze.json'
    frozen=dict(routes=cards,trials=trials,teacher='original Q3.5',slow_anchor_mps=4.,
                comparison='each matched geometry at 4m/s and its high speed; no wind and identical clean teacher; observation past last gate')
    if fr.exists() and read(fr)!=frozen: raise ValueError('changed high-speed freeze')
    if not fr.exists(): write_json(fr,frozen)
    def execute(port,work):
        teacher=ConvexTeacher(); records=[]
        for s in work:
            p=out/s['id']
            if p.exists():
                r=read(p/'report.json')
            else:
                r=fly(port,cards[s['layout']],s,p,out/f'Blocks_{port}/Saved/Logs/Blocks.log',teacher)
            short={k:r.get(k) for k in ('spec','outcome','timing_valid','finished','worst_cm','min_gate_cm','error')}
            short['observed_vx_mps']=median(z['velocity'][0] for z in r['track']) if r['track'] else None
            print(s['id'],short['outcome'],short['timing_valid'],short['observed_vx_mps'],short['error'],flush=True)
            records.append(short)
        return records
    with ThreadPoolExecutor(max_workers=len(ports)) as workers:
        pending=[workers.submit(execute,port,trials[i::len(ports)]) for i,port in enumerate(ports)]
        write_json(out/'highspeed_airsim_results.json',[r for t in pending for r in t.result()])


def airsim_sensitivity(out,ports):
    """Apply sampled signed residuals to the CPU teacher as a sensitivity screen."""
    from concurrent.futures import ThreadPoolExecutor
    from .q7_update_flight import fly
    from ..convex_teacher import ConvexTeacher

    frozen=read(out/'highspeed_airsim_freeze.json')
    inputs=read(out/'highspeed_inputs.json')
    rows=read(out/'highspeed_residual.json')['rows']
    trials=[]
    seed='high_8_8_1_80'
    for speed in (8,16):
        baseline=next(x for x in frozen['trials'] if x['id']==f'high_{speed}_{speed}_1_80')
        for model in (5,9,11):
            tagged=[(inputs[r['key']]['t_s'],r['signed_error']) for r in rows
                    if r['model']==model and 'signed_error' in r and inputs[r['key']].get('flight')==seed]
            time,errors=zip(*sorted(tagged))
            if len(time)!=8: raise ValueError('incomplete empirical residual path')
            for scale in ((.5,1.) if speed==8 else (-1.,1.)):
                trials.append(dict(baseline,id=f'sensitivity_{speed}_{model}_{scale:g}',gain=scale,
                                   residual_model=model,residual_path_id=seed,time_s=list(time),errors=list(errors)))
    plan=out/'highspeed_sensitivity_freeze.json'
    if plan.exists() and read(plan)!=trials: raise ValueError('changed sensitivity interventions')
    if not plan.exists(): write_json(plan,trials)

    class SignedPerturbation:
        def __init__(self,spec):
            self.teacher=ConvexTeacher()
            self.time=np.array(spec['time_s'])
            self.errors=np.array(spec['errors'])
            self.gain=spec['gain']
        def query(self,state,references):
            u,diag=self.teacher.query(state,references)
            # Reference x rises monotonically in both routes. Their target-speed
            # flights use the same 23 s clock, including the same warmup.
            x=references[0].position[0]
            t=(x-self.start_x)/self.speed
            e=np.array([np.interp(t,self.time,self.errors[:,i],left=0.) for i in range(4)])
            return u+self.gain*e,diag

    def worker(port,specs):
        result=[]
        for s in specs:
            route=frozen['routes'][s['layout']]
            proxy=SignedPerturbation(s); proxy.speed=route['speed']
            proxy.start_x=float(reference(route['layout'],0.)[0])
            path=out/s['id']
            r=read(path/'report.json') if path.exists() else fly(port,route,s,path,
                                                  out/f'Blocks_{port}/Saved/Logs/Blocks.log',proxy)
            short={k:r.get(k) for k in ('outcome','timing_valid','finished','worst_cm','min_gate_cm','error')}
            short.update(id=s['id'],layout=s['layout'],model=s['residual_model'],scale=s['gain'],
                         source='8 m/s empirical residual path; signed extrapolation sensitivity only' if route['speed']==16
                                else '8 m/s empirical residual path; perturbation sensitivity only')
            result.append(short); print(short,flush=True)
        return result

    with ThreadPoolExecutor(max_workers=len(ports)) as workers:
        pending=[workers.submit(worker,port,trials[i::len(ports)]) for i,port in enumerate(ports)]
        write_json(out/'highspeed_sensitivity.json',[r for t in pending for r in t.result()])


def capture(out,host,port,kind):
    registry=read(BUNDLE/'dpu_model_registry.json')
    board=query_client(host,port)
    file=out/f'{kind}_int8.jsonl'; qa=[]
    with file.open('x',encoding='utf-8',buffering=1) as f:
        def query(vector,key):
            for i in range(1,19):
                try:
                    response=board.infer(i,vector)
                    row=dict(key=key,model=i,**response)
                except (OSError,ValueError) as e:
                    row=dict(key=key,model=i,error=repr(e))
                f.write(json.dumps(row,allow_nan=False)+'\n')
        try:
            if kind=='golden':
                for item in registry['models']:
                    i=item['numeric_id']; p=BUNDLE/'golden'/f'{item["id"]}.txt'
                    for j,row in enumerate(np.loadtxt(p)):
                        response=board.infer(i,row[:237]); err=float(np.max(abs(response['U_raw_physical']-row[237:241])))
                        flag=response['status']==0 and err<=GOLDEN_TOLERANCE
                        rec=dict(model=i,row=j,max_error=err,pass_=flag,**response); qa.append(flag)
                        f.write(json.dumps(rec,allow_nan=False)+'\n')
                if len(qa)!=576 or not all(qa): raise RuntimeError('release001 golden mismatch')
            elif kind=='representative':
                # Raw packets are collected before first contact in actual three-DPU-loop flights.
                inp=[]
                paths=sorted([*out.glob('dev_*_C_*/result.json'),*out.glob('formal_01_*_C/result.json'),
                              *out.glob('formal_04_*_C/result.json')])
                for p in paths:
                    r=read(p); config=read(p.with_name('config.json')); case=config['case']
                    for i,name in enumerate(('Drone1','Drone2','Drone3')):
                        rows=[s for s in r['requests'] if s['vehicle']==name and 'raw237' in s and s['status']=='adopted']
                        speeds=reference(case['layouts'][i],0.,1)[0]
                        if not rows: continue
                        targets=[('straight',2.),*[(name,t) for a,b in case['bends'][i]
                                                   for name,t in (('entry',a+.25),('exit',(a+b)/2+.4))]]
                        picked=[(name,min(rows,key=lambda z:abs(z['release_ms']/1000-t))) for name,t in targets]
                        picked.append(('peak_lateral_speed',max(rows,key=lambda z:abs(z['velocity'][1]))))
                        seen=set()
                        for purpose,s in picked:
                            if s['tag'] in seen: continue
                            seen.add(s['tag'])
                            tm=(s['sample_server_ns']-r['server_origin_ns'])/1e9
                            group=s['route_progress']['group']
                            k=dict(flight=p.parent.name,split='fit' if p.parent.name.startswith('dev_') else 'holdout',
                                   v=name,tag=s['tag'],speed_mps=float(speeds),t_s=tm,
                                   layout=case['layouts'][i],phase=('straight','entry','exit')[group//2],
                                   outward=bool(group%2),selection=purpose,
                                   state={z:s[z] for z in ('position','velocity','quaternion')},raw237=s['raw237'])
                            query(s['raw237'],len(inp)); inp.append(k)
                write_json(out/'representative_inputs.json',inp)
            else:
                inp=[]
                closed_loop=out/'highspeed_airsim_freeze.json'
                if closed_loop.exists():
                    freeze=read(closed_loop)
                    for p in sorted(out.glob('high_*/report.json')):
                        trial=read(p); route=freeze['routes'][trial['spec']['layout']]; window=native_window(route['layout'])
                        rows=[r for r in trial['track'] if r['t_ms']>=0. and r['t_ms']<route['horizon_ms']]
                        if len(rows)<5: continue
                        for ix in np.linspace(0,len(rows)-1,8,dtype=int):
                            row=rows[ix]; t=(row['sim_ns']-trial['epoch_ns'])/1e9
                            state={k:row[k] for k in ('position','velocity','quaternion')}
                            v=encode(raw(state),window.window(t,include_body_rates=False)).tolist()
                            query(v,len(inp)); inp.append(dict(route=trial['spec']['layout'],flight=p.parent.name,t_s=t,
                                    layout=route['layout'],state=state,raw237=v,source='AirSim actual Q3.5 flight state'))
                for tag,card in read(out/'highspeed_geometry.json').items():
                    layout=card['layout']; window=native_window(layout)
                    for t in np.linspace(.5,layout['duration']-1.,20):
                        refs=window.window(float(t),include_body_rates=False)
                        for e,vy in ((0.,0.),(.10,-.30),(-.10,.30)):
                            state=dict(position=(refs[0].position+[0,e,0]).tolist(),velocity=(refs[0].velocity+[0,vy,0]).tolist(),
                                       quaternion=refs[0].orientation.tolist())
                            v=encode(raw(state),refs).tolist()
                            query(v,len(inp)); inp.append(dict(route=tag,t_s=float(t),layout=layout,state=state,raw237=v,
                                                               source='reference states and prescribed offsets, no closed-loop claim'))
                write_json(out/'highspeed_inputs.json',inp)
        finally:
            board.close()


def airsim_board_screen(out,host,port,sim_port):
    """Check real INT8 outputs in one step-clock 8 m/s flight per shortlisted model."""
    from .q7_update_flight import fly
    frozen=read(out/'highspeed_airsim_freeze.json')
    anchor=next(x for x in frozen['trials'] if x['id']=='high_8_8_1_80')
    routes=frozen['routes']

    class BoardController:
        def __init__(self,client,model,stream):
            self.client=client
            self.model=model
            self.stream=stream
        def query(self,state,references):
            vector=encode(state,references).tolist()
            r=self.client.infer(self.model,vector)
            self.stream.write(json.dumps(dict(raw237=vector,**r),allow_nan=False)+'\n')
            if r['status'] or r['saturated_input_channels']:
                raise RuntimeError(f"INT8 input refused: status={r['status']} channels={r['saturated_input_channels']}")
            return np.asarray(r['U_raw_physical']),dict(solve_ms=r['run_api_wall_us']/1000)

    plan=[dict(anchor,id=f'hardware_high_8_model{m}',model=m) for m in (5,9,11)]
    write_json(out/'highspeed_board_freeze.json',plan)
    client=query_client(host,port)
    try:
        output=[]
        for s in plan:
            with (out/(s['id']+'.jsonl')).open('x',encoding='utf-8',buffering=1) as raw_log:
                r=fly(sim_port,routes[s['layout']],s,out/s['id'],out/f'Blocks_{sim_port}/Saved/Logs/Blocks.log',
                      BoardController(client,s['model'],raw_log))
            row={k:r.get(k) for k in ('outcome','timing_valid','finished','min_gate_cm','worst_cm','error')}
            row.update(model=s['model'],id=s['id'],commands=len(r['commands']))
            output.append(row); print(row,flush=True)
        write_json(out/'highspeed_board_screen.json',output)
    finally:
        client.close()


def run_board_screen(out,sim_port):
    run_board(out,'192.168.77.2',5241,lambda path,host,port:airsim_board_screen(path,host,port,sim_port),
              lambda _:None,ssh_options=('-b','192.168.125.1','-o','ConnectTimeout=5'))


def residual(out,kind):
    from ..convex_teacher import ConvexTeacher
    source=read(out/f'{kind}_inputs.json'); teacher=ConvexTeacher(); target=[]
    norm=read(BUNDLE/'normalization.json')
    reg=read(BUNDLE/'dpu_model_registry.json')
    x_mean=np.asarray(norm['x_mean'],dtype=np.float32); x_std=np.asarray(norm['x_std'],dtype=np.float32)
    u_min=np.array([2.,-3.,-3.,-2.]); u_max=np.array([20.,3.,3.,2.])
    cached={}
    for r in source:
        k=(r.get('source'),r.get('route'),r.get('flight'),r.get('v'))
        if k not in cached: cached[k]=native_window(r['layout'])
        refs=cached[k].window(r['t_s'],include_body_rates=False)
        target.append(teacher.query(raw(r['state']),refs)[0].tolist())
    rows=[]; groups={}
    for line in (out/f'{kind}_int8.jsonl').read_text(encoding='utf-8').splitlines():
        r=json.loads(line); k=r['key']; query=source[k]
        # Release001 uses a common scale verified from the running service's
        # model headers. Mirror the float32 arithmetic of the actual precheck.
        x=(np.asarray(query['raw237'],dtype=np.float32)-x_mean)/x_std*16
        outside=np.flatnonzero(~np.isfinite(x)|(x>=128.)|(x<=-129.))
        r['out_of_range_channels']=outside.tolist()
        r['range_matches_board']=len(outside)==r.get('saturated_input_channels')
        if r.get('status')==0:
            u=np.array(r['U_raw_physical'])
            r['signed_error']=(u-target[k]).tolist()
            r['output_clipped_channels']=np.flatnonzero((u<u_min)|(u>u_max)).tolist()
        group=(query.get('route',query.get('speed_mps')),query.get('source','real board closed-loop state'),query.get('phase'),r['model'])
        groups.setdefault(group,[]).append(r)
        rows.append(r)
    stats=[]
    for (condition,source,phase,m),g in groups.items():
        accepted=[r for r in g if 'signed_error' in r]
        err=np.array([r['signed_error'] for r in accepted]); stats.append(dict(condition=condition,source=source,phase=phase,model=m,n=len(g),valid=len(accepted),
          saturated=sum(r.get('saturated_input_channels',0)>0 for r in g),range_disagreements=sum(not r['range_matches_board'] for r in g),
          output_clipped=sum(bool(r['output_clipped_channels']) for r in accepted),
          bias=np.mean(err,axis=0).tolist() if len(err) else None,p95_abs=np.quantile(abs(err),.95,axis=0).tolist() if len(err) else None,
          median_dpu_us=median(r['run_api_wall_us'] for r in accepted) if accepted else None))
    write_json(out/f'{kind}_residual.json',dict(summary=stats,teacher_outputs=target,rows=rows,
               normalization=norm['input_contract'],registry=reg['wire_tag_hex'],physical_channels=['thrust_mps2','roll_rad_s','pitch_rad_s','yaw_rad_s']))


def proxy_holdout(out):
    """Test a coarse signed residual predictor on entirely held-out flights."""
    records=read(out/'representative_inputs.json'); r=read(out/'representative_residual.json')['rows']
    valid=[s for s in r if 'signed_error' in s]; outrows=[]
    for y in valid:
        state=records[y['key']]; speed=state['speed_mps']; model=y['model']
        if state['split']!='holdout':continue
        peers=[x['signed_error'] for x in valid if x['model']==model and records[x['key']]['split']=='fit'
               and records[x['key']]['speed_mps']==speed and records[x['key']]['phase']==state['phase']]
        if not peers: continue
        prediction=np.median(peers,axis=0); actual=np.array(y['signed_error']); error=prediction-actual
        outrows.append(dict(flight=state['flight'],phase=state['phase'],model=model,speed_mps=speed,actual=actual.tolist(),
                            prediction=prediction.tolist(),error=error.tolist(),matched=len(peers)))
    strata=[]
    for speed in sorted({x['speed_mps'] for x in outrows}):
        for model in range(1,19):
            chosen=[z for z in outrows if z['speed_mps']==speed and z['model']==model]
            if not chosen: continue
            e=np.array([z['error'] for z in chosen]); a=np.array([z['actual'] for z in chosen]); p=np.array([z['prediction'] for z in chosen])
            strata.append(dict(speed_mps=speed,model=model,n=len(chosen),p95_unmodelled=np.quantile(abs(a),.95,axis=0).tolist(),
                               p95_prediction_error=np.quantile(abs(e),.95,axis=0).tolist(),sign_agreement=np.mean(np.sign(a)==np.sign(p),axis=0).tolist()))
    write_json(out/'proxy_holdout.json',dict(prediction='Fit on the two development flights per speed; evaluate formal blocks 1 and 4; same model/speed/flight phase median signed channel residual',
                     qualification='pointwise command check only; no A/C closed-loop equivalence asserted',rows=outrows,strata=strata))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('action',choices=('freeze','capture','residual','airsim','holdout','sensitivity','board-screen')); a.add_argument('out',type=Path)
    a.add_argument('--kind',choices=('golden','highspeed','representative'),default='golden'); a.add_argument('--ports',type=int,nargs='+',default=[41610]); q=a.parse_args()
    if q.action=='freeze': freeze(q.out)
    elif q.action=='capture':
        run_board(q.out,'192.168.77.2',5241,lambda out,h,p:capture(out,h,p,q.kind),lambda _:None,
                  ssh_options=('-b','192.168.125.1','-o','ConnectTimeout=5'))
    elif q.action=='board-screen': run_board_screen(q.out,q.ports[0])
    elif q.action=='airsim': airsim_baseline(q.out,q.ports)
    elif q.action=='holdout': proxy_holdout(q.out)
    elif q.action=='sensitivity': airsim_sensitivity(q.out,q.ports)
    else: residual(q.out,q.kind)
