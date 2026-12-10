"""Run the frozen pre-gust control-capacity comparison without replacing first runs."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .control_boundary_plan import CAL, DECISION, OLD, make_trial
from .fullroute_plan import write_json
from .gate_duration_teacher import physical_to_native
from .gate_guard_audit import frame
from .joint18_board_stage import GOLDEN_TOLERANCE, run_board
from .joint18_catalog import BUNDLE
from .run_fullroute import read
from .run_single_period_contrast import digest


TEACHER_PY = 'D:/files/PYTHON/cv_lab/Yolov8_Beginner_Demo-main/.venv/Scripts/python.exe'
SITE = str(Path(TEACHER_PY).parents[1]/'Lib/site-packages')+os.pathsep+str(Path(sys.executable).parents[1]/'Lib/site-packages')
BLOCKS=('b01','b03')


def paired(a,b,basis):
    state={}
    for target in (str(DECISION-80),str(DECISION)):
        p,q=a['state_checks'].get(target),b['state_checks'].get(target)
        if p is None or q is None:
            return dict(qualified=False,reason='no matched pre-intervention state')
        dist=lambda k: float(np.linalg.norm(np.array(p[k])-q[k]))
        u,v=map(np.array,(p['quaternion'],q['quaternion']))
        cosine=abs(u@v)/(np.linalg.norm(u)*np.linalg.norm(v))
        pose=float(2*np.arccos(np.clip(cosine,0,1)))
        state[target]=dict(position_m=dist('position'),velocity_mps=dist('velocity'),pose_rad=pose,
                           lateral_m=float(basis[1]@(np.array(q['position'])-p['position'])),
                           angular_rps=dist('angular_velocity'),old_command=dist('old_command'))
    slots=[{c['planned_ms']:c for c in r['commands'] if c.get('adopted_before_ms') is not None} for r in (a,b)]
    common=(slots[0].keys()&slots[1].keys())-{None}
    wind=[{w['planned_ms']:w['physical_ms'] for w in r['wind']} for r in (a,b)]
    dt=max((abs(slots[0][t]['adopted_before_ms']-slots[1][t]['adopted_before_ms']) for t in common),default=None)
    dw=max((abs(wind[0][t]-wind[1][t]) for t in wind[0].keys()&wind[1].keys()),default=None)
    ds=max((abs(slots[0][t]['sample_ms']-slots[1][t]['sample_ms']) for t in common),default=None)
    matched=(a['timing_valid'] and b['timing_valid'] and bool(common) and dw is not None and max(dt,ds,dw)<=3.3
             and all(c['position_m']<=.035 and c['velocity_mps']<=.18 and c['pose_rad']<=.09 for c in state.values()))
    return dict(qualified=matched,states=state,common_slots=len(common),adoption_delta_ms=dt,sample_delta_ms=ds,wind_delta_ms=dw)


def run(out, attempt, host, port, stage, adopt_existing=False):
    import airsim
    from .control_boundary_flight import replay

    freeze=read(out/'freeze.json'); geometry=read(out/'geometry.json')
    for p,expected in freeze['hashes'].items():
        if digest(Path(p))!=expected:
            raise ValueError(f'frozen input changed: {p}')
    _,basis=frame(freeze['case'])
    client=airsim.MultirotorClient(ip='127.0.0.1',port=41595,timeout_value=8)
    dll=next(p for p in freeze['hashes'] if p.endswith('UE4Editor-AirSim.dll'))
    installed=out/'Blocks_boundary/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
    if digest(installed)!=freeze['hashes'][dll] or not client.ping():
        raise RuntimeError('isolated Blocks is unavailable')
    root=out/'first_runs' if not attempt else out/'technical'/attempt
    root.mkdir(parents=True,exist_ok=True)
    log=out/'Blocks_boundary/Saved/Logs/Blocks.log'
    registry=read(BUNDLE/'dpu_model_registry.json')
    codec_spec=spec_from_file_location('boundary_wire',BUNDLE/'windows/pool237_udp.py')
    codec=module_from_spec(codec_spec); codec_spec.loader.exec_module(codec)
    board=codec.Client(host,port,int(registry['wire_tag_hex'],16),timeout_ms=110)
    gold={}

    def golden(model):
        if model in gold:
            return
        name=next(r['id'] for r in registry['models'] if r['numeric_id']==model)
        gold[model]=[]
        for i,row in enumerate(np.loadtxt(BUNDLE/'golden'/f'{name}.txt')):
            data=board.infer(model,row[:237]); actual=data['U_raw_physical']
            err=float(np.max(abs(np.array(actual)-row[237:241])))
            gold[model].append(dict(row=i,status=data['status'],max_error=err))
            if data['status']!=0 or err>GOLDEN_TOLERANCE:
                raise RuntimeError(f'golden row rejected: model {model}, row {i}')

    def on_board(controller,x):
        model=int(controller[1:]); golden(model)
        data=board.infer(model,x)
        if data['status']!=0:
            raise RuntimeError(f'model {model} RAW237 status {data["status"]}, wire sequence {data["sequence"]}')
        return data['U_raw_physical'],data

    with (root/'teacher_stderr.log').open('a',encoding='utf-8') as err, subprocess.Popen(
            [TEACHER_PY,'-u','-m',__package__+'.control_boundary_teacher','worker',str(out)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,env=dict(os.environ,PYTHONPATH=SITE)) as teacher:
        try:
            raw_identity=teacher.stdout.readline()
            if not raw_identity:
                raise RuntimeError('teacher worker did not initialize, see teacher_stderr.log')
            write_json(root/'teacher_identity.json',json.loads(raw_identity)['identity'])
            golden(5)
            def predict(controller,s,x,_):
                if controller.startswith('M'):
                    return on_board(controller,x)
                teacher.stdin.write(json.dumps(dict(s,controller=controller))+'\n'); teacher.stdin.flush()
                row=json.loads(teacher.stdout.readline())
                if 'error' in row:
                    raise RuntimeError(row['error'])
                return row['output'],row['diagnostics']

            def execute(plan):
                results={}
                for name,spec in plan.items():
                    where=root/name
                    if where.exists():
                        if not (where/'report.json').exists():
                            raise RuntimeError(f'interrupted first run preserved at {where}; use a separate technical attempt')
                        if not adopt_existing:
                            raise FileExistsError(where)
                        results[name]=read(where/'report.json')
                        if results[name]['spec']!=spec:
                            raise ValueError(f'log does not match frozen trial {name}')
                    else:
                        results[name]=replay(client,predict,freeze,geometry,spec,where,log)
                    r=results[name]
                    print(name,r['outcome'],r.get('timing_valid'),len(r['commands']),r.get('error',''),flush=True)
                return results

            # Repetitions are never substituted for the first F80.
            baseline=execute(freeze['baseline'])
            refs={(b,w):baseline[f'{b}_M5_80_{w}_1'] for b in BLOCKS for w in (4,-4,0)}
            baseline_status={b:dict(repeat=paired(refs[b,4],baseline[f'{b}_M5_80_4_2'],basis),
                    stable=refs[b,4]['outcome']==baseline[f'{b}_M5_80_4_2']['outcome'],
                    initial_outcomes={w:refs[b,w]['outcome'] for w in (4,-4,0)}) for b in BLOCKS}
            write_json(root/'baseline_status.json',baseline_status)
            if stage=='baseline':
                return
            if not all(r['timing_valid'] and r['outcome'] not in ('unknown','technical_or_control_failure') for r in baseline.values()):
                print('Baseline has timing/observation failures. First runs preserved.',flush=True)
                return
            if not any(r['timing_valid'] and r['outcome']=='bar_contact' for (b,w),r in refs.items() if w==4):
                earlier={f'{b}_earlier_M5_80_4':make_trial(b,'M5',80,4,earlier=True,stage='earlier') for b in BLOCKS}
                freeze_branch(root,'earlier',earlier)
                diagnostic=execute(earlier)
                print('No positive F80 recurrence at frozen anchor. Earlier diagnoses:',
                      {k:r['outcome'] for k,r in diagnostic.items()},flush=True)
                return
            if any(read(p)['confirmed_reference_collision'] for p in out.glob('geometry_sweep*.json')):
                geometry['confirmed_reference_collision']=True
                trials={f'{b}_{c}_{p}_geometry_4':make_trial(b,c,p,4,stage='geometry_teacher') for b in BLOCKS
                        for c in ('Q3.5','Qgate') for p in (80,60)}
                freeze_branch(root,'geometry_teacher',trials)
                execute(trials)
                print('Confirmed swept reference collision. Ordinary grid deferred; evaluate the gate-aware reference first.',flush=True)
                return
            grid=dict(baseline)|execute(freeze['period_grid'])|execute(freeze['wind_grid'])
            cell={(s['block'],s['controller'],s['period'],s['wind']):r for name,r in grid.items()
                  if not name.endswith('_4_2') for s in (r['spec'],)}
            if stage=='grid':
                return
            details=branches(out,root,cell,refs,baseline_status,freeze,geometry,basis,execute,on_board,predict)
            write_json(root/'decision.json',details)
        finally:
            write_json(root/'golden_check.json',gold)
            board.close(); teacher.stdin.close(); teacher.wait(timeout=10)


def freeze_branch(root,name,trials):
    path=root/f'{name}_freeze.json'
    if path.exists() and read(path)!=trials:
        raise ValueError(f'changed frozen branch: {name}')
    if not path.exists():
        write_json(path,trials)


def board_us(data):
    return sum(r['details'].get('run_api_wall_us',0) for r in data['commands'] if 'details' in r)


def branches(out,root,cell,refs,baseline_status,freeze,geometry,basis,execute,on_board,predict):
    def commit(name,trials):
        if not trials:
            return {}
        freeze_branch(root,name,trials)
        return execute(trials)

    def linked(name,trials):
        for r in commit(name,trials).values():
            s=r['spec']; cell[s['block'],s['controller'],s['period'],s['wind']]=r

    def compare(a,b):
        q=paired(a,b,basis)
        first,second=a['outcome'],b['outcome']
        q.update(first=first,second=second,first_dpu_us=board_us(a),second_dpu_us=board_us(b),
                 rescue=q['qualified'] and first=='bar_contact' and second=='clean_pass',
                 harm=q['qualified'] and ((first!='bar_contact' and second=='bar_contact') or
                                           (first=='clean_pass' and second!='clean_pass')))
        return q

    def rescue(a,b,p,c,w):
        r,s=cell.get((b,a,p,w)),cell.get((b,c,p,w))
        return bool(r and s and compare(r,s)['rescue'])

    for w in (3,2):
        choices=[c for c in ('M5','Q3.5') if any(compare(cell[b,c,80,w],cell[b,c,40,w])['rescue'] for b in BLOCKS)]
        if choices:
            linked('wind60',{f'{b}_{c}_60_{w}':make_trial(b,c,60,w,stage='wind60') for b in BLOCKS for c in choices})
            break
    if any(compare(refs[b,4],cell[b,'M5',60,4])['rescue'] for b in BLOCKS if baseline_status[b]['stable']):
        commit('late60',{f'{b}_M5_late60_4':make_trial(b,'M5',60,4,switch=18400,stage='late60') for b in BLOCKS})

    improved={}
    if any(baseline_status[b]['stable'] and all(cell[b,c,p,4]['timing_valid'] and cell[b,c,p,4]['outcome']=='bar_contact'
           for c in ('M5','Q3.5') for p in (20,40,60,80)) for b in BLOCKS) or geometry['confirmed_reference_collision']:
        controllers=('Q7','Q10','Qgate') if not geometry['confirmed_reference_collision'] else ('Q3.5','Qgate')
        linked('teacher',{f'{b}_{c}_{p}_4':make_trial(b,c,p,4,stage='teacher') for b in BLOCKS for c in controllers for p in (80,60)})
        improved={name:3+i for i,name in enumerate(controllers)}

    costs=read(OLD/'duration_freeze.json')['costs']; model_rule=[]
    def reservation(c,p):
        if not c.startswith('M'):
            return None
        jobs=int(np.ceil(2880/p))
        return 73800-37*82+jobs*int(np.ceil(costs[c[1:]]['api_us']))+82

    target=next(((w,p) for w in (4,3,2) for p in (80,60,40,20) if any(rescue('M5',b,p,'Q3.5',w) for b in BLOCKS)),None)
    if target:
        w,p=target; metric=read(CAL)
        span=np.array([6.,6.,4.,metric['max_throttle']-metric['min_throttle']])
        for b in BLOCKS:
            r=cell.get((b,'M5',p,w))
            if not r:
                continue
            for row in r['commands']:
                if row['planned_ms'] is None or row['planned_ms']<DECISION or row['controller']!='M5':
                    continue
                q=predict('Q3.5',row['state'],row['raw237'],row['planned_ms'])[0]
                for model in range(1,19):
                    c=f'M{model}'
                    try:
                        ans,e=on_board(c,row['raw237'])
                        mse=float(np.mean(((np.array(physical_to_native(ans,metric))-physical_to_native(q,metric))/span)**2))
                        model_rule.append(dict(block=b,tag=row['tag'],model=c,mse=mse,raw_output=ans,teacher_output=q,board=e))
                    except (RuntimeError,ValueError,OSError) as exc:
                        model_rule.append(dict(block=b,tag=row['tag'],model=c,error=str(exc)))
        write_json(root/'model_replay.json',dict(target=target,rows=model_rule))
        ranked=sorted((float(np.mean([r['mse'] for r in group])),c) for model in range(1,19) for c in (f'M{model}',)
                      for group in ([r for r in model_rule if r['model']==c],)
                      if c!='M5' and group and all('mse' in r and r['board']['saturated_input_channels']==0 for r in group))
        selected=dict.fromkeys([c for _,c in ranked[:1]]+([c for _,c in ranked if reservation(c,p)<=75000][:1]))
        linked('model_flights',{f'{b}_{c}_{p}_{w}':make_trial(b,c,p,w,stage='model') for b in BLOCKS for c in selected})

    candidates=[]; comparisons=[]
    for c,p,w in sorted({(c,p,w) for b,c,p,w in cell if w>0 and p<=80}):
        if c=='M5' and p==80:
            continue
        pairs={b:compare(refs.get((b,w),cell.get((b,'M5',80,w))),cell[b,c,p,w])
               for b in BLOCKS if (b,c,p,w) in cell and ((b,w) in refs or (b,'M5',80,w) in cell)}
        cost=reservation(c,p)
        comparisons.append(dict(controller=c,period=p,wind=w,pairs=pairs,reserved_us=cost))
        if len(pairs)==2 and all(v['qualified'] and not v['harm'] and v['second'] in ('clean_pass','bar_contact') for v in pairs.values()) and any(
                v['rescue'] and (w!=4 or baseline_status[b]['stable']) for b,v in pairs.items()):
            candidates.append((-(w),cost is None or cost>75000,cost is None,cost or 0,(p!=80)+(c!='M5'),-p,
                               int(c[1:]) if cost is not None else improved.get(c,0),c))
    verdict=dict(candidates=comparisons,chosen=None)
    if not candidates:
        return verdict
    _,_,_,cost,_,period,_,c=min(candidates); period=-period; w=-min(candidates)[0]
    # A dedicated later branch records 3 initial states x 3 wind conditions in paired order.
    verdict['chosen']=dict(controller=c,period=period,wind=w,reserved_us=cost or None)
    write_json(root/'selected_action.json',verdict['chosen'])
    for delayed in (False,True):
        trials={}; labels=[]
        for i,offset in enumerate(freeze['holdout_offsets_m']):
            for j,wind in enumerate((w,) if delayed else (w,-w,0)):
                prefix='delay_' if delayed else ''
                texts=(f'{prefix}r{i+1}_w{wind}_base',f'{prefix}r{i+1}_w{wind}_candidate'); labels.append((wind,*texts))
                selected=[make_trial('b05','M5',80,wind,offset_m=offset,delay_steps=int(delayed)),
                          make_trial('b05',c,period,wind,offset_m=offset,delay_steps=int(delayed),restore=(20480 if c.startswith('M') else 20801))]
                order=(1,0) if (i+j)%2 else (0,1)
                trials.update((texts[k],selected[k]) for k in order)
        runs=commit('delay_holdout_physics_step' if delayed else 'holdout',trials)
        pairs=[dict(wind=w0,base=a,edit=b,**compare(runs[a],runs[b])) for w0,a,b in labels]
        good=(sum(x['rescue'] for x in pairs if x['wind']==w)>=2 and all(x['qualified'] and not x['harm'] and
               x['first'] in ('clean_pass','bar_contact') and x['second'] in ('clean_pass','bar_contact') for x in pairs))
        verdict['delayed_pairs' if delayed else 'holdout_pairs']=pairs
        verdict['delayed_passed' if delayed else 'holdout_passed']=good
        if not good:
            break
    return verdict


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--stage',choices=('baseline','grid','all'),default='all')
    p.add_argument('--attempt')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--board',default='192.168.77.2')
    p.add_argument('--port',type=int,default=5241)
    p.add_argument('--vitis-source-ip',default='192.168.125.1')
    a=p.parse_args()
    run_board(a.out,a.board,a.port,lambda out,host,port:run(out,a.attempt,host,port,a.stage,a.resume),
              lambda _:None,ssh_options=('-b',a.vitis_source_ip,'-o','ConnectTimeout=8'))
