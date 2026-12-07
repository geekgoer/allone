"""Release001 inventory and phase-specific FP32 teacher analysis on archived flights."""

import argparse
import csv
from pathlib import Path

import numpy as np

from airsim_interface import RawDroneState
from .fullroute_plan import SPEED, VEHICLES, write_json
from .run_fullroute import read
from .run_single_period_contrast import digest

ROOT = Path('controller_architecture_study')
RESULTS = ROOT/'results'
DELIVERY = ROOT/'docs/main18_requant_release001_delivery_20261115'
BUNDLE = DELIVERY/'board_package_requant18_release001'
RELEASE = DELIVERY/'results/release001_board480'
SCENE = RESULTS/'central_fullroute_20261202_001/freeze/route.json'
FLIGHTS = RESULTS/'central_online_20261203_001/equal_calls'
SEGMENTS = RESULTS/'ps_segments_20261122_001/dnndk'
BINS = tuple(f'{p}/{g}' for p in ('straight','entry','exit') for g in ('outward','other'))


def phase(progress, bends):
    for a,b in bends:
        if a<=progress<(a+b)/2:
            return 'entry'
        if (a+b)/2<=progress<b+.45:
            return 'exit'
    return 'straight'


def switch_observations():
    paths=sorted((RESULTS/'central_turn_models_20261207_001/formal').glob('*.json'))
    values={}
    for path in paths:
        rows=read(path)['requests']
        for prev,r in zip(rows,rows[1:]):
            if not r.get('dpu_switched') or 'dpu_dispatch_to_run_us' not in r:
                continue
            before,m=prev['inferred_model'],r['inferred_model']
            group=values.setdefault(str(m),{})
            group.setdefault(str(before),[]).append(r['dpu_dispatch_to_run_us'])
    return values,paths


def inventory():
    registry=read(BUNDLE/'dpu_model_registry.json')
    summary=read(RELEASE/'summary.json')
    assert summary['group']=='final480' and summary['wire_tag_hex']==registry['wire_tag_hex']
    by_id={r['model_id']:r for r in summary['models']}
    switches,paths=switch_observations()
    segments=read(SEGMENTS/'timing_summary.json')
    counts={}
    with (RELEASE/'requests.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            i=int(row['model_id'])
            count=counts.setdefault(i,[0,0])
            count[0]+=1
            count[1]+=int(int(row['saturated_input_channels'] or 0)>0)
    inventory={}
    for row in registry['models']:
        i=row['numeric_id']
        r=by_id[i]
        assert r['kernel']==row['kernel'] and r['status']=='PASS'
        assert digest(BUNDLE/row['elf_file'])==row['elf_sha256']
        inventory[str(i)]=dict(id=i,model=row['id'],kernel=row['kernel'],macs=row['mac_count'],
            elf_file=row['elf_file'],elf_sha256=row['elf_sha256'],
            input_scale=r['actual_getter_scales']['input_scale'],output_scale=r['actual_getter_scales']['output_scale'],
            input_contract=registry['contract'],scaled_input_open_interval=[-129,128],
            board_run_api_us=r['dpu_call_wall_us'],board_service_us=r['board_service_us'],
            final480_counts=dict(r['counts'],with_saturated_channels=counts[i][1]),final480_teacher=r['board_vs_teacher'],
            final480_fp32=r['board_vs_same_source_fp32'],train512_teacher_mse=row['train_selection']['teacher_std_mse'],
            incoming_switch_dispatch_to_run_us=switches.get(str(i),{}),
            split=dict(cut_after_relu=2,activation_int8_bytes=1024,timing=segments) if i==11 else None)
    assert set(inventory)=={str(i) for i in range(1,19)}
    return registry,inventory,paths


def samples():
    from controller_architecture_study.convex_teacher import ConvexTeacher
    from controller_architecture_study.fast_convex_preprocess import FastReferenceWindow, encode
    from controller_architecture_study.fly_decision_dnn import StoredRoutePlanner

    case=read(SCENE)
    teacher=ConvexTeacher()
    features,labels,meta,paths=[],[],[],[]
    for i in range(1,7):
        folder=FLIGHTS/f'pair_{i:02}_b'
        path=folder/'result.json'
        paths.extend((path,folder/'config.json'))
        doc=read(path)
        cfg=read(folder/'config.json')
        assert doc['clock_consistent'] and cfg['layouts']==case['layouts']
        for v,layout,bends in zip(VEHICLES,cfg['layouts'],case['bends']):
            planner=StoredRoutePlanner(layout)
            window=FastReferenceWindow(planner.trajectory,planner.config)
            for r in [r for r in doc['requests'] if r['vehicle']==v and 'quaternion' in r][::3]:
                elapsed=max(0.,(r['sample_server_ns']-doc['server_origin_ns'])/1e9)
                state=RawDroneState(np.array(r['position']),np.array(r['quaternion']),np.array(r['velocity']),
                                    np.zeros(3),np.zeros(3))
                refs=window.window(elapsed,include_body_rates=False)
                progress=state.position[0]/SPEED
                expected=window.window(max(0.,progress),horizon=1,include_body_rates=False)[0]
                y=float(state.position[1]-expected.position[1])
                vy=float(state.velocity[1]-expected.velocity[1]*state.velocity[0]/SPEED)
                group=f'{phase(progress,bends)}/{"outward" if abs(y)>.01 and y*vy>0 else "other"}'
                features.append(encode(state,refs))
                labels.append(teacher.query(state,refs)[0])
                meta.append(dict(flight=i,vehicle=v,tag=r['tag'],group=group,
                                 split='development' if i<=3 else 'heldout',y_m=y,vy_mps=vy,progress_s=float(progress)))
    return np.array(features),np.array(labels),meta,paths


def pareto(rows):
    best=float('inf')
    frontier=[]
    for cost,error,model in sorted(rows):
        if error<best:
            best=error
            frontier.append(model)
    return frontier


def evaluate(output):
    import torch
    from controller_architecture_study.eval_offline import load_checkpoint, load_normalization

    torch.set_num_threads(1)
    registry,models,switch_paths=inventory()
    assert digest(BUNDLE/'normalization.json')==registry['normalization_sha256']
    normalization=load_normalization(BUNDLE)
    x,y,meta,paths=samples()
    normalized=(x-normalization['x_mean'])/normalization['x_std']
    output.mkdir(parents=True,exist_ok=True)
    preds={}
    for r in registry['models']:
        i=str(r['numeric_id'])
        checkpoint=Path(r['source_checkpoint'])
        assert digest(checkpoint)==r['source_checkpoint_sha256']
        net=load_checkpoint(checkpoint,device='cpu')
        scaled=normalized*np.float32(models[i]['input_scale'])
        rejected=np.any((scaled<=-129)|(scaled>=128),axis=1)
        with torch.inference_mode():
            z=net(torch.from_numpy(normalized)).numpy()
        physical=z*normalization['u_std']+normalization['u_mean']
        preds['model_'+i]=physical
        err=(physical-y)/normalization['u_std']
        for split in ('development','heldout'):
            groups=models[i].setdefault('fp32_phase',{}).setdefault(split,{})
            for group in BINS:
                mask=np.array([p['split']==split and p['group']==group for p in meta])
                n=int(mask.sum())
                groups[group]=dict(rows=n,
                    mse=float(np.mean(err[mask]**2)) if n else None,
                    channel_rmse=np.sqrt(np.mean((physical[mask]-y[mask])**2,axis=0)).tolist() if n else None,
                    input_reject_rows=int(rejected[mask].sum()))
    np.savez_compressed(output/'development_predictions.npz',raw237=x,teacher=y,**preds)
    write_json(output/'development_rows.json',meta)
    frontiers={}
    for group in BINS:
        rows=[(r['board_service_us']['p99'],v['mse'],int(i)) for i,r in models.items()
              if (v:=r['fp32_phase']['development'][group])['rows']>=12 and not v['input_reject_rows']]
        frontiers[group]=dict(pareto=pareto(rows),rejected_models=18-len(rows),
            development_rows=models['5']['fp32_phase']['development'][group]['rows'],
            heldout_rows=models['5']['fp32_phase']['heldout'][group]['rows'],
            historical_default=5,source='development FP32 rank and observed board service; shortlist for experiments')
    refs=[*paths,*switch_paths,SCENE,RELEASE/'summary.json',RELEASE/'requests.csv',BUNDLE/'dpu_model_registry.json',
          BUNDLE/'normalization.json',SEGMENTS/'timing_summary.json']
    write_json(output/'model_catalog.json',dict(models=models,frontiers=frontiers,source_sha256={str(p):digest(p) for p in refs}))
    with (output/'models.csv').open('w',encoding='utf-8-sig',newline='') as f:
        csv_out=csv.writer(f)
        csv_out.writerow(('id','model','macs','elf_sha256','run_p50_us','run_p99_us','run_max_us',
                          'service_p50_us','service_p99_us','service_max_us','board_teacher_mse_final480',
                          'train512_teacher_mse','board_rows','switch_from_models','verified_segment_cut'))
        for r in models.values():
            csv_out.writerow((r['id'],r['model'],r['macs'],r['elf_sha256'],
                *(r['board_run_api_us'][k] for k in ('p50','p99','max')),
                *(r['board_service_us'][k] for k in ('p50','p99','max')),
                r['final480_teacher']['standardized_mse'],r['train512_teacher_mse'],
                r['final480_counts']['success'],'/'.join(r['incoming_switch_dispatch_to_run_us']),
                r['split']['cut_after_relu'] if r['split'] else ''))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    evaluate(parser.parse_args().output)
