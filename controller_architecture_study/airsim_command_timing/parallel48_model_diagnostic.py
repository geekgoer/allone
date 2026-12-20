"""Seven original FP32 networks, DNNDK input-only Q/DQ and recorded INT8 on identical RAW237."""
import argparse
from collections import defaultdict
import hashlib
import csv
import json
from pathlib import Path
import struct

import numpy as np
import torch
from torch import nn

from .parallel48_model_stage import DEFAULT, PRIOR, STAGE
from .gate_duration_teacher import native_window, raw
from .model_segment_audit import SCREEN
from .run_fullroute import read
from .seven_segment.seven_state_study import (DEFAULT_HANDOFF, MODELS, digest, group_state,
    signals, MANIFEST_SHA, write_csv, write_json)
from ..convex_teacher import ConvexTeacher
from ..fast_convex_preprocess import encode


def input_quantize(x, scale):
    scaled = x * np.float32(scale)
    valid = ((scaled > -129) & (scaled < 128) & np.isfinite(scaled)).all(axis=1)
    return np.trunc(scaled) / np.float32(scale), valid


def original_network(handoff, item):
    checkpoint = handoff/item['checkpoint']
    assert digest(checkpoint) == item['checkpoint_sha256']
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    layers, width = item['hidden_layers'], item['hidden_width']
    model = nn.Sequential(*[layer for i in range(layers) for layer in
                           (nn.Linear(237 if i == 0 else width,width), nn.ReLU())], nn.Linear(width,4))
    model.load_state_dict(state['model_state'], strict=True)
    return model.eval()


def old_inputs(batch):
    yield from device_inputs(PRIOR/'device'/batch)


def device_inputs(folder):
    count = struct.unpack('<I', (folder/'vectors.bin').read_bytes()[:4])[0]
    X = np.fromfile(folder/'vectors.bin', dtype='<f4', offset=4).reshape(count,237)
    provenance = read(folder/'provenance.json')
    jobs = read(folder/'schedule.json')['jobs']
    header, *events = [json.loads(line) for line in (folder/'device.jsonl').read_text().splitlines()]
    meta=header['metadata']
    assert meta['normalization_sha256']==digest(DEFAULT_HANDOFF/'board/normalization.json')
    definitions=read(DEFAULT_HANDOFF/'manifest.json')['models']
    assert {m['id']:(m['kernel'],m['input_scale'],m['output_scale']) for m in meta['models']} == {
        m['logical_id']:(m['kernel'],m['input_scale_actual'],m['output_scale_actual']) for m in definitions}
    output = defaultdict(dict)
    assert len(provenance) == count and len(jobs) == count*7
    for job, event in zip(jobs, events, strict=True):
        assert job['id'] == event['id'] and job['model'] == event['model']
        assert event['status'] == 0 and event['outcome'] == 'completed'
        output[job['input']][job['model']] = event['output']
    assert set(output) == set(range(count))
    for x, p, i in zip(X, provenance, range(count), strict=True):
        assert set(output[i]) == set(MODELS)
        yield x, p, output[i]


def teacher_contract(handoff, teacher):
    root = PRIOR.parent
    base = root/'decision_convex_96k_v1/manifest.json'
    recovery = root/'decision_convex_recovery_v1/manifest.json'
    split = root/'decision_convex_recovery_v1/datasets/features_recovery/split_manifest.json'
    norm = split.with_name('normalization.json')
    s = read(split)
    assert (digest(base),digest(recovery)) == (s['source_manifest_sha256'],s['augmentation_manifest_sha256'])
    assert digest(norm) == digest(handoff/'board/normalization.json')
    active = json.loads(json.dumps(teacher.signature()))
    for path in (base,recovery):
        saved = read(path)['config']['teacher']
        assert all(saved[k] == active[k] for k in ('teacher','settings','osqp_version','independent_zero_primal_dual_start'))
    for m in MODELS:
        path = handoff/f'models/{m}'/('provenance/config.json' if m == 16 else 'config.json')
        cfg = read(path)
        assert cfg['input_contract'] == s['contract'] and digest(norm) == cfg['dataset_file_sha256']['normalization.json']
        assert Path(cfg['data_dir']).resolve() == split.parent.resolve()
    return active


def resolve_source(p, out):
    name = p['source']
    if name.startswith('model-development_'):
        return PRIOR/'model-development'/name
    if name.startswith('model-rotation_'):
        return out/STAGE/name
    matches = list((PRIOR.parent/'central_60_admission_next2_20261219_001/formal').glob(f'*/{name}'))
    if len(matches) != 1:
        raise ValueError(f'ambiguous source {name}: {matches}')
    return matches[0]


def teacher_row(teacher, x, p, folder, cache):
    if folder not in cache:
        data = read(folder/'result.json')
        case = read(folder/'config.json')['case']
        cache[folder] = (data['server_origin_ns'], {j['tag']:j for j in data['requests']}, case,
                         {v:native_window(layout) for v,layout in zip(case['vehicles'],case['layouts'])})
    origin, jobs, case, windows = cache[folder]
    j = jobs[p['tag']]
    assert (j['vehicle'],j['release_ms']) == (p['vehicle'],p['release_ms'])
    np.testing.assert_array_equal(np.asarray(j['raw237'],dtype=np.float32), x)
    state = raw(j)
    t = (j['sample_server_ns']-origin)/1e9
    refs = windows[j['vehicle']].window(t,include_body_rates=False)
    gap = float(np.max(abs(encode(state,refs)-x)))
    # Validate the 21-reference window against the original float32 record.
    # No inversion of thrust magnitude or surrogate reference is allowed.
    if gap > 1e-4:
        return None,gap,t,case.get('direction'),'reference window does not match RAW237'
    try:
        u, _ = teacher.query(state,refs)
    except RuntimeError as error:
        return None,gap,t,case.get('direction'),str(error)
    return u,gap,t,case.get('direction'),None


def new_inputs(out):
    from .frozen_schedule import open_schedule
    freeze = out/STAGE/'gate3_freeze.json'
    if not freeze.is_file():
        return
    _, rows = open_schedule(freeze)
    for row in rows:
        path = out/STAGE/row['id']/'result.json'
        if not path.is_file():
            continue
        jobs = read(path)['requests']
        by_tag = {j['tag']:j for j in jobs}
        for j in jobs:
            if not row['anchor']-106 <= j['release_ms'] <= row['anchor']+212 or 'raw237' not in j:
                continue
            prev = by_tag.get(j.get('sample_adopted_id'),{})
            age = (j['sample_server_ns']-prev['adopt_server_ns'])/1e6 if prev.get('adopt_server_ns') else None
            yield np.asarray(j['raw237'],dtype='<f4'),dict(source=row['id'],vehicle=j['vehicle'],tag=j['tag'],
                release_ms=j['release_ms'],hold_age_ms=age),({j['inferred_model']:j['dnn_output']}
                    if j.get('dnn_output') and j.get('inferred_model') else {})


def run(out, handoff, dest):
    torch.set_num_threads(1)
    dest.mkdir(parents=True, exist_ok=True)
    assert digest(handoff/'manifest.json') == MANIFEST_SHA
    manifest=read(handoff/'manifest.json')
    assert digest(handoff/'golden/validation.npz') == manifest['validation_sha256']
    assert digest(handoff/'board/normalization.json') == manifest['normalization_sha256']
    with np.load(handoff/'golden/validation.npz') as f:
        golden={k:f[k] for k in ('X','U')}
    identity=dict(manifest_sha256=MANIFEST_SHA,verified_checkpoint_and_elf={})
    for item in manifest['models']:
        assert digest(handoff/item['elf'])==item['elf_sha256']
        identity['verified_checkpoint_and_elf'][item['logical_id']]=[item['checkpoint_sha256'],item['elf_sha256']]
    freeze16=read(handoff/'models/16/main18_freeze.json')
    entry16=next(x for x in freeze16['models'] if x['numeric_id']==16)
    assert entry16['deployment_checkpoint_sha256']==manifest['models'][0]['checkpoint_sha256']
    identity['model16_original_source_sha256']=entry16['source_checkpoint_sha256']
    state16=torch.load(handoff/'models/16/best_model.pt',map_location='cpu',weights_only=True)
    assert state16['source_checkpoint_sha256']==entry16['source_checkpoint_sha256']
    source16=Path(entry16['source_checkpoint'])
    identity['model16_original_source_available']=source16.is_file()
    if source16.is_file():
        assert digest(source16)==entry16['source_checkpoint_sha256']
        original=torch.load(source16,map_location='cpu',weights_only=False)['model_state']
        assert original.keys()==state16['model_state'].keys() and all(torch.equal(v,state16['model_state'][k]) for k,v in original.items())
    print('identity verified',flush=True)
    teacher = ConvexTeacher()
    signature = teacher_contract(handoff,teacher)
    norm = read(handoff/'board/normalization.json')
    xm,xs,um,us = [np.array(norm[k],dtype=np.float32) for k in ('x_mean','x_std','u_mean','u_std')]
    unique = {}; aliases = []; cache = {}
    replay=out/'device_rotation'
    new_board=list(device_inputs(replay)) if (replay/'device.jsonl').is_file() else []
    for x,p,board in list(old_inputs('all_models'))+list(old_inputs('delayed_models'))+list(new_inputs(out))+new_board:
        key = hashlib.sha256(x.tobytes()).hexdigest()
        folder = resolve_source(p,out)
        u,gap,t,direction,error = teacher_row(teacher,x,p,folder,cache)
        aliases.append(dict(sha256=key,**p,reference_s=t,reencode_max_abs=gap,direction=direction,
                            teacher_error=error,source_path=str(folder)))
        if key not in unique:
            unique[key] = dict(x=x,teacher=u,board=board.copy(),metadata=aliases[-1])
        else:
            item = unique[key]
            if u is not None and item['teacher'] is not None:
                np.testing.assert_allclose(u,item['teacher'],atol=1e-4)
            elif u is not None:
                item['teacher'] = u
            for m, v in board.items():
                if m in item['board']:
                    np.testing.assert_array_equal(v,item['board'][m])
                item['board'][m] = v
    print(f"teacher checked {len(aliases)} inputs",flush=True)
    keys = list(unique); X = np.stack([unique[k]['x'] for k in keys]); z = (X-xm)/xs
    sig = signals(X); groups = group_state(sig,read(SCREEN)['thresholds'])
    outputs = {}; validation = {}
    golden_indices=np.linspace(0,len(golden['X'])-1,32,dtype=int)
    gz = (golden['X'][golden_indices].astype(np.float32)-xm)/xs
    # Only the existing validation set is used to confirm original checkpoint identity.
    # No rule selection and no test-set access.
    with (handoff/'fp32_and_frozen_int8_validation.csv').open(newline='') as f:
        expected={int(r['model_id']):float(r['validation_mse']) for r in csv.DictReader(f)}
    with torch.inference_mode():
        for item in manifest['models']:
            m = item['logical_id']; model = original_network(handoff,item)
            q, valid = input_quantize(z,item['input_scale_actual'])
            fp = model(torch.from_numpy(z)).numpy()*us+um
            qfp = model(torch.from_numpy(q)).numpy()*us+um
            qfp[~valid] = np.nan
            gp = model(torch.from_numpy(gz)).numpy()*us+um
            validation[m] = float(np.mean(((gp-golden['U'][golden_indices])/us)**2))
            print(f'Model {m} FP32 complete',flush=True)
            outputs[m] = fp,qfp,valid
    rows=[]
    for i,k in enumerate(keys):
        entry=unique[k]; p=entry['metadata']; u=entry['teacher']
        for m in MODELS:
            fp,qd,valid=outputs[m]; b=entry['board'].get(m)
            row=dict(sha256=k,model=m,group=str(groups[i]),geometry='straight' if abs(sig['lat_accel'][i])<.24 else 'bend',
                     direction=p['direction'],long_hold=bool(p.get('hold_age_ms') and p['hold_age_ms']>=160),
                     input_out_of_range=not bool(valid[i]),teacher_available=u is not None,board_available=b is not None)
            for label,values in [('teacher',u),('fp32',fp[i]),('input_qdq',qd[i] if valid[i] else None),('board_int8',b)]:
                for a in range(4):
                    row[f'{label}_u{a}']=float(values[a]) if values is not None else None
                row[f'{label}_nmse']=float(np.mean(((np.array(values)-u)/us)**2)) if values is not None and u is not None else None
            rows.append(row)
    augment(rows,um,us)
    write_csv(dest,'input_provenance.csv',aliases); write_csv(dest,'seven_outputs.csv',rows)
    write_json(dest,'identity.json',dict(teacher_signature=signature,verified_package=identity,validation_32_sample_fp32_nmse=validation, reported_full_validation_fp32_nmse=expected,
               unique_inputs=len(keys),raw_input_count=len(aliases),teacher_count=sum(v['teacher'] is not None for v in unique.values()),
               board_complete=sum(len(v['board'])==7 for v in unique.values()),
               input_qdq='DNNDK FP32 setter truncates x*16 toward zero; no saturation clipping',
               quantized_simulation='not run; no independently executable Caffe/Vitis runtime used'))
    summarize(rows,dest,us)


def augment(rows,mean,std):
    baseline={r['sha256']:r for r in rows if r['model']==19}
    for r in rows:
        for stage in ('fp32','input_qdq','board_int8'):
            a,b=r[f'{stage}_nmse'],baseline[r['sha256']][f'{stage}_nmse']
            r[f'{stage}_vs19']=None if a is None or b is None else 'better' if a-b<-1e-12 else 'worse' if a-b>1e-12 else 'tie'
        if r['board_available']:
            for axis in range(4):
                scaled=(r[f'board_int8_u{axis}']-mean[axis])/std[axis]/.0625
                code=round(scaled)
                assert -128<=code<=127 and abs(code-scaled)<.002
                r[f'board_q{axis}']=code


def summarize(rows,dest,std):
    by=defaultdict(list); baseline={r['sha256']:r for r in rows if r['model']==19}
    for r in rows:
        for g in ('all',r['group'],r['geometry'],'long_hold' if r['long_hold'] else 'ordinary_hold',f'direction_{r["direction"]}'):
            by[g,r['model']].append(r)
    stats=[]
    for (g,m), cohort in by.items():
        for stage in ('fp32','input_qdq','board_int8'):
            available=[r for r in cohort if r[f'{stage}_u0'] is not None]
            errors=[r for r in available if r[f'{stage}_nmse'] is not None]
            pairs=[(r,baseline[r['sha256']]) for r in available if baseline[r['sha256']][f'{stage}_u0'] is not None]
            delta=[r[f'{stage}_nmse']-b[f'{stage}_nmse'] for r,b in pairs if r[f'{stage}_nmse'] is not None and b[f'{stage}_nmse'] is not None]
            item=dict(group=g,model=m,stage=stage,n=len(cohort),available=len(available),teacher_n=len(errors),
                nmse=float(np.mean([r[f'{stage}_nmse'] for r in errors])) if errors else None,
                better=sum(d<-1e-12 for d in delta),tie=sum(abs(d)<=1e-12 for d in delta),worse=sum(d>1e-12 for d in delta),
                same_four=sum(all(r[f'{stage}_u{a}']==b[f'{stage}_u{a}'] for a in range(4)) for r,b in pairs))
            for a in range(4):
                v=f'{stage}_u{a}'; t=f'teacher_u{a}'; lo=(2,-3,-3,-2)[a]; hi=(20,3,3,2)[a]
                item.update({f'axis{a}_mae':float(np.mean([abs(r[v]-r[t]) for r in errors])) if errors else None,
                    f'axis{a}_saturated':sum(r[v]<=lo or r[v]>=hi for r in available),
                    f'axis{a}_sign_flip_vs_teacher':sum(r[v]*r[t]<0 for r in errors),
                    f'axis{a}_sign_flip_vs_fp32':sum(r[v]*r[f'fp32_u{a}']<0 for r in available),
                    f'axis{a}_code_boundary':sum(r.get(f'board_q{a}') in (-128,127) for r in available) if stage=='board_int8' else None,
                    f'axis{a}_same_vs19':sum(r[v]==b[v] for r,b in pairs)})
            stats.append(item)
    write_csv(dest,'group_stage_metrics.csv',stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--handoff',type=Path,default=DEFAULT_HANDOFF)
    p.add_argument('--dest',type=Path)
    a=p.parse_args(); run(a.out,a.handoff,a.dest or a.out/'diagnostic')
