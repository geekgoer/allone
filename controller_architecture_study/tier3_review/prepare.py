"""Prepare an isolated DNNDK batch using the frozen Route B ELF deliveries."""
import csv
import hashlib
import json
import shutil
import struct
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'controller_architecture_study/results'
ASSET = ROOT.with_name('airsim_control_models')/'controller_architecture_study/results'
TIER = ASSET/'tier3_20261220_001'
OLD = ASSET/'medium6_board_20261216_001/handoff'
TRAIN = RESULTS/'decision_convex_recovery_v1/datasets/features_recovery'
FLEET = RESULTS/'central_local53_fleet_20261218_001'
PAST = RESULTS/'central_model_segment_3_20261219_001/device'
NEW = tuple(range(25,31))
ALL = (16,19,20,21,22,23,24)+NEW
ARCHIVE_SHA = 'c94debe234b53a473c7c5d444e80cbe030ba4a968bec70da194c99fff48638a2'
NORM_SHA = 'fe9c44ee80aef1cf97138536a66a4ee3a126f459f2ef963370db354ada8f19ac'


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n',encoding='utf-8')


def hash_stream(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(1024**2),b''):
        h.update(block)
    return h.hexdigest()


def sha(p):
    with p.open('rb') as f:
        return hash_stream(f)


def check_delivery():
    archive=TIER/'tier3_offline_handoff.tar.gz'
    assert sha(archive)==ARCHIVE_SHA
    sums=TIER/'delivery_files.sha256'
    bank={name:h for h,name in (s.split('  ',1) for s in sums.read_text().splitlines())}
    assert len(bank)==330
    bank[sums.name]=sha(sums)
    with tarfile.open(archive,'r|gz') as tar:
        for e in tar:
            assert e.isfile() and e.name in bank
            expected=bank.pop(e.name)
            assert expected==hash_stream(tar.extractfile(e)), e.name
            if not e.name.startswith(('docs/','source/')):
                assert expected==sha(TIER/e.name), e.name
    assert not bank
    assert sha(OLD/'manifest.json')=='1e0fa1a20fb7983dc6db4bd3c2859dde1fc349160d269e791247dacdef22ff94'
    for s in (OLD/'SHA256SUMS.txt').read_text().splitlines():
        h,name=s.split(maxsplit=1)
        if name.lstrip('./').startswith(('board/','golden/')):
            assert sha(OLD/name)==h,name
    assert sha(OLD/'board/normalization.json')==sha(TRAIN/'normalization.json')==NORM_SHA
    assert sha(TRAIN/'validation.npz')==sha(OLD/'golden/validation.npz')
    assert sha(TRAIN/'train.npz')==read(TIER/'run.json')['dataset_file_sha256']['train.npz']
    report=[]
    for i in NEW:
        d=TIER/'handoff'/f'id{i}'
        cfg,done,log=(read(d/(k+'.json')) for k in ('config','completion','history'))
        entry=read(d/'freeze.json')['models'][0]
        m=read(d/'ubuntu/compiled/mapping.json')
        files=read(d/'frozen_candidate.json')
        assert [a['epoch'] for a in log]==list(range(121))
        assert done['epochs_completed']==120 and not done['test_used_for_selection']
        best=min(log[1:],key=lambda a:a['score'])
        assert (best['epoch'],best['score'])==(done['best_epoch'],done['best_score'])
        assert cfg['input_contract']==read(TRAIN/'normalization.json')['input_contract']
        assert done['best_epoch']==entry['best_epoch'] and len(files['candidates'])==4
        assert all(c['eligible'] and c['rejected_train4096']==0 for c in files['candidates'])
        assert files['selection_source']=='TRAIN-selection512 only'
        assert all(c['selection']['rows']==512 for c in files['candidates'])
        assert files['selected']==min(files['candidates'],key=lambda c:c['selection']['teacher_std_mse'])
        assert files['selected']['label']==entry['selected_label']
        assert done['sha']==sha(d/'best_model.pt')==entry['source_checkpoint_sha256']
        assert cfg['parent_hash']==sha(OLD/f"models/{cfg['parent']}/best_model.pt")
        assert m['numeric_id']==entry['numeric_id']==cfg['model_id']==i
        assert m['input_scale']==16 and m['output_scale']==.0625 and m['single_dpu_kernel'] and not m['cpu_fallback']
        assert m['mapped_nodes']==cfg['hidden_layers']+1 and m['kernel']==f'tier237_{i}'
        assert m['freeze_sha256']==sha(d/'freeze.json')
        assert m['dcf_sha256']==sha(OLD/'tooling/axu3egb_B1152.dcf')
        elf=d/f'ubuntu/compiled/dpu_tier237_{i}.elf'
        assert m['elf_sha256']==sha(elf)
        with elf.open('rb') as f:
            head=f.read(64)
        assert head[:6]==b'\x7fELF\x02\x01' and struct.unpack_from('<HH',head,16)==(1,183)
        report.append(dict(id=i,sha256=m['elf_sha256'],parent=cfg['parent'],epoch=done['best_epoch'],
                           chosen=entry['selected_label'],eligible=4,floor_met=done['floor_met']))
    return report


def prepare_runner(b):
    (b/'elf').mkdir(parents=True)
    for name in ('pool237_runner.cc','medium6_batch.cc'):
        shutil.copyfile(OLD/'board'/name,b/name)
    files=(OLD/'board/kernel_files.txt').read_text().splitlines()
    for name in files:
        shutil.copyfile(OLD/'board'/name,b/name)
    config=(OLD/'board/pool237_config.h').read_text()
    tag=ARCHIVE_SHA[:16]
    config=config.replace('6d2e8616f7f8bc1c',tag)
    rows=''
    for i in NEW:
        d=TIER/f'handoff/id{i}/ubuntu/compiled'
        m=read(d/'mapping.json')
        k=m['kernel']
        rows+='  {%d, "train_%d", "%s", "%s", "%s"},\n'%(i,i,k,m['input_node'],m['output_node'])
        name=f'dpu_{k}.elf'
        shutil.copyfile(d/name,b/'elf'/name)
        files.append('elf/'+name)
    assert config.count('};\nstatic const std::size_t kModelCount')==1
    config=config.replace('};\nstatic const std::size_t kModelCount',rows+'};\nstatic const std::size_t kModelCount')
    (b/'pool237_config.h').write_bytes(config.encode())
    (b/'kernel_files.txt').write_bytes(('\n'.join(files)+'\n').encode())
    for name in ('medium6_batch.cc','pool237_runner.cc'):
        (b/name).write_bytes((b/name).read_text().replace('1e-4f','1e-6f').encode())


def flight_inputs():
    seen=set()
    for group in ('all_models','delayed_models'):
        raw=np.fromfile(PAST/group/'vectors.bin',dtype='<f4',offset=4).reshape(-1,237)
        for x in raw:
            h=hashlib.sha256(x.tobytes()).hexdigest()
            if h not in seen:
                yield x,dict(kind='history',sha256=h)
                seen.add(h)
    assert len(seen)==163
    with (FLEET/'analysis/fleet_trials.csv').open(encoding='utf-8-sig') as f:
        trials=[r for r in csv.DictReader(f) if r['n']=='48' and r['arm'] in ('E','L')]
    assert len(trials)==6
    for tr in trials:
        p=FLEET/tr['source']
        case=read(p/'config.json')['case']
        gates={v:g[2] for v,g in zip(case['vehicles'],case['gate_times'])}
        data=read(p/'result.json')
        for j in data['requests']:
            t=(j['sample_server_ns']-data['server_origin_ns'])/1e9
            before=gates[j['vehicle']]-t
            if 0<before<=.50:
                x=np.asarray(j['raw237'],dtype='<f4')
                yield x,dict(kind='fleet',source=tr['source'],vehicle=j['vehicle'],tag=j['tag'],
                             before=before,sample=t,sha256=hashlib.sha256(x.tobytes()).hexdigest())
        del data


def prepare_inputs(out):
    b=out/'payload'
    with np.load(TRAIN/'validation.npz') as v,np.load(TIER/'diagnostic.npz') as d:
        raw=[*v['X'],*d['X']]
        ids=[*map(int,v['row_id']),*map(int,d['row_id'])]
    assert len(raw)==12480
    meta=[]
    for x,item in flight_inputs():
        meta.append(dict(index=len(raw),**item))
        ids.append(-1-len(meta))
        raw.append(x)
    write(out/'flight_inputs.json',meta)
    lines=[]; refs=[]
    for i in NEW:
        with np.load(TIER/f'handoff/id{i}/ubuntu/verified/goldens.npz') as g:
            for x,r,q,y in zip(g['X_raw'],g['row_id'],g['U_fixed_code'],g['U_physical']):
                lines.append(f'golden {i} {len(raw)}')
                refs.append(f'{i} {r} '+' '.join(str(a) for a in q)+' '+' '.join('%.9g'%a for a in y))
                ids.append(int(r)); raw.append(x)
    assert len(lines)==192
    for name,seq in [('golden.schedule',lines),('golden.expected',refs)]:
        (b/name).write_bytes(('\n'.join(seq)+'\n').encode())
    x=np.stack(raw)
    assert x.shape==(len(ids),237) and np.isfinite(x).all()
    with (b/'inputs.txt').open('w',newline='\n') as f:
        for r,v in zip(ids,x):
            f.write(str(r)+' '+' '.join('%.9g'%a for a in v)+'\n')
    np.savez(out/'inputs.npz',X=x,ids=ids)
    # Warm and time with identical input rows per model. Randomized cycles avoid fixed neighbours.
    rng=np.random.default_rng(20261220)
    times=rng.choice(9600,1000,replace=False)
    with (b/'measure.schedule').open('w',newline='\n') as f:
        for i in ALL:
            for j in times[:100]: print('warm',i,j,file=f)
            for j in times: print('same',i,j,file=f)
        last=i
        for n,j in enumerate([*times[:100],*times]):
            order=rng.permutation(ALL)
            if order[0]==last: order[[0,1]]=order[[1,0]]
            for i in order: print('prime' if n<100 else 'mixed',i,j,file=f)
            last=order[-1]
        for r in meta:
            for i in ALL: print(r['kind'],i,r['index'],file=f)
        for j in range(9600,12480):
            for i in ALL: print('disturbance',i,j,file=f)
        for j in range(9600):
            for i in NEW: print('valid',i,j,file=f)


if __name__=='__main__':
    import sys
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'payload').exists()
    write(out/'delivery_verified.json',check_delivery())
    prepare_runner(out/'payload')
    prepare_inputs(out)
    print('Prepared',out)
