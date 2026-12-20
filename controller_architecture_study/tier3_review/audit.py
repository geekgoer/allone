"""Check raw board replies, paired timing and same-state controller errors."""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .prepare import ALL, NEW, OLD, RESULTS, TIER, TRAIN, read, sha, write, check_delivery
from ..airsim_command_timing.seven_segment.seven_state_study import signals,group_state


def table(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def groups(x):
    cfg=read(TIER/'run.json')
    path=RESULTS/'central_model_cut_screen_20261219_001/relabelled/state_freeze_candidate.json'
    assert sha(path)=='3d9091ef480b6c1c0d0204f497d65280229abb02e904bd2a12855178125f4198'
    limits=read(path)['thresholds']
    assert all(limits[k]==v for k,v in cfg['limits'].items())
    cut=cfg['coefficient_cut']
    x=x.astype(float)
    g=group_state(signals(x),limits)
    ref=x[:,7:217].reshape(-1,21,10)
    v=x[:,None,4:6]+ref[:,:6,7:9]
    speed=np.linalg.norm(v[:,:5],axis=-1)
    normal=v[:,:5,::-1]*[-1,1]/np.maximum(speed[...,None],1.e-12)
    accel=np.abs((np.diff(v,axis=1)*normal).sum(-1)/.1).max(1)
    moving=speed.min(1)>=2
    tracking=moving & (g=='track')
    recovery=np.isin(g,['single_in','single_out','multi_out','multi_in','multi_neutral'])
    h1=moving & (accel>=cut) & np.isin(g,['single_out','multi_out'])
    masks=[tracking & (accel<.24),tracking & (accel>=.24) & (accel<cut),
           tracking & (accel>=cut),h1,recovery & ~h1]
    result=np.select(masks,np.arange(5),default=5)
    np.testing.assert_array_equal(result[:9600],np.load(TIER/'validation_groups.npz')['group'])
    np.testing.assert_array_equal(result[9600:12480],np.load(TIER/'diagnostic.npz')['group'])
    return np.array(['S','O','H0','H1','R0','other'])[result]


def check_raw(out,attempt,ids,mean,std):
    raw=out/attempt/'result'
    seen=set()
    for line in (raw/'data.sha256').read_text().splitlines():
        h,name=line.split()
        assert sha(raw/name)==h
        seen.add(name)
    assert seen=={'golden.csv','measurements.csv','golden.log','measurements.log'}
    for line in (raw/'board_files.sha256').read_text().splitlines():
        h,name=line.split()
        if name!='tier3_batch':
            assert sha(out/'payload'/name)==h
    codes=np.full((31,len(ids),4),-999,dtype=np.int16)
    perf={i:{'same':[],'mixed':[]} for i in ALL}
    counts=Counter()
    for name,schedule in [('golden','golden'),('measurements','measure')]:
        prev=0
        floats=[]
        integer=[]
        with (raw/(name+'.csv')).open() as f,(out/'payload'/(schedule+'.schedule')).open() as planned:
            for n,(r,line) in enumerate(zip(csv.DictReader(f),planned,strict=True)):
                phase,m,k=line.split()
                i,j=int(m),int(k)
                assert (int(r['request']),r['phase'],int(r['model_id']),int(r['input_index']))==(n,phase,i,j)
                assert int(r['row_id'])==ids[j] and int(r['previous_model_id'])==prev
                assert int(r['switched'])==int(prev!=0 and prev!=i)
                assert int(r['status'])==int(r['saturation'])==0,(name,n,r['status'])
                prev=i
                q=tuple(int(r['q'+str(k)]) for k in range(4))
                if codes[i,j,0]!=-999:
                    assert tuple(codes[i,j])==q
                codes[i,j]=q
                floats.append([float(r['u'+str(k)]) for k in range(4)])
                integer.append(q)
                counts[phase]+=1
                if phase in ('same','mixed'):
                    assert int(r['switched'])==(phase=='mixed')
                    perf[i][phase].append([j,int(r['api_us']),int(r['service_us'])])
        np.testing.assert_allclose(np.array(floats,np.float32),np.array(integer,np.float32)/16*std+mean,atol=1.e-6,rtol=0)
    assert sum(counts.values())==153082
    for i in ALL:
        files=[(0,TIER/f'handoff/id{i}/ubuntu/verified/fixed.npz' if i in NEW else OLD/f'golden/fixed_{i}.npz')]
        if i in NEW:
            files.append((9600,TIER/f'diagnostic_results/id{i}.npz'))
            files.append((14730+32*(i-25),TIER/f'handoff/id{i}/ubuntu/verified/goldens.npz'))
        for start,path in files:
            data=np.load(path)
            gold='U_fixed_code' in data
            if not gold:
                assert data['valid'].all()
            expected=data['U_fixed_code'] if gold else data['pred']*16
            n=len(expected)
            ref=codes[i,start:start+n]
            measured=ref[:,0]!=-999
            if i not in NEW:
                assert measured.sum()==1000
            else:
                assert measured.all()
            np.testing.assert_array_equal(ref[measured],expected[measured])
            np.testing.assert_array_equal(ids[start:start+n],data['row_id'])
            ref[~measured]=expected[~measured]
        assert (codes[i,:14730,0]!=-999).all()
    times=[]
    for i,d in perf.items():
        s,m=map(np.array,[d['same'],d['mixed']])
        assert len(s)==len(m)==1000 and (s[:,0]==m[:,0]).all()
        row=dict(id=i)
        for key,v in [('same_api',s[:,1]),('mixed_api',m[:,1]),('same',s[:,2]),('mixed',m[:,2]),('mixed_minus_same',m[:,2]-s[:,2])]:
            for pct in (50,95,99,100):
                row[f'{key}_p{pct}_us']=float(np.percentile(v,pct))
            row[key+'_mean_us']=float(v.mean())
        times.append(row)
    return codes[:,:14730],times,counts


def analyze(out,attempt):
    assert read(out/'delivery_verified.json')==check_delivery()
    a=np.load(out/'inputs.npz')
    x,ids=a['X'],a['ids']
    norm=read(TRAIN/'normalization.json')
    mean,std=(np.array(norm[k],np.float32) for k in ('u_mean','u_std'))
    g=groups(x[:14730])
    codes,perf,counts=check_raw(out,attempt,ids,mean,std)
    table(out/'timing.csv',perf)
    flight=read(out/'flight_labels.json')['rows']
    assert [r['index'] for r in flight]==list(range(12480,14730))
    labels=np.array([r['teacher'] for r in flight],np.float32)
    delta=np.abs(codes[19,12643:].astype(np.float32)/16*std+mean-
                 np.asarray([r['original_u'] for r in flight[163:]],np.float32))
    assert delta.max()<=1.e-6, delta.max()
    dev=np.load(TRAIN/'validation.npz')
    diag=np.load(TIER/'diagnostic.npz')
    target=(np.vstack([dev['U'],diag['U'],labels])-mean)/std
    err=codes.astype(float)/16-target
    mse=np.square(err).mean(axis=-1)*1000
    rows=[]
    def score(name,idx):
        if not len(idx): return
        for i in ALL:
            e=mse[i,idx]
            rows.append(dict(group=name,id=i,n=len(e),mean=e.mean(),p95=np.percentile(e,95),
                        beats19=int((e<mse[19,idx]).sum()),same_code19=int((codes[19,idx]==codes[i,idx]).all(1).sum()),
                        **{k:float(np.sqrt((err[i,idx,j]**2).mean())*std[j]) for j,k in enumerate(['thrust','wx','wy','wz'])}))
    ref=read(TIER/'offline_summary.json')['errors']
    idx=np.arange(14730)
    score('validation',idx[:9600])
    score('diagnostic',idx[9600:12480])
    score('history',idx[12480:12643])
    score('fleet',idx[12643:])
    for key in np.unique(g):
        for label,ix in [('validation',idx[:9600]),('diagnostic',idx[9600:12480]),('history',idx[12480:12643]),('fleet',idx[12643:])]:
            score(label+'_'+key,ix[g[ix]==key])
    for i in ALL:
        v={r['group'][11:]:r['mean'] for r in rows if r['group'].startswith('validation_') and r['id']==i}
        v['H']=(v['H0']+v['H1'])/2
        for k,value in ref[str(i)].items():
            assert abs(value*1000-v[k])<1.e-6,(i,k,value*1000,v[k])
    improvements=[]
    for i,j in [(19,25),(19,28),(25,26),(26,27),(28,29),(29,30),(25,29),(25,27),(25,30),(29,27),(30,27),(26,30)]:
        for k in ('S','O','H0','H1','R0'):
            use=g[:9600]==k
            lo,hi=mse[[i,j],:9600][:,use]
            env=dev['environment_id'][use]
            win=sum(hi[env==e].mean()<lo[env==e].mean() for e in np.unique(env))
            gain=100*(1-hi.mean()/lo.mean())
            tail=100*(np.percentile(hi,95)/np.percentile(lo,95)-1)
            improvements.append(dict(base=i,candidate=j,group=k,n=int(use.sum()),gain_pct=gain,
              wins=win,envs=len(np.unique(env)),p95_change_pct=tail,screen=bool(gain>=5 and win>=4 and tail<=5)))
    table(out/'upgrades.csv',improvements)
    for arm in ('E','L'):
        score('fleet_'+arm,[r['index'] for r in flight if r.get('arm')==arm])
    for folder in sorted({r['source'] for r in flight if r['kind']=='fleet'}):
        score('fleet_'+Path(folder).name,[r['index'] for r in flight if r['source']==folder])
    hit=[r for r in flight if r.get('third_contact') and r['pre_contact']]
    score('fleet_precontact',[r['index'] for r in hit])
    for f,v in sorted({(r['source'],r['vehicle']) for r in hit}):
        score('precontact_'+Path(f).name+'_'+v,[r['index'] for r in hit if (r['source'],r['vehicle'])==(f,v)])
    table(out/'errors.csv',rows)
    # Paired state changes within one reference, including both signs.
    pairs=[]
    for n in range(0,len(diag['U']),5):
        assert diag['trend'][n:n+5].tolist()==[0,1,1,-1,-1]
        for k in ('route_index','phase','environment_id','curvature_bin'):
            assert np.unique(diag[k][n:n+5]).size==1
        for side in (1,2):
            for label,l,h in [('track_to_out',0,side),('out_to_in',side,side+2)]:
                change=err[:,9600+n+h]-err[:,9600+n+l]
                pairs.append((label,diag['curvature_bin'][n],(change**2).mean(1)*1000))
    table(out/'paired_change.csv',[dict(contrast=k,curvature=c,id=i,n=len(values),mse=np.mean(values))
            for k in ('track_to_out','out_to_in') for c in range(3) for i in ALL
            for values in [[a[i] for label,cur,a in pairs if label==k and cur==c]]])
    table(out/'flight_scores.csv',[dict(index=r['index'],trial=Path(r['source']).name,vehicle=r['vehicle'],tag=r['tag'],
          sample=r['sample'],group=g[r['index']],contact=r.get('third_contact',''),**{f'mse_{i}':mse[i,r['index']] for i in ALL}) for r in flight])
    info=dict(counts=counts,repeated_19_fleet_max_abs=float(delta.max()),original_reviewed_fleet=len(delta),
              validation=dict(Counter(g[:9600])),fleet=dict(Counter(g[12643:])),contact_rows=len(hit),
              precontact=dict(Counter(g[r['index']] for r in hit)),max_gap=max(r['reconstructed_gap'] for r in flight),
              source_checksums={f:sha(out/f) for f in ('inputs.npz','flight_labels.json','flight_inputs.json',
                              attempt+'/result/data.sha256',attempt+'/result/board_files.sha256')})
    print(info)
    write(out/'checks.json',info)


if __name__=='__main__':
    analyze(Path(sys.argv[1]),sys.argv[2])
