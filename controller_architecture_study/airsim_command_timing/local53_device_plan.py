"""Frozen model 19 replay schedules backed by two actual RAW237 flight sources."""
from bisect import bisect_right
from collections import Counter
from math import ceil
from pathlib import Path
import json
import shutil

import numpy as np

from .gate_rescue19 import WINDOW, command_valid, lane, reconcile, read
from .gate_rescue19_capacity import HORIZON
from .frozen_schedule import open_schedule
from .gate_risk_audit import emit
from .local53_flight_plan import PREVIOUS
from .fullroute_plan import write_json
from .run_single_period_contrast import digest

ORDERS={
    45:('f106','f60','stagger','f53','overlap','f99'),
    60:('f106','f60','stagger','f82','f53','overlap','f99'),
    48:('f60','stagger'),
}
REPLAY=PREVIOUS.parent/'central_45_seven_segment_20261216_001/runtime/capacity_replay'
PERIODS=(53,57,60,82,90,99,106)


def difficulty(i,n,groups):
    delta=(2*(i%groups)-groups+1)*1000
    phase=i*106//n
    a,b=lane('A',phase,HORIZON,(WINDOW[0]+delta,WINDOW[1]+delta))[1:]
    return a,b,9627.1022727+delta


def naked(n,arm,groups=None):
    groups=ceil(n/9) if groups is None else groups
    rows=[]; switches=[]
    for i in range(n):
        if arm in ('stagger','overlap'):
            g=groups if arm=='stagger' else 1
            a,b,_=difficulty(i,n,g)
            phi=i*106//n
            # The fixed shift is recovered from the unrounded gate reference.
            delta=(2*(i%g)-g+1)*1000
            seq,aa,bb=lane('B53',phi,HORIZON,(WINDOW[0]+delta,WINDOW[1]+delta))
            assert (a,b)==(aa,bb)
            switches.extend(((a,1),(b,-1)))
            rows.extend((t,i,p,(t-phi)%106!=0) for t,p,_ in seq)
        else:
            period=int(arm[1:])
            rows.extend((t,i,period,False) for t in range(i*period//n,HORIZON,period))
    active=peak=0
    for _,step in sorted(switches):
        active+=step; peak=max(peak,active)
    return rows,peak


def acquire(source_number,vectors):
    place=PREVIOUS/f'slot_{source_number:02d}'/f'rescue_{source_number:02d}'
    cfg=read(place/'config.json'); raw_path=place/'result.json'; raw=read(raw_path)
    o=read(place/'start_clock.json')['release_origin_ns']
    saved,errors=reconcile(raw,read(place/'adoption_wire.json'),raw['trial_id'],o,cfg['trial_command_base'])
    assert not errors and saved==read(place/'adoption_audit.json')
    assert raw['clock_consistent'] and read(place/'measurement.json')['finished']
    streams=[]; provenance=[]
    _,specs=open_schedule(place.parent/'gate3_freeze.json')
    roles=next(specs)['roles']
    for role in ('A','A2','F53'):
        v=next(v for v,r in roles.items() if r==role)
        prior=None; version=0; stream=[]
        events={e['id']:e for e in saved[v]['events'] if e['accepted']}
        for j in (r for r in raw['requests'] if r['vehicle']==v):
            tag=j['tag']; rel=j['release_ms']*1000
            due=min(j['cutoff_ns'],j['release_ns']+j['period_ms']*1_000_000)
            assert j['model']==19 and command_valid(j,events.get(tag),prior,version,due)
            delay=(j['ready_ns']-j['release_ns'])//1000
            stamp=(j['sample_server_ns']-o)//1000-rel
            assert delay>=0 and stamp>=0
            stream.append((rel,len(vectors),delay,stamp,tag))
            provenance.append(dict(index=len(vectors),source=source_number,trial=raw['trial_id'],vehicle=v,role=role,
                                   tag=tag,release_us=rel,ready_delay_us=delay,sample_delay_us=stamp))
            vectors.append(j['raw237'])
            prior=j['sample_server_ns']; version=tag
        streams.append((v,stream))
    return streams,provenance,dict(number=source_number,path=str(raw_path),sha256=digest(raw_path))


def mapped(rows,streams):
    keys=[[e[0] for e in stream] for _,stream in streams]
    jobs=[]
    for t,i,p,added in rows:
        j=i%3; vehicle,stream=streams[j]; rel=t*1000
        k=bisect_right(keys[j],rel)-1
        ref,vec,delay,stamp,tag=stream[max(0,k)]
        jobs.append(dict(vehicle=i,priority=i,release_us=rel,ready_us=rel+delay,device_due_us=rel+30000,
                         logged_due_us=rel+min(55000,p*1000,stamp+36000)-6000,period_ms=p,model=19,input=vec,
                         src_vehicle=vehicle,src_tag=tag,input_delta_us=rel-ref,early_template=k<0,extra=added))
    jobs.sort(key=lambda j:(j['ready_us'],j['release_us'],j['priority']))
    return [dict(job,id=i) for i,job in enumerate(jobs,1)]


def freeze(out):
    out=out.resolve(); index=out/'analysis/device_freeze.csv'
    if index.is_file():
        for part in ('device_main','device_boundary'):
            plan=read(out/part/'replay_freeze.json')
            assert digest(out/part/'raw237.bin')==plan['vectors_sha256']
            assert all(digest(out/part/(n+'.json'))==v['sha256'] for n,v in plan['scenarios'].items())
        return
    vectors=[]; sources={}; provenance=[]; meta=[]
    for number in (1,2):
        streams,lane_rows,info=acquire(number,vectors)
        sources[number]=streams; provenance.extend(lane_rows); meta.append(info)
    assert len(vectors)==1672 and len(vectors)<10000
    g=next(m for m in json.loads((out/'runtime/goldens_board.json').read_text(encoding='utf-8-sig'))['models'] if m['identity']['id']==19)
    error=max(abs(x-y) for r in g['rows'] for x,y in zip(r['actual'],r['reference']))
    assert all(r['status']==0 for r in g['rows']) and error<1e-6
    write_json(out/'analysis/golden19.json',dict(identity=g['identity'],rows=len(g['rows']),max_abs_error=error,
                                                 golden_sha256=digest(out/'runtime/goldens_board.json')))
    emit(out/'analysis/input_provenance.csv',provenance)
    manifest=[]; usage=Counter()
    for part,sizes in (('device_main',(45,60)),('device_boundary',(48,))):
        d=out/part; d.mkdir()
        vector_file=d/'raw237.bin'
        with vector_file.open('wb') as f:
            np.array([len(vectors)],dtype='<u4').tofile(f)
            np.array(vectors,dtype='<f4').tofile(f)
        shutil.copyfile(REPLAY,d/'capacity_replay')
        scenarios={}
        for n in sizes:
            for src in (1,2):
                order=ORDERS[n] if src==1 else ORDERS[n][::-1]
                for arm in order:
                    rows,k=naked(n,arm); jobs=mapped(rows,sources[src])
                    name=f'n{n}_{arm}_buffered{src}'
                    dest=d/(name+'.json')
                    dest.write_text(json.dumps(dict(jobs=jobs,edf=True,record_output=True),separators=(',',':')),encoding='utf-8')
                    usage.update(j['input'] for j in jobs)
                    scenarios[name]=dict(n=n,source=src,arm=arm,planned=len(jobs),peak_active=k,
                        sha256=digest(dest),early_templates=sum(j['early_template'] for j in jobs))
                    manifest.append(dict(order=len(manifest)+1,stage=part,scenario=name,**scenarios[name]))
        files=('capacity_replay','raw237.bin',*(name+'.json' for name in scenarios))
        (d/'SHA256SUMS.txt').write_text(''.join(f'{digest(d/n)}  {n}\n' for n in files),encoding='ascii',newline='\n')
        write_json(d/'replay_freeze.json',dict(scenarios=scenarios,sources=meta,private_staging=True,
                   duration_us=HORIZON*1000,binary_sha256=digest(REPLAY),vectors_sha256=digest(vector_file),
                   identity=g['identity'],median_api_us=1253,median_service_us=1271,reservation_service_us=1355))
    assert len(manifest)==30 and all(r['peak_active']=={45:9,48:8,60:9}[r['n']] for r in manifest if r['arm']=='stagger')
    assert {r['arm']:r['planned'] for r in manifest if r['n']==45 and r['source']==1 and r['arm'] in ('stagger','overlap')}=={'stagger':10066,'overlap':10066}
    emit(out/'analysis/input_usage.csv',[dict(index=i,first_requests=usage[i]) for i in range(len(vectors))])
    emit(index,manifest)


if __name__=='__main__':
    import sys
    freeze(Path(sys.argv[1]))
