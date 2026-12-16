"""Recheck earlier flight logs before freezing the model-19 experiments."""
import argparse
from collections import Counter
from pathlib import Path

from .fullroute_plan import reference, write_json
from .gate_risk_audit import emit
from .run_fullroute import read
from .seven_segment.seven_segment_replay import real_overlap, unpack
from .time_joint_audit import project


def state(r, guides):
    layout, gate, x0, speed = guides[r['vehicle']]
    x, y, _ = r['position']
    vx, vy, _ = r['velocity']
    progress=max(0., (x-x0)/speed)
    h=gate-progress
    e=y-reference(layout,progress)[1]
    v=vy-reference(layout,progress,1)[1]*vx/speed
    return h,e,v


def weight(h,e,v,half_width):
    if not 0<=h<=.75:
        return 1.
    margin=half_width-abs(e+min(.15,h)*v)
    return 1+min(1,max(0,(.50-margin)/.50))


def historical(previous,out):
    old=previous/'formal'
    out.mkdir(parents=True,exist_ok=True)
    profile=read(old/'profile/profile.json')
    services={int(m):v['service_us']+80 for m,v in profile['costs'].items()}
    cuts={(r['model'],r['cut']):r['timing'] for r in read(previous/'segmentation/probe_summary.json')
          if r['source']=='probe_development' and r['method']=='insert19'}
    direct=[]; overlaps=[]; availability=Counter()
    for path in sorted(old.glob('formal_*_C/result.json')):
        raw=read(path)
        cfg=read(path.parent/'config.json')
        case=cfg['case']
        half=(case['width_m']-case['bar_m'])/2-case['body_plus_margin_m']
        guide={v:(l,g[2],reference(l,0.)[0],reference(l,0.,1)[0])
               for v,l,g in zip(case['vehicles'],case['layouts'],case['gate_times'])}
        requests=raw['requests']
        configured={x['receiver']+1:x for x in case.get('recovery',{}).get('reassign',[])}
        action_models={i:r['model'] for i,r in enumerate(cfg['jobs'],1)}
        active={i for i,r in enumerate(cfg['jobs'],1) if not r.get('optional')}
        for r in sorted((x for x in requests if 'admission_transfer' in x),
                        key=lambda x:x['admission_transfer']['lock_acquired_ns']):
            t=r['tag']; trace=r['admission_transfer']; receiver=trace['receiver']
            if not receiver['valid']:
                continue
            h,e,v=(receiver[k] for k in ('lead_s','error_m','error_rate_mps'))
            needs_model=(.10<=h<=.65 and abs(e)>=.08 and abs(v)>=.08 and e*v>0
                         and receiver['margin_m']<half-.03)
            if needs_model and configured.get(t,{}).get('model')==22 and (action_models[t]==19 or t not in active):
                now=trace['lock_acquired_ns']
                begin=next((i for i,r0 in enumerate(requests,1) if i in active and
                            r0['release_ns']+55_000_000>=now),t)
                if begin<=t:
                    in_flight=max((now//1000+services[action_models[row['tag']]] for row in requests[:t]
                                   if row.get('dispatch_ns',now+1)<=now<row.get('dpu_done_ns',0)),default=0)
                    cand=project(requests,begin,max(now//1000,in_flight),services,active|{t},
                                 action_models | {t:22},now)
                    failed=next((i for i,v0 in cand.items() if v0[2]<=0),None)
                    direct.append(dict(run=path.parent.name,tag=t,vehicle=r['vehicle'],new_mid=t not in active,
                        e_m=e,v_mps=v,lead_s=h,first_failed=failed,min_device_slack_us=min(
                            (x[2] for x in cand.values()),default=None),old_installed=trace['installed'],
                        device_fits=bool(cand) and failed is None))
            if trace['installed']:
                active.add(t)
                action_models[t]=r['model']
                if 'transfer_from' in r:active.discard(r['transfer_from'])
                peer=r.get('time_joint_model',{}).get('pair_donor')
                if peer:action_models[peer]=requests[peer-1]['model']
        inferred=unpack(raw,cfg)
        incoming=[r for r in requests if 'visible_ns' in r]
        for peer,k,_ in real_overlap(inferred,incoming):
            if k+1>=len(inferred) or inferred[k+1].tag!=peer['tag']:
                continue
            head=inferred[k]; item=requests[head.tag-1]
            if head.model not in (16,22) or 'position' not in peer or 'position' not in item:
                continue
            lead,e,v=state(peer,guide)
            weight_s=weight(lead,e,v,half)
            weight_l=weight(*state(item,guide),half)
            availability['adjacent']+=1
            availability['short_risk_window']+=int(0<=lead<=.75)
            if not 0<=lead<=.75 or e*v<=0:
                continue
            for (model,cut),times in cuts.items():
                if head.model!=model:
                    continue
                tail=times['tail_service_us']['p50']
                front=times['front_service_us']['p50']
                ps=services[peer['model']]
                g=weight_s*tail-weight_l*ps
                in_prefix=peer['visible_ns']<=head.start+front*1000
                overlaps.append(dict(run=path.parent.name,head=head.tag,peer=peer['tag'],head_model=model,
                    peer_model=peer['model'],cut=cut,head_weight=weight_l,peer_weight=weight_s,outward=True,
                    risk_lead_s=lead,risk_e_m=e,risk_slope_mps=v,visible_from_head_us=(peer['visible_ns']-head.start)/1000,
                    actual_overlap_proxy=in_prefix,weighted_gain_us=g,passes_gain=in_prefix and g>300,
                    head_cutoff_ns=item['cutoff_ns'],peer_cutoff_ns=peer['cutoff_ns']))
    emit(out/'direct_upper_bound.csv',direct)
    emit(out/'historical_segment_opportunities.csv',overlaps)
    write_json(out/'history.json',dict(
        direct={key:dict(candidates=len(rows),full_suffix_passes=sum(r['device_fits'] for r in rows))
                for key,rows in ((k,[r for r in direct if r['new_mid']==m])
                                 for k,m in (('upgrade',False),('add_midpoint',True)))},
        old_overlap=availability,risk_cut_pairs=len(overlaps),
        in_prefix=sum(r['actual_overlap_proxy'] for r in overlaps),
        weighted_over_300=sum(bool(r['passes_gain']) for r in overlaps)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('previous',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    historical(a.previous,a.output)
