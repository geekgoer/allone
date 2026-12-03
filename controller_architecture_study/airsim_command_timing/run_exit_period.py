"""Freeze, run, and score the prespecified full-route period intervention."""

import argparse
from bisect import bisect_left
import hashlib
from math import acos, dist, sqrt
from pathlib import Path
from statistics import median

from gate_route import segment_gate_crossing
from .exit_period import COMMIT, FRESHNESS, SETTLE, TARGET, VEHICLES, comparison, cost_account, key
from .fullroute_plan import COST_US, MAIN_CALLS, gates, reference, write_calendar, write_json
from .run_fullroute import fly, jobs, read, summarize


def release_sequences(protocol):
    a=protocol['anchor_ms']
    successor=protocol.get('successor_ms',a+SETTLE+180)
    return ([a,a+180,a+360,a+SETTLE,successor],
            [a,a+135,a+270,a+405,a+SETTLE,successor])


def window_fields(protocol):
    return {k:protocol[k] for k in ('target','anchor_ms','observation_ms','successor_ms')}


def freeze(original, out):
    for file,digest in read(original/'sha256.json').items():
        assert hashlib.sha256((original/file).read_bytes()).hexdigest()==digest, file
    case=read(original/'route.json')
    default=jobs(original/'b180_150.csv')
    anchor=18060
    protocol=dict(target=TARGET,anchor_ms=anchor,observation_ms=18090,successor_ms=18780,
        next_gates=[5,4,4],budget_us=MAIN_CALLS*COST_US,noise_cm=1.30,rmse_tolerance_cm=1.,
        repeatability_pairs=1,pair_count=3,position_m=.035,velocity_mps=.18,attitude_rad=.09,
        period_tolerance_ms=10,alignment_gap_ms=50)
    changed,check=comparison(default,protocol['target'],anchor)
    out.mkdir(parents=True)
    write_json(out/'calendar_check.json',check)
    assert check['reason']=='calendar_fits',check
    assert check['peer_before']==check['peer_after']
    assert [r for r in changed if r['vehicle']!=TARGET or r['release_ms']>=anchor+SETTLE]==[
        r for r in default if r['vehicle']!=TARGET or r['release_ms']>=anchor+SETTLE]
    for rows,expected in zip((default,changed),release_sequences(protocol)):
        assert [r['release_ms'] for r in rows if r['vehicle']==TARGET and
                anchor<=r['release_ms']<=protocol['successor_ms'] and r['model']==5]==expected
    assert protocol['observation_ms']+12<next(r['release_ms'] for r in changed
                                             if r['release_ms']>protocol['observation_ms'])
    assert [next(i+1 for i,t in enumerate(times) if t*1000>protocol['observation_ms'])
            for times in case['gate_times']]==protocol['next_gates']
    assert len(changed)==len(default)+1 and len(changed)*COST_US<=MAIN_CALLS*COST_US
    write_calendar(out/'keep.csv',default)
    write_calendar(out/'short.csv',changed)
    write_json(out/'route.json',case)
    write_json(out/'protocol.json',protocol)
    write_json(out/'sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()})


def difference(first,second):
    cos=abs(sum(x*y for x,y in zip(first['quaternion'],second['quaternion'])))
    return [dist(first['position'],second['position']),dist(first['velocity'],second['velocity']),
            2*acos(min(1.,cos))]


def next_gate_time(track, gate, origin):
    for a,b in zip(track,track[1:]):
        cross=segment_gate_crossing(a['position'],b['position'],gate)
        if cross is not None:
            step=dist(a['position'],b['position'])
            fraction=dist(a['position'],cross.point)/step if step else 0
            return (a['host_ns']+(b['host_ns']-a['host_ns'])*fraction-origin)/1e6
    return None


def timings(raw, anchor):
    span=[r for r in raw['requests'] if anchor<=r['release_ms']<=anchor+SETTLE]
    def stage(a,b):
        return max(((r[b]-r[a])/1e6 for r in span if a in r and b in r),default=None)
    return dict(prepare_max_ms=stage('dispatch_ns','ready_ns'),
                release_wait_max_ms=stage('release_ns','dispatch_ns'),
                device_wait_max_ms=stage('ready_ns','dpu_start_ns'),
                dpu_path_max_ms=stage('dpu_start_ns','dpu_done_ns'),
                adopt_after_dpu_max_ms=stage('dpu_done_ns','adoption_upper_ns'),
                device_api_us=sum(r.get('dpu_run_us',0) for r in span),
                decision_ms=None)


def aligned_state(track, stamp, cutoff, gap_ns):
    """Interpolate the logged state on the common reference clock before any action."""
    idx=bisect_left([r['host_ns'] for r in track],stamp)
    if idx==0 or idx==len(track):
        return None
    a,b=track[idx-1:idx+1]
    if ('quaternion' not in a or 'quaternion' not in b or b['host_end_ns']>=cutoff or
        b['host_end_ns']-a['host_begin_ns']>gap_ns):
        return None
    ratio=(stamp-a['host_ns'])/(b['host_ns']-a['host_ns'])
    def mix(key):
        return [x+ratio*(y-x) for x,y in zip(a[key],b[key])]
    sign=1 if sum(x*y for x,y in zip(a['quaternion'],b['quaternion']))>=0 else -1
    attitude=[x+ratio*(sign*y-x) for x,y in zip(a['quaternion'],b['quaternion'])]
    norm=sqrt(sum(x*x for x in attitude))
    return dict(position=mix('position'),velocity=mix('velocity'),quaternion=[x/norm for x in attitude],
                sim_ns=a['sim_ns']+round(ratio*(b['sim_ns']-a['sim_ns'])),
                bracket_ms=(b['host_end_ns']-a['host_begin_ns'])/1e6)


def matching_packet(raw, probe, packet, first):
    if not packet['valid']:
        return False
    done=probe['finished_ns']
    known=packet['known_ns']
    stamp=packet['sample_server_ns']-raw['server_origin_ns']
    width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    sent=[r for r in raw['requests'] if r['vehicle']==packet['vehicle'] and r.get('command_send_ns',done+1)<=done]
    return (0<=stamp<=known<=done<first*1e6 and done-stamp+width<=FRESHNESS*1e6 and bool(sent)
            and packet['version']==sent[-1]['tag']==packet.get('last_sent_version')
            and packet['adopted_server_ns']==sent[-1].get('adopt_server_ns')
            and sent[-1]['receipt_ns']<=known)


def budget_at_observation(raw, probe, baseline, budget):
    finish=probe['finished_ns']+COMMIT*1_000_000
    completed=[r for r in raw['requests'] if r.get('dpu_done_ns',finish+1)<=finish]
    used=sum(r['dpu_run_us'] for r in completed)
    result={}
    for cost in (100,140):
        ledger=cost_account(baseline,finish/1e6,{key(r) for r in completed},used,{5:cost})
        result[str(cost)]=dict(**ledger,with_extra_us=sum(ledger.values())+cost,
                               with_extra_fits=finish/1e6<probe['window']['anchor_ms']+135 and
                               sum(ledger.values())+cost<=budget)
    return result


def compare(out, case, protocol, repeatability=False, frozen=None):
    target,anchor=protocol['target'],protocol['anchor_ms']
    observation=protocol['observation_ms']
    first=anchor+135
    align='alignment_gap_ms' in protocol
    names=('keep','keep_repeat') if repeatability else ('keep','short')
    count=protocol['repeatability_pairs'] if repeatability else protocol['pair_count']
    expected_sequences=(release_sequences(protocol)[0],)*2 if repeatability else release_sequences(protocol)
    trials={}
    pair_rows=[]
    for i in range(1,count+1):
        folders=[out/f'pair_{i:02}_{arm}' for arm in names]
        row=dict(pair=i,qualified=False,raw=[str(f) for f in folders],reasons=[])
        pair_rows.append(row)
        runners=[summarize(f) if (f/'config.json').exists() else None for f in folders]
        trials.update((f.name,r) for f,r in zip(folders,runners))
        if not all((f/'result.json').exists() and (f/'tracks.json').exists() for f in folders):
            row['reasons'].append('board_or_flight_trace_missing')
            continue
        raw=[read(f/'result.json') for f in folders]
        traces=[read(f/'tracks.json') for f in folders]
        if frozen:
            for folder,arm in zip(folders,names):
                cfg=read(folder/'config.json')
                if (cfg['case']!=case or cfg['budget_us']!=protocol['budget_us'] or
                    cfg.get('period_window')!=window_fields(protocol) or
                    cfg['jobs']!=jobs(frozen/('short.csv' if arm=='short' else 'keep.csv'))):
                    row['reasons'].append('freeze_mismatch')
        evidence=[r['period_observation'] for r in raw]
        if not all(e is not None and len(e['packets'])==len(VEHICLES) for e in evidence):
            row['reasons'].append('period_observation_missing')
            continue
        if align:
            if any(e.get('window')!=window_fields(protocol) for e in evidence):
                row['reasons'].append('board_window_mismatch')
            elif frozen:
                baseline=jobs(frozen/'keep.csv')
                row['projected_budget']=[budget_at_observation(r,e,baseline,protocol['budget_us'])
                                         for r,e in zip(raw,evidence)]
                if not repeatability and not all(b['140']['with_extra_fits'] for b in row['projected_budget']):
                    row['reasons'].append('empirical_window_budget')
        changes={}
        data={}
        for n,name in enumerate(VEHICLES):
            a,b=(e['packets'][n] for e in evidence)
            packets=(a,b)
            if align:
                aligned=[]
                prefix=[]
                for run,track,probe,packet in zip(raw,traces,evidence,packets):
                    origin=run['server_origin_ns']
                    if packet['vehicle']!=name or not matching_packet(run,probe,packet,first):
                        row['reasons'].append(name+'_observation_unmatched')
                    gap=protocol['alignment_gap_ms']*1e6
                    here=aligned_state(track.get(name,[]),origin+observation*1_000_000,
                                       origin+first*1_000_000,gap)
                    start=aligned_state(track.get(name,[]),origin,origin+first*1_000_000,gap)
                    if here is not None and start is not None:
                        here['sim_elapsed_ms']=(here['sim_ns']-start['sim_ns'])/1e6
                    aligned.append(here)
                    prefix.append([(r['release_ms'],r.get('adoption_upper_ns'),r['tag'],r['model'])
                                   for r in run['requests'] if r['vehicle']==name and r['release_ms']<first])
                if [(t,tag,model) for t,_,tag,model in prefix[0]]!=[(t,tag,model) for t,_,tag,model in prefix[1]]:
                    row['reasons'].append(name+'_command_prefix_mismatch')
                lag=[abs(x[1]-y[1])/1e6 for x,y in zip(*prefix)
                     if x[0]==y[0] and x[1] is not None and y[1] is not None]
                alignment=dict(common_state=aligned,max_prefix_adoption_difference_ms=max(lag,default=None),
                               command_prefix=prefix,reference_time_ms=observation)
            else:
                aligned=packets if a['valid'] and b['valid'] else (None,None)
                alignment=None
            if any(s is None for s in aligned):
                row['reasons'].append(name+'_common_state_missing')
            else:
                changes[name]=difference(*aligned)
                if any(z>protocol[k] for z,k in zip(changes[name],('position_m','velocity_mps','attitude_rad'))):
                    row['reasons'].append(name+'_pre_state_mismatch')
            g=protocol['next_gates'][n]-1
            gate=list(gates(case,n))[g]
            margins=[r['aircraft'][name]['margin_by_gate_m'][g] for r in runners]
            cross=[next_gate_time(t.get(name,[]),gate,r['server_origin_ns']) for t,r in zip(traces,raw)]
            state=[]
            intervals=[]
            changed_before=[]
            for j,(e,r) in enumerate(zip((a,b),raw)):
                if e['valid']:
                    t=(e['sample_server_ns']-r['server_origin_ns'])/1e9
                    ref=reference(case['layouts'][n],t)
                    ref_v=reference(case['layouts'][n],t,1)
                    y=float(e['position'][1]-ref[1])
                    vy=float(e['velocity'][1]-ref_v[1])
                    state.append(dict(y_m=y,vy_mps=vy,t_s=t,diverging=y*vy>0,version=e['version']))
                    if t*1e3>=first or e['known_ns']/1e6>=first:
                        row['reasons'].append(name+'_post_intervention_observation')
                else:
                    state.append(None)
                adopted=[x for x in r['requests'] if x['vehicle']==name and
                         anchor-55<=x['release_ms']<=expected_sequences[j][-1] and 'adopt_server_ns' in x]
                intervals.append([(y['adopt_server_ns']-x['adopt_server_ns'])/1e6 for x,y in zip(adopted,adopted[1:])])
                changed_before.append([x['tag'] for x in adopted if name==target and
                    anchor<x['release_ms']<anchor+SETTLE and cross[j] is not None and
                    x['adoption_upper_ns']/1e6<cross[j]])
            if margins[0] is None or margins[1] is None:
                row['reasons'].append(name+'_gate_missing')
            if align and any(t is None or t<=observation for t in cross):
                row['reasons'].append(name+'_gate_not_after_observation')
            if align and not repeatability and name==target and not changed_before[1]:
                row['reasons'].append(name+'_no_changed_command_before_gate')
            data[name]=dict(gate=g+1,margin_cm=[None if m is None else 100*m for m in margins],cross_ms=cross,
                lateral_state=state,adopt_intervals_ms=intervals,modified_window_used_before_gate=changed_before,
                next_margin_delta_cm=None if None in margins else 100*(margins[1]-margins[0]),
                rmse_m=[r['aircraft'][name]['rmse_m'] for r in runners],alignment=alignment)
        for j,(r,release) in enumerate(zip(raw,expected_sequences)):
            got=[x for x in r['requests'] if x['vehicle']==target and anchor<=x['release_ms']<=release[-1]]
            if ([x['release_ms'] for x in got]!=release or not all(x['status']=='adopted' and x['model']==5 for x in got)
                or any(abs((b['adopt_server_ns']-a['adopt_server_ns'])/1e6-(v-u))>protocol['period_tolerance_ms']
                       for a,b,u,v in zip(got,got[1:],release,release[1:]))):
                row['reasons'].append(names[j]+'_adoption_or_recovery')
        if not all(r['qualified'] for r in runners):
            row['reasons'].append('flight_or_timing')
        team=[min(s['margin_cm'][j] for s in data.values())
              if all(s['margin_cm'][j] is not None for s in data.values()) else None for j in range(2)]
        row.update(qualified=not row['reasons'],pre_state_differences=changes,aircraft=data,team_next_margin_cm=team,
                   team_next_delta_cm=None if None in team else team[1]-team[0],
                   observation_ms=[(e['finished_ns']-e['started_ns'])/1e6 for e in evidence],
                   api_us=[r['dpu_us'] for r in runners], minimum_m=[r['min_margin_m'] for r in runners],
                   window_timings=[timings(r,anchor) for r in raw])
    good=[p for p in pair_rows if p['qualified']]
    own=[p['aircraft'][target]['next_margin_delta_cm'] for p in good]
    team=[p['team_next_delta_cm'] for p in good]
    peers_ok=all(p['aircraft'][v]['next_margin_delta_cm']>=-protocol['noise_cm'] and
                 p['aircraft'][v]['rmse_m'][1]-p['aircraft'][v]['rmse_m'][0]<=protocol['rmse_tolerance_cm']/100
                 for p in good for v in VEHICLES if v!=target)
    effect=lambda values: len(values)>=3 and min(values)>0 and median(values)>protocol['noise_cm']
    return dict(trials=trials,pairs=pair_rows,qualified_pairs=len(good),peer_quality_ok=peers_ok if good else None,
                target_effect_pass=effect(own),team_effect_pass=effect(team),
                repeatability_pass=repeatability and len(good)==count,
                admitted=not repeatability and effect(own) and peers_ok and (effect(team) if align else True))


def action_row(result, protocol):
    good=[p for p in result['pairs'] if p['qualified']]
    stats=[p['aircraft'] for p in good]
    target=protocol['target']
    peers=[name for name in VEHICLES if name!=target]
    names=[target,*peers]
    def bounds(name):
        states=[s[name]['lateral_state'][0] for s in stats]
        return {k:[min(s[k] for s in states),max(s[k] for s in states)]
                for k in ('y_m','vy_mps')} if states else {}
    changes=[[s[v]['next_margin_delta_cm'] for s in stats] for v in names]
    return dict(source='zynq_airsim_development',context=[180,135,5,540,'recovery',target,protocol['anchor_ms']],
                admitted=result['admitted'],pair_count=len(result['pairs']),qualified=len(good),
                noise_cm=protocol['noise_cm'],
                state=bounds(target),peer_state={v:bounds(v) for v in peers},
                baseline_cm=[median(s[v]['margin_cm'][0] for s in stats) for v in names] if stats else [],
                gain_cm=[median(seq) for seq in changes] if stats else [],
                uncertainty_cm=[max(abs(x-median(seq)) for x in seq) for seq in changes] if stats else [],
                descriptive_only=[dict(pair=p['pair'],reasons=p['reasons'],
                    next_margin_delta_cm={v:s['next_margin_delta_cm'] for v,s in p.get('aircraft',{}).items()})
                    for p in result['pairs'] if not p['qualified']])


def plot(out, result, protocol):
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(3,1,figsize=(10,9),layout='constrained')
    colors=('#0072B2','#D55E00','#009E73')
    target,anchor=protocol['target'],protocol['anchor_ms']
    successor=release_sequences(protocol)[0][-1]
    for level,arm in enumerate(('keep','short')):
        path=out/f'pair_01_{arm}'/'result.json'
        if not path.exists():
            continue
        rows=[r for r in read(path)['requests'] if r['vehicle']==target and anchor<=r['release_ms']<=successor]
        axes[0].scatter([r['release_ms']/1000 for r in rows],[level]*len(rows),marker='|',s=180,
                        color='#595959',label='计划发布' if level==0 else None)
        axes[0].scatter([r['adoption_upper_ns']/1e9 for r in rows if 'adoption_upper_ns' in r],
                        [level+.16]*sum('adoption_upper_ns' in r for r in rows),s=28,color=colors[level],
                        label='实际采用时间上界' if level==0 else None)
        crosses=result['pairs'][0].get('aircraft',{}).get(target,{}).get('cross_ms',[None,None])
        if crosses[level] is not None:
            axes[0].scatter(crosses[level]/1000,level+.16,marker='D',s=30,color='#111111',
                            label='穿过下一门' if level==0 else None)
    axes[0].set(yticks=[0,1],yticklabels=['保持周期','暂时缩短'],ylim=(-.3,1.55),xlabel='航程时间（秒）',
                title=f'第一对 · {target} 的计划发布和飞控采用',xlim=((anchor-90)/1000,(successor+80)/1000))
    axes[0].legend(loc='upper left',ncols=3,frameon=False)
    for n,name in enumerate(VEHICLES):
        for p in result['pairs']:
            recorded=p.get('aircraft',{}).get(name,{})
            where=p['pair']+(n-1)*.23
            point=dict(color=colors[n],marker=['o','s','^'][n],s=45)
            if recorded.get('next_margin_delta_cm') is not None:
                axes[1].scatter(where,recorded['next_margin_delta_cm'],**point,
                                label=name if p['pair']==1 else None)
            if name in p.get('pre_state_differences',{}):
                axes[2].scatter(where,p['pre_state_differences'][name][0]*100,**point)
    axes[1].axhline(0,color='#888888',lw=1)
    noise=protocol['noise_cm']
    axes[1].axhspan(-noise,noise,color='#999999',alpha=.16)
    axes[1].set(xticks=[1,2,3],ylabel='缩短组 − 保持组（cm）',
                title='三机下一门净空变化（前态合格配对见结果表）')
    axes[1].legend(ncols=3,frameon=False)
    axes[2].axhline(protocol['position_m']*100,color='#666666',ls='--',label='配对位置差上限')
    axes[2].set(xticks=[1,2,3],xlabel='配对编号',ylabel='三维位置差（cm）',title='改期前已有位置差')
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'exit_period_evidence.png',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite',choices=('freeze','repeatability','run','replay','replay-repeatability'))
    parser.add_argument('freeze',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--plot',action='store_true')
    parser.add_argument('--repeatability',type=Path,help='raw keep/keep directory required before the second-window trial')
    args=parser.parse_args()
    if args.suite=='freeze':
        return freeze(args.freeze,args.output)
    for file,digest in read(args.freeze/'sha256.json').items():
        assert hashlib.sha256((args.freeze/file).read_bytes()).hexdigest()==digest,file
    case=read(args.freeze/'route.json')
    protocol=read(args.freeze/'protocol.json')
    configured='repeatability_pairs' in protocol
    repeatability=args.suite in ('repeatability','replay-repeatability')
    if repeatability and not configured:
        parser.error('keep/keep belongs to the second-window protocol')
    if args.suite=='run' and configured:
        if not args.repeatability or not compare(args.repeatability,case,protocol,repeatability=True,
                                                  frozen=args.freeze)['repeatability_pass']:
            parser.error('keep/keep did not pass from the same freeze. Review repeatability.json before flying keep/short.')
    if args.suite in ('run','repeatability'):
        import airsim

        if not args.binary:
            parser.error('flight trial requires --binary')
        client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
        if not client.ping():
            raise RuntimeError('isolated Blocks unavailable')
        args.output.mkdir(parents=True)
        count=protocol['repeatability_pairs'] if repeatability else protocol['pair_count']
        for i in range(1,count+1):
            sequence=('keep','keep_repeat') if repeatability else (('keep','short') if i%2 else ('short','keep'))
            for arm in sequence:
                trial=args.output/f'pair_{i:02}_{arm}'
                try:
                    fly(args,client,trial,case,jobs(args.freeze/('short.csv' if arm=='short' else 'keep.csv')),
                        protocol['budget_us'],observation_ms=0 if configured else protocol['observation_ms'],
                        period_window=window_fields(protocol) if configured else None)
                except Exception as error:
                    trial.mkdir(exist_ok=True)
                    write_json(trial/'failure.json',dict(error=repr(error)))
                print(trial.name, summarize(trial)['status'] if (trial/'config.json').exists() else 'missing_config',
                      flush=True)
    result=compare(args.output,case,protocol,repeatability=repeatability,frozen=args.freeze if configured else None)
    if repeatability:
        write_json(args.output/'repeatability.json',result)
        print('keep/keep', 'PASS' if result['repeatability_pass'] else 'STOP', 'details in repeatability.json')
        if not result['repeatability_pass']:
            raise SystemExit(2)
        return
    write_json(args.output/'comparison.json',result)
    write_json(args.output/'action.json',action_row(result,protocol))
    if args.plot:
        plot(args.output,result,protocol)
    print('qualified',result['qualified_pairs'],'of',len(result['pairs']), 'admitted',result['admitted'])


if __name__=='__main__':
    main()
