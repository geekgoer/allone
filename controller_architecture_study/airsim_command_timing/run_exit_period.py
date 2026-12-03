"""Freeze, run, and score the prespecified full-route period intervention."""

import argparse
import hashlib
from math import acos, dist
from pathlib import Path
from statistics import median

from gate_route import segment_gate_crossing
from .exit_period import ANCHOR, OBSERVE, SETTLE, TARGET, VEHICLES, comparison
from .fullroute_plan import COST_US, MAIN_CALLS, gates, reference, write_calendar, write_json
from .run_fullroute import fly, jobs, read, summarize


def freeze(original, out):
    for file,digest in read(original/'sha256.json').items():
        assert hashlib.sha256((original/file).read_bytes()).hexdigest()==digest, file
    case=read(original/'route.json')
    default=jobs(original/'b180_150.csv')
    changed,check=comparison(default,TARGET,ANCHOR)
    out.mkdir(parents=True)
    write_json(out/'calendar_check.json',check)
    assert check['reason']=='calendar_fits',check
    assert check['peer_before']==check['peer_after']
    assert [r for r in changed if r['vehicle']!=TARGET or r['release_ms']>=ANCHOR+SETTLE]==[
        r for r in default if r['vehicle']!=TARGET or r['release_ms']>=ANCHOR+SETTLE]
    assert len(changed)==len(default)+1 and len(changed)*COST_US<=MAIN_CALLS*COST_US
    write_calendar(out/'keep.csv',default)
    write_calendar(out/'short.csv',changed)
    write_json(out/'route.json',case)
    write_json(out/'protocol.json',dict(target=TARGET,anchor_ms=ANCHOR,observation_ms=OBSERVE,
        next_gates=[3,2,2],budget_us=MAIN_CALLS*COST_US,noise_cm=1.30,rmse_tolerance_cm=1.,
        pair_count=3,position_m=.035,velocity_mps=.18,attitude_rad=.09,period_tolerance_ms=10))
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


def timings(raw):
    span=[r for r in raw['requests'] if ANCHOR<=r['release_ms']<=ANCHOR+SETTLE]
    def stage(a,b):
        return max(((r[b]-r[a])/1e6 for r in span if a in r and b in r),default=None)
    return dict(prepare_max_ms=stage('dispatch_ns','ready_ns'),
                release_wait_max_ms=stage('release_ns','dispatch_ns'),
                device_wait_max_ms=stage('ready_ns','dpu_start_ns'),
                dpu_path_max_ms=stage('dpu_start_ns','dpu_done_ns'),
                adopt_after_dpu_max_ms=stage('dpu_done_ns','adoption_upper_ns'),
                device_api_us=sum(r.get('dpu_run_us',0) for r in span),
                decision_ms=None)


def compare(out, case, protocol):
    trials={}
    pair_rows=[]
    for i in range(1,protocol['pair_count']+1):
        folders=[out/f'pair_{i:02}_{arm}' for arm in ('keep','short')]
        row=dict(pair=i,qualified=False,raw=[str(f) for f in folders],reasons=[])
        pair_rows.append(row)
        runners=[summarize(f) if (f/'config.json').exists() else None for f in folders]
        trials.update((f.name,r) for f,r in zip(folders,runners))
        if not all((f/'result.json').exists() and (f/'tracks.json').exists() for f in folders):
            row['reasons'].append('board_or_flight_trace_missing')
            continue
        raw=[read(f/'result.json') for f in folders]
        traces=[read(f/'tracks.json') for f in folders]
        evidence=[r['period_observation'] for r in raw]
        if not all(e is not None and len(e['packets'])==len(VEHICLES) for e in evidence):
            row['reasons'].append('period_observation_missing')
            continue
        changes={}
        data={}
        for n,name in enumerate(VEHICLES):
            a,b=(e['packets'][n] for e in evidence)
            if not (a['valid'] and b['valid']):
                row['reasons'].append(name+'_observation_missing')
            else:
                changes[name]=difference(a,b)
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
                    if t*1e3>=ANCHOR+135 or e['known_ns']/1e6>=ANCHOR+135:
                        row['reasons'].append(name+'_post_intervention_observation')
                else:
                    state.append(None)
                adopted=[x for x in r['requests'] if x['vehicle']==name and
                         ANCHOR-55<=x['release_ms']<=ANCHOR+SETTLE+180 and 'adopt_server_ns' in x]
                intervals.append([(y['adopt_server_ns']-x['adopt_server_ns'])/1e6 for x,y in zip(adopted,adopted[1:])])
                changed_before.append([x['tag'] for x in adopted if name==TARGET and
                    ANCHOR<x['release_ms']<ANCHOR+SETTLE and cross[j] is not None and
                    x['adoption_upper_ns']/1e6<cross[j]])
            if margins[0] is None or margins[1] is None:
                row['reasons'].append(name+'_gate_missing')
            data[name]=dict(gate=g+1,margin_cm=[None if m is None else 100*m for m in margins],cross_ms=cross,
                lateral_state=state,adopt_intervals_ms=intervals,modified_window_used_before_gate=changed_before,
                next_margin_delta_cm=None if None in margins else 100*(margins[1]-margins[0]),
                rmse_m=[r['aircraft'][name]['rmse_m'] for r in runners])
        for j,r in enumerate(raw):
            release=[7140,7320,7500,7680,7860] if j==0 else [7140,7275,7410,7545,7680,7860]
            got=[x for x in r['requests'] if x['vehicle']==TARGET and 7140<=x['release_ms']<=7860]
            if ([x['release_ms'] for x in got]!=release or not all(x['status']=='adopted' and x['model']==5 for x in got)
                or any(abs((b['adopt_server_ns']-a['adopt_server_ns'])/1e6-(v-u))>protocol['period_tolerance_ms']
                       for a,b,u,v in zip(got,got[1:],release,release[1:]))):
                row['reasons'].append(('keep','short')[j]+'_adoption_or_recovery')
        if not all(r['qualified'] for r in runners):
            row['reasons'].append('flight_or_timing')
        row.update(qualified=not row['reasons'],pre_state_differences=changes,aircraft=data,
                   observation_ms=[(e['finished_ns']-e['started_ns'])/1e6 for e in evidence],
                   api_us=[r['dpu_us'] for r in runners], minimum_m=[r['min_margin_m'] for r in runners],
                   window_timings=[timings(r) for r in raw])
    good=[p for p in pair_rows if p['qualified']]
    target=[p['aircraft'][TARGET]['next_margin_delta_cm'] for p in good]
    peers_ok=all(p['aircraft'][v]['next_margin_delta_cm']>=-protocol['noise_cm'] and
                 p['aircraft'][v]['rmse_m'][1]-p['aircraft'][v]['rmse_m'][0]<=protocol['rmse_tolerance_cm']/100
                 for p in good for v in VEHICLES[1:])
    return dict(trials=trials,pairs=pair_rows,qualified_pairs=len(good),peer_quality_ok=peers_ok if good else None,
                admitted=len(good)>=3 and min(target)>0 and median(target)>protocol['noise_cm'] and peers_ok)


def action_row(result, protocol):
    good=[p for p in result['pairs'] if p['qualified']]
    stats=[p['aircraft'] for p in good]
    states=[s[TARGET]['lateral_state'][0] for s in stats]
    changes=[[s[v]['next_margin_delta_cm'] for s in stats] for v in VEHICLES]
    return dict(source='zynq_airsim_development',context=[180,135,5,540,'recovery',TARGET,ANCHOR],
                admitted=result['admitted'],pair_count=len(result['pairs']),qualified=len(good),
                noise_cm=protocol['noise_cm'],
                state={k:[min(s[k] for s in states),max(s[k] for s in states)]
                       for k in ('y_m','vy_mps')} if states else {},
                baseline_cm=[median(s[v]['margin_cm'][0] for s in stats) for v in VEHICLES] if stats else [],
                gain_cm=[median(seq) for seq in changes] if stats else [],
                uncertainty_cm=[max(abs(x-median(seq)) for x in seq) for seq in changes] if stats else [],
                descriptive_only=[dict(pair=p['pair'],reasons=p['reasons'],
                    next_margin_delta_cm={v:s['next_margin_delta_cm'] for v,s in p.get('aircraft',{}).items()})
                    for p in result['pairs'] if not p['qualified']])


def plot(out, result, noise):
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(3,1,figsize=(10,9),layout='constrained')
    colors=('#0072B2','#D55E00','#009E73')
    for level,arm in enumerate(('keep','short')):
        path=out/f'pair_01_{arm}'/'result.json'
        if not path.exists():
            continue
        rows=[r for r in read(path)['requests'] if r['vehicle']==TARGET and 7140<=r['release_ms']<=7860]
        axes[0].scatter([r['release_ms']/1000 for r in rows],[level]*len(rows),marker='|',s=180,
                        color='#595959',label='计划发布' if level==0 else None)
        axes[0].scatter([r['adoption_upper_ns']/1e9 for r in rows if 'adoption_upper_ns' in r],
                        [level+.16]*sum('adoption_upper_ns' in r for r in rows),s=28,color=colors[level],
                        label='实际采用时间上界' if level==0 else None)
        crosses=result['pairs'][0].get('aircraft',{}).get(TARGET,{}).get('cross_ms',[None,None])
        if crosses[level] is not None:
            axes[0].scatter(crosses[level]/1000,level+.16,marker='D',s=30,color='#111111',
                            label='穿过第三门' if level==0 else None)
    axes[0].set(yticks=[0,1],yticklabels=['保持周期','暂时缩短'],ylim=(-.3,1.55),xlabel='航程时间（秒）',
                title='第一对 · Drone1 的计划发布时间和飞控采用时间',xlim=(7.05,7.94))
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
    axes[1].axhspan(-noise,noise,color='#999999',alpha=.16)
    axes[1].set(xticks=[1,2,3],ylabel='缩短组 − 保持组（cm）',title='三机下一门净空变化 · 全部为描述性数据')
    axes[1].legend(ncols=3,frameon=False)
    axes[2].axhline(3.5,color='#666666',ls='--',label='配对位置差上限')
    axes[2].set(xticks=[1,2,3],xlabel='配对编号',ylabel='三维位置差（cm）',title='改期前已有位置差')
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'exit_period_evidence.png',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite',choices=('freeze','run','replay'))
    parser.add_argument('freeze',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args()
    if args.suite=='freeze':
        return freeze(args.freeze,args.output)
    for file,digest in read(args.freeze/'sha256.json').items():
        assert hashlib.sha256((args.freeze/file).read_bytes()).hexdigest()==digest,file
    case=read(args.freeze/'route.json')
    protocol=read(args.freeze/'protocol.json')
    if args.suite=='run':
        import airsim

        if not args.binary:
            parser.error('run requires --binary')
        client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
        if not client.ping():
            raise RuntimeError('isolated Blocks unavailable')
        args.output.mkdir(parents=True)
        for i in range(1,protocol['pair_count']+1):
            for arm in (('keep','short') if i%2 else ('short','keep')):
                trial=args.output/f'pair_{i:02}_{arm}'
                try:
                    fly(args,client,trial,case,jobs(args.freeze/f'{arm}.csv'),protocol['budget_us'],
                        observation_ms=protocol['observation_ms'])
                except Exception as error:
                    trial.mkdir(exist_ok=True)
                    write_json(trial/'failure.json',dict(error=repr(error)))
                print(trial.name, summarize(trial)['status'] if (trial/'config.json').exists() else 'missing_config',
                      flush=True)
    result=compare(args.output,case,protocol)
    write_json(args.output/'comparison.json',result)
    write_json(args.output/'action.json',action_row(result,protocol))
    if args.plot:
        plot(args.output,result,protocol['noise_cm'])
    print('qualified',result['qualified_pairs'],'of',len(result['pairs']), 'admitted',result['admitted'])


if __name__=='__main__':
    main()
