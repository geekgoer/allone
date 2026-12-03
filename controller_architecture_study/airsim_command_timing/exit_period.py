"""One four-interval period change, applied to a frozen full-route calendar."""

TARGET = 'Drone1'
VEHICLES = ('Drone1','Drone2','Drone3')
ANCHOR = 7140
OBSERVE = 7170
SETTLE = 540
DEADLINE = 55
HOLD = 250
FRESHNESS = 36
COMMIT = 3
STAGES = (7,1,6)  # Empirical PS preparation, DPU path and command/actuation envelope, ms.


def key(job):
    return job['vehicle'], job['release_ms']


def patch(jobs, vehicle, anchor):
    own={r['release_ms']:r for r in jobs if r['vehicle']==vehicle}
    originals=[anchor,anchor+180,anchor+360,anchor+SETTLE]
    if not all(t in own and own[t]['period_ms']==180 and own[t]['model']==5 for t in originals):
        return None
    updates=[dict(own[anchor],release_ms=anchor+i*135,period_ms=135) for i in range(4)]
    changed=set(originals[:-1])
    return sorted([r for r in jobs if r['vehicle']!=vehicle or r['release_ms'] not in changed]+updates,
                  key=lambda r:(r['release_ms'],r['priority']))


def reserve_day(jobs, fixed=()):
    """Book discrete serialized paths. Existing bookings are immutable."""
    protected=sorted(fixed,key=lambda r:r['prepare_ms'])
    protected_by_key={key(r):r for r in protected}
    cursor=0
    last={}
    placed=[]
    prep,device,send=STAGES
    span=prep+device+send
    blocks_seen=0
    for job in jobs:
        release=job['release_ms']
        existing=protected_by_key.get(key(job))
        start=existing['prepare_ms'] if existing else max(release,cursor)
        conflicts=[]
        if not existing:
            while blocks_seen<len(protected) and protected[blocks_seen]['adopt_by_ms']<=start:
                blocks_seen+=1
            for k in range(blocks_seen,len(protected)):
                block=protected[k]
                if start+span<=block['prepare_ms']:
                    break
                conflicts.append(dict(job=key(block),prepare_ms=block['prepare_ms'],dpu_ms=block['dpu_ms'],
                                      dpu_end_ms=block['dpu_end_ms'],adopt_by_ms=block['adopt_by_ms']))
                start=block['adopt_by_ms']
        booking=dict(job,prepare_ms=start,dpu_ms=start+prep,dpu_end_ms=start+prep+device,adopt_by_ms=start+span)
        due=min(release+DEADLINE,start+FRESHNESS)
        if job['vehicle'] in last:
            due=min(due,last[job['vehicle']]+HOLD)
        if start<cursor or booking['adopt_by_ms']>due:
            return placed,dict(job=key(job),reason='path_or_hold_deadline',deadline_ms=due,
                               proposed_adoption_ms=booking['adopt_by_ms'],conflicts=conflicts,
                               previous_appointment=key(placed[-1]) if placed else None)
        cursor=booking['adopt_by_ms']
        last[job['vehicle']]=booking['prepare_ms']+prep+device  # earliest adoption in the path model
        placed.append(booking)
    return placed,None


def comparison(jobs, vehicle, anchor):
    changed=patch(jobs,vehicle,anchor)
    if changed is None:
        return None,dict(reason='default_configuration')
    original,error=reserve_day(jobs)
    if error:
        return changed,dict(reason='default_calendar',detail=error)
    untouched=[r for r in original if r['vehicle']!=vehicle or
               not anchor<r['release_ms']<anchor+SETTLE]
    updated,error=reserve_day(changed,untouched)
    if error:
        return changed,error
    altered=[r for r in updated if r['vehicle']==vehicle and anchor<r['release_ms']<anchor+SETTLE]
    peer=[r for r in original if r['vehicle']!=vehicle and anchor-55<=r['release_ms']<=anchor+SETTLE+180]
    window=[r for r in updated if anchor-55<=r['release_ms']<=anchor+SETTLE+180]
    return changed,dict(reason='calendar_fits',modified=altered,
                        window=window,
                        peer_before=peer,peer_after=[r for r in updated if key(r) in {key(p) for p in peer}])


def cost_account(jobs, t, completed, use_us, model_us):
    published=[r for r in jobs if r['release_ms']<=t and key(r) not in completed]
    future=[r for r in jobs if r['release_ms']>t]
    return dict(completed_us=use_us,committed_us=sum(model_us[r['model']] for r in published),
                remaining_us=sum(model_us[r['model']] for r in future))


def evidence_rows(document):
    """Accept a historical table or a single row emitted by the flight scorer."""
    if isinstance(document,dict) and 'context' in document:
        return [document]
    if isinstance(document,list) and all(isinstance(row,dict) for row in document):
        return document
    raise ValueError('expected a list of action rows or one row with context')


def select(*, now, anchor, target, target_obs, peers, evidence, calendar, ledger, budget,
           version_after=None, ledger_after=None, submit=None, extra_us=100, phase='recovery'):
    """Same decision for real recorded events and explicitly synthetic validation."""
    first=anchor+135
    observation=[target_obs,*peers]
    names=(target,*(name for name in VEHICLES if name!=target))
    now_submit=now+COMMIT if submit is None else submit
    def valid_at(s,t):
        return (s is not None and s['known_ms']<=now and s['version']==s['known_version'] and
                t-s['sample_ms']<=FRESHNESS and s['adopt_ms']<=s.get('sample_upper_ms',s['sample_ms'])<=now and
                t-s.get('adopt_lower_ms',s['adopt_ms'])<=HOLD)
    validity=[valid_at(s,now) for s in observation]
    validity_at_submit=[valid_at(s,now_submit) for s in observation]
    def in_range(state,bounds):
        return state is not None and all(field in state and lo<=state[field]<=hi
                                         for field,(lo,hi) in bounds.items())
    context=[180,135,5,540,phase,target,anchor]
    row=next((r for r in evidence_rows(evidence) if r.get('context')==context and r['admitted'] and
              in_range(target_obs,r['state']) and all(in_range(s,r.get('peer_state',{}).get(name,{}))
                                                     for name,s in zip(names[1:],peers))),None)
    current_ledger=ledger if ledger_after is None else ledger_after
    diagnosis=dict(target=target,anchor_ms=anchor,last_commit_before_ms=first,observations=observation,
                   state_valid=validity,state_valid_at_submit=validity_at_submit,
                   evidence_matches=row is not None,calendar=calendar,ledger=ledger,
                   ledger_at_submit=current_ledger,budget_us=budget,extra_us=extra_us,
                   default_over_budget=sum(current_ledger.values())>budget,
                   assessed_at_ms=now)
    diagnosis['submitted_at_ms']=now_submit
    diagnosis['versions_at_submit']=version_after
    if now+COMMIT>=first or not now<=now_submit<first:
        reason='commit_late'
    elif not all(validity):
        reason='state_stale_or_unmatched'
    elif version_after is not None and tuple(s['version'] for s in observation)!=tuple(version_after):
        reason='version_changed'
    elif not all(validity_at_submit):
        reason='state_expired_at_submit'
    elif calendar['reason']!='calendar_fits':
        reason=calendar['reason']
    elif sum(current_ledger.values())+extra_us>budget:
        reason='default_over_budget' if sum(current_ledger.values())>budget else 'extra_budget'
    else:
        hold_checks={}
        for name,state in zip(names,observation):
            next_slot=next((r for r in calendar['window'] if r['vehicle']==name and r['release_ms']>now),None)
            if next_slot is None:
                continue
            adopt_by=next_slot['adopt_by_ms']
            expiry=state.get('adopt_lower_ms',state['adopt_ms'])+HOLD
            hold_checks[name]=dict(adopt_by_ms=adopt_by,expiry_ms=expiry)
        diagnosis['hold_checks']=hold_checks
        if any(r['adopt_by_ms']>r['expiry_ms'] for r in hold_checks.values()):
            reason='observed_hold_deadline'
        elif row is None:
            reason='no_matching_effect'
        else:
            usable=[g-u for g,u in zip(row['gain_cm'],row['uncertainty_cm'])]
            value=min(m+g for m,g in zip(row['baseline_cm'],usable))-min(row['baseline_cm'])
            diagnosis.update(evidence=row,conservative_gain_cm=value)
            reason='install' if value>row['noise_cm'] and min(usable[1:])>=-1.30 else 'quality'
    return dict(**diagnosis,reason=reason,selected=reason=='install')
