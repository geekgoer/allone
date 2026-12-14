from collections import Counter

import pytest

from controller_architecture_study.airsim_command_timing.gate3_timing import (
    OLD, active_signature, case, check_calendar, conditional_row, development_rows, fleet_rows,
    logical_table, midpoints, read, roster,
)
from controller_architecture_study.airsim_command_timing.large_pool_flight import SOURCE

pytestmark=pytest.mark.skipif(not SOURCE.is_file() or not (OLD/'profile/profile.json').is_file(),
                             reason='requires the frozen route and measured model profile')


@pytest.fixture(scope='module')
def three():
    c=case(45,('single',4.28,1,101))
    return roster(c,logical_table(c),[2,17,32])


@pytest.mark.parametrize('arm,delta,model',[('E-',-30,16),('E+',30,16),('L-',-30,16),
                                            ('L+',30,16),('K3',0,3),('K7',0,7)])
def test_one_logical_job_changes(three,arm,delta,model):
    c,base,_=three
    (_,plan),identity,w=conditional_row(c,base,'Drone1',arm,30,'single')
    a,b=map(active_signature,(base,plan))
    assert a.keys()==b.keys()
    assert {k for k in a if a[k]!=b[k]}=={identity}
    assert b[identity]==('Drone1',model,w['t']+delta)
    assert min(w['t']+delta-w['left'],w['right']-w['t']-delta)>=60


def test_full_roster_identity_and_true_slots(three):
    c,base,mapping=three
    source=case(45,('single',4.28,1,101))
    for origin,live in mapping.items():
        per_lane=[j for j in base if j['vehicle']==live]
        assert [j['release_ms'] for j in per_lane]==[j['release_ms'] for j in logical_table(source)
                                                      if j['vehicle']==origin]
        assert [x['number'] for x in midpoints(c,base,live)]==[1,2,3,4]


def test_observer_and_live_group_have_one_active_reservation():
    rows=development_rows(30,technical=True)
    for r in rows:
        for j in r['jobs']:
            if w:=j.get('risk_window'):
                options=[r['jobs'][i] for i in w['timing_slots']]
                assert len({p['logical_job_id'] for p in options})==1
                assert sum(not p.get('optional') for p in options)==1
    assert all(len(active_signature(r['jobs']))==len(active_signature(rows[0]['jobs'])) for r in rows)


def test_no_effect_uses_observer_and_merges_identical_bphi():
    profile=read(OLD/'profile/profile.json')
    rows=fleet_rows(dict(route=dict(single='B0',reverse='B0'),effects={}),profile)
    assert Counter(r['arm'] for r in rows)=={'Aeq':12,'B':12,'C4-T':12}
    baseline={(r['block'],r['condition']):active_signature(r['jobs']) for r in rows if r['arm']=='B'}
    for r in rows:
        if r['arm']=='C4-T':
            assert r['observer_only']
            assert active_signature(r['jobs'])==baseline[r['block'],r['condition']]
        assert check_calendar(r['jobs'],profile,12_969_670)['feasible']
