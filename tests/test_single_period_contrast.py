from controller_architecture_study.airsim_command_timing.run_single_period_contrast import (
    ANCHOR, MS, ORDER, calendar, early_command,
)


def test_frozen_period_calendar_shares_prefix_anchor_and_restored_suffix():
    long,short=calendar(False),calendar(True)
    assert [t for t in long if t<=ANCHOR]==[t for t in short if t<=ANCHOR]
    assert [t-ANCHOR for t in long if ANCHOR<=t<=ANCHOR+540]==[0,180,360,540]
    assert [t-ANCHOR for t in short if ANCHOR<=t<=ANCHOR+540]==[0,135,270,405,540]
    assert [t for t in long if t>=ANCHOR+540]==[t for t in short if t>=ANCHOR+540]
    assert len(short)==len(long)+1 and sum(map(len,ORDER))==12


def test_early_command_distinguishes_receipt_and_gate_timing():
    a=ANCHOR*MS
    old=dict(release_ns=a,adopt_server_ns=a+20*MS,adoption_upper_ns=a+20*MS,
             sample_server_ns=a,tag=1,status='adopted',command_wire=[.25,0,0,.5])
    early=dict(release_ns=a+135*MS,sample_server_ns=a+136*MS,tag=2,previous_tag=1,
               sample_adopted_id=1,status='adoption_unconfirmed',command_wire=[-.25,0,0,.625])
    gate=dict(lo_ns=a+495*MS,hi_ns=a+510*MS)
    assert early_command([old],gate,MS)['status']=='unpublished'
    assert early_command([old,early],gate,MS)['gate_relation']=='unconfirmed'
    for adopted_at,expected in [(155,'before'),(505,'uncertain'),(540,'after')]:
        stamp=a+adopted_at*MS
        item=dict(early,adopt_server_ns=stamp,adoption_upper_ns=stamp,
                  status='adopted_late' if adopted_at>155 else 'adopted')
        got=early_command([old,item],gate,MS)
        assert got['gate_relation']==expected and got['delta']==[-.5,0,0,.125]
        assert early_command([old,dict(item,previous_tag=9)],gate,MS)['comparison']=='old_command_unconfirmed'
