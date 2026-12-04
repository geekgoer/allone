from controller_architecture_study.airsim_command_timing.run_single_insert import (
    INSERT, MS, OBSERVE, pre_state,
)
from controller_architecture_study.airsim_command_timing.run_single_period_contrast import early_command


def test_pre_state_rejects_rpc_that_overlaps_insert():
    def row(t,finish):
        return dict(host_ns=t*MS,host_begin_ns=(t-1)*MS,host_end_ns=finish*MS,
                    position=[t,0,0],velocity=[0,0,0],quaternion=[1,0,0,0],sim_ns=t*MS)
    assert pre_state([row(3650,3652),row(3670,3672)],0)['position']==[OBSERVE,0,0]
    assert pre_state([row(3650,3652),row(3685,3690)],0) is None


def test_insert_without_receipt_is_unconfirmed():
    extra=dict(release_ns=INSERT*MS,status='adoption_unconfirmed',tag=22,command_wire=[0,0,0,.5])
    row=early_command([extra],dict(lo_ns=4500*MS,hi_ns=4530*MS),MS,INSERT,0)
    assert row['gate_relation']=='unconfirmed' and row['release_ms']==INSERT and 'delta' not in row
