import unittest

from .admission_trial_identity import command_base, reconcile
from .gate_rescue19 import ROOT, read
from .local53_fleet_audit import MS, peak100, statuses
from .local53_fleet_plan import BLOCKS, SWAP, fleet_row


class FleetStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile=read(ROOT/'central_local53_overload_20261218_001/runtime/seven_profile.json')

    def test_swaps_cover_every_role_and_phase_at_every_aircraft(self):
        for phi in (10,23,38):
            rows=[roles for p,roles in SWAP if p==phi]
            self.assertEqual(len(rows),3)
            for i in range(3):
                self.assertEqual({roles[i] for roles in rows},{'A','B53','F60'})

    def test_fleet_count_and_overload_fallback(self):
        totals=dict(core=0,overload=0)
        for block,(n,wind,phase,arms) in enumerate(BLOCKS,1):
            for arm in arms:
                r=fleet_row(self.profile,block,n,wind,phase,arm,block,False)
                self.assertTrue(r['reserved']['feasible'])
                self.assertEqual(r['strict_admission']['feasible'],arm!='H')
                self.assertEqual(r['case']['api_budget_us'],22140000)
                totals['overload' if arm=='H' else 'core']+=r['raw_demand']
                if arm=='H':
                    self.assertFalse(r['aligned_protection']['feasible'])
                    self.assertLess(r['reserved']['reserved_us'],r['case']['api_budget_us'])
                    self.assertEqual({j['study_role'] for j in r['jobs']},{'base','overload_optional'})
                elif arm=='L':
                    for i,v in enumerate(r['case']['vehicles']):
                        a,b=r['bounds'][v]
                        phase_ms=((i+phase)%n)*106//n
                        ordinary={j['release_ms'] for j in r['jobs'] if j['vehicle']==v and j['study_role']=='base'}
                        extra={j['release_ms'] for j in r['jobs'] if j['vehicle']==v and j['study_role']=='inserted'}
                        self.assertEqual(ordinary,set(range(phase_ms,22140,106)))
                        self.assertEqual(extra,set(range(a+53,b,106)))
        self.assertEqual(totals,dict(core=411244,overload=163836))

    def test_dense_trial_join_detects_stale_and_preserves_high_id(self):
        span=32768
        base,other=(command_base(x,span) for x in ('trial','previous'))
        origin=6_000_000_000
        tag=22140
        self.assertTrue(0<base and base%span==0)
        self.assertEqual(int(float(base+tag)),base+tag)
        board=dict(trial_id='trial',server_origin_ns=origin,clock_offset_ns=[0,1000],trial_command_span=span,
                   requests=[dict(tag=tag,vehicle='Drone60',release_ns=100,command_send_ns=300,
                                  adopt_server_ns=origin+500,sample_adopted_id=0)])
        event=dict(id=base+tag,accepted=True,previous=0,received_ns=origin+350,
                   taken_ns=origin+400,adopted_ns=origin+500)
        journal=dict(Drone60=dict(vehicle='Drone60',enabled=True,events=[event,dict(event,id=other+tag)]))
        valid,issues=reconcile(board,journal,'trial',origin,base)
        self.assertEqual([e['id'] for e in valid['Drone60']['events']],[tag])
        self.assertIn('wrong_trial_command',issues[0]['reason'])
        for small in (8192,16384):
            self.assertEqual(command_base('trial',small)%small,0)

    def test_timing_uses_both_ends_and_interval_union(self):
        plans=[dict(tag=1,release_ms=0,adopt_ms=20,on_time=True),
               dict(tag=2,release_ms=60,adopt_ms=None,on_time=False,outcome='late_before_dpu'),
               dict(tag=3,release_ms=120,adopt_ms=145,on_time=True)]
        for r in plans:
            r.update(ready_ms=r['release_ms']+3,dpu_start_ms=r['release_ms']+4)
        self.assertEqual(statuses(plans,0,300)['max_gap_ms'],155)
        self.assertEqual(statuses(plans,0,300)['first_miss_tag'],2)
        self.assertEqual(peak100([(0,30*MS),(25*MS,70*MS),(95*MS,120*MS)]),75000)


if __name__=='__main__':
    unittest.main()
