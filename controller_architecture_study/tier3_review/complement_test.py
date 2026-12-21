import unittest

import numpy as np

from .complement_audit import paired, pos_delta
from .complement_flight import realtime_short
from .complement_offline import mirror_audit
from .complement_plan import MODELS, case, job_grid, short_rows, slots, wind
from .complement_shadow import candidates, choose
from ..airsim_command_timing.control_boundary_plan import STEP, step_index
from ..airsim_command_timing.fullroute_plan import gates, reference
from ..airsim_command_timing.turn_score import spatial_score


class ComplementTests(unittest.TestCase):
    def test_hold_is_a_valid_action_and_stale_cannot_upgrade(self):
        self.assertEqual(choose({'mid':-.1},{'mid'},150)[0],'keep')
        self.assertEqual(choose({'mid':1.1},{'mid'},150,False)[0],'keep')
        self.assertEqual(choose({'mid':1.1},{'mid'},150)[0],'mid')
        prices={str(m):{'service_us':2500,'api_us':2200} for m in (25,26,30)}
        self.assertFalse(candidates(70,prices,106)['extra']['fits'])
        self.assertTrue(candidates(150,prices,106)['extra']['fits'])

    def test_main_and_repeat_count(self):
        cases=short_rows('screen')
        self.assertEqual(len(cases),58)
        self.assertEqual(sum(x['repeat'] for x in cases),10)
        for block in range(1,9):
            z=[x for x in cases if x['block']==block]
            self.assertEqual({int(x['arm']) for x in z if not x['repeat']},set(MODELS))
            common=[tuple((j[0],j[1]) for j in x['jobs'] if j[0]<x['begin']) for x in z]
            self.assertTrue(all(h==common[0] for h in common))
            for r in z:
                self.assertEqual(sum(r['begin']<=j[0]<r['stop'] for j in r['jobs']),12)
                cfg=realtime_short(r)
                self.assertEqual([(j['release_ms'],j['model']) for j in cfg['jobs'][:len(r['jobs'])]],
                                 [tuple(j) for j in r['jobs']])
                self.assertEqual(cfg['case']['duration_ms']-cfg['case']['route_finish_ms'],540)

    def test_timing_slot_protection(self):
        trials=short_rows('timing')
        self.assertEqual(len(trials),16)
        for x in trials:
            ts=dict(x['jobs']); t=x['begin']
            self.assertEqual(ts[t+106],25)
            self.assertEqual(ts[t+212],25)
            self.assertEqual(t+53 in ts,x['arm']=='extra')
            self.assertLessEqual(abs(step_index(t,0)*STEP-t*1e6),STEP/2)
        self.assertEqual(trials[4]['begin']-trials[0]['begin'],212)

    def test_route_controls(self):
        for d in (1,-1):
            c=case('multi',d,22)
            r,b=(job_grid(c,a) for a in ('route','reverse'))
            t,j=(job_grid(c,a) for a in ('period','joint'))
            g=list(gates(c,0))
            self.assertEqual([x.index for x in g],[1,2,3,4])
            self.assertLess(g[1].center[0],g[2].center[0])
            for idx,sign in ((1,d),(2,-d)):
                a,z=c['bends'][0][idx-1]
                self.assertAlmostEqual(reference(c['layouts'][0],(a+z)/2,2)[1],sign*4.4)
                self.assertAlmostEqual(c['gate_widths']['Drone2'][str(idx+1)]-c['bar_m'],1.62)
            self.assertEqual([x['release_ms'] for x in r],[x['release_ms'] for x in b])
            self.assertEqual(sorted(x['model'] for x in r),sorted(x['model'] for x in b))
            self.assertEqual([x['model'] for x in r if x['release_ms'] in slots(c,2)], [30 if d==1 else 28]*12)
            self.assertLessEqual({x['release_ms'] for x in j},{x['release_ms'] for x in t})

    def test_mirror_and_external_wind(self):
        a,b=(case('multi',d,23) for d in (1,-1))
        self.assertEqual(wind(a,1),wind(b,1))
        self.assertTrue(all(v[1]<=0 for _,v in wind(b,-1)))
        self.assertEqual(len(mirror_audit()),6)

    def test_spatial_score_has_two_distinct_bends_and_cm_units(self):
        c=case('multi',1,23)
        layout=c['layouts'][0]
        for bias in (0.,.02):
            track=[dict(host_ns=round(t*1e9),position=(reference(layout,t)+[0,bias,0]).tolist())
                   for t in np.arange(0.,21.,.005)]
            for a,b in c['score_spans_m'][0]:
                r=spatial_score(track,0,layout,a,b)
                self.assertEqual(r['points'],480)
                self.assertAlmostEqual(r['equivalent_cm'],bias*100,places=2)

    def test_pair_does_not_impute_missing(self):
        s=dict(position=[0.,0.,0.],velocity=[1.,0.,0.],quaternion=[1.,0.,0.,0.],raw237=[0.]*237)
        self.assertTrue(pos_delta(s,s)['byte_equal'])
        self.assertIsNone(pos_delta({},s)['pos'])
        item=dict(aircraft='Drone2',block=1,wind=0,direction=1,lead=None,arm='1',aliases=['1'],
            trial='a',before=s,before_start=s,before_frame=1,before_prev=0,physical_grid=True,
            known=True,clean=True,bar_contact=False,max_gap_ms=106,api_us=100,window_api_us=10,
            coverage_to_end=True,min_cm=12,target_cm=13,gate2_cm=14,gate3_cm=15,bend_cm=1)
        missing=dict(item,trial='b',clean=False,coverage_to_end=False,min_cm=0)
        result=paired(item,missing,'screen')
        self.assertIsNone(result['pct_api'])
        self.assertIsNone(result['gate3_cm'])
        self.assertFalse(result['usable'])


if __name__=='__main__':
    unittest.main()
