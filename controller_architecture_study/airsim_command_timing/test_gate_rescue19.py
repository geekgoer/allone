"""Regression checks for the frozen Gate 3 intervention and receipt rules."""
import unittest
from copy import deepcopy
from pathlib import Path

from .admission_trial_identity import dense_trial_fixture, failed_trial_fixture
from .gate_rescue19 import ANCHOR, MODELS, anchor, command_valid, geometry, lane, read, screen_rows, spatial_sample
from .route_gust_audit import wind_evidence

OUT=Path('controller_architecture_study/results/central_gate_rescue19_20261218_001')


class RescueTests(unittest.TestCase):
    def test_geometry(self):
        c,i=anchor()
        self.assertAlmostEqual(geometry(c,read(ANCHOR/'gates.json'),[i])[0]['opening_m'],1.62,delta=.0002)
        wrong=deepcopy(c); wrong['layouts'][i]['segments'][0]['coefficients'][1][2]+=4
        with self.assertRaises(AssertionError):
            geometry(wrong,read(ANCHOR/'gates.json'),[i])

    def test_schedule(self):
        profile=read(OUT/'runtime/seven_profile.json')
        trials=screen_rows(profile)
        self.assertEqual(len(trials),14)
        self.assertEqual({j['model'] for r in trials for j in r['jobs']},set(MODELS))
        for phi,expected in [(23,(8503,10093)),(77,(8451,10041))]:
            base,a,b=lane('A',phi,22140); self.assertEqual((a,b),expected)
            fast,*_=lane('B53',phi,22140)
            self.assertEqual(len(fast)-len(base),15)
            self.assertEqual([(t,p,m) for t,p,m in fast if not a<=t<b],
                             [(t,p,m) for t,p,m in base if not a<=t<b])
            for m in MODELS:
                items,*_=lane(f'M{m}',phi,22140)
                self.assertEqual([t for t,p,m in items],[t for t,p,m in base])
            for action in ('B57','B60','B90','B24/53','F53','F57','F60','F90','Equal'):
                items,*_=lane(action,phi,22140)
                for (t,p,m),(u,_,_) in zip(items,items[1:]):
                    self.assertEqual(u-t,p)
                    self.assertGreaterEqual(p,53)
                    if action.startswith('B'): self.assertLessEqual(p,106)
                if action.startswith('B'): self.assertIn((b,106,19),items)
            for action in ('F53','F57','F60','F90','Equal'):
                items,*_=lane(action,phi,22140)
                self.assertLess(items[0][0],106)
                self.assertIn(a,[t for t,p,m in items])
        # Every role is represented equally by physical aircraft number.
        dev=trials[2:]
        for v in ('Drone1','Drone2','Drone3'):
            self.assertEqual(sum(r['roles'][v]=='A' for r in dev),4)
            self.assertEqual(sum(r['roles'][v].startswith('M') for r in dev),4)

    def test_receipts(self):
        j=dict(status='adopted',model=19,inferred_model=19,sample_server_ns=60,
               sample_adopted_id=2,adoption_upper_ns=53_000_000,saturated_input_channels=[],
               ready_ns=1,dpu_start_ns=2,dpu_done_ns=3,command_send_ns=4,raw237=[0.]*237)
        e=dict(previous=2,adopted_ns=36_000_060)
        self.assertTrue(command_valid(j,e,59,2,53_000_000))
        self.assertFalse(command_valid(j,e,59,2,52_999_999))
        self.assertFalse(command_valid(j,{},59,2,53_000_000))
        self.assertFalse(command_valid(j,e,60,2,53_000_000))
        self.assertFalse(command_valid(j,dict(previous=1),59,2,53_000_000))
        self.assertFalse(command_valid(dict(j,inferred_model=24),e,59,2,53_000_000))
        self.assertFalse(command_valid(j,dict(e,adopted_ns=36_000_061),59,2,53_000_000))
        self.assertFalse(command_valid(dict(j,dpu_done_ns=5),e,59,2,53_000_000))
        self.assertFalse(command_valid(dict(j,saturated_input_channels=[1]),e,59,2,53_000_000))
        failed_trial_fixture()
        dense_trial_fixture()

    def test_wind_and_spatial(self):
        p=OUT/'slot_01/rescue_01'; w=read(p/'wind.json')
        o=read(p/'start_clock.json')['release_origin_ns']
        tracks=read(p/'tracks.json')
        spec=dict(wind=w['schedule'])
        self.assertTrue(wind_evidence(w,tracks,o,spec,30)['valid'])
        broken=deepcopy(w); broken['rpc']=[r for r in broken['rpc'] if not r.get('cleanup')]
        self.assertFalse(wind_evidence(broken,tracks,o,spec,30)['valid'])
        a=dict(along_m=-2.,t_ms=100.,right_m=.1,right_mps=.2,roll_deg=1.,tag=1,adopted_ms=80.,roll_command=.1)
        b=dict(a,along_m=-1.,t_ms=140.,right_m=.2,tag=2,adopted_ms=135.)
        sample=spatial_sample([a,b],-1.5)
        self.assertAlmostEqual(sample['right_m'],.15)
        self.assertEqual(sample['tag'],1)
        self.assertFalse(spatial_sample([a,dict(b,t_ms=151.)],-1.5))
        self.assertFalse(spatial_sample([a,b],-.5))


if __name__=='__main__': unittest.main()
