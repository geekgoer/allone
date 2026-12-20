import unittest

from .parallel48_audit import feedback_choice, peak
from .parallel48_fleet import ROOT, FORMAL, scene, route_rows, stage_rows, uniform
from .local53_fleet_plan import demand, fleet_scene


class Fleet48Test(unittest.TestCase):
    def test_legacy_counts_and_exact_feedback_base(self):
        def old(arm,p):
            c,shifts=fleet_scene(48,0,p)
            c['phase_rotation']=0
            return demand(c,shifts,arm)[0]
        self.assertEqual(len(old('A',106)),10026)
        self.assertEqual(len(old('E',99)),10735)
        self.assertEqual(len(old('L',106)),10738)
        for spec in FORMAL:
            c,shifts,_=scene(48,spec)
            a,_=route_rows(c,shifts,False)
            b,_=route_rows(c,shifts,True)
            def base(jobs):return {(j['vehicle'],j['release_ms']) for j in jobs if j['study_role']=='base'}
            base_jobs=base(b)
            self.assertEqual(base(a),base_jobs)
            self.assertEqual(sum('feedback_edge' in j for j in b),4*48)
            for j in b:
                if j['study_role']=='inserted':
                    v,t=j['vehicle'],j['release_ms']
                    self.assertIn((v,t-53),base_jobs);self.assertIn((v,t+53),base_jobs)

    def test_same_frozen_initial_condition_and_different_decisions(self):
        grid=uniform(48,19,99)
        rows=stage_rows(ROOT,'formal',dict(main=grid,equal=grid))
        self.assertEqual(len(rows),24)
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual({'A','C'},{a['arm'],b['arm']})
            self.assertEqual(a['wind'],b['wind'])
            for key in ('layouts','gate_times','initial_offsets','lane_sources','gate_widths'):
                self.assertEqual(a['case'][key],b['case'][key])
        self.assertFalse(feedback_choice(0,True,.86,1.2,0,.01,.02,.53,False))
        self.assertTrue(feedback_choice(0,True,.86,1.2,0,.08,.4,.53,False))
        self.assertTrue(feedback_choice(0,True,.86,1.2,0,-.08,-.4,.53,False))
        self.assertTrue(feedback_choice(2,False,0,0,0,0,0,.53,False))

    def test_exact_busy_interval_union(self):
        self.assertEqual(peak([(0,10_000_000),(6_000_000,13_000_000),(25_000_000,40_000_000)],33),21000)


if __name__=='__main__': unittest.main()
