"""Regression checks for the independent fixed search."""
import unittest
from itertools import permutations

import numpy as np

from .fleet24 import check_calendar
from .parallel48_search import Fixed, Search, configuration, ready_replay


class FixedSearchTest(unittest.TestCase):
    def setUp(self):
        self.case = dict(vehicles=['Drone1','Drone2','Drone3'],lane_sources=[0,1,2],
                         duration_ms=500, bends=[[(.1,.2)]]*3,
                         gate_times=[[0,0,.15,.3]]*3)
        self.profile = dict(costs={'19':dict(api_us=1200,service_us=1300),
                                  '22':dict(api_us=2400,service_us=2420)})
        self.ev=dict(actual_api={19:1200,22:2400},busy_step={19:1380,22:2500},
                     batch_risk={0:.1}, sample_limits={53:28,106:55,180:94},
                     arms={'A':dict(third_contacts=6,n=144),'E':dict(third_contacts=4,n=144)},
                     models={19:dict(n=100,contacts=10)},teacher={19:(1,1),22:(1,.9)})
        self.search=Search(self.case,[0]*3,self.profile,self.ev)

    def test_release_calendar_matches_reference(self):
        for phases in ((0,0,0),(0,10,20),(10,0,3)):
            for models in ((19,19,19),(19,19,22),(22,22,22)):
                a=tuple(Fixed(m,99,p,i) for i,(m,p) in enumerate(zip(models,phases)))
                _,jobs=configuration(self.case,a)
                result=check_calendar(jobs,self.profile,22_140_000)
                self.assertEqual(result['min_slack_us'],self.search.calendar(a)[0])

    def test_lane_remapping(self):
        a=(Fixed(19,99,0,2),Fixed(22,130,7,0),Fixed(19,83,21,1))
        for mapping in permutations(range(3)):
            q,jobs=configuration(dict(self.case,lane_sources=list(mapping)),a)
            self.assertEqual(q['initial_phase_ms'],[a[i].phase for i in mapping])
            first={v:next(j for j in jobs if j['vehicle']==v) for v in q['vehicles']}
            for v,i in zip(q['vehicles'],mapping):
                j=first[v]
                self.assertEqual((j['model'],j['period_ms'],j['release_ms'],j['priority']),tuple(a[i]))
                self.assertFalse(j['optional'])
        with self.assertRaises(ValueError):
            configuration(dict(self.case,lane_sources=[0,0,1]),a)

    def test_real_ready_policies_choose_different_order(self):
        # Blocking first job makes an older and newer job ready together.
        jobs=[dict(vehicle='Drone1',release_ms=0,model=22,priority=2),
              dict(vehicle='Drone2',release_ms=1,model=19,priority=1),
              dict(vehicle='Drone3',release_ms=2,model=19,priority=0)]
        trace={j['vehicle']:(np.array([j['release_ms']*1000]),np.array([0])) for j in jobs}
        edf=ready_replay(jobs,trace,self.ev['busy_step'],'ready_edf')
        fixed=ready_replay(jobs,trace,self.ev['busy_step'],'ready_fixed_priority')
        self.assertEqual(edf['non_edf_selections'],0)
        self.assertEqual(fixed['non_edf_selections'],1)
        self.assertGreater(edf['min_slack_us'],fixed['min_slack_us'])

    def test_budget_and_short_window(self):
        a=self.search.uniform(19,99)
        self.assertEqual(self.search.evaluate(a)['reason'],'feasible')
        self.ev['sample_limits']={53:1,106:2,180:3}
        b=self.search.uniform(19,100)
        self.assertEqual(self.search.evaluate(b)['reason'],'historical_short_window_sampling_limit')


if __name__=='__main__':
    unittest.main()
