import unittest
from collections import Counter

import numpy as np

from .parallel48_model_stage import stage_rows, ROLES, SOURCE
from .parallel48_model_audit import pair_observations, observation, inspect
from .parallel48_model_diagnostic import input_quantize, old_inputs
from .frozen_schedule import open_schedule
from .base19_trials import compact
from .run_fullroute import read
from .parallel48_model_stage import PRIOR


class RotationTests(unittest.TestCase):
    def test_exact_frozen_conditions_and_roles(self):
        rows=list(stage_rows()); original={r['block']:r for r in open_schedule(SOURCE)[1]}
        self.assertEqual(len(rows),9)
        self.assertEqual([r['order'] for r in rows],list(range(1,10)))
        for block in (1,2,3):
            cohort=[r for r in rows if r['block']==block]
            old=original[block]
            for r in cohort:
                for k in ('case','wind','bounds','anchor','phase_ms'):
                    self.assertEqual(r[k],old[k])
                self.assertEqual(Counter(j['model'] for j in r['jobs']),Counter({19:627,22:1}))
                for v,role in r['roles'].items():
                    jobs=[j for j in r['jobs'] if j['vehicle']==v]; t=r['anchor']
                    slots={j['release_ms']:j['model'] for j in jobs}
                    self.assertEqual(slots[t],22 if role=='once22' else 19)
                    self.assertEqual(t+53 in slots,role=='twice19')
                    self.assertEqual((slots[t+106],slots[t+212]),(19,19))
                    self.assertEqual([j['release_ms'] for j in jobs if j['study_role']=='base'],
                                     list(range(r['phase_ms'],r['case']['duration_ms'],106)))
            for v in old['case']['vehicles']:
                self.assertEqual({r['roles'][v] for r in cohort},set(ROLES))

    def test_old_profile_admission(self):
        profile=read(PRIOR/'runtime/seven_profile.json')
        for row in stage_rows():
            self.assertTrue(compact(row['jobs'],profile)['feasible'],row['id'])

    def test_unknown_pair_is_not_a_success(self):
        a=dict(block=1,aircraft='Drone1',role='once19',trial='a',known=False)
        b=dict(a,role='once22',trial='b',known=True)
        self.assertFalse(pair_observations(a,b)['known'])

    def test_real_historical_audit_fixture(self):
        row=next(open_schedule(SOURCE)[1]); folder=PRIOR/'model-holdout'
        ledger,planes,commands,paths,context=inspect(PRIOR,folder,row,plane_only=True)
        a=observation(row,'Drone1',planes[0],commands,paths,read(folder/row['id']/'result.json'),context,ledger)
        b=dict(a,role='once22')
        pair=pair_observations(a,b)
        self.assertTrue(pair['strict'])
        self.assertEqual(pair['delta_third_cm'],0.)

    def test_dnndk_truncation_and_rejection(self):
        x=np.float32([[.10,-.10,7.99,-8.05],[8,0,0,0],[-129/16,0,0,0]])
        q, valid=input_quantize(x,16)
        np.testing.assert_array_equal(q[0],[.0625,-.0625,127/16,-8])
        np.testing.assert_array_equal(valid,[True,False,False])

    def test_historical_input_counts(self):
        self.assertEqual(len(list(old_inputs('all_models'))),126)
        self.assertEqual(len(list(old_inputs('delayed_models'))),37)


if __name__=='__main__': unittest.main()
