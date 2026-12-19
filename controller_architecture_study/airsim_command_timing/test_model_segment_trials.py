from pathlib import Path
import struct
import tempfile
import unittest

from .model_segment_decision import affected_suffix, order_options, phase_crossing_probability
from .model_segment_replay import write_vectors
from .model_segment_trials import estimated_cut, model_rows, segment_rows


class CrossoverTest(unittest.TestCase):
    def test_board_raw237_file_starts_with_record_count(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'board.bin'
            write_vectors(path,[[1.25]*237,[.5]*237])
            raw=path.read_bytes()
            self.assertEqual(len(raw),4+2*237*4)
            self.assertEqual(struct.unpack_from('<Iff',raw),(2,1.25,1.25))
            self.assertEqual(struct.unpack_from('<f',raw,4+237*4),(.5,))

    def test_three_model_arms_restore_original_grid(self):
        rows=list(model_rows('model-development'))
        self.assertEqual(len(rows),6)
        for row in rows:
            a=row['anchor']
            for v,role in row['roles'].items():
                jobs=[j for j in row['jobs'] if j['vehicle']==v]
                window=[j for j in jobs if a<=j['release_ms']<a+106]
                self.assertEqual([j['model'] for j in window],{'once19':[19],'once22':[22],'twice19':[19,19]}[role])
                self.assertEqual(next(j['model'] for j in jobs if j['release_ms']==a+106),19)
                self.assertTrue(all(j['model']==19 for j in jobs if j['release_ms']<a))

    def test_segment_counterfactual_holds_original_limits_and_uses_real_prefix(self):
        arms=order_options(800,4000,3000,2400,1300,1100,1200)
        self.assertFalse(arms['whole']['feasible'])
        self.assertFalse(arms['wait']['feasible'])
        self.assertTrue(arms['yield']['feasible'])
        self.assertNotIn('yield',order_options(0,4000,3000,2400,1300,1100,1200))
        self.assertNotIn('yield',order_options(1400,4000,3000,2400,1300,1100,1200))
        self.assertFalse(order_options(800,4000,2500,2400,1300,1100,1200)['yield']['feasible'])

    def test_two_successors_and_phase_uncertainty(self):
        self.assertEqual(affected_suffix([(3,106,2,111),(4,212,2,214)],0,104),{3:3,4:0})
        self.assertEqual(phase_crossing_probability(700,800),0.)
        self.assertAlmostEqual(phase_crossing_probability(700,100),.2)

    def test_segment_modes_have_identical_routes_releases_and_models(self):
        rows=list(segment_rows('segment-holdout',[(200,1,5),(400,1,4),(600,2,4)]))
        self.assertEqual(len(rows),12)
        for i in (0,4,8):
            same=rows[i:i+4]
            self.assertEqual({r['arm'] for r in same},{'whole','wait','split','yield'})
            self.assertTrue(all(r['jobs']==same[0]['jobs'] and r['wind']==same[0]['wind'] for r in same))
        self.assertGreater(estimated_cut(5)['front_us'],estimated_cut(4)['front_us'])


if __name__=='__main__':
    unittest.main()
