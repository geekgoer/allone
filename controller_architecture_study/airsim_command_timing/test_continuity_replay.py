import unittest

from .continuity_replay import Job, MS, choose, timeline
from .continuity_audit import long_gap


class ContinuityReplayTest(unittest.TestCase):
    def test_equal_cutoff_and_expired(self):
        queue=[Job(2,1,99*MS,0,0,0),Job(1,1,99*MS,0,0,0),
               Job(3,0,90*MS+7_355_000,0,0,0)]
        self.assertEqual(choose(queue,90*MS,'D')[:2],(1,1))

    def test_last_opportunity_and_protected_peer(self):
        first=Job(1,1,98*MS,250*MS,190*MS,0)
        urgent=Job(2,2,98_500_000,170*MS,180*MS,1)
        self.assertEqual(choose([first,urgent],90*MS,'P'),(2,1,2,1,1))
        risky=Job(1,1,98*MS,170*MS,180*MS,1)
        self.assertEqual(choose([risky,urgent],90*MS,'P'),(1,1,2,0,2))

    def test_version_confirmed_only_if_visible(self):
        previous=dict(vehicle='Drone1',tag=1,release_ns=0,receipt_ns=90*MS)
        next_job=dict(vehicle='Drone1',tag=2,release_ns=80*MS,visible_ns=85*MS,
                      ready_ns=84*MS,cutoff_ns=120*MS,sample_adopted_id=1)
        jobs,_=timeline([previous,next_job],{1:50*MS},0,MS)
        self.assertEqual(jobs[2].hold,0)
        next_job['visible_ns']=95*MS
        jobs,_=timeline([previous,next_job],{1:50*MS},0,MS)
        self.assertEqual((jobs[2].hold,jobs[2].misses),(299*MS,0))

    def test_late_adoption_is_not_absence(self):
        commands=[dict(adopt_ms='20',on_time='True'),dict(adopt_ms='220',on_time='False'),
                  dict(adopt_ms='410',on_time='True')]
        self.assertEqual(long_gap(commands,500)['gap_max_ms'],390)
        self.assertEqual(long_gap(commands,500,False)['gap_max_ms'],200)


if __name__=='__main__':
    unittest.main()
