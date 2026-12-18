"""Small invariants in the model 19 launch, mapping, and device score."""
import unittest

from .gate_rescue19 import lane
from .local53_device_audit import classify, demand_witness, gaps
from .local53_device_plan import mapped, naked
from .local53_device_sensitivity import simulate
from .local53_flight_audit import common_state
from .local53_flight_plan import ROLES

class Local53Tests(unittest.TestCase):
    def test_same_inner_sampling_for_half_cycle(self):
        for phi in (10,38):
            first=lane('B53',phi,22140)[0]
            second=lane('B53',phi+53,22140)[0]
            inner=lambda a:[r for r,_,_ in a if 8524<=r<=9987]
            self.assertEqual(inner(first),inner(second))
        self.assertEqual([sum(roles[i]=='A' for roles in ROLES) for i in range(3)],[4,4,4])
        self.assertEqual([sum(roles[i]=='B53' for roles in ROLES) for i in range(3)],[6,6,6])
        self.assertTrue(all('A' not in r for r in ROLES[12:]))

    def test_replay_counts_and_magic_deadline(self):
        for n,peak in ((45,9),(48,8),(60,9)):
            fixed,_=naked(n,'f53')
            stagger,k=naked(n,'stagger')
            overlap,l=naked(n,'overlap')
            self.assertEqual((k,l),(peak,n))
            self.assertGreater(len(fixed),18000)
            self.assertEqual(len(set((t,i) for t,i,_,_ in stagger)),len(stagger))
            self.assertEqual({(t,i) for t,i,_,x in stagger if not x},{(t,i) for t,i,_,x in overlap if not x})
        self.assertEqual(len(naked(60,'stagger')[0]),13423)
        self.assertEqual(len(naked(60,'overlap')[0]),13421)
        out=dict(outcome='completed',end_us=41000)
        self.assertEqual(classify(out,30000),'completed_late')
        self.assertEqual(classify(out,55000),'on_time')

    def test_mapping_invariant(self):
        lanes=[(f'Drone{i}',[(23000,2*i,4000,1000,1),(129000,2*i+1,5000,1200,2)]) for i in range(3)]
        jobs=mapped([(10,0,106,False),(23,0,53,True),(140,3,106,False)],lanes)
        self.assertEqual([j['input'] for j in jobs],[0,0,1])
        self.assertEqual([j['early_template'] for j in jobs],[True,False,False])
        self.assertEqual([j['ready_us'] for j in jobs],[14000,27000,145000])
        self.assertEqual(jobs[0]['device_due_us'],40000)

    def test_gaps_and_boundaries(self):
        statuses=['on_time','completed_late','expired_before_service','on_time']
        rows=[dict(release_us=i*10_000,end_us=5_000+i*10_000,status=s) for i,s in enumerate(statuses)]
        m=gaps(rows,0,40_000)
        self.assertEqual(m['longest_miss_run'],2)
        self.assertEqual(m['first_consecutive_release_us'],10000)
        self.assertEqual(m['longest_no_result_us'],30000)
        m=gaps(rows,10000,30000)
        self.assertTrue(m['no_result'])
        self.assertEqual(m['longest_no_result_us'],20000)
        m=gaps(rows,6000,4000+10000)
        self.assertEqual(m['longest_no_result_us'],8000)

    def test_causal_dispatch(self):
        jobs=[dict(id=i,vehicle=0,priority=i,release_us=0,ready_us=0,device_due_us=30000,
                   logged_due_us=30000) for i in range(1,70)]
        old=simulate(jobs)
        cut=simulate(jobs,guard='30ms_projected')
        self.assertGreater(old['late'],0)
        self.assertEqual(cut['late'],0)
        self.assertEqual(sum(cut[k] for k in ('on_time','late','expired')),69)
        new=[dict(jobs[0],ready_us=30999)]
        self.assertEqual(simulate(new)['late'],1)
        evidence,count=demand_witness(jobs)
        self.assertGreater(evidence['estimated_deficit_us'],0)
        self.assertEqual(len(count),69)

    def test_pre_action_no_future_interpolation(self):
        def row(t,x):
            return dict(host_ns=t,position=[x,0,0],velocity=[0,0,0],quaternion=[1,0,0,0])
        a=[row(100,0),row(200,1),row(300,99)]
        b=[row(100,0),row(200,1),row(300,99)]
        ms,states=common_state({'A':a,'B':b},('A','B'),0,201)
        self.assertEqual(ms,199/1e6)
        self.assertAlmostEqual(states[0]['position'][0],.99)
        self.assertEqual(common_state({'A':a,'B':b},('A','B'),0,100),(None,None))


if __name__=='__main__':unittest.main()
