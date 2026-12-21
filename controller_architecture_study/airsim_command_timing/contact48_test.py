import unittest

from .contact48_dispatch import current, matched, reserved, risk, later_bases, check_options
from .contact48_audit import paired, aggregate
from .contact48_plan import DESIGN, ORDER
from ..tier3_review.constrained_replay import Job


class Contact48Tests(unittest.TestCase):
    def test_causal_boundary_and_units(self):
        at=9_300_000_000
        self.assertTrue(reserved({'study_role':'inserted'},{},at))
        self.assertFalse(reserved({'feedback_edge':0},{},at))
        x={'fleet48_feedback':{'kept':True,'commit_ns':at}}
        self.assertTrue(reserved({'feedback_edge':0},x,at))
        self.assertFalse(reserved({'feedback_edge':0},x,at-1))
        x['fleet48_feedback']['kept']=False
        self.assertFalse(reserved({'feedback_edge':0},x,at+1))
        self.assertFalse(current({'visible_ns':at+1000},at))
        self.assertFalse(current({'visible_ns':at-1,'dispatch_ns':at-1},at))
        self.assertTrue(current({'visible_ns':at-1},at))
        self.assertFalse(matched({'sample_adopted_id':4},5))

    def test_mirrored_outward(self):
        f=(1.,0.,1.,0.)
        self.assertEqual(risk(f,dict(position=[0.,.18],velocity=[5.,.9]),.285),.2)
        self.assertEqual(risk(f,dict(position=[0.,-.18],velocity=[5.,-.9]),.285),.2)
        self.assertIsNone(risk(f,dict(position=[0.,.18],velocity=[5.,-.9]),.285))

    def test_second_successor_and_existing_midpoint(self):
        proto=dict(vehicle='a',release_ns=0,study_role='base')
        z=[proto,dict(proto,release_ns=53,study_role='inserted'),
           dict(proto,release_ns=106),dict(proto,release_ns=212)]
        self.assertEqual([x['release_ns'] for x in later_bases(z,proto)],[106,212])
        jobs=[Job(1,'a',0,0,10_000,19,True),Job(2,'b',0,0,10_500,19,True),
              Job(3,'a',1000,30_000,50_000,19,True),Job(4,'a',2000,60_000,60_100,19,True),
              Job(5,'b',1000,40_000,56_000,19,True),Job(6,'b',2000,80_000,99_000,19,True)]
        lanes={j.tag:j.lane for j in jobs}
        common={1:[3,4],2:[5,6],3:[],4:[],5:[],6:[]}
        self.assertEqual(check_options(jobs,0,{'a':-100,'b':-100},{19:1250},20,2,lanes,common)[0],
                         'successor_or_new_miss')
        self.assertEqual(check_options(jobs,0,{'a':-100,'b':-100},{19:1250},20,2,lanes,
                         dict(common)|{1:[3]})[0],'open_successor_tail')

    def test_frozen_matrix(self):
        self.assertEqual(sorted(ORDER),list(range(1,17)))
        self.assertEqual(sum(len(q[-1]) for q in DESIGN),44)
        self.assertEqual(sum(q[1]!=0 for q in DESIGN),12)

    def test_unknown_is_not_zero_contacts(self):
        a=dict(id='formal_01_A',arm='A',block=1,condition='wind-',direction=1,state='complete',
               contact=2,unknown=0,api_us=150)
        c=dict(id='formal_02_C',arm='C',block=1,condition='wind-',direction=1,state='failed',unknown=48)
        pairs,_=paired([a,c],[])
        self.assertFalse(pairs[0]['complete'])
        self.assertIsNone(pairs[0]['C_contact'])
        stats=aggregate(pairs)['main/gust']
        self.assertEqual(stats['known_pairs'],0)
        self.assertEqual(stats['sensitivity']['unknown_delta_lower'],-2)
        self.assertEqual(stats['sensitivity']['unknown_delta_upper'],46)


if __name__=='__main__':
    unittest.main()
