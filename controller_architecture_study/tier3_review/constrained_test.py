import unittest
from dataclasses import replace

from .constrained_flight import frozen_rows,apply_action
from .constrained_policy import decision,commit,calibrate
from .constrained_replay import Job,queue,pressure_tables,calculate


class ConstrainedTests(unittest.TestCase):
    def test_common_timetable_and_permutations(self):
        seq=frozen_rows('develop_fixed')
        self.assertEqual(len(seq),24)
        orders=set()
        for k in range(1,7):
            rows=[r for r in seq if r['block']==k]
            orders.add(tuple(r['arm'] for r in rows if r['arm']!='repeat'))
            lines={r['arm']:{j['release_ms']:j['model'] for j in r['jobs']} for r in rows}
            a,b,h=map(lines.get,('K','M','H'))
            self.assertEqual(a,lines['repeat'])
            self.assertEqual(b,dict(a,**{})|{11050:26})
            self.assertEqual(h,a|{11103:25})
            self.assertEqual(a[11156],25)
        self.assertEqual(len(orders),6)

    def test_edf_visible_not_release_and_single_charging(self):
        jobs=[Job(1,'a',0,300,8000,19,True),Job(2,'b',25,27,9000,25,True),
              Job(3,'c',100,500,4000,26,True)]
        cost={19:1100,25:1250,26:2020}
        result=queue(jobs,0,{'a':0,'b':0,'c':0},cost,70,delivery=0)
        self.assertEqual(result[2]['start'],27)
        self.assertEqual(result[3]['start'],27+1250+70)
        self.assertEqual(result[3]['end']-result[3]['start'],2020)
        self.assertEqual(result[1]['start'],result[3]['end']+70)

    def test_changing_model_only_changes_current_service(self):
        a=Job(4,'a',1000,1300,30000,19,True)
        seq=[a,Job(5,'a',107000,107001,135000,19,True),Job(6,'a',213000,213001,241000,19,True)]
        slots=pressure_tables(seq,4,54000,58000)
        self.assertEqual({n:[j.model for j in z if j.tag==4] for n,z in slots.items()},
                         {'K':[25],'M':[26],'H':[25]})
        self.assertEqual([q.ready for q in slots['H'] if q.tag<0],[58000])
        self.assertEqual([q.model for q in slots['M'] if q.tag==5],[19])
        self.assertGreater(next(q.next_release for q in slots['K'] if q.tag==4),
                           next(q.next_release for q in slots['H'] if q.tag==4))

    def test_old_hold_cannot_be_extended_by_extra(self):
        before={'a':0}
        jobs=[Job(1,'a',228000,230000,254000,25,False),Job(2,'a',250000,252000,285000,25,True)]
        r=queue(jobs,230000,before,{25:1250},50,delivery=0)
        self.assertEqual(r[1]['reason'],'pass')
        self.assertEqual(r[2]['reason'],'old_command_or_input')

    def test_actual_local_fork_and_phase_rescue(self):
        seq=[Job(1,'a',0,0,12000,19,True),Job(2,'b',50000,57700,65200,19,True),
             Job(3,'a',106000,107000,140000,19,True),Job(4,'b',156000,157000,190000,19,True),
             Job(5,'a',212000,213000,245000,19,True),Job(6,'b',262000,263000,295000,19,True)]
        held={'a':-10000,'b':-10000}
        cost={19:1260,25:1300,26:2050}
        _,_,normal=calculate(seq,1,0,0,held,cost,80,4000)
        _,_,shifted=calculate(seq,1,0,0,held,cost,80,4000,delta=59)
        self.assertTrue(normal['M']['ok'])
        self.assertFalse(normal['H']['ok'])
        self.assertEqual(normal['H']['first_issue'][0],2)
        self.assertTrue(shifted['H']['ok'])
        lost=seq[:-1]
        _,_,r=calculate(lost,1,0,0,held,cost,80,4000)
        self.assertEqual(r['H']['reason'],'closure_open')

    def test_online_decision_clamps_to_existing_state_and_resource(self):
        a=dict(version_ok=True,started=False,hold_ok=True,want_H=True,H=False,M=True,M_next2=True,
            resource_only=True,eta_ms=150,m_adopt_bound_ms=15,state_class='shrinking')
        evidence={'shrinking':dict(eligible=True)}
        self.assertEqual(decision(a,evidence,upgrade=True)[0],'M')
        self.assertEqual(decision(dict(a,H=True),evidence,upgrade=True)[0],'H')
        self.assertEqual(decision(dict(a,state_class='other'),evidence,upgrade=True)[0],'K')
        self.assertEqual(decision(dict(a,started=True),evidence,upgrade=True)[0],'K')
        self.assertEqual(decision(dict(a,actual_collision=True),evidence,upgrade=True),
                         decision(dict(a,actual_collision=False),evidence,upgrade=True))
        self.assertEqual(calibrate([])['effects']['M']['all']['eligible'],False)

    def test_commit_revalidates_and_cannot_double_reserve(self):
        key=dict(version=2,calendar_revision=3,entry=('target',8),started=False,expired=False)
        reserved=set()
        self.assertFalse(commit(key,dict(key,version=4),'M',reserved)[0])
        self.assertFalse(commit(key,dict(key,started=True),'M',reserved)[0])
        self.assertTrue(commit(key,key,'M',reserved)[0])
        self.assertFalse(commit(key,key,'H',reserved)[0])


if __name__=='__main__':
    unittest.main()
