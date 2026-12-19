import unittest

from .admission_next2_history import MS, compare, forecast


class Next2Test(unittest.TestCase):
    def setUp(self):
        self.profile=dict(step_ns=2*MS,infer_ns=MS,ready_ns=4*MS,slow_ready_ns=6*MS,margin_ns=[0]*6)
        self.states={'Drone1':(290*MS,100),'Drone2':(108*MS,90)}
        pairs=((1,'Drone1',95,97,108,3,4),(2,'Drone2',96,98,108,0,0),
               (3,'Drone1',205,0,240,4,0),(4,'Drone1',311,0,345,0,0))
        self.jobs=[dict(tag=tag,vehicle=lane,release_ns=release*MS,due=due*MS,
                       study_role='base',b1=b1,b2=b2,misses_since_adoption=0,
                       **({'visible_ready':ready*MS} if ready else {}))
                   for tag,lane,release,ready,due,b1,b2 in pairs]

    def test_same_as_board_fixture(self):
        r=compare(self.jobs,self.states,100*MS,380*MS,2,'promote',self.profile)
        self.assertEqual((r['verdict'],r['donor'],r['b1'],r['b2']),('accepted',1,3,4))
        self.assertEqual((r['b1_end_ns'],r['b2_end_ns']),(216*MS,322*MS))
        self.assertFalse(r['b2_survives_missed_b1'])
        self.jobs[3]['due']=322*MS
        self.assertEqual(compare(self.jobs,self.states,100*MS,380*MS,2,'promote',self.profile)['verdict'],
                         'successor_loss')

    def test_busy_residual_and_slow_input_keep_original_due(self):
        self.jobs[2]['due']=217*MS
        normal=forecast(self.jobs,self.states,100*MS,self.profile,first=2)
        slow=forecast(self.jobs,self.states,100*MS,self.profile,first=2,slow=True)
        self.assertTrue(normal[3][0])
        self.assertEqual(slow[3],(0,217*MS,-MS))
        late=forecast(self.jobs,self.states,102*MS,self.profile,at=100*MS)
        self.assertFalse(late[1][0])

    def test_rejected_opportunity_does_not_consume_slot(self):
        self.jobs[1]['study_role']='inserted'
        self.jobs[1]['due']=110*MS
        self.states['Drone2']=(110*MS,90)
        self.assertEqual(compare(self.jobs,self.states,100*MS,380*MS,2,'insert',self.profile)['verdict'],'accepted')
        self.jobs.append(dict(self.jobs[1],tag=5,vehicle='Drone3',visible_ready=99*MS))
        self.assertEqual(compare(self.jobs,self.states,100*MS,380*MS,5,'insert',self.profile)['verdict'],
                         'cannot_finish')


if __name__=='__main__':
    unittest.main()
