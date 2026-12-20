import unittest

from .pilot_flight import ARMS, OPENING, rows
from .pilot_shadow import edf


class PilotTables(unittest.TestCase):
    def test_same_aircraft_crossover_and_base_grid(self):
        for name,count in (('technical',3),('model',9),('timing',12)):
            plan=list(rows(name)); self.assertEqual(len(plan),count)
            for i in range(0,count,3):
                chunk=plan[i:i+3]; ref=chunk[0]
                for v in ref['roles']:
                    self.assertEqual({r['roles'][v] for r in chunk},set(ARMS[name]))
                    def slots(r,base=False):
                        return [(j['release_ms'],j['model']) for j in r['jobs'] if j['vehicle']==v and
                                (not base or j['study_role']=='base')]
                    base=[t for t,_ in slots(ref,True)]
                    for r in chunk:
                        c=r['case']; ix=c['vehicles'].index(v); g=round(1000*c['gate_times'][ix][2])
                        self.assertAlmostEqual(c['gate_widths'][v]['3']-c['bar_m'],OPENING)
                        self.assertEqual(r['wind'],ref['wind']); self.assertEqual(c['initial_phase_ms'],ref['case']['initial_phase_ms'])
                        self.assertEqual([t for t,_ in slots(r,True)],base)
                        if name=='model':
                            self.assertEqual([t for t,_ in slots(r)],[t for t,_ in slots(ref)])
                            self.assertTrue(all(m==25 for t,m in slots(r) if not 0<g-t<=500))
                        if name=='timing':
                            t=r['anchors'][v]
                            self.assertTrue((300<g-t<=400) if r['lead_ms']==355 else (100<g-t<=200))
                            self.assertEqual({q for q,_ in slots(r)}-set(base),{t+53} if r['roles'][v]=='twice25' else set())
                            self.assertIn((t+106,25),slots(r))

    def test_edf_dispatch_respects_readiness_and_busy_time(self):
        start,end=edf([(1,11,1,4),(2,5,2,2),(3,8,3,3)],4)
        self.assertEqual(list(start.items()),[(2,4),(3,6),(1,9)])
        self.assertEqual(end,{2:6,3:9,1:13})


if __name__=='__main__':unittest.main()
