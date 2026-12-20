import tempfile
import unittest
import subprocess
import shutil
from pathlib import Path
from . import parallel48_segment_analysis as a
from . import parallel48_segment_patch as p
from .parallel48_segment_trace import decode

class SegmentTest(unittest.TestCase):
    def test_arrival_and_phase(self):
        self.assertEqual(a.arrival(10,10,20),"already_ready")
        self.assertEqual(a.arrival(20,10,20),"during_api")
        self.assertEqual(a.arrival(21,10,20),"after_api")
        self.assertEqual(a.phase_probability(750),.25)
        self.assertTrue(a.take_crossing(750,2500))
        self.assertFalse(a.take_crossing(750,147))
    def test_wait_and_yield(self):
        self.assertIn("yield",a.option(1000,2400,1500,900,1300))
        self.assertNotIn("yield",a.option(0,2400,1500,900,1300))
        self.assertNotIn("oracle_capped_wait",a.option(1400,2400,1500,900,1300))
        self.assertEqual(a.bounded_wait(1300,2400,1300,800),(3600,4980))
        self.assertEqual(a.bounded_wait(900,2400,1300,None),(2400,3780))
    def test_suffix_third_aircraft(self):
        def job(tag,ready,due):
            return dict(tag=tag,visible_ns=ready*1000,cutoff_ns=(due+6000)*1000,
                        sample_server_ns=0,release_ns=0,model=19)
        jobs=[job(1,100,1050),job(2,100,700),job(3,100,1600)]
        self.assertEqual(a.replay(jobs,100,{19:400},0,{}),{2:200,1:150,3:300})
        self.assertLess(a.replay(jobs,400,{19:400},0,{})[2],0)
        self.assertIsNone(a.replay([dict(jobs[0],visible_ns=None)],0,{19:400},0,{}))
    def test_trace_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"trace.csv"
            fields="frame,wall_ns,body,sensor,id,previous,sample_ns,expires_ns,stage,rotor,v0,v1,v2,v3,v4,v5,v6,v7"
            rows=[]
            def event(frame,stage,sensor=0,ident=0,values=()):
                rows.append(",".join(map(str,[frame,frame*100,1,sensor,ident,0,frame*100,9999,stage,0,
                    *(tuple(values)+(0,)*(8-len(values)))])))
            event(1,"take_remove",2,100);event(1,"goal_written",2,100);event(1,"adopt",2,100)
            event(1,"sample",2,100);event(1,"rotor_input",values=(.5,))
            for frame in (2,3,4):
                event(frame,"rotor_wrench");event(frame,"rotor_filter",values=(.5,.1,.2,.1))
                event(frame,"integration",values=(.003,))
            path.write_text("origin_ns,1,lost,0\n"+fields+"\n"+"\n".join(rows))
            cmd=decode(path,{"2":"Drone1"})["commands"][0]
            self.assertEqual(cmd["first_filter_read_frame"],2)
            self.assertEqual(cmd["first_cache_frame"],3)
            self.assertEqual(cmd["first_integration_frame"],4)
    def test_frozen_source_patch(self):
        self.assertEqual(p.sha(p.SOURCE/p.DLL),p.EXPECTED_DLL)
        self.assertEqual(p.patch(p.SOURCE,p.changes(p.SOURCE)),Path(p.__file__).with_suffix(".patch").read_text())
    @unittest.skipUnless(shutil.which("g++"),"no local C++ compiler")
    def test_cpp_trace_header(self):
        # Small isolated header compilation; not a UE or AirLib build.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            header=root/"trace.hpp"
            header.write_text(p.changes(p.SOURCE)[p.HEADER])
            cpp=root/"main.cpp"
            cpp.write_text('#include "trace.hpp"\n#include <cassert>\nint main(){using namespace parallel48_trace; begin(42); step(3); delay(9,2); assert(defer(9)&&defer(9)&&!defer(9)); add("sample"); auto s=finish(); assert(s.find("origin_ns,42,lost,0")!=std::string::npos);}')
            exe=root/"test.exe"
            try:
                subprocess.run([shutil.which("g++"),"-std=c++14","-I",str(p.SOURCE/p.INC),str(cpp),"-o",str(exe)],check=True)
            except OSError as exc:
                self.skipTest(f"local compiler could not start: {exc}")
            subprocess.run([str(exe)],check=True)

if __name__=="__main__": unittest.main()
