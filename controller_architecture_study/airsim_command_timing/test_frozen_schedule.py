import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .frozen_schedule import open_schedule
from .fullroute_plan import write_json
from .gate3_timing import campaign
from .run_single_period_contrast import digest


class FrozenScheduleTest(unittest.TestCase):
    def test_preserves_metadata_and_order_for_both_newlines(self):
        rows=[dict(id='a',jobs=[dict(t=0)]),dict(id='b',jobs=[dict(t=1),dict(t=2)])]
        original=dict(stage='development',rows=rows,profile_sha256='verified')
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'freeze.json'
            for nl in (b'\n',b'\r\n'):
                with self.subTest(newline=nl):
                    path.write_bytes(json.dumps(original,indent=2).encode().replace(b'\n',nl)+nl)
                    header,decoded=open_schedule(path)
                    self.assertEqual(header,dict(original,rows=[]))
                    self.assertEqual(list(decoded),rows)

    def test_interrupted_json_write_preserves_previous_file(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'record.json'
            write_json(path,{'first':1})
            before=path.read_bytes()
            with self.assertRaises(ValueError):
                write_json(path,{'second':float('nan')})
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual(list(Path(tmp).iterdir()),[path])

    def test_ram_and_commit_are_independent_and_checked_before_registration(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'runtime').mkdir()
            (root/'profile').mkdir()
            profile=root/'profile/profile.json'
            write_json(profile,{})
            row=dict(id='first')
            write_json(root/'gate3_freeze.json',dict(rows=[row],profile_sha256=digest(profile)))
            args=SimpleNamespace(memory_floor_gib=6,commit_floor_gib=4.5,max_new_trials=1)
            gib=2**30
            with patch(f'{campaign.__module__}.fly_row') as fly:
                for physical,commit in ((5,8),(9,4)):
                    with patch(f'{open_schedule.__module__}.windows_memory',return_value=(physical*gib,commit*gib)):
                        with self.assertRaises(MemoryError):
                            campaign(root,args,None,{})
                fly.assert_not_called()
                self.assertFalse((root/'positions').exists())
                with patch(f'{open_schedule.__module__}.windows_memory',return_value=(7*gib,5*gib)):
                    campaign(root,args,None,{})
                fly.assert_called_once_with(root,args,None,{},row)


if __name__=='__main__':
    unittest.main()
