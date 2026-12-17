import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .frozen_schedule import open_schedule
from .fullroute_plan import write_json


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


if __name__=='__main__':
    unittest.main()
