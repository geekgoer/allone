"""Freeze all seven-model inputs from the actual same-aircraft intervention windows."""
import argparse
from pathlib import Path
from hashlib import sha256

import numpy as np

from .model_segment_replay import write_model_batch
from .parallel48_model_stage import DEFAULT, STAGE
from .frozen_schedule import open_schedule
from .run_fullroute import read


def freeze(model_root):
    folder=model_root/STAGE
    _,rows=open_schedule(folder/'gate3_freeze.json')
    batch=model_root/'device_rotation'
    if batch.exists():raise FileExistsError(batch)
    items={}
    for row in rows:
        path=folder/row['id']/'result.json'
        if not path.is_file():continue
        data=read(path)['requests']; tags={j['tag']:j for j in data}
        for j in data:
            if not row['anchor']-106<=j['release_ms']<=row['anchor']+212 or not j.get('raw237'):continue
            x=np.asarray(j['raw237'],dtype='<f4'); key=sha256(x.tobytes()).hexdigest()
            prev=tags.get(j.get('sample_adopted_id'),{})
            age=(j['sample_server_ns']-prev['adopt_server_ns'])/1e6 if prev.get('adopt_server_ns') else None
            items.setdefault(key,dict(source=row['id'],tag=j['tag'],vehicle=j['vehicle'],release_ms=j['release_ms'],hold_age_ms=age,raw=x))
    if not items:raise ValueError('no real rotation inputs')
    return write_model_batch(batch,list(items.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',nargs='?',type=Path,default=DEFAULT)
    print(freeze(p.parse_args().out))
