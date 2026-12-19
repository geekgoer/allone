"""Freeze the 60-aircraft model-19 continuity experiment from the prior tables."""
import argparse
from pathlib import Path
from shutil import copyfile

from .frozen_schedule import open_schedule
from .fullroute_plan import write_json
from .gate3_timing import freeze
from .gate_rescue19 import PLUGIN
from .local53_fleet_plan import model_hashes
from .run_fullroute import read
from .run_single_period_contrast import digest


ROOT = Path('controller_architecture_study/results')
OLD = ROOT/'central_local53_fleet_20261218_001'
DEFAULT = ROOT/'central_60_continuity_20261219_001'
ORDER = {4:'EO LD LP ED EP LO',5:'LD ED EO LO LP EP',6:'ED LO LD EP EO LP',
         7:'LO EP ED LP LD EO',8:'EP LP LO EO ED LD'}


def make(out):
    old = read(OLD/'analysis/fleet_freeze.json')['rows']
    sources = {(r['block'],r['arm']):r for r in old if r['n']==60}
    binary = out/'runtime/fleet_board/arm_resources/ps_central_admission'
    profile = OLD/'runtime/seven_profile.json'
    elfs = model_hashes()
    assert PLUGIN.is_file()
    for stage, trials in (
        ('technical',[(5,'LD'),(4,'LP')]),
        ('formal',[(block,arm) for block,order in ORDER.items() for arm in order.split()]),
    ):
        manifest = []
        for number,(block,arm) in enumerate(trials,1):
            src = sources[block,arm[0]]
            original = OLD/f'fleet_{src["slot"]:02d}'
            old_freeze = original/'gate3_freeze.json'
            assert digest(old_freeze)==src['sha256']
            _,rows = open_schedule(old_freeze)
            row = next(rows)
            assert row['n']==60 and row['arm']==arm[0] and row['strict_admission']['feasible']
            assert row['case']['api_budget_us']==22140000 and all(j['model']==19 and not j['optional'] for j in row['jobs'])
            row['case']['fleet60_continuity']=arm[1]
            row.update(id=f'{stage}_{number:02d}_{arm}',order=number,arm=arm,batch=stage)
            folder=out/stage/f'slot_{number:02d}'
            freeze(folder,[row],stage,0,profile_path=profile,binary_sha256=digest(binary),
                   model_elf_sha256=elfs,plugin_sha256=digest(PLUGIN),prior_table_sha256=digest(old_freeze),
                   policy_header_sha256=digest(Path(__file__).with_name('continuity_dispatch.hpp')))
            copyfile(original/'sim_model16.json',folder/'sim_model16.json')
            _,frozen_rows=open_schedule(folder/'gate3_freeze.json')
            r=next(frozen_rows)
            assert r==row and r['admission']['feasible']
            manifest.append(dict(slot=number,id=row['id'],block=block,arm=arm,condition=row['condition'],
                                 n=60,planned=len(row['jobs']),previous=src['slot'],
                                 sha256=digest(folder/'gate3_freeze.json')))
        if stage=='formal':
            assert sum(r['planned'] for r in manifest)==402606
            for schedule in 'EL':
                for mode in 'ODP':
                    group=[r for r in manifest if r['arm']==schedule+mode]
                    assert len(group)==5 and sum(r['planned'] for r in group)==(67095 if schedule=='E' else 67107)
        write_json(out/f'analysis/continuity-{stage}_freeze.json',dict(rows=manifest,binary_sha256=digest(binary)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    make(p.parse_args().out)
