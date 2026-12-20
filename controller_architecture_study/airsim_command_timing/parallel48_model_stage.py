"""Three same-aircraft rotations of each of the first three frozen 20261219 conditions."""
import argparse
from copy import deepcopy
from pathlib import Path
from shutil import copyfile

from .base19_trials import freeze_campaign
from .frozen_schedule import open_schedule
from .fullroute_plan import write_json
from .model_segment_trials import DEFAULT as PRIOR, releases
from .run_single_period_contrast import digest

DEFAULT = PRIOR.parent / 'central_48_parallel_20261219_001/model'
SOURCE = PRIOR / 'model-holdout/gate3_freeze.json'
STAGE = 'model-development'
ROLES = ('once19', 'once22', 'twice19')


def stage_rows(source=SOURCE):
    _, frozen = open_schedule(source)
    conditions = {r['block']: r for r in frozen if r['block'] in (1, 2, 3)}
    if set(conditions) != {1, 2, 3}:
        raise ValueError('missing original frozen conditions')
    # Each condition gets a different cyclic start, while the execution
    # order follows a Latin square across the three condition blocks.
    for round_index in range(3):
        for index in range(3):
            block = (round_index + index) % 3 + 1
            rotation = (round_index + block - 1) % 3
            row = deepcopy(conditions[block])
            roles = ROLES[rotation:] + ROLES[:rotation]
            case = row['case']
            anchor = row['anchor']
            row.update(id=f'model-rotation_{block:02d}_{rotation+1}', batch=STAGE,
                       order=3*round_index+index+1, rotation=rotation+1,
                       source_trial=row['id'], roles=dict(zip(case['vehicles'], roles)))
            row.pop('admission', None)
            row['jobs'] = releases(case, case['initial_phase_ms'],
                                   {(roles.index('once22'), anchor): 22},
                                   [(roles.index('twice19'), anchor+53)])
            yield row


def freeze(out, profile, binary, source=SOURCE):
    """Freeze under out/model-development using the parent agent's verified artifacts."""
    target = out / STAGE
    rows = list(stage_rows(source))
    freeze_campaign(target, rows, STAGE, profile, binary,
                    planner_sha256=digest(Path(__file__)), rotation_source_sha256=digest(source))
    _, existing = open_schedule(target/'gate3_freeze.json')
    for actual, expected in zip(existing, rows, strict=True):
        if any(actual[k] != expected[k] for k in ('id', 'case', 'jobs', 'wind', 'roles')):
            raise ValueError('existing rotation freeze differs')
    runtime = target/'runtime'
    (runtime/'arm_resources').mkdir(parents=True, exist_ok=True)
    deployed=runtime/'arm_resources/ps_central_admission'
    if binary.resolve()!=deployed.resolve():
        copyfile(binary,deployed)
    for name in ('board_binary.txt', 'goldens_board.json'):
        witness = binary.parent.parent/name
        if witness.is_file() and witness.resolve()!=(runtime/name).resolve():
            copyfile(witness, runtime/name)
    write_json(target/'schedule_summary.json', [{k:v for k,v in r.items()
               if k not in ('case', 'jobs', 'admission')} | {'planned':len(r['jobs'])} for r in rows])
    return target


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=DEFAULT)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--binary', type=Path, required=True)
    a = p.parse_args()
    print(freeze(a.out, a.profile, a.binary))
