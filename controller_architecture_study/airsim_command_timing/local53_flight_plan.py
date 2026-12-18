"""Freeze the model 19 route study. All scope and counts are predeclared."""
from pathlib import Path

from .frozen_schedule import open_schedule
from .gate_rescue19 import ANCHOR, OLD, PLUGIN, anchor, geometry, make, read, store
from .fullroute_plan import write_json
from .run_single_period_contrast import digest

PREVIOUS=OLD.parent/'central_gate_rescue19_20261218_001'
SOURCE=PREVIOUS/'slot_03/rescue_03'
PHASES=(23,77,77,23,23,77,10,63,91,38,10,91,77,23,38,91,63,10)
WINDS=(-1,)*10+(0,1)+(-1,)*6
ROLES=(('A','B53','F60'),('B53','F60','A'),('F60','A','B53'),
       ('B53','F60','A'),('F60','A','B53'),('A','B53','F60'),
       ('A','B53','F60'),('B53','F60','A'),('F60','A','B53'),
       ('A','B53','F60'),('F60','A','B53'),('B53','F60','A'),
       ('F82','B53','Equal'),('Equal','F82','B53'),('B53','Equal','F82'))+(
       ('F82','B53','Equal'),('Equal','F82','B53'),('B53','Equal','F82'))


def freeze(out):
    out=out.resolve()
    old=read(SOURCE/'config.json')['case']
    source,i=anchor()
    old_geom=geometry(old,read(SOURCE/'gates.json'))
    geometry(source,read(ANCHOR/'gates.json'),[i])
    assert all(l==source['layouts'][i] for l in old['layouts'])
    assert all(x==source['initial_offsets'][i] for x in old['initial_offsets'])
    calibration=read(out/'runtime/width_calibration.json')
    assert calibration['engine_named_contacts_verified'] and 1.62 in calibration['inner_m']
    assert digest(PLUGIN)==(PREVIOUS/'slot_03/runtime/plugin_hash.txt').read_text().strip().lower()
    game_map=PLUGIN.parents[4]/'Content/FalconEmpty.umap'
    assert game_map.is_file()
    profile=out/'runtime/seven_profile.json'
    board=read(profile)
    manifest=[]
    for n,(phi,wind,roles) in enumerate(zip(PHASES,WINDS,ROLES),1):
        row=make(n,phi,wind,roles,0,board)
        row.update(batch='main' if n<=12 else 'fixed_alternatives',id=f'local53_{n:02d}')
        expected=row['case'].copy()
        for k in ('layouts','bends','gate_times','score_spans_m','initial_offsets','gate_widths','offsets'):
            assert expected[k]==old[k]
        assert row['stagger_ms']==(0,0,0) and {j['model'] for j in row['jobs']}=={19}
        for vehicle,role in row['roles'].items():
            jobs=[j for j in row['jobs'] if j['vehicle']==vehicle]
            times=[j['release_ms'] for j in jobs]
            a,b=row['bounds'][vehicle]
            assert all(t1-t0==j['period_ms'] for j,t0,t1 in zip(jobs,times,times[1:]))
            assert a in times
            if role=='B53':
                ordinary=set(range(phi,22140,106))
                assert ordinary<=set(times) and set(times)-ordinary==set(range(a+53,b,106))
                assert next(j for j in jobs if j['release_ms']==b)['period_ms']==106
            if role=='Equal':
                assert jobs[0]['period_ms']==(100 if phi==38 else 99)
        store(out,row,profile)
        f=out/f'slot_{n:02d}/gate3_freeze.json'
        _,saved_rows=open_schedule(f); saved=next(saved_rows)
        assert saved['case']==row['case'] and saved['jobs']==row['jobs']
        manifest.append(dict(slot=n,phase_ms=phi,wind=wind,roles=row['roles'],planned=len(row['jobs']),
                        slack_us=saved['admission']['min_slack_us'],sha256=digest(f)))
    assert sum(r['planned'] for r in manifest[:12])==9623
    assert sum(r['planned'] for r in manifest[12:])==4303
    assert min(r['slack_us'] for r in manifest)==1935
    write_json(out/'analysis/flight_freeze.json',dict(rows=manifest,source=str(SOURCE),
        source_config_sha256=digest(SOURCE/'config.json'),geometry=old_geom,plugin_sha256=digest(PLUGIN),
        map_path=str(game_map),map_sha256=digest(game_map),profile_sha256=digest(profile),
        strict_position_m=.035,strict_velocity_mps=.18,strict_angle_rad=.09,wind_error_ms=30,cross_run_wind_error_ms=20,
        primary_min_rescues=3,primary_min_rescue_phases=2,primary_min_new_phase_rescues=1))


if __name__=='__main__':
    import sys
    freeze(Path(sys.argv[1]))
