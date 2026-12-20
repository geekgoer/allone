"""Prepare a private thirteen-model PS build without changing the flight mainline."""
import argparse
import csv
from math import ceil
from pathlib import Path
import shutil
import tarfile

import numpy as np

from .prepare import ALL, NEW, OLD, RESULTS, TIER, TRAIN, read, sha, write


OUT = RESULTS/'central_tier3_switch_pilot_20261220_001'
ACCEPT = RESULTS/'central_tier3_acceptance_20261220_001'
SRC = RESULTS.parent/'airsim_command_timing'
WIRE = 'c94debe234b53a47'


def replace(path, old, new):
    data = path.read_text(encoding='utf-8')
    if data.count(old) != 1:
        raise ValueError((path.name, old))
    path.write_bytes(data.replace(old, new).encode())


def prepare(out):
    r = out/'runtime'
    r.mkdir(parents=True, exist_ok=True)
    s = r/'source'; s.mkdir()
    for f in SRC.iterdir():
        if f.suffix in ('.hpp', '.cpp') or f.name == 'build_ps_central_admission.sh':
            (s/f.name).write_bytes(f.read_bytes().replace(b'\r\n',b'\n'))
    shutil.copytree(SRC/'seven_segment',s/'seven_segment')
    replace(s/'build_ps_central_admission.sh', '-eq 7','-eq 13')
    replace(s/'resource_pipeline.hpp','std::array<bool,25> allowed{};', 'std::array<bool,31> allowed{};')
    replace(s/'resource_pipeline.hpp','count==7 && allowed[16]',
            'count==13 && allowed[25] && allowed[26] && allowed[27] && allowed[28] && allowed[29] && allowed[30] && allowed[16]')
    replace(s/'resource_pipeline.hpp','identity.at("wire_tag_hex")=="6d2e8616f7f8bc1c"',
            f'identity.at("wire_tag_hex")=="{WIRE}"')
    replace(s/'resource_pipeline.hpp','    require(!fleet48_trial ||',
            '    require(fleet48=="fixed" && layouts.size()==3 && !window_guard && !recovery_admit && !time_joint_order,\n'
            '            "private whole-network three-aircraft pilot only");\n    require(!fleet48_trial ||')
    cpp = s/'ps_central_admission.cpp'
    replace(cpp,'constexpr auto resident_wire_tag="6d2e8616f7f8bc1c";',f'constexpr auto resident_wire_tag="{WIRE}";')
    replace(cpp,'identity.at("models").size()==7 && identity.at("wire_tag_hex")=="6d2e8616f7f8bc1c"',
            f'identity.at("models").size()==13 && identity.at("wire_tag_hex")=="{WIRE}"')
    replace(cpp,'        std::cout << "{\\"ready\\":true}" << std::endl;', '''        require(joint18_mode,"private pilot requires pipeline");
        const std::string spec_path=argv[3];
        const auto slash=spec_path.find_last_of('/');
        require(slash!=std::string::npos,"private pilot requires absolute configuration path");
        const auto warmup_directory=spec_path.substr(0,slash)+"/warmups/";
        for (const auto& model:dpu.identity().at("models").get<std::vector<Json>>()) {
            std::ifstream warm(warmup_directory+model.at("model").get<std::string>()+".txt");
            require(bool(warm),"missing warm-up inputs");
            for (int n=0;n<32;++n) {
                psdpu::Input vector;
                for (auto& x:vector) require(bool(warm>>x),"invalid warm-up input");
                require(dpu.infer(model.at("id"),vector).status==0,"warm-up inference failed");
            }
        }
        std::cout << "{\\"ready\\":true}" << std::endl;''')
    board = r/'board'; board.mkdir()
    payload = ACCEPT/'payload'
    names = (payload/'kernel_files.txt').read_text().splitlines()
    expected = {line.split('  ',1)[1]:line.split('  ',1)[0] for line in (payload/'files.sha256').read_text().splitlines()}
    files = ['pool237_runner.cc','pool237_config.h','kernel_files.txt',*names]
    for f in files:
        assert sha(payload/f)==expected[f],f
        (board/f).parent.mkdir(parents=True,exist_ok=True)
        (board/f).write_bytes((payload/f).read_bytes())
    (r/'golden').mkdir(); (r/'warmups').mkdir()
    frozen = np.load(TRAIN/'validation.npz')
    for m in ALL:
        name = 'main18_plain_mlp_h6_w1024_seed0' if m==16 else f'train_{m}'
        if m in NEW:
            g = np.load(TIER/f'handoff/id{m}/ubuntu/verified/goldens.npz')
            x,y = g['X_raw'],g['U_physical']
        else:
            g = np.load(OLD/f'golden/fixed_{m}.npz')
            norm = read(TRAIN/'normalization.json')
            u = norm['U'] if 'U' in norm else None
            if u is None:
                # Match the exact decoder used by the earlier acceptance.
                ymean,ystd = norm['u_mean'],norm['u_std']
            else:
                ymean,ystd = u['mean'],u['std']
            indices=np.linspace(0,len(frozen['X'])-1,32,dtype=int)
            x,y=frozen['X'][indices],g['pred'][indices]*np.asarray(ystd,np.float32)+np.asarray(ymean,np.float32)
        assert x.shape==(32,237) and y.shape==(32,4)
        np.savetxt(r/'warmups'/f'{name}.txt',x,fmt='%.9g')
        np.savetxt(r/'golden'/f'{name}.txt',np.c_[x,y,np.zeros((32,4))],fmt='%.9g')
    with (ACCEPT/'timing.csv').open(encoding='utf-8-sig') as f:
        timings = {int(row['id']):row for row in csv.DictReader(f)}
    costs = {str(m):dict(api_us=ceil(float(row['mixed_api_p99_us'])),service_us=ceil(float(row['mixed_p99_us'])),
                         median_us=float(row['mixed_p50_us'])) for m,row in timings.items()}
    write(r/'profile.json',dict(allowed_models=list(ALL),seven_models=True,default_model=16,costs=costs))
    write(r/'model_manifest.json',dict(wire_tag=WIRE,models=list(ALL),files={k:sha(board/k) for k in files},
          source={f.name:sha(SRC/f.name) for f in s.iterdir() if f.is_file() and (SRC/f.name).is_file()}))
    with tarfile.open(r/'source.tar','x') as tar:
        for f in ('source','board','warmups','golden'):
            tar.add(r/f,arcname=f)


def goldens(out):
    r=out/'runtime'; measured=read(r/'goldens_board.json')
    assert measured['wire_tag_hex']==WIRE and {m['identity']['id'] for m in measured['models']}==set(ALL)
    n=0; error=0.
    for m in measured['models']:
        i=m['identity']; assert (i['input_scale'],i['output_scale'])==(16.,.0625)
        assert len(m['rows'])==32
        for row in m['rows']:
            assert row['status']==0
            error=max(error,float(np.max(abs(np.array(row['actual'])-row['reference'])))); n+=1
    assert n==416 and error<2.e-6
    write(r/'goldens_check.json',dict(calls=n,max_abs_error=error,wire_tag=WIRE))
    print('goldens',n,'max absolute error',error)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path,nargs='?',default=OUT)
    p.add_argument('--goldens',action='store_true'); a=p.parse_args()
    (goldens if a.goldens else prepare)(a.out)
