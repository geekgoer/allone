"""Run the ARM calendar and existing ID 11 split kernel benchmark in an isolated directory."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import subprocess


def summarize(out):
    def rows(name):
        with (out/name).open(newline='',encoding='utf-8') as f:
            return list(csv.DictReader(f))
    timings=rows('segment_timings.csv')
    groups=defaultdict(list)
    for r in rows('contention.csv'):
        groups[int(r['offset_us']),r['policy']].append(r)
    def p99(v):
        x=sorted(v)
        n=(len(x)-1)*.99
        i=int(n)
        return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(n-i)
    result=dict(invocations=len(timings),exact=sum(int(x['max_abs_output_lsb'])==0 for x in timings),
        timing_p99_us={k:p99([float(r[k]) for r in timings]) for k in ('whole_us','prefix_us','suffix_us','seq_total_us')},
        extra_p99_us=p99([float(r['seq_total_us'])-float(r['whole_us']) for r in timings]),
        decisions=[dict(offset_us=offset,policy=arm,trials=len(data),both_met=sum(
            float(r['urgent_done_us'])<=float(r['urgent_due_us']) and
            float(r['donor_done_us'])<=float(r['donor_due_us']) for r in data)) for (offset,arm),data in groups.items()])
    (out/'segment_recheck_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


def measure(out):
    build_path=(out/'build_host_path.txt').read_text(encoding='utf-8-sig').strip()
    host=['ssh','-o','BatchMode=yes','vitis-vm']

    def board(script):
        cmd=shlex.join(['ssh','-o','BatchMode=yes','axu3egb',script])
        return subprocess.check_output([*host,cmd])

    active=board('ps').decode()
    if any(x in active for x in ('pool237_runner','ps_central_admission','ps_obligation','ps_onboard','benchmark_segments')):
        raise RuntimeError('board is busy')
    bin_dir='/home/root/route_b_segments_20261122_2w9IOE'
    work=board('mktemp -d /home/root/tcs_joint18_validation_XXXXXX').decode().strip()
    (out/'checks_board_path.txt').write_text(work+'\n',encoding='ascii')
    source=shlex.quote(build_path+'/joint_calendar_test_arm')
    dest=shlex.quote('axu3egb:'+work+'/')
    subprocess.run([*host,f'scp -p -o BatchMode=yes {source} {dest}'],check=True)
    (out/'board_checks_identity.txt').write_bytes(board(f'sha256sum {work}/joint_calendar_test_arm '
        f'{bin_dir}/benchmark_segments_four_policies {bin_dir}/normalized_input_int8.txt'))
    (out/'calendar_arm_tests.log').write_bytes(board(f'{work}/joint_calendar_test_arm'))
    (out/'segment_board_console.log').write_bytes(board(
        f'cd {work} && {bin_dir}/benchmark_segments_four_policies '
        f'{bin_dir}/normalized_input_int8.txt contention.csv > segment_timings.csv 2>segment_stderr.log; '
        'stat=$?; cat segment_stderr.log; exit "$stat"'))
    for name in ('contention.csv','segment_timings.csv','segment_stderr.log'):
        (out/name).write_bytes(board(f'cat {work}/{name}'))
    summarize(out)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--replay',action='store_true')
    args=p.parse_args()
    (summarize if args.replay else measure)(args.out)
