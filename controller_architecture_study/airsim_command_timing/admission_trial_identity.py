"""Join each AirSim adoption to one causal, trial-owned PS transmission."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import shlex
import subprocess


def command_base(nonce, span=8192):
    if span not in (8192,16384,32768):
        raise ValueError('invalid trial command span')
    count=(1<<53)//span
    seed=int.from_bytes(sha256(nonce.encode()).digest()[:5], 'big')
    return (1+seed%(count-1) if span==32768 else seed%count)*span


def reconcile(board, journal, trial, origin, base=0):
    if board['trial_id'] != trial or board['server_origin_ns'] != origin:
        raise ValueError('trial or clock origin mismatch')
    low, high = board['clock_offset_ns']
    width = high - low
    if width < 0:
        raise ValueError('inverted clock bracket')
    span=board.get('trial_command_span',8192)
    if (span not in (8192,16384,32768) or (span==32768 and not base) or
            (base and (base%span or base+span>(1<<53)))):
        raise ValueError('invalid trial command namespace')
    by_tag = {j['tag']: j for j in board['requests']}
    expected = defaultdict(set)
    for j in by_tag.values():
        if 'adopt_server_ns' in j:
            expected[j['vehicle']].add(j['tag'])
    kept, issues = {}, []
    for vehicle in sorted(set(journal) | {j['vehicle'] for j in by_tag.values()}):
        evidence = journal.get(vehicle, {})
        seen = Counter(
            e['id'] for e in evidence.get('events', []) if e['accepted'] and e['adopted_ns'])
        events = []
        if evidence.get('vehicle') != vehicle or not evidence.get('enabled'):
            issues.append(dict(vehicle=vehicle, reason='missing_or_wrong_journal'))
            kept[vehicle] = dict(vehicle=vehicle, enabled=False, events=[])
            continue
        for e in evidence.get('events', []):
            if not e['accepted'] or not e['adopted_ns']:
                continue
            wire = e['id']
            tag = wire - base
            r = by_tag.get(tag, {})
            received = e['received_ns'] - origin
            adoption = e['adopted_ns'] - origin
            send = r.get('command_send_ns')
            why = []
            if base and not (0 < tag < span):
                why.append('wrong_trial_command')
            if not r or r['vehicle'] != vehicle:
                why.append('unknown_tag_or_wrong_aircraft')
            if seen[wire] > 1:
                why.append('duplicate_adoption')
            if received < r.get('release_ns', 0) or adoption < r.get('release_ns', 0):
                why.append('before_release')
            if send is None or received < send:
                why.append('no_causal_send')
            if not e['received_ns'] <= e['taken_ns'] <= e['adopted_ns']:
                why.append('receiver_chronology')
            if 'sample_adopted_id' in r and e['previous'] != (
                base + r['sample_adopted_id'] if r['sample_adopted_id'] else 0):
                why.append('previous_version')
            if r.get('receipt_ns') is not None and adoption - width > r['receipt_ns']:
                why.append('receipt_before_adoption')
            if 'adopt_server_ns' in r and r['adopt_server_ns'] != e['adopted_ns']:
                why.append('different_adoption_stamp')
            if why:
                issues.append(dict(vehicle=vehicle, tag=tag, wire_id=wire, received_ns=received,
                                   adoption_ns=adoption, release_ns=r.get('release_ns'),
                                   command_send_ns=send, reason='|'.join(why)))
                continue
            events.append(dict(e, wire_id=wire, id=tag,
                               previous=e['previous']-base if e['previous'] else 0))
            expected[vehicle].discard(tag)
        kept[vehicle] = dict(evidence, events=events)
    issues.extend(dict(vehicle=v, tag=t, reason='ps_adoption_missing_in_aircraft')
                  for v, tags in expected.items() for t in sorted(tags))
    return kept, issues


def isolated_process(args, folder, pid='', cleanup=False):
    """Only the current campaign has access to this binary path."""
    from .run_central_admission import remote_shell
    binary = shlex.quote(args.binary)
    target = (
        'for e in /proc/[0-9]*/exe; do '
        f'if test "$(readlink "$e" 2>/dev/null)" = {binary}; then '
        'p=${e%/exe}; p=${p##*/}; '
    )
    if cleanup and pid.isascii() and pid.isdigit():
        target += f'if test "$p" = {pid}; then kill -TERM "$p"; fi; '
    target += 'fi; done'
    check = (
        'for e in /proc/[0-9]*/exe; do '
        f'if test "$(readlink "$e" 2>/dev/null)" = {binary}; then '
        'echo "active flight at $e"; exit 1; fi; done; echo idle'
    )
    if cleanup:
        check = f'{target}; for a in 1 2 3; do if ( {check} ); then exit 0; fi; sleep 1; done; exit 1'
    with (Path(folder)/'isolation.log').open('a', encoding='utf-8') as log:
        subprocess.run(remote_shell(args, check), stdout=log, stderr=log,
                       check=True, timeout=12)


def failed_trial_fixture():
    now=10_000_000_000
    base=command_base('next')
    previous=command_base('previous')
    request={'tag':1,'vehicle':'Drone1','release_ns':20_000_000,
             'command_send_ns':30_000_000,'sample_adopted_id':0}
    cfg=dict(trial_id='next',server_origin_ns=now,clock_offset_ns=[0,1_250_000],requests=[request])
    def reply(wire,at):
        return dict(id=wire,previous=0,received_ns=now+at,taken_ns=now+at+200,
                    adopted_ns=now+at+400,accepted=True)
    stale=reply(previous+1,10_000_000)
    genuine=reply(base+1,31_000_000)
    journal={'Drone1':dict(vehicle='Drone1',enabled=True,events=[stale,genuine])}
    kept,errors=reconcile(cfg,journal,'next',now,base)
    assert [x['id'] for x in kept['Drone1']['events']]==[1]
    assert errors[0]['reason']=='wrong_trial_command|unknown_tag_or_wrong_aircraft|no_causal_send'
    journal['Drone1']['events']=[reply(base+1,5_000_000)]
    kept,errors=reconcile(cfg,journal,'next',now,base)
    assert not kept['Drone1']['events'] and errors[0]['reason']=='before_release|no_causal_send'
    journal['Drone1']['events']=[genuine,genuine]
    kept,errors=reconcile(cfg,journal,'next',now,base)
    assert not kept['Drone1']['events'] and all(e['reason']=='duplicate_adoption' for e in errors)
    try:
        reconcile(cfg,journal,'previous',now,previous)
    except ValueError:
        pass
    else:
        raise AssertionError('wrong handshake admitted')
    print('Rejected late previous-run IDs, early same-run IDs, duplicates and wrong trial origins.')


def dense_trial_fixture():
    origin=10_000_000_000
    trial='dense'
    base=command_base(trial,16384)
    other=command_base('other dense',16384)
    tag=9600
    def reply(wire):
        return dict(id=wire,previous=0,received_ns=origin+3_000_000,taken_ns=origin+4_000_000,
                    adopted_ns=origin+4_000_000,accepted=True)
    raw=dict(trial_id=trial,server_origin_ns=origin,clock_offset_ns=[0,1000],trial_command_span=16384,
             requests=[dict(tag=tag,vehicle='Drone1',release_ns=1_000_000,command_send_ns=2_000_000)])
    journal={'Drone1':dict(vehicle='Drone1',enabled=True,events=[reply(base+tag),reply(other+tag)])}
    evidence,issues=reconcile(raw,journal,trial,origin,base)
    assert [row['id'] for row in evidence['Drone1']['events']]==[tag]
    assert len(issues)==1 and issues[0]['reason'].startswith('wrong_trial_command')
    assert (base+16383)<(1<<53)
    print('Wide namespace accepted tag 9600 and rejected an adjacent-trial command.')
