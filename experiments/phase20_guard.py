"""Linux guard and command-line entry point for Phase 20. No torch in the supervisor."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TESTS = ('phase20_ace phase19_logits phase18_head phase17_replication phase17_coverage '
         'phase16_replication phase16_duration phase15_calibration phase10_training '
         'phase10_balance phase12_fixed_placement phase13_momentum phase14_distillation '
         'matched_placement memory_margin_math pair_competition group_offset_calibration')
SEEDS = (91,92,93,94)
SMOKE = 991


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    names = ('phase20_ace','phase20_guard','phase20_protocol','test_phase20_ace')
    return {k:sha(ROOT/'experiments'/(k+'.py')) for k in names}


def read_gpu(query):
    return subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader,nounits'],
                                   text=True,timeout=5).strip()


def sample():
    fields = read_gpu('--query-gpu=temperature.gpu,memory.used,utilization.gpu')
    temp,used,util = map(float,fields.split(','))
    pids = [int(x) for x in read_gpu('--query-compute-apps=pid').splitlines() if x.strip()]
    power = next(Path('/sys/class/power_supply').glob('AC*/online'))
    memory = Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]
    pressure = Path('/proc/pressure/memory').read_text().split('full avg10=')[1].split()[0]
    return dict(ac=int(power.read_text()),available_kib=int(memory),full=float(pressure),
                temperature=temp,used_mib=used,utilization=util,pids=pids)


def safety(row, active_pid=None):
    check(row['ac']==1 and row['temperature']<85 and row['used_mib']<3584, 'AC or GPU')
    check(row['full']<1 and row['available_kib']>=1536*1024, 'host memory pressure')
    if active_pid is None:
        check(row['available_kib']>=4194304 and row['full']<.2, 'host not recovered')
        check(not row['pids'] and row['utilization']==0 and row['used_mib']<64, 'GPU busy')
    else:
        check(all(pid==active_pid for pid in row['pids']), 'competing GPU process')


def preflight(deadline):
    begin = time.monotonic()
    while True:
        safety(sample())
        check(time.time()<deadline, 'allocation deadline')
        if time.monotonic()-begin>=60:
            return
        time.sleep(1)


def execute(cmd, deadline, log, gpu):
    env = dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    safety(sample())
    check(time.time()<deadline, 'allocation deadline')
    with log.open('x') as stream:
        proc = subprocess.Popen(cmd,env=env)
        try:
            while proc.poll() is None:
                row = sample()
                print(json.dumps(dict(at=time.time(),**{k:v for k,v in row.items()
                                                       if k!='pids'})),file=stream,flush=True)
                safety(row,proc.pid)
                check(time.time()<deadline, 'deadline')
                time.sleep(1)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        check(proc.returncode==0, 'child failure, preserve partial output')


def proof(folder,seed):
    report = json.loads((folder/'summary.json').read_text())
    cpu = json.loads((folder/'cpu.json').read_text())
    check(report['complete'] and cpu['verified'] and cpu['local_verified']
          and report['config']['seed']==cpu['seed']==seed
          and cpu['summary_sha256']==sha(folder/'summary.json'), 'missing prior audit')
    for key,value in report['phase20'].items():
        check(sha(ROOT/key)==value, 'source drift')
    return report


def budget(root,seed):
    if seed==SMOKE:
        return 180
    smoke = proof(root/'smoke',SMOKE)
    for earlier in SEEDS[:SEEDS.index(seed)]:
        proof(root/str(earlier),earlier)
    old = json.loads((ROOT/'artifacts/phase19_logits/87/summary.json').read_text())
    er6 = old['arms']['A']['seconds']/2160
    smoke_pace = max(t['training_seconds']/8 for a in smoke['arms'].values() for t in a['tasks'])
    return math.ceil(4320*1.2*max(er6,smoke_pace)+120)


def worker(action,seed,data,root):
    import torch
    from . import phase20_ace as ace
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    folder = root/('smoke' if seed==SMOKE else str(seed))
    if action=='train':
        ace.run(seed,data,folder)
        return
    if action=='verify':
        output = folder/'cpu.json'
        result = ace.verify(folder,data,True)
    else:
        output = root/f'through-{seed}.json'
        result = ace.summarize([root/str(i) for i in SEEDS if i<=seed],data)
    with output.open('x') as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--started-unix',type=int,required=True)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--tests',action='store_true')
    actions.add_argument('--smoke',action='store_true')
    actions.add_argument('--seed',type=int,choices=SEEDS)
    actions.add_argument('--verify',type=int,choices=(*SEEDS,SMOKE))
    actions.add_argument('--through',type=int,choices=SEEDS)
    args = parser.parse_args()
    check(0 <= time.time()-args.started_unix < 5400, 'allocation start')
    end = args.started_unix+5400
    cutoff = end-300
    root = args.archive.resolve()
    root.mkdir(parents=True,exist_ok=True)
    with (root/'phase20.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight(end)
        stamp = root/'tests.json'
        if args.tests:
            cmd = [sys.executable,'-m','unittest']+['experiments.test_'+k for k in TESTS.split()]
            execute(cmd,end,root/f'tests-{args.started_unix}.jsonl',False)
            stamp.write_text(json.dumps(sources()))
            return
        check(json.loads(stamp.read_text())==sources(), 'CPU tests required on same sources')
        seed = SMOKE if args.smoke else (args.seed or args.verify or args.through)
        name = 'smoke' if seed==SMOKE else str(seed)
        # Only child processes import the experiment and its heavy dependencies.
        def command(action):
            return [sys.executable,'-u','-c',
                    'from experiments.phase20_guard import worker; from pathlib import Path; '
                    'import sys; worker(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))',
                    action,str(seed),str(args.data_dir.resolve()),str(root)]
        if args.through:
            execute(command('summarize'),end,root/f'through-{seed}.jsonl',False)
            return
        if not args.verify:
            check(not (root/name).exists() and
                  not (ROOT/'artifacts/phase20_ace'/name).exists(), 'duplicate output')
            check(cutoff-time.time()>budget(root,seed), 'insufficient time')
            execute(command('train'),cutoff,root/(name+'.train.jsonl'),True)
            preflight(end)
        check(not (root/name/'cpu.json').exists(), 'already verified')
        execute(command('verify'),end,root/(name+'.verify.jsonl'),False)


if __name__=='__main__':
    main()
