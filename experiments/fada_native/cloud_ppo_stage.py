"""Bounded cloud execution, CUDA continuation check and source-only development gates.

No FADA training, reward edits or unbounded retries are performed by this runner.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import unittest
import numpy as np
import torch
import ppo_teacher as P
from ppo_resume import atomic_json, read_resume

HERE=Path(__file__).resolve().parent


def cuda_check(root, reward_version='legacy_v1'):
    from test_ppo_resume import assert_tree
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    common=[sys.executable,str(HERE/'ppo_teacher.py'),'--envs','2','--steps','130',
            '--epochs','8','--minibatches','4','--device','cuda','--threads','2','--save-interval','1','--reward-version',reward_version]
    for folder,total in [('continuous',5),('resumed',2)]:
        subprocess.run(common+['--output',str(root/folder),'--iterations',str(total)],check=True)
    subprocess.run([sys.executable,str(HERE/'ppo_teacher.py'),'--resume',str(root/'resumed/resume.pt'),
                    '--iterations','5','--save-interval','1'],check=True)
    a=read_resume(root/'continuous/resume.pt');b=read_resume(root/'resumed/resume.pt')
    test=unittest.TestCase()
    for k in ('checkpoint','totals','serial','envs','episode_returns','completed_returns','rng'):
        assert_tree(test,a[k],b[k])
    def metrics(folder):
        return [{k:v for k,v in json.loads(line).items() if k!='seconds'}
                for line in (root/folder/'metrics.jsonl').read_text().splitlines()]
    assert_tree(test,metrics('continuous'),metrics('resumed'))
    assert a['totals']['episodes']>0
    report=dict(passed=True,bitwise_equal=True,device=a['runtime']['gpu'],
                controls_per_path=a['totals']['controls'],episodes=a['totals']['episodes'],
                runtime=a['runtime'])
    atomic_json(root/'cuda_resume_check.json',report)
    print(json.dumps(report),flush=True)


def evaluate(checkpoint, output, episodes=32, seed_base=190010000):
    from genedynamics.solvers.single.fada.learning.source_training import _observed_mode
    if episodes%2 or episodes<2 or not 190000000<=seed_base<seed_base+episodes<200000000:
        raise ValueError('invalid source development evaluation seeds')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    collision_mode = saved['config'].get('box_collision_mode', 'analytic')
    rows=[]
    for i in range(episodes):
        seed=seed_base+i;mode=i%2
        task=P.make_task(seed,'moderate',box_collision_mode=collision_mode);task.reset((seed,),seed=seed);task.set_modes(mode)
        policy=P.PPOTeacher(task,mode,checkpoint)
        best_goal=float('inf');max_waypoint=policy.waypoint;controls=0
        start_position=task.observe()['tcp_position'][0].copy()
        best_route_progress=0.;closest_by_phase={};angle_sum=0.;clipped=0;coordinates=0
        def route_measure(obs):
            phase=policy.waypoint
            distance=float(np.linalg.norm(obs['tcp_position'][0]-policy.route[phase]))
            segment_start=start_position if phase==0 else policy.route[phase-1]
            length=max(float(np.linalg.norm(policy.route[phase]-segment_start)),.012)
            progress=phase+float(np.clip(1-distance/length,0,1))
            return phase,distance,progress
        while task.state.status[0]==0:
            obs=task.observe();action=policy.act(obs)
            phase,distance,route_progress=route_measure(obs)
            closest_by_phase[str(phase)]=min(closest_by_phase.get(str(phase),float('inf')),distance)
            best_route_progress=max(best_route_progress,route_progress)
            from genedynamics.core.control.transfer import orientation_distance
            angle_sum+=float(orientation_distance(np,obs['tcp_rotation'][0],obs['goal_rotation'][0]))
            clipped+=int(np.sum(np.abs(action[policy.active])>=policy.high[policy.active]-1e-7))
            coordinates+=len(policy.active)
            best_goal=min(best_goal,float(np.linalg.norm(obs['tcp_position'][0]-obs['goal_position'][0])))
            max_waypoint=max(max_waypoint,policy.waypoint)
            task.step(action);controls+=1
        obs=task.observe()
        best_goal=min(best_goal,float(np.linalg.norm(obs['tcp_position'][0]-obs['goal_position'][0])))
        phase,distance,route_progress=route_measure(obs)
        closest_by_phase[str(phase)]=min(closest_by_phase.get(str(phase),float('inf')),distance)
        best_route_progress=max(best_route_progress,route_progress)
        final_angle=float(orientation_distance(np,obs['tcp_rotation'][0],obs['goal_rotation'][0]))
        observed=_observed_mode(task,task.records[0]);outcome=next(iter(task.evaluate()['outcomes']))
        success=outcome=='success' and observed==mode
        reached=max_waypoint+int(max_waypoint==3 and np.linalg.norm(obs['tcp_position'][0]-policy.route[-1])<.012)
        rows.append(dict(seed=seed,mode=mode,observed_mode=observed,outcome=outcome,success=success,
                         waypoints=reached,best_goal_distance=best_goal,controls=controls,
                         best_route_progress=best_route_progress,closest_by_phase=closest_by_phase,
                         final_orientation_error=final_angle,mean_orientation_error=angle_sum/max(controls,1),
                         action_saturation_fraction=clipped/max(coordinates,1)))
    per_mode={str(m):dict(successes=sum(r['success'] for r in rows if r['mode']==m),
        episodes=episodes//2,mean_waypoints=float(np.mean([r['waypoints'] for r in rows if r['mode']==m])),
        mean_best_goal_distance=float(np.mean([r['best_goal_distance'] for r in rows if r['mode']==m]))) for m in (0,1)}
    report=dict(checkpoint=str(checkpoint),sha256=P.sha256(checkpoint),box_collision_mode=collision_mode,episodes=episodes,seed_base=seed_base,
        successes=sum(r['success'] for r in rows),per_mode=per_mode,
        mean_waypoints=float(np.mean([r['waypoints'] for r in rows])),
        mean_best_goal_distance=float(np.mean([r['best_goal_distance'] for r in rows])),outcomes=rows)
    for key in ('best_route_progress','final_orientation_error','mean_orientation_error','action_saturation_fraction'):
        report['mean_'+key]=float(np.mean([r[key] for r in rows]))
        for m in (0,1):
            report['per_mode'][str(m)]['mean_'+key]=float(np.mean([r[key] for r in rows if r['mode']==m]))
    atomic_json(output,report);print(json.dumps({k:v for k,v in report.items() if k!='outcomes'}),flush=True)
    return report


def progress(previous,current):
    """Conservative, predeclared engineering budget gate, not significance testing."""
    reasons=[]
    if current['successes']>=previous['successes']+2:reasons.append('at least two more successful dev episodes')
    if current['mean_waypoints']>=previous['mean_waypoints']+.25:reasons.append('mean sequential waypoints improved by at least 0.25')
    before=previous['mean_best_goal_distance'];after=current['mean_best_goal_distance']
    if after<=before*.8 and before-after>=.01 and current['mean_waypoints']>=previous['mean_waypoints']:
        reasons.append('best goal distance improved >=20% and >=1cm without waypoint regression')
    return reasons


def guarded_command(command,root,tag,deadline):
    """Resource/time fence. Signal the entire child group, then kill only if necessary."""
    log=Path(root)/(tag+'.log')
    with log.open('w') as stream:
        child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        reason=None
        try:
            while child.poll() is None:
                mem={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
                if time.monotonic()>deadline:reason='wall-clock budget reached'
                if mem['MemAvailable']<1024*1024:reason='host memory available below 1GiB'
                if reason:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=120)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                    raise RuntimeError(reason)
                with (Path(root)/'memory.jsonl').open('a') as f:
                    f.write(json.dumps(dict(time=time.time(),stage=tag,available_kib=mem['MemAvailable']))+'\n')
                time.sleep(3)
            if child.returncode:raise RuntimeError(f'{tag} failed, exit={child.returncode}; see {log}')
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=120)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()


def run(root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'status.json').exists():raise ValueError('refuse duplicate supervisor start')
    deadline=time.monotonic()+5*3600
    status=dict(state='cuda_check',maximum_controls=1999872,stages=[521,1303,2605,5208],
                wall_clock_limit_hours=5,started=time.time(),training_dir=str(root/'teacher'))
    def write(**values):status.update(values,updated=time.time());atomic_json(root/'status.json',status)
    write()
    try:
        guarded_command([sys.executable,str(Path(__file__).resolve()),'cuda-check','--root',str(root/'cuda_check')],root,'cuda_check',deadline)
        if not json.loads((root/'cuda_check/cuda_resume_check.json').read_text())['passed']:
            raise RuntimeError('CUDA parity did not pass')
        write(state='cuda_passed')
        teacher=root/'teacher'
        # Save an initialization checkpoint without changing training config. Stop after one update.
        # Baseline evaluation below uses model_0.pt produced by this normal first segment.
        command=[sys.executable,str(HERE/'ppo_teacher.py'),'--output',str(teacher),
                 '--envs','16','--steps','24','--iterations','261','--device','cuda',
                 '--threads','2','--save-interval','50']
        write(state='training',target_iteration=261,target_controls=100224)
        guarded_command(command,root,'train_100k',deadline)
        def dev(iteration):
            output=root/f'dev_{iteration}.json'
            guarded_command([sys.executable,str(Path(__file__).resolve()),'evaluate','--checkpoint',str(teacher/f'model_{iteration}.pt'),
                 '--output',str(output)],root,f'eval_{iteration}',deadline)
            return json.loads(output.read_text())
        previous=dev(0);dev(261)
        for total in status['stages']:
            write(state='training',target_iteration=total,target_controls=total*384)
            guarded_command([sys.executable,str(HERE/'ppo_teacher.py'),'--resume',str(teacher/'resume.pt'),
                '--iterations',str(total),'--save-interval','50'],root,f'train_{total}',deadline)
            current=dev(total)
            write(state='evaluated',completed_controls=total*384,dev=current)
            candidate=all(v['successes']/v['episodes']>=.9 for v in current['per_mode'].values())
            if candidate:
                passed=[]
                for batch,seed in enumerate((190020000,190030000)):
                    output=root/f'qualification_{total}_{batch}.json'
                    guarded_command([sys.executable,str(Path(__file__).resolve()),'evaluate','--checkpoint',str(teacher/f'model_{total}.pt'),
                        '--output',str(output),'--episodes','64','--seed-base',str(seed)],root,f'qualify_{total}_{batch}',deadline)
                    report=json.loads(output.read_text());passed.append(all(v['successes']>=29 for v in report['per_mode'].values()))
                if all(passed):
                    qualification=dict(checkpoint_sha256=report['sha256'],dynamics='moderate',episodes=64,
                        per_mode_success={m:v['successes']/v['episodes'] for m,v in report['per_mode'].items()},
                        qualified=True,outcomes=report['outcomes'],seed_interval=[190030000,190030064],
                        independent_validation_reports=[str(root/f'qualification_{total}_{b}.json') for b in (0,1)])
                    atomic_json(str(teacher/f'model_{total}.pt')+'.qualification.json',qualification)
                    write(state='teacher_qualified',reason='both independent 64-episode source validation batches passed; no FADA launched')
                    return
            improvement=progress(previous,current)
            if total==status['stages'][-1]:
                write(state='budget_finished',reason='two-million-step ceiling reached; no automatic extension');return
            if not improvement:
                write(state='needs_diagnosis',reason='no predeclared meaningful progress; inspect source trajectories and reward before any repair/restart');return
            write(state='continuing',reason=improvement)
            previous=current
    except Exception as exc:
        write(state='failed',reason=str(exc),traceback=traceback.format_exc())
        raise


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cuda-check','evaluate','run'])
    p.add_argument('--reward-version',choices=['legacy_v1','pose_v2'],default='legacy_v1')
    p.add_argument('--root');p.add_argument('--checkpoint');p.add_argument('--output')
    p.add_argument('--episodes',type=int,default=32);p.add_argument('--seed-base',type=int,default=190010000)
    a=p.parse_args();torch.set_num_threads(2)
    if a.action=='cuda-check':cuda_check(a.root,a.reward_version)
    elif a.action=='evaluate':evaluate(a.checkpoint,a.output,a.episodes,a.seed_base)
    else:run(a.root)

if __name__=='__main__':main()
