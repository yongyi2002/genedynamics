"""Frozen pose-v2 comparison: <=200064 new controls; 50k dev checkpoints."""
import argparse,json,sys,time,traceback
from pathlib import Path
import cloud_ppo_stage as C
from ppo_resume import atomic_json

STAGES=(131,261,391,521)
PREVIOUS_TRAINING_CONTROLS=200064

def rank(report):
    return (report['successes'],report['mean_waypoints'],report['mean_best_route_progress'],
            -report['mean_final_orientation_error'])

def regression(best,current):
    reasons=[]
    for mode in ('0','1'):
        b,c=best['per_mode'][mode],current['per_mode'][mode]
        if c['successes']<b['successes']-1:reasons.append(f'mode {mode}: success count dropped >=2')
        if c['mean_waypoints']<b['mean_waypoints']-.25:reasons.append(f'mode {mode}: waypoint regression >0.25')
        if c['mean_best_route_progress']<b['mean_best_route_progress']-.25:reasons.append(f'mode {mode}: route-progress regression >0.25')
    return reasons

def run(root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'status.json').exists():raise ValueError('refuse duplicate run')
    status=dict(state='cuda_check',reward_version='pose_v2',previous_training_controls=PREVIOUS_TRAINING_CONTROLS,
                new_controls_cap=200064,cumulative_training_cap=400128,global_cap=2000000,
                stages=list(STAGES),started=time.time(),cuda_validation_controls=2600)
    def write(**kw):status.update(kw,updated=time.time());atomic_json(root/'status.json',status)
    write();deadline=time.monotonic()+2*3600
    here=Path(__file__).resolve().parent;teacher=root/'teacher'
    try:
        C.guarded_command([sys.executable,str(here/'cloud_ppo_stage.py'),'cuda-check','--root',str(root/'cuda_check'),
                           '--reward-version','pose_v2'],root,'cuda_check',deadline)
        if not json.loads((root/'cuda_check/cuda_resume_check.json').read_text())['passed']:raise RuntimeError('CUDA resume parity failed')
        best=None
        for total in STAGES:
            write(state='training',target_iteration=total,target_controls=total*384)
            command=[sys.executable,str(here/'ppo_teacher.py'),'--iterations',str(total),'--save-interval','50']
            if total==STAGES[0]:command+=['--output',str(teacher),'--envs','16','--steps','24','--device','cuda','--threads','2','--reward-version','pose_v2','--seed','7']
            else:command+=['--resume',str(teacher/'resume.pt')]
            C.guarded_command(command,root,f'train_{total}',deadline)
            for iteration in ([0,total] if best is None else [total]):
                path=root/f'dev_{iteration}.json'
                C.guarded_command([sys.executable,str(here/'cloud_ppo_stage.py'),'evaluate','--checkpoint',str(teacher/f'model_{iteration}.pt'),'--output',str(path)],root,f'eval_{iteration}',deadline)
                current=json.loads(path.read_text())
                if iteration==0:best=current;best_iteration=0
            reasons=regression(best,current)
            if rank(current)>rank(best):best=current;best_iteration=total
            write(state='evaluated',completed_controls=total*384,cumulative_training_controls=PREVIOUS_TRAINING_CONTROLS+total*384,
                  dev=current,best_iteration=best_iteration,best_checkpoint=best['checkpoint'])
            atomic_json(root/'best_dev.json',best)
            if reasons:
                write(state='needs_diagnosis',reason=reasons);return
            if total==STAGES[-1]:
                write(state='comparison_complete',reason='200k comparison budget complete; review before extending; no FADA launched');return
            write(state='continuing',reason='no prespecified per-mode regression; continue bounded comparison')
    except Exception as exc:
        write(state='failed',reason=str(exc),traceback=traceback.format_exc());raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);run(p.parse_args().root)
