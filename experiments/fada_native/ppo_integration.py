"""Source-only PPO hooks, qualified checkpoint identity, and relabeled suboptimal data."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys
import torch
from ppo_teacher import PPOTeacher, SCHEMA, sha256


def selected_checkpoints(run_dir, count=20):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir/'manifest.json').read_text())
    if manifest['schema'] != SCHEMA or not manifest['complete']:
        raise ValueError('PPO run must be complete')
    # Call the pinned upstream reward-aware/logspace selector rather than approximate it.
    source = Path(__file__).resolve().parents[2]/'baselines/FADA/src/holosoma/holosoma/fada/planner_idm/offline_data_utils.py'
    spec = importlib.util.spec_from_file_location('_fada_offline_selection', source)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    paths = [run_dir/r['path'] for r in manifest['checkpoints']]
    for p,r in zip(paths,manifest['checkpoints']):
        if sha256(p) != r['sha256']: raise ValueError(f'PPO checkpoint checksum changed: {p}')
    rewards = {r['iteration']:r['reward'] for r in manifest['checkpoints'] if r.get('reward') is not None}
    return module.select_suboptimal_checkpoints(paths,n_target=count,sampling_mode='reward_aware',reward_map=rewards)


def identity(args):
    if getattr(args,'teacher_kind','scripted') == 'scripted': return None
    checkpoint=Path(args.oracle_checkpoint).resolve()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if saved.get('schema') != SCHEMA: raise ValueError('oracle checkpoint schema mismatch')
    report_path=Path(str(checkpoint)+'.qualification.json')
    qualification=json.loads(report_path.read_text()) if report_path.exists() else {}
    valid=(qualification.get('qualified') and qualification.get('checkpoint_sha256')==sha256(checkpoint)
           and qualification.get('dynamics')==args.source_dynamics)
    smoke=getattr(args,'oracle_smoke',False)
    if not valid and not smoke: raise ValueError('PPO oracle has not passed matching source qualification')
    paths=selected_checkpoints(checkpoint.parent,args.suboptimal_checkpoints)
    if not paths: raise ValueError('need at least one intermediate PPO checkpoint')
    manifest=json.loads((checkpoint.parent/'manifest.json').read_text())
    if checkpoint.name != manifest['checkpoints'][-1]['path']:
        raise ValueError('use final qualified oracle; suboptimal selection excludes that final checkpoint')
    if manifest['config']['source_dynamics'] != args.source_dynamics:
        raise ValueError('oracle source dynamics mismatch')
    return dict(schema=SCHEMA,checkpoint=str(checkpoint),sha256=sha256(checkpoint),
        training_seed_interval=saved['seed_interval'], qualification=qualification,
        suboptimal=[dict(path=str(p.resolve()),sha256=sha256(p)) for p in paths],
        smoke=smoke,suboptimal_ratio=args.suboptimal_ratio)


def install(N):
    args=N.ARGS
    if getattr(args,'teacher_kind','scripted')!='ppo':
        if hasattr(N.R, '_scripted_teacher_factory'):
            N.R.teacher_factory = N.R._scripted_teacher_factory
        return
    if args.task!='t1' or args.source_recipe!='release': raise ValueError('PPO oracle supports release T1 only')
    R=N.R
    if not hasattr(R,'_scripted_teacher_factory'): R._scripted_teacher_factory=R.teacher_factory
    checkpoint=args.oracle_checkpoint
    def factory(task,mode):
        if task.config.robot=='panda': return PPOTeacher(task,mode,checkpoint)
        return R._scripted_teacher_factory(task,mode)
    R.teacher_factory=factory


def suboptimal_stage(N, root):
    import release_source as RS
    ident=N.ARGS.oracle_identity
    out=root/'suboptimal'
    fingerprint=dict(N.base_fingerprint('suboptimal'),upstream=N.teacher_fingerprint(),
                     ratio=N.ARGS.suboptimal_ratio,checkpoints=ident['suboptimal'],val_ratio=N.ARGS.val_ratio)
    if N.guarded(out,fingerprint): return
    summary=N.R.read_json(root/'teacher'/'summary.json')
    controls=0
    for row in summary['episodes']:
        if row['split']=='train' and row['success']:
            report=N.R.read_json(Path(row['path']).parent/'report.json')
            if report.get('observed_mode')==row['mode']:
                import numpy as np
                with np.load(row['path']) as arrays: controls+=len(arrays['actions'])
    if N.ARGS.oracle_smoke: controls=N.ARGS.rollout_steps * N.ARGS.logical_envs
    budget=round(controls*N.ARGS.suboptimal_ratio)
    paths=ident['suboptimal']; n=len(paths)
    if budget<n*2*N.R.HORIZON: raise ValueError('not enough suboptimal budget for checkpoint/mode coverage')
    jobs=[]; cursor=N.R.SEEDS['teacher']+3_000_000
    for i in range(2*n):
        steps=budget//(2*n)+int(i<budget%(2*n))
        jobs.append(dict(checkpoint_path=None,behavior_checkpoint=paths[i//2]['path'],env_index=i,
                         fixed_mode=i%2,steps=steps,seed_base=cursor,seed_block=steps,noise_seed=i,sigma=0.))
        cursor+=steps
    if cursor>N.R.SEEDS['teacher']+4_000_000: raise ValueError('suboptimal seeds would overlap DAgger')
    results,seconds=RS.run_jobs(jobs,N.worker_setup(),N.ARGS.workers)
    groups=[g for r in results for g in r['groups']]
    train,val,_=RS.split_groups(groups,keep_ratio=1.,val_ratio=N.ARGS.val_ratio,seed=N.ARGS.train_seed+29)
    if not train: raise ValueError('no suboptimal training episodes')
    out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(train=train,val=val),out/'groups.pt')
    N.R.write_json(out/'summary.json',dict(student_controls=budget,seconds=seconds,
        counts={k:sum(r['counts'][k] for r in results) for k in results[0]['counts']},
        seed_interval=[N.R.SEEDS['teacher']+3_000_000,cursor],train_episodes=len(train),val_episodes=len(val)))
    N.seal(out,fingerprint)


def load_suboptimal(N,root):
    if getattr(N.ARGS,'teacher_kind','scripted')!='ppo': return None,None
    suboptimal_stage(N,root)
    from vector_windows import VectorWindows,VectorLabels
    groups=N.load_state(root/'suboptimal'/'groups.pt')['train']
    real=VectorWindows([g['trajectory'] for g in groups],history_len=N.R.HISTORY,pred_horizon_k=N.R.HORIZON)
    shadows=VectorLabels([v for g in groups for v in g['labels']])
    if not len(shadows): raise ValueError('no valid suboptimal oracle shadow labels')
    return real,shadows
