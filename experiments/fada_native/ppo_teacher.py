"""T1 MuJoCo oracle adapter and CPU/CUDA PPO; see PPO_TEACHER.md for provenance.

No scripted actions, BC initialization, target robot data, or target dynamics.
Route waypoints are task-specific reward/command metadata, not action labels.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
import random
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

UPSTREAM = '290b3a9c5c0ebe2e9851b61350617544be05e9bc'
SCHEMA = 't1-ppo-oracle-v1'

@dataclass
class PPOConfig:
    envs: int = 16
    steps: int = 24
    iterations: int = 25000
    epochs: int = 8
    minibatches: int = 4
    gamma: float = .99
    lam: float = .95
    clip: float = .2
    entropy: float = .01
    lr: float = 1e-5
    weight_decay: float = .001
    grad_clip: float = 1.
    desired_kl: float = .01
    seed: int = 7
    seed_base: int = 100000000
    source_dynamics: str = 'moderate'
    hidden: tuple = (512, 256, 128)
    reward_version: str = 'legacy_v1'
    minibatch_order: str = 'legacy_reshuffle'
    box_collision_mode: str = 'analytic'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_task(seed, dynamics, *, box_collision_mode='analytic'):
    from genedynamics.envs.adapters.transfer_task import instantiate_task
    from genedynamics.tasks.transfer.runtime import MechanismSpec
    rng = np.random.default_rng([seed, 7919])
    mechanism = MechanismSpec(servo_gain=float(rng.uniform(.85, 1.15)),
        delay_steps=int(rng.integers(0, 2)), payload_mass=float(rng.uniform(.4, .6))) \
        if dynamics == 'moderate' else MechanismSpec(servo_gain=1., delay_steps=0, payload_mass=.5)
    return instantiate_task('T1', robot='panda', mechanism_spec=mechanism, seed=seed, history_len=30,
        config_overrides={'box_collision_mode': box_collision_mode})


class OracleInterface:
    def __init__(self, task, mode):
        from genedynamics.tasks.transfer.teachers import PublicTeacher
        from genedynamics.solvers.single.fada.learning.task_training import task_action_bounds
        if task.spec.alias != 'T1' or task.config.robot != 'panda':
            raise ValueError('PPO oracle is source Panda T1 only')
        self.task, self.mode, self.waypoint = task, int(mode), 0
        self.route = PublicTeacher(task, mode=mode, recipe='upper_clearance').route
        self.low, self.high = task_action_bounds(task)
        self.active = np.flatnonzero(self.high > self.low)  # T1 force coordinate is fixed zero.

    @property
    def memory(self):
        return SimpleNamespace(phase=np.array([self.waypoint]))

    def features(self, obs):
        p = np.asarray(obs['tcp_position'])[0]
        if np.linalg.norm(p - self.route[self.waypoint]) < .012 and self.waypoint < 3:
            self.waypoint += 1
        mechanism = self.task._provider.mechanism
        # Both actor/critic receive simulator-known SOURCE dynamics, as an oracle.
        pieces = [obs['joint_position'][0], np.asarray(obs['joint_velocity'][0]) / 10,
            p, np.asarray(obs['tcp_rotation'][0]).reshape(-1), np.asarray(obs['tcp_twist'][0]),
            obs['reference_position'][0], np.asarray(obs['reference_rotation'][0]).reshape(-1),
            obs['goal_position'][0], np.asarray(obs['goal_rotation'][0]).reshape(-1),
            np.asarray(obs['previous_action'][0]) / np.maximum(self.high, 1e-6),
            [float(obs['elapsed_seconds'][0, 0]) / 10], self.route[self.waypoint] - p,
            np.eye(4)[self.waypoint], np.eye(2)[self.mode],
            [mechanism.servo_gain, mechanism.delay_steps / 3., mechanism.payload_mass]]
        result = np.concatenate(pieces).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite oracle observation')
        return result

    def decode(self, raw):
        action = np.zeros_like(self.high)
        action[self.active] = (self.low[self.active] + self.high[self.active]) / 2 + \
            np.clip(raw, -1, 1) * (self.high[self.active] - self.low[self.active]) / 2
        return action


def reward_terms(version, before, after, angle, waypoint_advanced, success, done, raw):
    """Versioned source-only task reward; coefficients frozen before each run.

    Dense costs avoid paying the agent to park just outside a waypoint. Failure
    cost 20 exceeds the maximum discounted per-step cost (0.14 / (1-.99)=14),
    so the running cost alone does not favor an immediate failure.
    """
    if version not in ('legacy_v1', 'pose_v2'):
        raise ValueError('unknown reward version')
    terms = dict(progress=20*(before-after), time=-.01,
                 waypoint=2*float(waypoint_advanced), success=10*float(success),
                 failure=-(5 if version=='legacy_v1' else 20)*float(done and not success),
                 action=-.001*float(np.mean(np.square(np.clip(raw,-1,1)))))
    if version=='pose_v2':
        terms['position_cost'] = -.02*float(np.clip(after/.05,0,5))
        terms['orientation_cost'] = -.01*float(np.clip(angle/.3,0,3))
    return terms


def mlp(inp, out, hidden):
    layers = []
    for width in hidden:
        layers += [nn.Linear(inp, width), nn.ELU()]
        inp = width
    return nn.Sequential(*layers, nn.Linear(inp, out))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(512,256,128)):
        super().__init__()
        self.actor, self.critic = mlp(obs_dim, act_dim, hidden), mlp(obs_dim, 1, hidden)
        self.std = nn.Parameter(torch.full((act_dim,), .8))
    def distribution(self, x):
        return Normal(self.actor(x), torch.nan_to_num(self.std.clamp_min(1e-6), nan=1e-6, posinf=1., neginf=1e-6).expand(x.shape[0], -1))


class PPOTeacher(OracleInterface):
    def __init__(self, task, mode, checkpoint):
        super().__init__(task, mode)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved.get('schema') != SCHEMA:
            raise ValueError('not a supported T1 PPO oracle checkpoint')
        self.model = ActorCritic(saved['obs_dim'], len(self.active), saved['config']['hidden'])
        self.model.load_state_dict(saved['model'])
        self.model.eval()
        self.model.requires_grad_(False)
        if len(self.features(task.observe())) != saved['obs_dim']:
            raise ValueError('oracle input schema mismatch')
    def act(self, observation):
        with torch.no_grad():
            raw = self.model.actor(torch.from_numpy(self.features(observation))[None])[0].numpy()
        return self.decode(raw)
    def fork(self, task):
        from copy import copy
        other = copy(self)  # immutable network shared; scalar route phase copied, never shared.
        other.task = task
        return other


def gae(rewards, values, dones, last_value, gamma, lam):
    advantage = torch.zeros_like(rewards)
    acc = torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        nxt = last_value if t == len(rewards)-1 else values[t+1]
        alive = 1 - dones[t]
        acc = rewards[t] + gamma * nxt * alive - values[t] + gamma * lam * alive * acc
        advantage[t] = acc
    return advantage, advantage + values


def minibatch_indices(batch_size, cfg, device):
    """Versioned shuffle semantics; official reuses one permutation per update."""
    if cfg.minibatch_order not in ('legacy_reshuffle', 'official_reuse'):
        raise ValueError('unknown minibatch order')
    if not 1 <= cfg.minibatches <= batch_size:
        raise ValueError('invalid minibatch count')
    if cfg.minibatch_order == 'official_reuse':
        if batch_size % cfg.minibatches:
            raise ValueError('official minibatches require a divisible rollout batch')
        order = torch.randperm(batch_size, device=device)
    for _ in range(cfg.epochs):
        if cfg.minibatch_order == 'legacy_reshuffle':
            order = torch.randperm(batch_size, device=device)
        yield from torch.tensor_split(order, cfg.minibatches)


def update(model, optimizers, batch, cfg):
    x, action, old_log, old_mu, old_std, old_value, returns, advantage = batch
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    metrics = []
    for ids in minibatch_indices(len(x), cfg, x.device):
        dist = model.distribution(x[ids])
        value = model.critic(x[ids]).squeeze(-1)
        kl = kl_divergence(Normal(old_mu[ids], old_std[ids]), dist).sum(-1).mean().detach()
        for opt in optimizers:
            lr = opt.param_groups[0]['lr']
            if kl > cfg.desired_kl * 2: lr = max(1e-5, lr / 1.5)
            elif 0 < kl < cfg.desired_kl / 2: lr = min(1e-2, lr * 1.5)
            opt.param_groups[0]['lr'] = lr
            opt.zero_grad()
        ratio = (dist.log_prob(action[ids]).sum(-1) - old_log[ids]).exp()
        actor_loss = torch.maximum(-advantage[ids] * ratio,
            -advantage[ids] * ratio.clamp(1-cfg.clip,1+cfg.clip)).mean() - cfg.entropy * dist.entropy().sum(-1).mean()
        clipped = old_value[ids] + (value-old_value[ids]).clamp(-cfg.clip,cfg.clip)
        critic_loss = torch.maximum((value-returns[ids]).square(), (clipped-returns[ids]).square()).mean()
        loss = actor_loss + critic_loss
        if not torch.isfinite(loss): raise RuntimeError('nonfinite PPO loss')
        loss.backward()
        nn.utils.clip_grad_norm_(list(model.actor.parameters())+[model.std], cfg.grad_clip)
        nn.utils.clip_grad_norm_(model.critic.parameters(), cfg.grad_clip)
        for opt in optimizers: opt.step()
        metrics.append([float(actor_loss.detach()), float(critic_loss.detach()), float(kl)])
    return dict(zip(('actor_loss','critic_loss','kl'), np.mean(metrics,axis=0).tolist()))


def train(cfg, output, *, device='cpu', save_interval=100, resume=None, stop_requested=None):
    from ppo_resume import training_lock
    with training_lock(output):
        return _train(cfg, output, device=device, save_interval=save_interval,
                      resume=resume, stop_requested=stop_requested)


def _train(cfg, output, *, device, save_interval, resume, stop_requested):
    from ppo_resume import (RESUME_SCHEMA, atomic_json, atomic_torch, atomic_write,
                           read_resume, restore_rng, rng_state, runtime_signature, validate_resume)
    output = Path(output)
    if resume is None and any(p.name != '.train.lock' for p in output.iterdir()):
        raise ValueError('use a new empty output directory or explicitly pass --resume')
    if cfg.envs < 1 or cfg.steps < 1 or cfg.iterations < 1 or cfg.epochs < 1 or save_interval < 1 or cfg.envs*cfg.steps < 2 or not 1 <= cfg.minibatches <= cfg.envs*cfg.steps:
        raise ValueError('invalid PPO budget')
    if cfg.seed_base < 100000000 or cfg.iterations * cfg.steps * cfg.envs >= 90000000:
        raise ValueError('oracle seeds must stay in the reserved [100M,190M) block')
    if cfg.seed_base + cfg.iterations*cfg.steps*cfg.envs + cfg.envs >= 190000000:
        raise ValueError('oracle reset seed budget exceeds reserved block')
    if cfg.reward_version not in ('legacy_v1', 'pose_v2'):
        raise ValueError('unknown reward version')
    if cfg.minibatch_order not in ('legacy_reshuffle', 'official_reuse') or cfg.box_collision_mode not in ('analytic', 'convex_mesh'):
        raise ValueError('unsupported sampler or collision mode')
    if cfg.minibatch_order == 'official_reuse' and cfg.envs*cfg.steps % cfg.minibatches:
        raise ValueError('official minibatches require a divisible rollout batch')
    signature = runtime_signature(device)
    recovery = read_resume(resume) if resume else None
    committed_metrics = validate_resume(recovery, asdict(cfg), signature, output, resume) if recovery else None
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    serial = 0
    def reset(index):
        nonlocal serial
        seed = cfg.seed_base + serial
        serial += 1
        task = make_task(seed,cfg.source_dynamics,box_collision_mode=cfg.box_collision_mode)
        task.reset((seed,),seed=seed)
        task.set_modes(index % 2)
        interface = OracleInterface(task,index % 2)
        return task,interface,interface.features(task.observe())
    if recovery:
        envs = []
        for item in recovery['envs']:
            task = make_task(item['task']['seed'], cfg.source_dynamics,box_collision_mode=cfg.box_collision_mode)
            task.restore_checkpoint(item['task'])
            task.lifetime_accounting = dict(item['task']['lifetime_accounting_at_export'])
            interface = OracleInterface(task, item['mode'])
            interface.waypoint, interface.route = item['waypoint'], item['route'].copy()
            envs.append((task, interface, item['features'].copy()))
        if len(envs) != cfg.envs:
            raise ValueError('resume environment count differs')
        serial = recovery['serial']
    else:
        envs = [reset(i) for i in range(cfg.envs)]
    model = ActorCritic(len(envs[0][2]), len(envs[0][1].active), cfg.hidden).to(device)
    optimizers = [torch.optim.AdamW(list(model.actor.parameters())+[model.std],lr=cfg.lr,weight_decay=cfg.weight_decay),
                  torch.optim.AdamW(model.critic.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)]
    manifest = dict(schema=SCHEMA, upstream=UPSTREAM, config=asdict(cfg), seed_interval=[cfg.seed_base,
        cfg.seed_base+cfg.iterations*cfg.steps*cfg.envs+cfg.envs], checkpoints=[], complete=False)
    totals = dict(controls=0,episodes=0,successes=0)
    episode_returns = np.zeros(cfg.envs)
    completed_returns = []
    first_iteration, elapsed = 0, 0.
    if recovery:
        checkpoint = recovery['checkpoint']
        model.load_state_dict(checkpoint['model'])
        for optimizer, state in zip(optimizers, checkpoint['optimizer']):
            optimizer.load_state_dict(state)
        first_iteration = checkpoint['iteration']
        totals = dict(recovery['totals'])
        episode_returns = recovery['episode_returns'].copy()
        completed_returns = list(recovery['completed_returns'])
        elapsed = recovery['elapsed_seconds']
        manifest['checkpoints'] = recovery['manifest']['checkpoints']
        # All validation and reconstruction succeeded before touching existing output.
        atomic_write(output/'metrics.jsonl', lambda stream: stream.write(committed_metrics))
        restore_rng(recovery['rng'])  # construction may consume RNG; restore it LAST
    manifest['runtime'] = signature
    atomic_json(output/'manifest.json', manifest)  # cannot qualify a running/incomplete run
    start = time.monotonic()

    def save(iteration, reward):
        path = output / f'model_{iteration}.pt'
        checkpoint = dict(schema=SCHEMA, config=asdict(cfg), obs_dim=len(envs[0][2]), model=model.state_dict(),
            iteration=iteration, optimizer=[o.state_dict() for o in optimizers], qualified=False,
            seed_interval=manifest['seed_interval'])
        atomic_torch(path, checkpoint)
        manifest['checkpoints'].append(dict(path=path.name,iteration=iteration,reward=reward,sha256=sha256(path)))
        manifest.update(complete=iteration==cfg.iterations, totals=dict(totals),
                        seconds=elapsed+time.monotonic()-start, saved_iteration=iteration)
        metrics_path = output/'metrics.jsonl'
        metrics_bytes = metrics_path.read_bytes() if metrics_path.exists() else b''
        state = dict(resume_schema=RESUME_SCHEMA, checkpoint=checkpoint, runtime=signature,
            manifest=manifest, totals=dict(totals), serial=serial,
            episode_returns=episode_returns.copy(), completed_returns=list(completed_returns[-100:]),
            elapsed_seconds=manifest['seconds'], metrics_bytes=len(metrics_bytes),
            metrics_sha256=hashlib.sha256(metrics_bytes).hexdigest(),
            envs=[dict(task=task.get_checkpoint(), mode=interface.mode, waypoint=interface.waypoint,
                       route=np.asarray(interface.route).copy(), features=features.copy())
                  for task,interface,features in envs], rng=rng_state(device))
        # The recovery journal is the commit point. A crash before this retains the old journal.
        atomic_torch(output/'resume.pt', state)
        atomic_json(output/'manifest.json', manifest)

    if not recovery:
        # Lazy simulator imports may touch global RNGs. Establish the run's initial
        # Python/NumPy streams after construction, independently of import history.
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        save(0,None)
    for iteration in range(first_iteration+1,cfg.iterations+1):
        storage = [[] for _ in range(8)]
        component_totals = {}
        for _ in range(cfg.steps):
            x = torch.as_tensor(np.stack([e[2] for e in envs]),device=device)
            with torch.no_grad():
                dist = model.distribution(x); raw = dist.sample(); value = model.critic(x).squeeze(-1)
                logp = dist.log_prob(raw).sum(-1)
            rewards,dones = [],[]
            for i,(task,interface,_) in enumerate(envs):
                obs = task.observe(); target = interface.route[interface.waypoint].copy()
                before = np.linalg.norm(obs['tcp_position'][0]-target)
                action = interface.decode(raw[i].cpu().numpy())
                result = task.step(action)
                after = np.linalg.norm(result.observation['tcp_position'][0]-target)
                phase = interface.waypoint
                features = interface.features(result.observation)
                done = bool(result.done[0])
                success = done and task.evaluate()['successes'] == 1
                from genedynamics.core.control.transfer import orientation_distance
                angle = float(orientation_distance(np, result.observation['tcp_rotation'][0],
                                                   result.observation['goal_rotation'][0]))
                components = reward_terms(cfg.reward_version, before, after, angle,
                    interface.waypoint>phase, success, done, raw[i].cpu().numpy())
                reward = sum(components.values())
                for key, value_ in components.items():
                    component_totals[key] = component_totals.get(key, 0.) + float(value_)
                rewards.append(reward); dones.append(done)
                episode_returns[i] += reward
                totals['controls'] += 1
                if done:
                    completed_returns.append(float(episode_returns[i])); completed_returns = completed_returns[-100:]; episode_returns[i] = 0
                    totals['episodes'] += 1; totals['successes'] += int(success)
                    envs[i] = reset(i)
                else: envs[i] = task,interface,features
            for buf,v in zip(storage,(x,raw,logp,dist.mean.detach(),dist.stddev.detach(),value,
                    torch.tensor(rewards,device=device),torch.tensor(dones,device=device,dtype=torch.float32))): buf.append(v.detach())
        with torch.no_grad():
            last = model.critic(torch.as_tensor(np.stack([e[2] for e in envs]),device=device)).squeeze(-1)
        values = torch.stack(storage[5]); rewards = torch.stack(storage[6]); dones = torch.stack(storage[7])
        adv,ret = gae(rewards,values,dones,last,cfg.gamma,cfg.lam)
        flat = [torch.stack(v).flatten(0,1) for v in storage[:6]]
        metrics = update(model,optimizers,(*flat,ret.flatten(),adv.flatten()),cfg)
        row = dict(iteration=iteration,**totals,**metrics,reward=float(rewards.mean()),seconds=elapsed+time.monotonic()-start)
        row['reward_components'] = {k:v/(cfg.envs*cfg.steps) for k,v in component_totals.items()}
        with (output/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        stopping = bool(stop_requested and stop_requested())
        if iteration % save_interval == 0 or iteration == cfg.iterations or stopping:
            save(iteration,float(np.mean(completed_returns[-100:])) if completed_returns else None)
            print(json.dumps(row),flush=True)
        if stopping:
            print('Stopped safely at update boundary; continue with --resume', flush=True)
            break
    return output / manifest['checkpoints'][-1]['path']


def qualify(checkpoint, *, episodes=32, seed_base=190000000, dynamics='moderate'):
    if episodes < 2 or episodes % 2 or seed_base < 190000000 or seed_base+episodes>=200000000:
        raise ValueError('qualification needs even episodes and reserved [190M,200M) seeds')
    from genedynamics.solvers.single.fada.learning.source_training import _observed_mode
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    collision_mode = saved['config'].get('box_collision_mode', 'analytic')
    outcomes=[]
    for i in range(episodes):
        seed=seed_base+i; task=make_task(seed,dynamics,box_collision_mode=collision_mode)
        task.reset((seed,),seed=seed); task.set_modes(i%2)
        policy=PPOTeacher(task,i%2,checkpoint)
        while task.state.status[0] == 0: task.step(policy.act(task.observe()))
        outcomes.append(dict(seed=seed,mode=i%2,observed_mode=_observed_mode(task, task.records[0]),
                             outcome=next(iter(task.evaluate()['outcomes']))))
    rates={str(m):sum(r['outcome']=='success' and r['observed_mode']==m for r in outcomes if r['mode']==m)/(episodes//2) for m in (0,1)}
    report=dict(checkpoint_sha256=sha256(checkpoint),dynamics=dynamics,box_collision_mode=collision_mode,episodes=episodes,per_mode_success=rates,
        qualified=episodes>=32 and min(rates.values())>=.9,outcomes=outcomes,seed_interval=[seed_base,seed_base+episodes])
    Path(str(checkpoint)+'.qualification.json').write_text(json.dumps(report,indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output')
    parser.add_argument('--resume', help='latest resume.pt; --iterations specifies total target, not additional updates')
    parser.add_argument('--device'); parser.add_argument('--threads',type=int)
    parser.add_argument('--envs',type=int);parser.add_argument('--steps',type=int)
    parser.add_argument('--iterations',type=int);parser.add_argument('--epochs',type=int)
    parser.add_argument('--minibatches',type=int);parser.add_argument('--seed',type=int)
    parser.add_argument('--seed-base',type=int)
    parser.add_argument('--save-interval',type=int,default=100)
    parser.add_argument('--source-dynamics',choices=['nominal','moderate'])
    parser.add_argument('--reward-version',choices=['legacy_v1','pose_v2'])
    parser.add_argument('--minibatch-order',choices=['legacy_reshuffle','official_reuse'])
    parser.add_argument('--box-collision-mode',choices=['analytic','convex_mesh'])
    parser.add_argument('--qualify');parser.add_argument('--eval-episodes',type=int,default=32)
    args=parser.parse_args()
    if args.qualify:
        if args.resume: parser.error('--qualify and --resume are mutually exclusive')
        torch.set_num_threads(args.threads or 2)
        print(json.dumps(qualify(args.qualify,episodes=args.eval_episodes,dynamics=args.source_dynamics or 'moderate'),indent=2));return
    from ppo_resume import read_resume
    recovery = read_resume(args.resume) if args.resume else None
    if recovery and args.iterations is None:
        parser.error('--resume requires explicit --iterations TOTAL')
    config = dict(recovery['checkpoint']['config']) if recovery else asdict(PPOConfig())
    for key in ('envs','steps','iterations','epochs','minibatches','seed','seed_base','source_dynamics','reward_version','minibatch_order','box_collision_mode'):
        if getattr(args,key) is not None: config[key] = getattr(args,key)
    cfg=PPOConfig(**config)
    output=args.output or (str(Path(args.resume).parent) if args.resume else 'results/_local/fada_native/ppo_t1')
    device=args.device or (recovery['runtime']['device'] if recovery else 'cpu')
    torch.set_num_threads(args.threads or (recovery['runtime']['threads'] if recovery else 2))
    import signal
    from threading import Event
    stopped=Event()
    def request_stop(signum, frame):
        stopped.set()
        print('Stop requested; finishing this PPO update and saving full state.',flush=True)
    previous={sig:signal.signal(sig,request_stop) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        train(cfg,output,device=device,save_interval=args.save_interval,resume=args.resume,
              stop_requested=stopped.is_set)
    finally:
        for sig, handler in previous.items(): signal.signal(sig,handler)

if __name__=='__main__': main()
