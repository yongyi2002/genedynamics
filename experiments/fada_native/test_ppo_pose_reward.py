"""Reward direction, actual trajectory ordering and exact pose-v2 continuation."""
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
import numpy as np
import torch
import ppo_teacher as P
from test_ppo_resume import assert_tree
from ppo_resume import read_resume

class PoseRewardTests(unittest.TestCase):
    def test_direction_and_legacy(self):
        def r(before=.08,after=.06,angle=.2,success=False,done=False):
            return sum(P.reward_terms('pose_v2',before,after,angle,False,success,done,np.zeros(12)).values())
        self.assertGreater(r(after=.04),r(after=.12))
        self.assertGreater(r(before=.02,after=.01),r(before=.02,after=.04))
        self.assertGreater(r(angle=.1),r(angle=.6))
        self.assertGreater(r(success=True,done=True),r(done=True))
        self.assertLess(r(before=.013,after=.013,angle=0),0) # no parking bonus
        rng=np.random.default_rng(8)
        for _ in range(100):
            before,after=rng.random(2).astype(np.float32);raw=rng.normal(size=12)
            old=20*(before-after)-.01+2*float(True)+10*False-5*(True and not False)-.001*float(np.mean(np.square(np.clip(raw,-1,1))))
            self.assertEqual(old,sum(P.reward_terms('legacy_v1',before,after,0,True,False,True,raw).values()))

    def test_real_source_trajectory_ordering(self):
        from genedynamics.tasks.transfer.teachers import PublicTeacher
        from genedynamics.core.control.transfer import orientation_distance
        results=[]
        for mode in [0,1]:
            scores=[]
            for kind in ['script','zero']:
                seed=190040000+mode;t=P.make_task(seed,'moderate');t.reset((seed,),seed=seed);t.set_modes(mode)
                it=P.OracleInterface(t,mode);teacher=PublicTeacher(t,mode=mode,recipe='upper_clearance');total=0;discounted=0
                for step in range(500):
                    obs=t.observe();it.features(obs);target=it.route[it.waypoint].copy();phase=it.waypoint
                    before=np.linalg.norm(obs['tcp_position'][0]-target)
                    a=teacher.act(obs) if kind=='script' else np.zeros(13)
                    res=t.step(a);after=np.linalg.norm(res.observation['tcp_position'][0]-target);it.features(res.observation)
                    done=bool(res.done[0]);success=done and t.evaluate()['successes']==1
                    angle=orientation_distance(np,res.observation['tcp_rotation'][0],res.observation['goal_rotation'][0])
                    reward=sum(P.reward_terms('pose_v2',before,after,angle,it.waypoint>phase,success,done,a[it.active]/it.high[it.active]).values())
                    total+=reward;discounted+=.99**step*reward
                    if done:break
                row=dict(mode=mode,policy=kind,return_=float(total),discounted=float(discounted),success=t.evaluate()['successes']);results.append(row);scores.append(row)
            self.assertEqual(scores[0]['success'],1);self.assertEqual(scores[1]['success'],0)
            self.assertGreater(scores[0]['return_'],scores[1]['return_']);self.assertGreater(scores[0]['discounted'],scores[1]['discounted'])
        print('POSE_REWARD_PROBES '+json.dumps(results),flush=True)

    def test_pose_resume_and_version_guard(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=P.PPOConfig(envs=2,steps=130,iterations=3,epochs=1,minibatches=2,reward_version='pose_v2')
            P.train(cfg,root/'full',save_interval=1)
            P.train(replace(cfg,iterations=1),root/'split',save_interval=1)
            with self.assertRaisesRegex(ValueError,'configuration differs'):
                P.train(replace(cfg,reward_version='legacy_v1'),root/'split',resume=root/'split/resume.pt')
            P.train(cfg,root/'split',resume=root/'split/resume.pt',save_interval=1)
            a=read_resume(root/'full/resume.pt');b=read_resume(root/'split/resume.pt')
            for k in ('checkpoint','totals','envs','rng','episode_returns','completed_returns'):assert_tree(self,a[k],b[k])

if __name__=='__main__':unittest.main()
