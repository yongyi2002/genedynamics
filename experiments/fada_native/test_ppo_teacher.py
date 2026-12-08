"""Local interface smoke tests; deliberately unqualified PPO is never a result."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
import ppo_teacher as P
import ppo_integration as I
import release_source as RS
import run_fada_native as N
from vector_windows import VectorWindows, VectorLabels


class PPOIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory(prefix='fada_ppo_test_')
        cls.root = Path(cls.tmp.name)
        cls.ckpt = P.train(P.PPOConfig(envs=2, steps=260, iterations=2, epochs=1,
                            minibatches=2), cls.root/'oracle', save_interval=1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_gae_episode_boundary(self):
        a,r=P.gae(torch.tensor([[1.],[2.]]),torch.tensor([[3.],[4.]]),
                  torch.tensor([[1.],[0.]]),torch.tensor([10.]),1.,1.)
        torch.testing.assert_close(r,torch.tensor([[1.],[12.]]))

    def test_training_and_qualification_gate(self):
        first=torch.load(self.ckpt.parent/'model_0.pt',weights_only=False)
        last=torch.load(self.ckpt,weights_only=False)
        for prefix in ('actor','critic'):
            self.assertTrue(any(not torch.equal(v,last['model'][k])
                for k,v in first['model'].items() if k.startswith(prefix)))
        manifest=json.loads((self.ckpt.parent/'manifest.json').read_text())
        self.assertGreater(manifest['totals']['episodes'],0)
        report=P.qualify(self.ckpt,episodes=2)
        self.assertFalse(report['qualified'])
        args=SimpleNamespace(teacher_kind='ppo',oracle_checkpoint=str(self.ckpt),
            source_dynamics='moderate',suboptimal_checkpoints=1,suboptimal_ratio=1.,oracle_smoke=False)
        with self.assertRaisesRegex(ValueError,'qualification'): I.identity(args)
        args.oracle_smoke=True
        ident=I.identity(args)
        self.assertNotIn(str(self.ckpt),[v['path'] for v in ident['suboptimal']])

    def test_reload_and_branch_isolation(self):
        from genedynamics.envs.adapters.transfer_task import CpuTaskAdapter
        t=P.make_task(100000099,'moderate');t.reset((100000099,),seed=100000099);t.set_modes(0)
        p=P.PPOTeacher(t,0,self.ckpt);q=P.PPOTeacher(t,0,self.ckpt)
        np.testing.assert_array_equal(p.act(t.observe()),q.act(t.observe()))
        before=t.observe()['tcp_position'].copy();phase=p.waypoint
        b=CpuTaskAdapter(t.spec,mechanism_spec=t._provider.mechanism,seed=0,history_len=t.history_len)
        b.restore_checkpoint(t.get_checkpoint());fork=p.fork(b)
        expected=p.act(t.observe());np.testing.assert_array_equal(fork.act(b.observe()),expected)
        for _ in range(6): b.step(fork.act(b.observe()))
        np.testing.assert_array_equal(before,t.observe()['tcp_position'])
        self.assertEqual(phase,p.waypoint)
        self.assertIs(fork.model,p.model)

    def test_routing_semantics(self):
        class Marker:
            def __init__(self,n): self.n=n
            def __len__(self):return 10
            def sample(self,n,generator=None):return {'x':torch.full((n,1),self.n)}
        for mixed in (False,True):
            b=RS.route_bundle(Marker(1),Marker(2) if mixed else None,Marker(3) if mixed else None,
                32,suboptimal=Marker(4),suboptimal_shadows=Marker(5))
            self.assertNotIn(4,b['planner']['x'].unique().tolist())
            self.assertNotIn(2,b['planner']['x'].unique().tolist())
            self.assertEqual(b['idm_sources']['suboptimal']['x'].unique().item(),4)
            self.assertEqual(b['idm_sources']['suboptimal_expert']['x'].unique().item(),5)
            self.assertEqual(sum(b['planner_counts'].values()),32)
            self.assertEqual(sum(b['idm_counts'].values()),32)

    def test_collection_fada_update_reload_and_spawn(self):
        from genedynamics.learning.datasets.transfer.chart import set_observation_chart
        from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy
        from genedynamics.solvers.single.fada.learning.task_training import portable_history
        set_observation_chart('task_joint_v1')
        N.R=N.load_base('t1');N.R.CONTEXT,N.R.MEMORY='memory','generic';N.R.ACTION_DECODER=None
        N.ARGS=SimpleNamespace(task='t1',source_recipe='release',interface='task_space',
            source_dynamics='moderate',teacher_kind='ppo',oracle_checkpoint=str(self.ckpt),
            observation_chart='task_joint_v1',device='cpu',planner_obs_loss_coef=0.)
        N.install_interface();I.install(N)
        setup=N.worker_setup()
        self.assertEqual(setup['args']['teacher_kind'],'ppo')
        jobs=[dict(checkpoint_path=None,behavior_checkpoint=str(self.ckpt.parent/'model_0.pt'),
              env_index=i,fixed_mode=i,steps=12,seed_base=24000000+i*100,
              seed_block=12,noise_seed=i,sigma=0.) for i in range(2)]
        serial,_=RS.run_jobs(jobs,setup,0)
        spawned,_=RS.run_jobs(jobs,setup,2)
        for a,b in zip(serial,spawned):
            self.assertEqual(a['counts'],b['counts'])
            np.testing.assert_array_equal(a['groups'][0]['trajectory'].actions,b['groups'][0]['trajectory'].actions)
            for x,y in zip(a['groups'][0]['labels'],b['groups'][0]['labels']):
                for k in x: torch.testing.assert_close(x[k],y[k],rtol=0,atol=0)
        # Failures are ONLY tensor fixtures here, never labeled successful or qualified.
        rows=[r['groups'][0]['trajectory'] for r in serial]
        labels=[x for r in serial for x in r['groups'][0]['labels']]
        real=VectorWindows(rows,history_len=30,pred_horizon_k=6);shadow=VectorLabels(labels)
        trainer=N.release_trainer(rows)
        for mixed in (False,True):
            bundle=RS.route_bundle(real,real if mixed else None,shadow if mixed else None,8,
                                    suboptimal=real,suboptimal_shadows=shadow)
            metrics=trainer.step(bundle)
            self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        ckpt=self.root/'fada.pt';torch.save(trainer.checkpoint(),ckpt)
        t=P.make_task(24000100,'moderate');t.reset((24000100,),seed=24000100);t.set_modes(0)
        policy=SourceTaskPolicy.from_checkpoint(torch.load(ckpt,weights_only=False),task=t,
                                                device='cpu',memory_factory=N.R.memory_factory())
        action=policy.act(portable_history(t));self.assertTrue(np.isfinite(action).all());t.step(action)
        jobs[0].update(checkpoint_path=str(ckpt),behavior_checkpoint=None,sigma=.05)
        online,_=RS.run_jobs(jobs[:1],setup,0)
        self.assertEqual(online[0]['counts']['student_controls'],12)
        self.assertEqual(online[0]['counts']['labels'],12)
        N.ARGS.teacher_kind='scripted';I.install(N)
        self.assertIs(N.R.teacher_factory,N.R._scripted_teacher_factory)

if __name__=='__main__':unittest.main()
