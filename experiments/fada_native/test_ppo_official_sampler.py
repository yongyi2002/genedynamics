"""Official permutation, opt-in collision and exact continuation guards."""
from dataclasses import replace
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
import torch
import ppo_teacher as P
import ppo_resume as R
from test_ppo_resume import assert_tree

class OfficialSamplerTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)

    def test_permutation_contract_and_legacy_default(self):
        cfg=P.PPOConfig(epochs=3,minibatches=4,minibatch_order='official_reuse')
        torch.manual_seed(42);expected=torch.randperm(16)
        torch.manual_seed(42);actual=list(P.minibatch_indices(16,cfg,'cpu'))
        for epoch in range(3):self.assertTrue(torch.equal(torch.cat(actual[epoch*4:(epoch+1)*4]),expected))
        torch.manual_seed(42);expected=[torch.randperm(16) for _ in range(3)]
        torch.manual_seed(42);actual=list(P.minibatch_indices(16,replace(cfg,minibatch_order='legacy_reshuffle'),'cpu'))
        for epoch in range(3):self.assertTrue(torch.equal(torch.cat(actual[epoch*4:(epoch+1)*4]),expected[epoch]))
        self.assertEqual(P.PPOConfig().minibatch_order,'legacy_reshuffle')
        with self.assertRaises(ValueError):list(P.minibatch_indices(15,cfg,'cpu'))

    def test_official_collision_resume_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=P.PPOConfig(envs=2,steps=130,iterations=4,epochs=2,minibatches=2,
                minibatch_order='official_reuse',box_collision_mode='convex_mesh')
            P.train(cfg,root/'full',save_interval=1)
            P.train(replace(cfg,iterations=2),root/'split',save_interval=1)
            ck=P.train(cfg,root/'split',resume=root/'split/resume.pt',save_interval=1)
            left=R.read_resume(root/'full/resume.pt');right=R.read_resume(root/'split/resume.pt')
            for key in ('checkpoint','totals','serial','envs','rng'):assert_tree(self,left[key],right[key])
            self.assertGreater(left['totals']['episodes'],0)
            with self.assertRaisesRegex(ValueError,'minibatch_order'):
                P.train(replace(cfg,iterations=5,minibatch_order='legacy_reshuffle'),root/'split',resume=root/'split/resume.pt')
            with self.assertRaisesRegex(ValueError,'box_collision_mode'):
                P.train(replace(cfg,iterations=5,box_collision_mode='analytic'),root/'split',resume=root/'split/resume.pt')
            with patch.object(P,'make_task',wraps=P.make_task) as make:
                q=P.qualify(ck,episodes=2,seed_base=190060000)
                self.assertTrue(all(c.kwargs['box_collision_mode']=='convex_mesh' for c in make.call_args_list))
            self.assertFalse(q['qualified'])
            self.assertEqual(q['box_collision_mode'],'convex_mesh')
            import cloud_ppo_stage as cloud
            with patch.object(P,'make_task',wraps=P.make_task) as make:
                report=cloud.evaluate(ck,root/'eval.json',episodes=2,seed_base=190060002)
                self.assertTrue(all(c.kwargs['box_collision_mode']=='convex_mesh' for c in make.call_args_list))
            self.assertEqual(report['box_collision_mode'],'convex_mesh')

if __name__=='__main__':unittest.main()
