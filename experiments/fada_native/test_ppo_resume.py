"""Real MuJoCo/PPO continuation: exact CPU parity, crash recovery and guardrails."""
from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
import ppo_teacher as P
import ppo_resume as R


def assert_tree(test, a, b):
    if torch.is_tensor(a):
        test.assertTrue(torch.equal(a,b), 'tensor differs')
    elif isinstance(a,np.ndarray):
        np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        test.assertEqual(a.keys(),b.keys())
        for k in a: assert_tree(test,a[k],b[k])
    elif isinstance(a,(list,tuple)):
        test.assertEqual(len(a),len(b))
        for x,y in zip(a,b):assert_tree(test,x,y)
    else: test.assertEqual(a,b)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.tmp=tempfile.TemporaryDirectory(prefix='ppo_resume_test_')
        self.root=Path(self.tmp.name)
        self.cfg=P.PPOConfig(envs=2,steps=130,iterations=5,epochs=1,minibatches=2)

    def tearDown(self):self.tmp.cleanup()

    def compare(self,a,b):
        left=R.read_resume(a/'resume.pt');right=R.read_resume(b/'resume.pt')
        for k in ('checkpoint','totals','serial','envs','episode_returns','completed_returns','rng'):
            with self.subTest(field=k):assert_tree(self,left[k],right[k])
        def metrics(path):
            return [{k:v for k,v in json.loads(line).items() if k!='seconds'}
                    for line in (path/'metrics.jsonl').read_text().splitlines()]
        assert_tree(self,metrics(a),metrics(b))
        self.assertEqual(left['totals']['controls'],self.cfg.iterations*self.cfg.steps*self.cfg.envs)
        self.assertGreater(left['totals']['episodes'],0)

    def test_extend_completed_run_exactly(self):
        full,split=self.root/'full',self.root/'split'
        P.train(self.cfg,full,save_interval=1)
        P.train(replace(self.cfg,iterations=2),split,save_interval=1)
        P.train(self.cfg,split,resume=split/'resume.pt',save_interval=1)
        self.compare(full,split)
        manifest=json.loads((split/'manifest.json').read_text())
        self.assertTrue(manifest['complete'])
        self.assertEqual([r['iteration'] for r in manifest['checkpoints']],list(range(6)))

    def test_crash_rolls_back_only_uncommitted_tail(self):
        full,split=self.root/'full',self.root/'crash'
        P.train(self.cfg,full,save_interval=2)
        original=P.update;calls=0
        def crash(*args,**kwargs):
            nonlocal calls
            calls+=1
            result=original(*args,**kwargs)
            if calls==4: raise RuntimeError('simulated interruption during update')
            return result
        with patch.object(P,'update',side_effect=crash):
            with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                P.train(self.cfg,split,save_interval=2)
        self.assertEqual(R.read_resume(split/'resume.pt')['checkpoint']['iteration'],2)
        # Iteration 3 was logged but not committed. Even a torn final log write is recoverable.
        with (split/'metrics.jsonl').open('a') as f:f.write('{"iteration":')
        P.train(self.cfg,split,resume=split/'resume.pt',save_interval=2)
        self.compare(full,split)

    def test_guardrails_and_legacy_loading(self):
        out=self.root/'run'
        P.train(replace(self.cfg,iterations=1),out,save_interval=1)
        before=(out/'manifest.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'configuration differs'):
            P.train(replace(self.cfg,envs=4),out,resume=out/'resume.pt')
        with self.assertRaisesRegex(ValueError,'total target'):
            P.train(replace(self.cfg,iterations=1),out,resume=out/'resume.pt')
        with self.assertRaisesRegex(ValueError,'legacy/inference'):
            P.train(self.cfg,out,resume=out/'model_1.pt')
        torch.set_num_threads(1)
        with self.assertRaisesRegex(ValueError,'runtime/code differs'):
            P.train(self.cfg,out,resume=out/'resume.pt')
        torch.set_num_threads(2)
        with R.training_lock(out):
            with self.assertRaisesRegex(ValueError,'another PPO trainer'):
                P.train(self.cfg,out,resume=out/'resume.pt')
        self.assertEqual(before,(out/'manifest.json').read_bytes())
        # Existing inference-only model format still works.
        task=P.make_task(100000090,'moderate');task.reset((100000090,),seed=100000090)
        self.assertTrue(np.isfinite(P.PPOTeacher(task,0,out/'model_1.pt').act(task.observe())).all())
        with (out/'model_1.pt').open('ab') as f:f.write(b'changed')
        with self.assertRaisesRegex(ValueError,'checksum differs'):
            P.train(self.cfg,out,resume=out/'resume.pt')

    def test_real_sigterm_and_cli_resume(self):
        out=self.root/'signal';script=Path(P.__file__).resolve()
        command=[sys.executable,str(script),'--output',str(out),'--envs','2','--steps','130',
                 '--iterations','100','--epochs','1','--minibatches','2','--save-interval','1','--threads','2']
        with (self.root/'child.log').open('w') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,JAX_PLATFORMS='cpu'))
            try:
                deadline=time.monotonic()+30
                while time.monotonic()<deadline:
                    if child.poll() is not None:self.fail('child stopped before signal: '+(self.root/'child.log').read_text())
                    if (out/'model_2.pt').exists():break
                    time.sleep(.02)
                else:self.fail('child did not reach two updates')
                child.send_signal(signal.SIGTERM)
                self.assertEqual(child.wait(timeout=30),0)
            finally:
                if child.poll() is None:child.kill();child.wait()
        state=R.read_resume(out/'resume.pt')
        self.assertFalse(json.loads((out/'manifest.json').read_text())['complete'])
        saved=state['checkpoint']['iteration']
        self.assertGreaterEqual(saved,2)
        # Keep the declared 100-update budget; stop after one continuation update via SIGTERM again.
        with (self.root/'resume.log').open('w') as log:
            child=subprocess.Popen([sys.executable,str(script),'--resume',str(out/'resume.pt'),
                    '--iterations','100','--save-interval','1'],stdout=log,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+30
                while time.monotonic()<deadline:
                    if child.poll() is not None:self.fail('resume CLI exited unexpectedly: '+(self.root/'resume.log').read_text())
                    if (out/f'model_{saved+1}.pt').exists():break
                    time.sleep(.02)
                else:self.fail('CLI resume made no progress')
                child.send_signal(signal.SIGTERM);self.assertEqual(child.wait(timeout=30),0)
            finally:
                if child.poll() is None:child.kill();child.wait()
        end=R.read_resume(out/'resume.pt')['checkpoint']['iteration']
        self.assertGreater(end,saved)
        # Independent continuous process uses the same total budget, stopping at the same boundary.
        count=0
        def stop():
            nonlocal count
            count+=1
            return count==end
        full=self.root/'continuous'
        P.train(replace(self.cfg,iterations=100),full,save_interval=1,stop_requested=stop)
        left=R.read_resume(full/'resume.pt');right=R.read_resume(out/'resume.pt')
        for k in ('checkpoint','totals','serial','envs','episode_returns','completed_returns','rng'):
            with self.subTest(field=k):assert_tree(self,left[k],right[k])

if __name__=='__main__':unittest.main()
