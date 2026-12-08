import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import cloud_ppo_pose as P

class BudgetTests(unittest.TestCase):
    def run_case(self,regress=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);updates=[]
            def command(cmd,*args):
                if 'cuda-check' in cmd:
                    p=Path(cmd[cmd.index('--root')+1]);p.mkdir();(p/'cuda_resume_check.json').write_text('{"passed":true}')
                elif '--iterations' in cmd:updates.append(int(cmd[cmd.index('--iterations')+1]))
                else:
                    out=Path(cmd[cmd.index('--output')+1]);it=int(out.stem.split('_')[1]);v=it/521
                    if regress and it>=261:v=0
                    report=dict(checkpoint=f'model_{it}.pt',successes=0,mean_waypoints=0.,mean_best_route_progress=v*3,
                        mean_final_orientation_error=.2,per_mode={m:dict(successes=0,mean_waypoints=0.,mean_best_route_progress=v*3) for m in ['0','1']})
                    out.write_text(json.dumps(report))
            with patch.object(P.C,'guarded_command',side_effect=command):P.run(root)
            return updates,json.loads((root/'status.json').read_text())
    def test_hard_budget(self):
        updates,s=self.run_case();self.assertEqual(updates,[131,261,391,521]);self.assertEqual(s['cumulative_training_controls'],400128);self.assertEqual(s['state'],'comparison_complete')
    def test_regression_stops(self):
        updates,s=self.run_case(True);self.assertEqual(updates,[131,261]);self.assertEqual(s['state'],'needs_diagnosis');self.assertEqual(s['best_iteration'],131)

if __name__=='__main__':unittest.main()
