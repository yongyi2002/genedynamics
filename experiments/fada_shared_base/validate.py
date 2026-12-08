"""Bounded local interface acceptance; no optimizer, no training, no success sweep."""
import os,sys,json,hashlib,gc,argparse
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--source-checkpoint',type=Path,required=True)
parser.add_argument('--output',type=Path)
args=parser.parse_args()
REPO=args.repo.resolve()
sys.path.insert(0,str(REPO));sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,torch
import bridge as B
from genedynamics.envs.adapters.transfer_task import instantiate_task
from genedynamics.tasks.transfer.runtime import MechanismSpec
from genedynamics.solvers.single.fada.learning.source_training import SourceTaskPolicy
from genedynamics.solvers.single.fada.learning.task_training import portable_history
from genedynamics.learning.datasets.transfer.chart import set_observation_chart,active_observation_chart,portable_observation
from genedynamics.solvers.single.cross_ebdm.learning.response import public_frame,response_windows
from genedynamics.solvers.single.cross_ebdm.learning.task_transport import PublicTaskResidualTransport
from genedynamics.solvers.single.cross_ebdm.learning.residual_transport import PublicTransportSpec
from genedynamics.solvers.single.cross_ebdm.learning.task_response import PublicTaskIssuedResponseEnsemble
ROOT=REPO;OUT=(args.output or ROOT/'results/_local/fada_shared_base/interface_validation').resolve();OUT.mkdir(parents=True,exist_ok=True)
CP=args.source_checkpoint.resolve();before=hashlib.sha256(CP.read_bytes()).hexdigest();ck=torch.load(CP,map_location='cpu',weights_only=False);torch.set_num_threads(1)
results=[];records=[];fixtures=[];steps=40;window_count=0;response_count=0

def rejects(fn):
    try:fn()
    except (ValueError,RuntimeError,IndexError):return True
    raise AssertionError('Invalid input was accepted')

def clone_public(p):return {k:np.asarray(v).copy() for k,v in p.items()}

for robot in ('panda','xarm7'):
 for mech in ('nominal','shifted'):
  for mode in (0,1):
   seed=21870000+len(results);np.random.seed(seed);torch.manual_seed(seed)
   mechanism=MechanismSpec(servo_gain=1 if mech=='nominal' else .65,delay_steps=0 if mech=='nominal' else 3,payload_mass=.5 if mech=='nominal' else .8)
   task=instantiate_task('T1',robot=robot,mechanism_spec=mechanism,seed=seed,history_len=30,config_overrides={'box_collision_mode':'convex_mesh'});task.reset((seed,),seed=seed,modes=[mode])
   set_observation_chart('task_joint_v1');reference=SourceTaskPolicy.from_checkpoint(ck,task=task,device='cpu');actor=B.SharedBaseActor(ck,task,mode)
   p=clone_public(task.observe());raw=[p];actions=[];first_action=None
   for tick in range(steps):
    expected=reference.act(portable_history(task));old_memory=actor.memory.last_tick.copy()
    set_observation_chart('task_v0' if tick%2 else 'task_joint_v1');selected=actor.act(task.observe());assert active_observation_chart()==('task_v0' if tick%2 else 'task_joint_v1')
    assert np.array_equal(expected,selected),(robot,mech,mode,tick,float(np.max(np.abs(expected-selected))))
    memory=actor.memory.get_state();again=actor.act(task.observe());assert np.array_equal(again,selected);assert np.array_equal(actor.memory.last_tick,memory['last_tick']);assert len(actor.history)==min(tick+1,30)
    if first_action is None:first_action=selected.copy()
    actions.append(selected[0].copy());task.step(selected);raw.append(clone_public(task.observe()));set_observation_chart('task_joint_v1')
    if task.state.status[0]!=0:break
   assert len(actions)==steps,'Unexpected early termination in interface prefix'
   assert actor.transport_calls==0
   row=B.RawT1Record(dict(version=B.PROTOCOL,task='T1',robot=robot,mode=mode,seed=seed,permission='source' if robot=='panda' and mech=='nominal' else 'B_log',purpose='fit',chart='shared13',controls=len(actions),recording_end='budget_stop'),{k:np.concatenate([p[k] for p in raw]) for k in raw[0]},np.asarray(actions))
   name=f'{robot}_{mech}_mode{mode}';dest=OUT/'records'/name
   if dest.exists():assert B.RawT1Record.load(dest).digest==row.digest
   else:row.save(dest)
   assert B.RawT1Record.load(dest).digest==row.digest
   records.append(row);fixtures.append((robot,mode,raw[0],first_action))
   f=B.fada_data(row);d=B.icdt_data(row);digest=row.digest
   set_observation_chart('task_joint_v1');assert np.array_equal(f.obs,portable_observation(row.public,spec=task.spec));assert f.current_command.shape==(steps+1,67)
   set_observation_chart('task_v0');official=response_windows(row.public,row.requests,body=robot,task='T1',calibration_context=[0,0,0],spec=B.PublicResponseSpec())
   for k in official:assert np.array_equal(d[k],official[k]),k
   set_observation_chart('task_joint_v1');d2=B.icdt_data(row);f2=B.fada_data(row)
   for k in official:assert np.array_equal(d[k],d2[k]),k
   assert np.array_equal(f.obs,f2.obs) and row.digest==digest
   ds=B.TaskWindowDataset([f],history_len=30,pred_horizon_k=6)
   for t in range(len(ds)):
    v=ds[t];assert np.array_equal(v['target_actions'].numpy(),row.requests[t:t+6]);assert np.array_equal(v['future_observations'].numpy(),f.obs[t+1:t+7]);assert np.array_equal(v['history_act'][-1].numpy(),row.public['previous_action'][t]);assert int(v['history_valid_mask'].sum())==min(t+1,30)
   assert np.array_equal(d['ticks'],np.arange(steps-10+1));assert np.allclose(d['commands']*B.BOUNDS,row.requests[d['ticks'][:,None]+np.arange(10)],rtol=0,atol=1e-7)
   # Forward-only consumer checks. True future is an offline IDM label/input only.
   v=ds[0]
   backend=reference.solver.backend
   from genedynamics.solvers.single.fada.learning.adaptation import _normalize_idm_if_enabled
   # Use the backend's already declared statistics in the same formula as adaptation.
   ho=v['history_obs'][None];ha=v['history_act'][None];co=v['current_command'][None];fo=v['future_observations'][None]
   if backend.io_normalization:
    ho=(ho-backend.stats['obs']['mean'])/backend.stats['obs']['std'];ha=(ha-backend.stats['act']['mean'])/backend.stats['act']['std'];co=(co-backend.stats['cmd']['mean'])/backend.stats['cmd']['std'];fo=(fo-backend.stats['obs']['mean'])/backend.stats['obs']['std']
   with torch.inference_mode():pred=reference.model.predict_idm_actions(ho,ha,co,fo,history_valid_mask=v['history_valid_mask'][None]);assert pred.shape==(1,6,13) and torch.isfinite(pred).all()
   rsp=PublicTaskIssuedResponseEnsemble(B.PublicResponseSpec()).eval()
   with torch.inference_mode():pred=rsp(torch.from_numpy(d['features'][:1]),torch.from_numpy(d['commands'][:1]));assert pred.shape[-1]==20 and torch.isfinite(pred).all()
   # Reset + first-action replay and skipped tick rejection.
   actor.reset();task.reset((seed,),seed=seed,modes=[mode]);assert np.array_equal(actor.act(task.observe()),first_action)
   bad=clone_public(task.observe());bad['elapsed_seconds'][:]=.04;rejects(lambda:actor.act(bad))
   bad=clone_public(task.observe());bad['tcp_position'][0,0]+=.001;rejects(lambda:actor.act(bad))
   result=dict(case=name,controls=len(actions),bitwise_action_parity=True,raw_sha256=digest,fada_windows=len(ds),icdt_windows=len(d['ticks']),chart_independent=True,reset_replay_exact=True)
   results.append(result);window_count+=len(ds);response_count+=len(d['ticks']);print(json.dumps(result),flush=True)
   del task,reference,actor,rsp;gc.collect()
# Combined dataset cannot cross episodes, and records must reject private fields/receipt edits.
trajectories=[B.fada_data(r) for r in records];ds=B.TaskWindowDataset(trajectories,history_len=30,pred_horizon_k=6);offset=0
for tr in trajectories:
 assert int(ds[offset]['history_valid_mask'].sum())==1;assert np.array_equal(ds[offset]['history_act'][-1].numpy(),tr.previous_issued[0]);offset+=len(tr.actions)-5
r=records[0];bad=dict(r.public,hidden_delay=np.zeros((41,1)));rejects(lambda:B.RawT1Record(dict(r.metadata),bad,r.requests));bad={k:v.copy() for k,v in r.public.items()};bad['previous_request'][2,0]+=.001;rejects(lambda:B.RawT1Record(dict(r.metadata),bad,r.requests));badm=dict(r.metadata,mechanism='private');rejects(lambda:B.RawT1Record(badm,r.public,r.requests))
# Native zero-initialized transport forward (no fitting) and forced fallback.
bank=B.SharedSourceBank([r for r in records if r.metadata['permission']=='source']);transport=PublicTaskResidualTransport(spec=PublicTransportSpec(residual_scale=.025)).eval();binding=dict(protocol=B.PROTOCOL,role='interface_test_only');checks=[]
for robot,mode,public,expected in fixtures:
 task=instantiate_task('T1',robot=robot,history_len=30,config_overrides={'box_collision_mode':'convex_mesh'})
 actor=B.SharedBaseActor(ck,task,mode,correction_enabled=True,transport=transport,bank=bank,transport_binding=binding,maximum_query_distance=1e9)
 value=actor.act(public);assert actor.transport_calls==1;assert actor.last_diagnostic['reason']=='zero_residual';assert np.array_equal(value,expected)
 # The runtime batch feeds the real ICDT transport and has training-reference fields.
 b=actor.last_diagnostic['batch'];assert b['base_proto'].shape==(1,10,13) and b['own_context'].shape==(1,9) and b['task_reference'].shape==(1,13)
 actor.reset();actor.bank=type('MissingSource',(),{'query':lambda self,*args:(None,np.array([np.inf]),np.array([-1]))})() ;value=actor.act(public);assert actor.transport_calls==0 and actor.last_diagnostic['reason']=='source_fallback';assert np.array_equal(value,expected)
 checks.append(dict(robot=robot,mode=mode,zero_residual_exact=True,source_fallback_exact=True))
 del task,actor;gc.collect()
class Nudge(torch.nn.Module):
 response_spec=B.PublicResponseSpec()
 def forward(self,target,source,commands,proto,phase,context):
  v=proto.clone();v[:,:,0]+=torch.where(v[:,:,0]>=0,-.001,.001);return v
robot,mode,public,expected=fixtures[0];task=instantiate_task('T1',robot=robot,history_len=30)
a=B.SharedBaseActor(ck,task,mode,correction_enabled=True,transport=Nudge(),bank=bank,transport_binding=binding,maximum_query_distance=1e9)
y=a.act(public);assert a.last_diagnostic['reason']=='corrected';assert not np.array_equal(y,expected);assert np.array_equal(y[:,1:],expected[:,1:]);assert np.allclose(np.abs(y[:,0]-expected[:,0]),.00008,atol=1e-8);assert a.transport_calls==1;assert np.array_equal(a.act(public),y) and a.transport_calls==1
# Future-label perturbation must not modify features at an earlier tick.
r=records[0];pub={k:v.copy() for k,v in r.public.items()};pub['tcp_position'][10,0]+=.001;altered=B.RawT1Record(dict(r.metadata),pub,r.requests)
assert np.array_equal(B.icdt_data(r)['features'][0],B.icdt_data(altered)['features'][0]);assert not np.array_equal(B.icdt_data(r)['targets'][0],B.icdt_data(altered)['targets'][0])
v0=B.TaskWindowDataset([B.fada_data(r)],history_len=30,pred_horizon_k=6)[4];v1=B.TaskWindowDataset([B.fada_data(altered)],history_len=30,pred_horizon_k=6)[4]
assert torch.equal(v0['history_obs'],v1['history_obs']) and torch.equal(v0['current_command'],v1['current_command']);assert not torch.equal(v0['future_observations'],v1['future_observations'])
assert hashlib.sha256(CP.read_bytes()).hexdigest()==before
summary=dict(no_training=True,optimizer_steps=0,no_aws=True,scope='Interface prefixes only; not a task-success evaluation or trained ICDT comparison',episodes=len(results),controls=sum(x['controls'] for x in results),max_absolute_action_error=0.,cases=results,fada_windows=window_count,icdt_windows=response_count,correction_checks=checks,checkpoint_sha256=before,checkpoint_unchanged=True,raw_data_saved=True,source_bank_protocol=B.PROTOCOL,negative_schema_checks=True,nonzero_correction_fixture=True,future_label_causality=True)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print('VALIDATION_COMPLETE',flush=True)
