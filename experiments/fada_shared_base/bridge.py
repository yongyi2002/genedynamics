"""Experimental T1 shared FADA base and ICDT residual seam; no training API.

All encoders are explicit and never change the repository's global chart.
The phase/reference monitor is FADA's public memory, not the xArm path base.
"""
from dataclasses import dataclass
from types import MappingProxyType
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from genedynamics.learning.datasets.transfer.chart import PORTABLE_FIELDS,joint_entries
from genedynamics.solvers.single.fada import FADASolver
from genedynamics.solvers.single.fada.learning.source_training import bind_source_action
from genedynamics.solvers.single.fada.learning.task_training import TaskTrajectory,TaskWindowDataset
from genedynamics.tasks.transfer.observation import PublicControllerMemory,context_sequence,obstacle_routes
from genedynamics.tasks.transfer.specs import task_spec
from genedynamics.solvers.single.cross_ebdm.learning.response import PUBLIC_FIELDS,PublicResponseSpec,features,rotation_log,DELTA_SCALE
from genedynamics.solvers.single.cross_ebdm.learning.residual_transport import BOUNDS
from genedynamics.solvers.single.cross_ebdm.learning.skill_bank import semantic_embedding

PROTOCOL='t1-fada-base-public-memory-v1'
SHAPES=dict(joint_position=(7,),joint_velocity=(7,),tcp_position=(3,),tcp_rotation=(3,3),tcp_twist=(6,),measured_wrench=(6,),goal_position=(3,),goal_rotation=(3,3),previous_action=(13,),previous_request=(13,),reference_position=(3,),reference_rotation=(3,3),elapsed_seconds=(1,),body_position=(3,),body_twist=(6,),controller_feedback=(2,))

def validate_public(public,n):
    if set(public)!=PUBLIC_FIELDS:raise ValueError('exact public sensor fields required')
    if any(np.shape(public[k])!=(n,*s) or not np.isfinite(public[k]).all() for k,s in SHAPES.items()):raise ValueError('finite fixed-arm T1 public arrays required')

def physical35(public):
    n=len(public['tcp_position'])
    return np.concatenate([np.asarray(public[k]).reshape(n,-1) for k in PORTABLE_FIELDS],axis=-1).astype(np.float32)

def fada56(public,spec):
    # The native online history stores raw joints as float32 before encoding.
    q=np.asarray(public['joint_position'],np.float32);v=np.asarray(public['joint_velocity'],np.float32)
    return np.concatenate((physical35(public),joint_entries(q,v,spec)),axis=-1).astype(np.float32)

def icdt_frames(public,body,spec):
    """Pinned public_frame formula with an explicit task_v0 base encoder."""
    n=len(public['tcp_position']);validate_public(public,n)
    if body not in ('panda','xarm7'):raise ValueError('qualified fixed-arm bodies only')
    obs=physical35(public);obs[:,:3]/=.5;obs[:,12:15]/=.08;obs[:,15:18]/=.4;obs[:,18:21]/=25.;obs[:,21:24]/=4.
    joints=[]
    for key,scale in (('joint_position',np.pi),('joint_velocity',3.)):
        a=np.asarray(public[key],np.float32);width=a.shape[1]
        if width>spec.maximum_joints:raise ValueError('joint padding too small')
        val=np.zeros((n,spec.maximum_joints),np.float32);mask=np.zeros_like(val);val[:,:width]=a/scale;mask[:,:width]=1;joints.extend((val,mask))
    reference=np.concatenate((np.asarray(public['reference_position'])/.5,np.asarray(public['reference_rotation']).reshape(n,9)),axis=1)
    goal=np.concatenate((np.asarray(public['goal_position'])/.5,np.asarray(public['goal_rotation']).reshape(n,9)),axis=1)
    actions=np.concatenate((np.asarray(public['previous_action'])/BOUNDS,np.asarray(public['previous_request'])/BOUNDS),axis=1)
    return np.concatenate((obs,reference,goal,np.asarray(public['elapsed_seconds']).reshape(n,1)/20.,actions,*joints),axis=1).astype(np.float32)

@dataclass(frozen=True)
class RawT1Record:
    """New explicit schema supports Panda dynamics targets and xArm targets."""
    metadata:dict
    public:dict
    requests:np.ndarray
    def __post_init__(self):
        m=dict(self.metadata);keys={'version','task','robot','mode','seed','permission','purpose','chart','controls','recording_end'}
        if set(m)!=keys or m['version']!=PROTOCOL or m['task']!='T1' or m['robot'] not in ('panda','xarm7') or m['mode'] not in (0,1):raise ValueError('explicit T1 record metadata required')
        if m['permission'] not in ('B_log','source') or m['purpose'] not in ('fit','validation') or m['chart']!='shared13' or m['recording_end'] not in ('budget_stop','terminal'):raise ValueError('invalid record permissions or chart')
        n=m['controls']
        if type(n)!=int or not 1<=n<=750 or type(m['seed'])!=int or m['seed']<0:raise ValueError('invalid control count or seed')
        r=np.array(self.requests,dtype=np.float32,copy=True);p={k:np.array(v,dtype=np.float32,copy=True) for k,v in self.public.items()}
        validate_public(p,n+1)
        if r.shape!=(n,13) or not np.isfinite(r).all():raise ValueError('one physical request per transition')
        if np.any(np.abs(r[:,:3])>.120001) or np.any(np.abs(r[:,3:6])>.600001) or np.any(np.abs(r[:,6:12])>1.000001) or np.any(r[:,12]!=0):raise ValueError('T1 physical request Box exceeded')
        if not np.allclose(p['elapsed_seconds'][:,0],np.arange(n+1)*.02,atol=1e-6,rtol=0):raise ValueError('cold reset and consecutive public ticks required')
        if np.any(p['previous_action'][0]) or np.any(p['previous_request'][0]):raise ValueError('fresh episode required')
        if not np.array_equal(p['previous_request'][1:],r):raise ValueError('request receipts differ')
        for k in ('tcp_rotation','goal_rotation','reference_rotation'):
            if not np.allclose(p[k]@np.swapaxes(p[k],-1,-2),np.eye(3),atol=1e-5) or not np.allclose(np.linalg.det(p[k]),1,atol=1e-5):raise ValueError('proper rotations required')
        for v in (*p.values(),r):v.setflags(write=False)
        object.__setattr__(self,'metadata',MappingProxyType(m));object.__setattr__(self,'public',MappingProxyType(p));object.__setattr__(self,'requests',r)
    @property
    def digest(self):
        h=hashlib.sha256(json.dumps(dict(self.metadata),sort_keys=True).encode())
        for k,v in sorted({**self.public,'requests':self.requests}.items()):h.update(k.encode());h.update(str(v.shape).encode());h.update(v.tobytes())
        return h.hexdigest()
    def save(self,path):
        path=Path(path);path.mkdir(parents=True,exist_ok=False)
        (path/'metadata.json').write_text(json.dumps(dict(self.metadata),indent=2));np.savez_compressed(path/'public.npz',requests=self.requests,**{'public.'+k:v for k,v in self.public.items()});(path/'sha256').write_text(self.digest)
    @classmethod
    def load(cls,path):
        path=Path(path)
        with np.load(path/'public.npz',allow_pickle=False) as z:
            if set(z.files)!={'requests'}|{'public.'+k for k in PUBLIC_FIELDS}:raise ValueError('unknown serialized arrays')
            row=cls(json.loads((path/'metadata.json').read_text()),{k:z['public.'+k] for k in PUBLIC_FIELDS},z['requests'])
        if row.digest!=(path/'sha256').read_text():raise ValueError('record digest mismatch')
        return row

def fada_data(row):
    p=row.public;m=row.metadata;spec=task_spec('T1',robot=m['robot']);n=len(row.requests)+1
    cmd=np.concatenate((p['goal_position'],p['goal_rotation'].reshape(n,9),np.repeat(np.eye(2,dtype=np.float32)[m['mode']:m['mode']+1],n,axis=0),context_sequence(p,spec,m['mode'])),axis=1).astype(np.float32)
    return TaskTrajectory(fada56(p,spec),row.requests.copy(),cmd,p['previous_action'].copy(),'shared_raw_'+row.digest)

def icdt_data(row,spec=None):
    """Native response labels; target futures are labels, never actor inputs."""
    spec=spec or PublicResponseSpec();p=row.public;n=len(row.requests);t=np.arange(max(0,n-spec.horizon+1));future=t+spec.horizon
    f=icdt_frames(p,row.metadata['robot'],spec);rotation=p['tcp_rotation'];dr=rotation_log(rotation[future]@np.swapaxes(rotation[t],-1,-2))
    delta=np.concatenate((p['tcp_position'][future]-p['tcp_position'][t],dr,p['tcp_twist'][future]-p['tcp_twist'][t],p['measured_wrench'][future]-p['measured_wrench'][t]),axis=1)
    wrench=p['measured_wrench'][t[:,None]+np.arange(1,spec.horizon+1)[None,:],:3]
    peaks=np.stack((np.linalg.norm(wrench,axis=-1).max(axis=1),np.linalg.norm(wrench[...,:2],axis=-1).max(axis=1)),axis=1) if len(t) else np.empty((0,2))
    return dict(features=features(f,t,row.metadata['robot'],'T1',[0,0,0],spec),commands=(row.requests[t[:,None]+np.arange(spec.horizon)]/BOUNDS).astype(np.float32),targets=np.concatenate((delta/DELTA_SCALE,np.log1p(peaks)),axis=1).astype(np.float32),ticks=t,raw_digest=row.digest)

class SharedSourceBank:
    """Only explicit Panda source records; shared FADA public phase monitor."""
    protocol=PROTOCOL
    task='T1'
    def __init__(self,records,spec=None):
        self.spec=spec or PublicResponseSpec();self.groups={};self.raw_digests=[]
        arrays=[];phases=[];modes=[];emb=[]
        for r in records:
            if r.metadata['permission']!='source' or r.metadata['purpose']!='fit' or r.metadata['robot']!='panda':raise ValueError('Panda training-source records only')
            d=icdt_data(r,self.spec);ticks=d['ticks'];obs=PublicControllerMemory(task_spec('T1',robot='panda'),[r.metadata['mode']]);seq=[]
            for i in range(len(r.requests)+1):obs.update({k:v[i:i+1] for k,v in r.public.items()});seq.append(int(obs.memory.phase[0]))
            arrays.append({k:d[k] for k in ('features','commands')});phases.extend(np.asarray(seq)[ticks]);modes.extend([r.metadata['mode']]*len(ticks));emb.append(semantic_embedding(r.public)[ticks]);self.raw_digests.append(r.digest)
        if not arrays or not sum(len(a['features']) for a in arrays):raise ValueError('source windows required')
        self.arrays={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]};self.embedding=np.concatenate(emb);self.phases=np.asarray(phases);self.modes=np.asarray(modes)
    def query(self,public,phase,modes):
        if len(phase)!=1 or len(modes)!=1:raise ValueError('batch one only')
        ids=np.flatnonzero((self.phases==phase[0])&(self.modes==modes[0]))
        if not len(ids):return None,np.array([np.inf]),np.array([-1])
        d=np.linalg.norm(self.embedding[ids]-semantic_embedding(public)[0],axis=1);i=ids[np.argmin(d)]
        return {k:v[i:i+1].copy() for k,v in self.arrays.items()},np.array([d.min()]),np.array([i])

class SharedBaseActor:
    """FADA source base plus optional native-shaped ICDT residual model.

    Model attachment requires explicit new-protocol metadata; archived ICDT
    checkpoints must not be silently presented as qualified common-base models.
    """
    def __init__(self,checkpoint,task,mode,*,correction_enabled=False,transport=None,bank=None,transport_binding=None,maximum_query_distance=5.,device='cpu'):
        cfg=checkpoint['cfg'];chart=checkpoint.get('genedynamics_task_adapter',{}).get('observation_chart',{})
        if task.spec.alias!='T1' or task.spec.config.robot not in ('panda','xarm7') or mode not in (0,1):raise ValueError('T1 fixed-arm single-mode binding required')
        if chart.get('name')!='task_joint_v1' or cfg['obs_dim']!=56 or cfg['cmd_dim']!=67 or cfg['act_dim']!=13:raise ValueError('qualified joint-chart FADA checkpoint required')
        if task.history_len!=cfg['history_len']:raise ValueError('history length mismatch')
        self.task=task;self.mode=mode;self.solver=FADASolver.from_checkpoint(checkpoint,device=device,task_action_binding=True);self.codec=checkpoint.get('genedynamics_task_adapter',{}).get('action_decoder',{'kind':'continuous13D'})
        self.enabled=bool(correction_enabled);self.transport=transport;self.bank=bank;self.device=torch.device(device);self.spec=transport.response_spec if transport is not None else PublicResponseSpec();self.limit=maximum_query_distance
        if not np.isfinite(self.limit) or self.limit<0:raise ValueError('finite nonnegative source-query threshold required')
        if self.enabled:
            if transport is None or bank is None or bank.spec!=self.spec or getattr(bank,'protocol',None)!=PROTOCOL:raise ValueError('explicit compatible transport and source bank required')
            if transport_binding is None or transport_binding.get('protocol')!=PROTOCOL or transport_binding.get('role') not in ('interface_test_only','adapted_shared_base'):raise ValueError('explicit shared-base transport provenance required')
            transport.to(self.device).eval()
        self.reset()
    def reset(self):
        self.solver.reset();self.memory=PublicControllerMemory(self.task.spec,[self.mode]);self.history=[];self.actions=[];self.frames=[];self.last_tick=-1;self.cached=None;self.last_public=None;self.last_diagnostic=None;self.transport_calls=0
    def act(self,public):
        validate_public(public,1);tick=int(round(float(public['elapsed_seconds'][0,0])/self.task.spec.config.control_dt))
        if tick==self.last_tick:
            if not all(np.array_equal(public[k],self.last_public[k]) for k in PUBLIC_FIELDS):raise ValueError('public state changed within a cached tick')
            return self.cached.copy()
        if tick!=self.last_tick+1:raise ValueError('explicit reset and every consecutive tick required')
        context=self.memory.update(public);self.history.append(fada56(public,self.task.spec)[0]);self.actions.append(np.asarray(public['previous_action'][0],np.float32));h=self.solver.model.history_len
        self.history=self.history[-h:];self.actions=self.actions[-h:];obs=np.zeros((1,h,56),np.float32);act=np.zeros((1,h,13),np.float32);valid=np.zeros((1,h),bool);n=len(self.history);obs[0,-n:]=self.history;act[0,-n:]=self.actions;valid[0,-n:]=True
        cmd=np.concatenate((public['goal_position'],public['goal_rotation'].reshape(1,9),np.eye(2,dtype=np.float32)[[self.mode]],context),axis=1)
        base=bind_source_action(self.task,self.solver.act(dict(history_obs=obs,history_act=act,history_valid_mask=valid,current_command=cmd)),self.codec)
        selected=base.copy();reason='disabled';batch=None;candidate=base.copy()
        if self.enabled:
            self.frames.append(icdt_frames(public,self.task.spec.config.robot,self.spec)[0]);self.frames=self.frames[-self.spec.history_len:]
            phase=self.memory.memory.phase.copy();source,distance,_=self.bank.query(public,phase,[self.mode])
            if source is None or not np.isfinite(distance[0]) or distance[0]>self.limit:reason='source_fallback'
            else:
                target=features(np.stack(self.frames),[len(self.frames)-1],self.task.spec.config.robot,'T1',[0,0,0],self.spec)
                proto=np.repeat(base[:,None],self.spec.horizon,axis=1)/BOUNDS
                batch=dict(target_features=target,source_features=source['features'],source_commands=source['commands'],base_proto=proto,phase=phase,own_context=np.concatenate((self.memory.memory.tracking_integral/.2,np.zeros((1,3))),axis=1).astype(np.float32))
                batch['current']={k:public[v].copy() for k,v in [('position','tcp_position'),('rotation','tcp_rotation'),('wrench','measured_wrench')]}
                reference=obstacle_routes(self.task.spec.config.goal_position)[self.mode,int(phase[0])]
                batch['task_reference']=np.concatenate((reference[None],public['goal_rotation'].reshape(1,9),np.zeros((1,1))),axis=1).astype(np.float32)
                tensors=[torch.as_tensor(batch[k],dtype=torch.float32,device=self.device) for k in ('target_features','source_features','source_commands','base_proto')]
                with torch.inference_mode():value=self.transport(*tensors,torch.as_tensor(phase,device=self.device),torch.as_tensor(batch['own_context'],device=self.device))
                self.transport_calls+=1
                if value.shape!=(1,self.spec.horizon,13) or not torch.isfinite(value).all():raise ValueError('invalid residual candidate')
                if torch.equal(value[:,0],tensors[3][:,0]):reason='zero_residual' # exact physical bypass
                else:
                    candidate=(value[:,0]*value.new_tensor(BOUNDS)).cpu().numpy()
                    # No normalized roundtrip on coordinates the transport left intact.
                    untouched=(value[:,0]==tensors[3][:,0]).cpu().numpy()
                    candidate=np.where(untouched,base,candidate).astype(np.float32)
                    selected=bind_source_action(self.task,candidate,self.codec);reason='corrected'
        self.last_diagnostic=dict(base=base.copy(),candidate=candidate.copy(),executed=selected.copy(),reason=reason,phase=self.memory.memory.phase.copy(),batch=batch)
        self.last_tick=tick;self.last_public={k:np.array(v,copy=True) for k,v in public.items()};self.cached=selected.copy();return selected.copy()
