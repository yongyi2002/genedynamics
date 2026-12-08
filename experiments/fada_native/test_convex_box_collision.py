import unittest,xml.etree.ElementTree as ET,itertools
from dataclasses import replace
import numpy as np,mujoco
from genedynamics.envs.domains.manipulation.transfer_workcell.workcell import convex_box_collision_xml,build_workcell
from genedynamics.tasks.transfer.runtime import ObstacleTransferConfig,MechanismSpec

FIXTURE='<mujoco><worldbody><geom name="blocker" type="box" pos="0.5 0.0 0.42" quat="1.0 0.0 0.0 0.0" size="0.035 0.055 0.09" margin="0.005"/><body pos="0.5618421530170875 -0.06542208518604384 0.5328861530723068" quat="-0.018897603375809573 0.9842109439360336 0.15536583029157697 0.08266291309287625"><freejoint/><geom name="finger" type="box" size="0.025 0.008 0.025" margin="0.005"/></body></worldbody></mujoco>'
class CollisionTests(unittest.TestCase):
 def test_minimal_separation_and_real_overlap(self):
  for case,shift in [('reproducer',None),('near',.003),('overlap',-.003)]:
   root=ET.fromstring(FIXTURE)
   if shift is not None:
    root.find('worldbody/body').set('pos',f'{.56+shift} 0 .42');root.find('worldbody/body').set('quat','1 0 0 0');root.find('worldbody/body').set('name','finger_body')
   else:root.find('worldbody/body').set('name','finger_body')
   old=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));convex_box_collision_xml(root,old);m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
   self.assertGreater(d.ncon,0)
   if shift is None:self.assertGreater(min(c.dist for c in d.contact),0)
   else:self.assertAlmostEqual(min(c.dist for c in d.contact),shift,places=5)
   np.testing.assert_allclose(m.geom_margin,old.geom_margin,atol=0,rtol=0)
   np.testing.assert_allclose(m.body_mass,old.body_mass,atol=1e-14,rtol=1e-14)
   np.testing.assert_allclose(m.body_inertia,old.body_inertia,atol=1e-14,rtol=1e-14)
 def test_workcell_geometry_inertia_and_default(self):
  cfg=ObstacleTransferConfig();old=build_workcell(cfg,MechanismSpec());new=build_workcell(replace(cfg,box_collision_mode='convex_mesh'),MechanismSpec())
  self.assertEqual(old.manifest['box_collision_mode'],'analytic');self.assertNotEqual(old.manifest['model_sha256'],new.manifest['model_sha256'])
  for name in ['body_mass','body_inertia','body_ipos','body_iquat','geom_margin','geom_friction','geom_contype','geom_conaffinity']:
   np.testing.assert_allclose(getattr(old.model,name),getattr(new.model,name),atol=1e-12,rtol=1e-12,err_msg=name)
  a=mujoco.MjData(old.model);b=mujoco.MjData(new.model);a.qpos[:]=old.start_qpos;b.qpos[:]=old.start_qpos;mujoco.mj_forward(old.model,a);mujoco.mj_forward(new.model,b)
  for name in new.manifest['convex_box_geoms']:
   i=old.model.geom(name).id;j=new.model.geom(name).id
   va=np.array(list(itertools.product([-1.,1.],repeat=3)))*old.model.geom_size[i];va=va@a.geom_xmat[i].reshape(3,3).T+a.geom_xpos[i]
   mid=new.model.geom_dataid[j];start=new.model.mesh_vertadr[mid];count=new.model.mesh_vertnum[mid]
   vb=new.model.mesh_vert[start:start+count]@b.geom_xmat[j].reshape(3,3).T+b.geom_xpos[j]
   self.assertLess(np.max(np.min(np.linalg.norm(va[:,None]-vb[None],axis=-1),axis=1)),2e-7,name)
  with self.assertRaises(ValueError):ObstacleTransferConfig(box_collision_mode='ignore')
if __name__=='__main__':unittest.main()
