import unittest
import numpy as np
import torch
from types import SimpleNamespace
from unittest.mock import patch
from pick_place import PickPlace
from so101_kinematics import Kinematics
class KinematicsTests(unittest.TestCase):
 def test_pick_and_place_waypoints(self):
  k=Kinematics();seed=None
  for p in [[.17,-.13,.135],[.17,-.13,.057],[.17,-.13,.135],[.27,.055,.13],[.27,.055,.066]]:
   seed=k.solve(p,seed);actual,r=k.fk(seed)
   self.assertLess(np.linalg.norm(actual-p),.004)
   self.assertGreater(r[2,2],.98)
   self.assertTrue(np.all(seed>=k.lo) and np.all(seed<=k.hi))
 def test_original_far_tray_rejected(self):
  with self.assertRaises(ValueError): Kinematics().solve([.35,.095,.061])

class ControllerTargetsTests(unittest.TestCase):
 def setUp(self):
  self.robot=SimpleNamespace(joint_names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper'],
                            body_names=['gripper'], data=SimpleNamespace(joint_pos=torch.tensor([[.1,-.2,.3,-.4,.1,.8]])))
  self.cube=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[.18,-.12,.057]])))
 def create(self,pick=(.18,-.12,.057),place=(.26,.06,.066)):
  return PickPlace(self.robot,self.cube,pick,place,1/60,
                   place_bounds=((.234,.286),(.037,.093)),settled_z=.061)
 def test_dynamic_targets_and_seed_continuity(self):
  with patch('pick_place.Kinematics') as factory:
   solver=factory.return_value.solve
   solver.side_effect=[np.full(5,i/100) for i in range(9)]
   self.create()
   calls=solver.call_args_list
   np.testing.assert_allclose(calls[0].args[1],self.robot.data.joint_pos[0,:5])
   np.testing.assert_allclose(calls[1].args[0],[.18,-.12,.057])
   np.testing.assert_allclose(calls[5].args[0],[.26,.06,.066])
   for i in range(1,9): np.testing.assert_allclose(calls[i].args[1],np.full(5,(i-1)/100))
 def test_reject_invalid_target_before_solving(self):
  with patch('pick_place.Kinematics') as factory:
   for pick,place in [([np.nan,0,0],[.26,.06,.066]),([.18,-.12,.057],[1,1,.066])]:
    with self.assertRaises(ValueError): self.create(pick,place)
   factory.assert_not_called()
 def test_shifted_targets_real_ik(self):
  controller=self.create()
  for idx,target in [(1,[.18,-.12,.057]),(5,[.26,.06,.066])]:
   actual,_=controller.k.fk(controller.phases[idx][1][:5])
   self.assertLess(np.linalg.norm(actual-target),.004)
if __name__=='__main__':unittest.main()
