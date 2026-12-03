import unittest
import numpy as np
from demo1_contract import *
class ContractTests(unittest.TestCase):
 def test_world_base_roundtrip(self):
  c=load_contract(); p=[0.2,-0.1,0.12]
  np.testing.assert_allclose(world_to_base(base_to_world(p,c),c),p)
  np.testing.assert_allclose(world_to_base([0,0,0.04],c),[0,0,0])
 def test_rotated_frame(self):
  c=load_contract(); c['world_from_robot_base']['quaternion']=[2**-0.5,0,0,2**-0.5]
  np.testing.assert_allclose(base_to_world([1,0,0],c),[0,1,0.04],atol=1e-12)
 def test_reordered_joints(self):
  c=load_contract(); self.assertEqual(joint_indices(list(reversed(c['joint_order'])),c),[5,4,3,2,1,0])
 def test_missing_joint_rejected(self):
  with self.assertRaises(ValueError): joint_indices(['gripper'],load_contract())
 def test_invalid_transform(self):
  c=load_contract(); c['world_from_robot_base']['quaternion']=[0]*4
  with self.assertRaises(ValueError): transform(c)
if __name__=='__main__': unittest.main()
