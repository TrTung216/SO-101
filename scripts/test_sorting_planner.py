import unittest
from sorting_planner import *
class PlannerTests(unittest.TestCase):
 def setUp(self):
  self.p=DedicatedZonePlanner(Pose3D(0,0,0.04)); self.z=make_zones(); self.o=make_objects()
 def test_order_and_completion(self):
  for expected in ['Cube','Sphere','Cylinder']:
   a=self.p.plan_next_action(self.o,self.z); self.assertEqual(a.object_id,expected)
   self.assertFalse(next(o for o in self.o if o.id==expected).is_placed)
   self.p.confirm_placement(a,self.o,self.z,a.place_pose)
  self.assertEqual(self.p.plan_next_action(self.o,self.z).status,'TASK_COMPLETE')
 def test_farthest_spot_and_no_overlap(self):
  a=self.p.plan_next_action(self.o,self.z); z=self.z[a.zone_id]
  self.assertAlmostEqual(a.place_pose.x,z.x_max-0.015-z.clearance)
  self.assertAlmostEqual(a.place_pose.y,z.y_max-0.015-z.clearance)
  self.p.confirm_placement(a,self.o,self.z,a.place_pose)
  self.o.append(RobotObject('Cube2','cube',(0.03,)*3))
  b=self.p.plan_next_action(self.o,self.z); self.assertEqual(b.object_id,'Cube2')
  self.assertGreaterEqual(max(abs(a.place_pose.x-b.place_pose.x),abs(a.place_pose.y-b.place_pose.y)),0.033-1e-9)
 def test_full_is_not_complete(self):
  o=[RobotObject('large','cube',(1,1,1))]
  self.assertEqual(self.p.plan_next_action(o,self.z).status,'NO_FEASIBLE_ACTION')
 def test_blocked_not_executed(self):
  self.o[0].blocked_by='Sphere'
  self.assertEqual(self.p.plan_next_action(self.o,self.z).status,'BLOCKED')
 def test_invalid_input(self):
  self.assertEqual(self.p.plan_next_action(self.o,{}).status,'INVALID_INPUT')
 def test_failure_does_not_commit(self):
  a=self.p.plan_next_action(self.o,self.z)
  with self.assertRaises(ValueError): self.p.confirm_placement(a,self.o,self.z,Pose3D(0,0,0))
  self.assertFalse(self.o[0].is_placed)
if __name__=='__main__': unittest.main()
