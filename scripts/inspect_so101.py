import json
from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,kit_args='--/app/vulkan=false').app
try:
 import isaaclab.sim as s
 from sorting_scene import build_scene
 from pxr import Usd,UsdGeom,UsdPhysics
 sim=s.SimulationContext(s.SimulationCfg(dt=1/60,device='cuda:0'))
 robot,objects=build_scene(single_object=True)
 sim.reset();robot.reset()
 robot.set_joint_position_target(robot.data.default_joint_pos)
 for _ in range(5):
  robot.write_data_to_sim();sim.step(render=False);robot.update(1/60)
 print('BODIES',robot.body_names,flush=True)
 print('POSES',robot.data.body_state_w[0,:,:7].tolist(),flush=True)
 stage=sim.stage
 records=[]
 for name in robot.joint_names:
  p=stage.GetPrimAtPath('/World/SO101/joints/'+name)
  def pose(n):
   q=p.GetAttribute('physics:localRot'+str(n)).Get()
   return {'p':list(p.GetAttribute('physics:localPos'+str(n)).Get()), 'q':[q.GetReal(),*q.GetImaginary()]}
  records.append({'name':name,'parent':pose(0),'child':pose(1),'axis':p.GetAttribute('physics:axis').Get()})
 Path('D:/SO-101/config/so101_kinematics.json').write_text(json.dumps(records,indent=2))

 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'])
 for p in stage.Traverse():
  if str(p.GetPath()).startswith('/World/SO101') and (p.HasAPI(UsdPhysics.RigidBodyAPI) or p.IsA(UsdPhysics.Joint)):
   print('PRIM',p.GetPath(),flush=True)
   if p.IsA(UsdPhysics.Joint):
    print([(a.GetName(),str(a.Get())) for a in p.GetAttributes() if a.GetName().startswith('physics:')],flush=True)
   else:
    b=cache.ComputeWorldBound(p).ComputeAlignedBox(); print('BOUND',b.GetMin(),b.GetMax(),flush=True)
 for body_name in ['gripper','jaw']:
  p=stage.GetPrimAtPath('/World/SO101/'+body_name)
  b=cache.ComputeRelativeBound(p,p).ComputeAlignedBox()
  print('LOCAL_BODY',body_name,b.GetMin(),b.GetMax(),flush=True)
  for child in Usd.PrimRange(p, Usd.TraverseInstanceProxies()):
   print('GEOM',child.GetPath(),child.GetTypeName(),flush=True)
   if child.IsA(UsdGeom.Mesh):
    b=cache.ComputeRelativeBound(child,p).ComputeAlignedBox();print('LOCAL_MESH',b.GetMin(),b.GetMax(),flush=True)
    if body_name=='gripper':
     matrix=UsdGeom.XformCache().ComputeRelativeTransform(child,p)[0]
     points=[matrix.Transform(v) for v in UsdGeom.Mesh(child).GetPointsAttr().Get()]
     tips=[v for v in points if v[2]<-0.075]
     if tips: print('TIP_BOUNDS',[(min(v[i] for v in tips),max(v[i] for v in tips)) for i in range(3)],flush=True)
 for p in stage.Traverse():
  if p.HasAPI(UsdPhysics.CollisionAPI) and ('/gripper/' in str(p.GetPath()) or '/jaw/' in str(p.GetPath())):
   body=p
   while not body.HasAPI(UsdPhysics.RigidBodyAPI): body=body.GetParent()
   b=cache.ComputeRelativeBound(p,body).ComputeAlignedBox()
   print('LOCAL_COLLIDER',p.GetPath(),b.GetMin(),b.GetMax(),flush=True)
finally: app.close(skip_cleanup=True)
