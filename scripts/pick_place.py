"""Finite, contact-based cube pick/place controller for Demo 1 simulation only."""
import json
from pathlib import Path
import numpy as np
import torch
from so101_kinematics import Kinematics

class PickPlace:
 def __init__(self,robot,cube,pick_pos,place_pos,dt,*,place_bounds,settled_z,lift_height=.135):
  """Targets are TCP positions in world metres; bounds describe valid cube centres.

  place_pos is the release pose, while settled_z is the resting cube centre.
  Camera-frame detections must be transformed to world before calling this API.
  """
  if not np.isclose(dt,1/60): raise ValueError("Controller requires 60 Hz physics / 30 Hz commands")
  pick_pos=np.asarray(pick_pos,dtype=float);place_pos=np.asarray(place_pos,dtype=float)
  bounds=np.asarray(place_bounds,dtype=float)
  if any(p.shape!=(3,) or not np.isfinite(p).all() for p in (pick_pos,place_pos)):
   raise ValueError('pick_pos and place_pos must be finite world xyz vectors')
  if bounds.shape!=(2,2) or not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]):
   raise ValueError('place_bounds must be [[xmin,xmax],[ymin,ymax]] for cube centres')
  if not np.isfinite([lift_height,settled_z]).all() or lift_height<=max(pick_pos[2],place_pos[2]) or place_pos[2]<settled_z:
   raise ValueError('Lift must clear both targets; release must be above the resting cube centre')
  if np.any(place_pos[:2]<bounds[:,0]) or np.any(place_pos[:2]>bounds[:,1]):
   raise ValueError('Release target is outside the tray centre bounds')
  self.pick_pos=pick_pos.copy();self.place_pos=place_pos.copy()
  self.place_bounds=bounds.copy();self.settled_z=float(settled_z)
  self.robot,self.cube,self.dt=robot,cube,dt
  self.k=Kinematics(); self.names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
  self.ids=[robot.joint_names.index(n) for n in self.names]
  self.body_id=robot.body_names.index('gripper')
  self.steps=0;self.index=0;self.events=[];self.finished=False;self.success=False
  self.start=robot.data.joint_pos[0,self.ids].cpu().numpy().copy()
  self.last=self.start.copy();self.initial_cube_z=float(cube.data.root_pos_w[0,2])
  # Preflight every endpoint before any movement; no actor teleports or attachments.
  seed=self.start[:5].copy();self.phases=[]
  for name,point,grip,duration in [
   ('APPROACH',[*pick_pos[:2],lift_height],.8,3.0),
   ('DESCEND',pick_pos,.8,2.0),
   ('CLOSE',pick_pos,-.12,1.5),
   ('LIFT',[*pick_pos[:2],lift_height],-.12,2.0),
   ('TRANSFER',[*place_pos[:2],lift_height],-.12,3.0),
   ('LOWER',place_pos,-.12,2.0),
   ('RELEASE',place_pos,.8,1.5),
   ('RETREAT',[*place_pos[:2],lift_height],.8,2.0),
   ('SETTLE',[*place_pos[:2],lift_height],.8,2.0)]:
   q=self.k.solve(point,seed);seed=q
   self.phases.append((name,np.r_[q,grip],round(duration/dt)))
  print('PICK_PLACE_PREFLIGHT_OK',flush=True)
 @staticmethod
 def phase_command(start,target,last,step,length):
  u=min(1,(step+1)/(length*.8));u=u*u*(3-2*u)
  return np.clip(start+(target-start)*u,last-.035,last+.035)

 def update(self):
  if self.finished:return
  name,target,length=self.phases[self.index]
  if self.steps==0:print('PICK_PLACE_PHASE:',name,flush=True)
  # Smooth joint setpoints at 30 Hz, physics at 60 Hz.
  if self.steps%2==0:
   cmd=self.phase_command(self.start,target,self.last,self.steps,length);self.last=cmd.copy()
   self.robot.set_joint_position_target(torch.tensor(cmd,device=self.robot.device,dtype=torch.float32).unsqueeze(0),joint_ids=self.ids)
  self.steps+=1
  if self.steps>=length:
   p=self.cube.data.root_pos_w[0].cpu().numpy()
   q=self.robot.data.joint_pos[0,self.ids].cpu().numpy()
   tcp,_=self.k.fk(q[:5])
   self.events.append({'phase':name,'cube':p.tolist(),'cube_quat':self.cube.data.root_quat_w[0].cpu().tolist(),'tcp':tcp.tolist(),'joints':q.tolist()})
   print('PICK_PLACE_CHECK:',self.events[-1],flush=True)
   if name=='LIFT' and (p[2]<self.initial_cube_z+.035 or np.linalg.norm(p-tcp)>.045):
    self.finish(False,'Cube was not lifted securely');return
   if name=='TRANSFER' and p[2]<self.initial_cube_z+.033:
    self.finish(False,'Cube slipped during transfer');return
   self.start=self.last.copy();self.steps=0;self.index+=1
   if self.index==len(self.phases):
    vel=self.cube.data.root_vel_w[0,:3].cpu().numpy()
    inside=bool(np.all(p[:2]>=self.place_bounds[:,0]) and np.all(p[:2]<=self.place_bounds[:,1]) and abs(p[2]-self.settled_z)<.004)
    stable=np.linalg.norm(vel)<.02
    self.finish(bool(inside and stable),'Released and settled in tray' if inside and stable else 'Object outside tray or still moving')
 def finish(self,success,reason):
  self.finished=True;self.success=success
  report={'success':success,'reason':reason,'contact_grasp':True,'pick_pos':self.pick_pos.tolist(),
          'place_pos':self.place_pos.tolist(),'place_bounds':self.place_bounds.tolist(),'settled_z':self.settled_z,'events':self.events}
  (Path(__file__).resolve().parents[1]/'logs/pick-place-result.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
  # Hold current pose on failure; do not continue blind motion.
  if not success:self.robot.set_joint_position_target(self.robot.data.joint_pos.clone())
  print('PICK_PLACE_RESULT:',json.dumps(report),flush=True)
