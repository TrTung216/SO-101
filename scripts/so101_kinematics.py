"""Numerical FK/IK from the USD joint frames, without moving the simulated robot."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from demo1_contract import load_contract, transform

class Kinematics:
 def __init__(self, tcp=(0.0071,0.0,-0.09)):
  self.tcp=np.array(tcp); self.frames=[]
  data=json.loads((Path(__file__).resolve().parents[1]/'config/so101_kinematics.json').read_text())

  for j in data[:5]:
   def mat(pose):
    a=np.eye(4);q=pose['q'];a[:3,:3]=Rotation.from_quat(q[1:]+q[:1]).as_matrix();a[:3,3]=pose['p'];return a
   self.frames.append((mat(j['parent']),np.linalg.inv(mat(j['child']))))

  self.base=np.eye(4);self.base[:3,:3],self.base[:3,3]=transform(load_contract())
  self.lo=np.deg2rad([-110,-100,-100,-95,-160]);self.hi=np.deg2rad([110,100,90,95,160])

 def fk(self,q):
  a=self.base.copy()
  for v,(p,c) in zip(q,self.frames):
   r=np.eye(4);r[:3,:3]=Rotation.from_rotvec([0,0,v]).as_matrix();a=a@p@r@c
  return a[:3,3]+a[:3,:3]@self.tcp,a[:3,:3]
 
 def solve(self,point,seed=None,yaw=None):
  point=np.array(point)
  target_x=None if yaw is None else np.array([np.cos(yaw),np.sin(yaw)])

  def error(q):
   p,r=self.fk(q)
   yaw_err=0.04*r[1,0] if target_x is None else 0.04*(r[:2,0]-target_x)
   return np.r_[p-point,0.1*(r[:,2]-[0,0,1]),yaw_err]
  
  seeds=[np.zeros(5),[1,-.8,.8,-1,0],[1,.5,-.8,-1,0],[-1,-.8,.8,-1,0]] if seed is None else [seed]
  solutions=[least_squares(error,np.clip(q,self.lo+1e-6,self.hi-1e-6),bounds=(self.lo,self.hi),max_nfev=200) for q in seeds]
  best=min(solutions,key=lambda s:np.linalg.norm(s.fun))
  p,r=self.fk(best.x)

  if np.linalg.norm(p-point)>.004 or r[2,2]<.98:
   raise ValueError(f'Unreachable top-down pose {point}: error={np.linalg.norm(p-point):.4f}, vertical={r[2,2]:.3f}')
  return best.x
 
if __name__=='__main__':
 k=Kinematics()
 for p in [[.17,-.13,.057],[.17,-.13,.16],[.35,.095,.061],[.24,.095,.061],[.24,.095,.16]]:
  try:
   q=k.solve(p);print(p,np.round(q,3),k.fk(q)[0])
  except ValueError as e: print(e)
