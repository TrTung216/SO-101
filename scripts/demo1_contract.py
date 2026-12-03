"""Shared Demo 1 coordinate contract. No hardware access or motion commands."""
import json
from pathlib import Path
import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / 'config/demo1.json'

def load_contract(path=CONFIG):
    c=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if c['units'] != {'length':'m','joint_position':'rad','quaternion':'wxyz'}:
        raise ValueError('Unsupported units')
    if len(c['joint_order'])!=6 or len(set(c['joint_order']))!=6:
        raise ValueError('Expected six unique joint names')
    if c['control_hz']<=0 or c['physics_hz'] % c['control_hz']:
        raise ValueError('Physics rate must be a positive integer multiple of control rate')
    transform(c)
    return c

def transform(c):
    pose=c['world_from_robot_base']
    t=np.asarray(pose['translation'],dtype=float)
    q=np.asarray(pose['quaternion'],dtype=float)
    if t.shape!=(3,) or q.shape!=(4,) or not np.isfinite(t).all() or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q),1):
        raise ValueError('Invalid rigid transform')
    w,x,y,z=q
    r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    return r,t

def base_to_world(point,c):
    r,t=transform(c); return r@np.asarray(point)+t

def world_to_base(point,c):
    r,t=transform(c); return r.T@(np.asarray(point)-t)

def joint_indices(observed_names,c):
    if len(observed_names)!=len(set(observed_names)) or set(observed_names)!=set(c['joint_order']):
        raise ValueError('Simulation joints do not match the Demo 1 contract')
    return [observed_names.index(name) for name in c['joint_order']]

def report_sim_contract(robot,c):
    idx=joint_indices(robot.joint_names,c)
    limits=robot.data.joint_pos_limits[0,idx].cpu().tolist()
    position=robot.data.root_pos_w[0].cpu().tolist()
    if not np.allclose(position,c['world_from_robot_base']['translation'],atol=1e-4):
        raise ValueError('Simulation root position does not match contract')
    report={'scope':'simulation only; not physical calibration', 'joint_order':c['joint_order'],
            'usd_joint_limits_rad':limits,'root_position_world_m':position,
            'control_hz_configured':c['control_hz'],'physics_hz_configured':c['physics_hz'],
            'hardware_calibrated':c['hardware']['calibrated']}
    path=CONFIG.parents[1]/'logs/demo1-sim-contract.json'
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

if __name__=='__main__':
    c=load_contract()
    print(json.dumps({'contract_valid':True,'hardware_calibrated':c['hardware']['calibrated'],
        'joint_order':c['joint_order'],'control_decimation':c['physics_hz']//c['control_hz'],
        'note':'Offline configuration check only; no GPU, servo or RL validation.'},indent=2))
