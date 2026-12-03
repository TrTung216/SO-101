"""SO-101 sorting scene, metres and kilograms. Robot USD: LightwheelAI/leisaac_env."""
from pathlib import Path
from sorting_planner import ZONE_LAYOUT
from demo1_contract import load_contract
import isaaclab.sim as sim
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg


def build_scene(single_object=False, pick_place=False):
    contract = load_contract()
    base = contract["world_from_robot_base"]
    material = sim.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6, restitution=0.0)
    def box(name, size, pos, color):
        cfg = sim.CuboidCfg(size=size, collision_props=sim.CollisionPropertiesCfg(),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=color), physics_material=material)
        cfg.func('/World/'+name, cfg, translation=pos)
    # Work surface z=0.04; fixed base bolted to surface.
    box('Table', (0.70,0.65,0.04), (0.18,0,0.02), (0.46,0.28,0.13))
    robot = Articulation(ArticulationCfg(
        prim_path='/World/SO101',
        spawn=sim.UsdFileCfg(usd_path=str(Path(__file__).resolve().parents[1]/'assets/robots/so101_follower.usd'),
            articulation_props=sim.ArticulationRootPropertiesCfg(fix_root_link=True, enabled_self_collisions=False)),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(base['translation']), rot=tuple(base['quaternion']), joint_pos={'.*':0.0}),
        actuators={
            'arm':ImplicitActuatorCfg(joint_names_expr=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll'],effort_limit_sim=10,
                velocity_limit_sim=2, stiffness=80 if pick_place else 17.8,damping=4 if pick_place else 0.6),
            'gripper':ImplicitActuatorCfg(joint_names_expr=['gripper'],effort_limit_sim=0.4 if pick_place else 10,
                velocity_limit_sim=1,stiffness=10 if pick_place else 17.8,damping=0.5 if pick_place else 0.6)}))
    # White work mat, approximately A4, ahead of the robot.
    # Top surface is z=0.042 m. Layout is approximate, not photo-calibrated.
    box('WhiteMat', (0.297,0.210,0.002), (0.25,-0.095,0.041), (0.94,0.94,0.94))
    # Three separate open trays alongside the long edge of the white mat.
    for zone_id, cx, color in ZONE_LAYOUT:
        if single_object and zone_id != 'Zone_A_Cubes':
            continue
        cy = 0.095
        if pick_place:
            cx, cy = 0.27, 0.075
        prefix = f'Trays/{zone_id}'
        box(prefix+'/Base',(0.09,0.10,0.006),(cx,cy,0.043),color)
        for name,size,pos in [
            ('Front',(0.09,0.004,0.025),(cx,cy-0.048,0.0585)),
            ('Back',(0.09,0.004,0.025),(cx,cy+0.048,0.0585)),
            ('Left',(0.004,0.092,0.025),(cx-0.043,cy,0.0585)),
            ('Right',(0.004,0.092,0.025),(cx+0.043,cy,0.0585))]:
            box(prefix+'/'+name,size,pos,color)
    objects=[]
    for name, shape, kwargs, pos, color in [
        ('Cube',sim.CuboidCfg,{'size':(0.03,0.03,0.03)},(0.17,-0.13,0.063),(0.85,0.12,0.10)),
        ('Cylinder',sim.CylinderCfg,{'radius':0.015,'height':0.035},(0.25,-0.065,0.0655),(0.10,0.70,0.25)),
        ('Sphere',sim.SphereCfg,{'radius':0.018},(0.33,-0.13,0.066),(0.15,0.35,0.95))]:
        if single_object and name != "Cube":
            continue
        cfg=shape(**kwargs,rigid_props=sim.RigidBodyPropertiesCfg(),mass_props=sim.MassPropertiesCfg(mass=0.025),
            collision_props=sim.CollisionPropertiesCfg(),physics_material=material,
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=color))
        objects.append(RigidObject(RigidObjectCfg(prim_path='/World/Objects/'+name,spawn=cfg,
            init_state=RigidObjectCfg.InitialStateCfg(pos=pos))))
    return robot, objects
