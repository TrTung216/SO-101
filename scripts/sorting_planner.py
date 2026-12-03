"""Dedicated-zone task planning; no robot motion or perception is performed here."""
from dataclasses import dataclass, field
from math import dist, ceil

OBJECT_TO_ZONE_MAP = {'cube':'Zone_A_Cubes','sphere':'Zone_B_Spheres','cylinder':'Zone_C_Cylinders'}

@dataclass(frozen=True)
class Pose3D:
    x: float
    y: float
    z: float
    def distance_to(self, other):
        return dist((self.x,self.y,self.z),(other.x,other.y,other.z))

@dataclass
class RobotObject:
    id: str  # unique instance ID, distinct from shape/type
    object_type: str
    bbox_3d: tuple[float,float,float]
    is_placed: bool = False
    blocked_by: str | None = None

@dataclass
class AreaZone:
    id: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    floor_z: float
    occupied: list = field(default_factory=list)  # (instance_id, x, y, width, depth)
    clearance: float = 0.003
    @property
    def center(self):
        return Pose3D((self.x_min+self.x_max)/2,(self.y_min+self.y_max)/2,self.floor_z)
    def find_free_spot(self, dx, dy, robot_base):
        if dx <= 0 or dy <= 0:
            raise ValueError('Footprint must be positive')
        c=self.clearance
        lo_x,hi_x=self.x_min+dx/2+c,self.x_max-dx/2-c
        lo_y,hi_y=self.y_min+dy/2+c,self.y_max-dy/2-c
        if lo_x>hi_x or lo_y>hi_y:
            return None
        def samples(lo,hi):
            n=max(1,ceil((hi-lo)/0.005))
            return [lo+(hi-lo)*i/n for i in range(n+1)]
        candidates=[(x,y) for x in samples(lo_x,hi_x) for y in samples(lo_y,hi_y)]
        candidates.sort(key=lambda p: (-robot_base.distance_to(Pose3D(*p,self.floor_z)),p))
        for x,y in candidates:
            if all(abs(x-ox)>=(dx+odx)/2+c or abs(y-oy)>=(dy+ody)/2+c
                   for _,ox,oy,odx,ody in self.occupied):
                return x,y
        return None

@dataclass(frozen=True)
class Plan:
    status: str
    object_id: str | None = None
    zone_id: str | None = None
    place_pose: Pose3D | None = None
    reason: str = ''

class DedicatedZonePlanner:
    def __init__(self, robot_base_pose):
        self.robot_base=robot_base_pose
    def plan_next_action(self, objects, zones_dict):
        if len({o.id for o in objects}) != len(objects):
            raise ValueError('Duplicate object instance IDs')
        remaining=[o for o in objects if not o.is_placed]
        if not remaining:
            return Plan('TASK_COMPLETE')
        if any(o.object_type not in OBJECT_TO_ZONE_MAP for o in remaining):
            return Plan('INVALID_INPUT',reason='Unmapped object type')
        if any(OBJECT_TO_ZONE_MAP[o.object_type] not in zones_dict for o in remaining):
            return Plan('INVALID_INPUT',reason='Missing destination zone')
        reasons=[]
        for zone in sorted(zones_dict.values(),key=lambda z:(-self.robot_base.distance_to(z.center),z.id)):
            targets=[o for o in remaining if OBJECT_TO_ZONE_MAP[o.object_type]==zone.id]
            for obj in sorted(targets,key=lambda o:(o.blocked_by is not None,o.id)):
                if obj.blocked_by:
                    reasons.append(f'{obj.id}: blocked by {obj.blocked_by}')
                    continue
                spot=zone.find_free_spot(*obj.bbox_3d[:2],self.robot_base)
                if spot:
                    return Plan('PICK_AND_PLACE',obj.id,zone.id,Pose3D(*spot,zone.floor_z+obj.bbox_3d[2]/2))
                reasons.append(f'{zone.id}: no free spot for {obj.id}')
            # A blocked priority zone needs a separate collision-aware clearing planner.
            if targets and all(o.blocked_by for o in targets):
                return Plan('BLOCKED',reason='; '.join(reasons))
        return Plan('NO_FEASIBLE_ACTION',reason='; '.join(reasons))
    def confirm_placement(self, plan, objects, zones_dict, actual_pose, tolerance=0.003):
        """Call only after execution has verified release and settling; never on planning alone."""
        if plan.status!='PICK_AND_PLACE' or actual_pose.distance_to(plan.place_pose)>tolerance:
            raise ValueError('Placement not verified at target')
        obj=next(o for o in objects if o.id==plan.object_id)
        if obj.is_placed:
            raise ValueError('Placement already committed')
        zone=zones_dict[plan.zone_id]
        dx,dy,_=obj.bbox_3d
        x,y=actual_pose.x,actual_pose.y
        c=zone.clearance
        if not(zone.x_min+dx/2+c<=x<=zone.x_max-dx/2-c and zone.y_min+dy/2+c<=y<=zone.y_max-dy/2-c):
            raise ValueError('Placement outside safe bounds')
        if any(abs(x-ox)<(dx+odx)/2+c and abs(y-oy)<(dy+ody)/2+c for _,ox,oy,odx,ody in zone.occupied):
            raise ValueError('Placement overlaps occupied space')
        zone.occupied.append((obj.id,x,y,dx,dy))
        obj.is_placed=True

# Shared geometry for the physical tray walls and planner interior bounds.
# A is farthest, B middle, C nearest in the current scene.
ZONE_LAYOUT = [('Zone_A_Cubes',0.35,(0.85,0.12,0.10)),('Zone_B_Spheres',0.25,(0.15,0.35,0.95)),('Zone_C_Cylinders',0.15,(0.10,0.70,0.25))]
def make_zones():
    return {name:AreaZone(name,x-0.041,x+0.041,0.049,0.141,0.046) for name,x,_ in ZONE_LAYOUT}
def make_objects():
    return [RobotObject('Cube','cube',(0.03,0.03,0.03)),RobotObject('Sphere','sphere',(0.036,)*3),RobotObject('Cylinder','cylinder',(0.03,0.03,0.035))]
