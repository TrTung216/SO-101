"""Small Windows-friendly Isaac Lab scene, with an optional finite render test."""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--steps", type=int, default=0, help="Stop after N steps; 0 runs until closed.")
parser.add_argument("--demo1", action="store_true", help="Single cube and dedicated target tray for Demo 1 preparation.")
parser.add_argument("--pick_place", action="store_true", help="Run contact-based cube pick/place; implies Demo 1.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.pick_place:
    args.demo1=True
    from pathlib import Path
    (Path(__file__).resolve().parents[1]/"logs/pick-place-result.json").write_text(
        '{"success": false, "reason": "Run has not completed"}', encoding="utf-8")
if args.steps < 0:
    parser.error("--steps must be nonnegative")
if os.name == "nt":
    args.kit_args += " --/app/vulkan=false"
args.kit_args += " --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"
launcher = AppLauncher(
    vars(args), width=800, height=600, window_width=1024, window_height=768,
    multi_gpu=False, anti_aliasing=0,
)
app = launcher.app
try:
    # Verify HDF5 after Kit has loaded its native DLLs (the failing import order).
    import h5py
    import isaaclab_tasks  # noqa: F401
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext

    with h5py.File("startup-check.h5", "w", driver="core", backing_store=False) as f:
        f["probe"] = [1, 2, 3]
        assert f["probe"][:].tolist() == [1, 2, 3]
    from demo1_contract import load_contract, report_sim_contract
    contract = load_contract()
    sim = SimulationContext(SimulationCfg(dt=1.0 / contract["physics_hz"], device=args.device))
    sim.set_camera_view([0.78, -0.65, 1.05], [0.20, 0.0, 0.06])



    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/GroundPlane", ground)


    light = sim_utils.DomeLightCfg(intensity=1500.0)
    light.func("/World/Light", light)
    from sorting_scene import build_scene
    robot, objects = build_scene(single_object=args.demo1, pick_place=args.pick_place)
    sim.reset()
    robot.reset()
    report_sim_contract(robot, contract)
    robot.set_joint_position_target(robot.data.default_joint_pos)
    print(f'SO101_LOADED: {robot.joint_names}; objects={len(objects)}', flush=True)
    print("SCENE_READY: HDF5 and Isaac Lab tasks loaded", flush=True)
    from sorting_planner import DedicatedZonePlanner, Pose3D, make_zones, make_objects
    planner = DedicatedZonePlanner(Pose3D(*robot.data.root_pos_w[0].tolist()))
    planning_objects = [o for o in make_objects() if not args.demo1 or o.object_type == "cube"]
    plan = planner.plan_next_action(planning_objects, make_zones())
    if not args.pick_place:
        print(f"NEXT_ACTION (preview only): {plan}", flush=True)
    else:
        print("PICK_PLACE_TARGET: cube pose and tray geometry read from Sim", flush=True)
    controller = None
    if args.pick_place:
        from pick_place import PickPlace
        from pxr import Usd, UsdGeom
        import numpy as np
        # Let the cube settle before sampling its current world-space position.
        for _ in range(30):
            robot.write_data_to_sim()
            sim.step(render=not args.headless)
            robot.update(sim.get_physics_dt())
            objects[0].update(sim.get_physics_dt())
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
        tray = '/World/Trays/Zone_A_Cubes/'
        def bounds(name):
            box = cache.ComputeWorldBound(sim.stage.GetPrimAtPath(tray + name)).ComputeAlignedBox()
            return np.array(box.GetMin()), np.array(box.GetMax())
        half = np.asarray(objects[0].cfg.spawn.size) / 2
        floor_lo, floor_hi = bounds('Base')
        valid_bounds = [[bounds('Left')[1][0] + half[0], bounds('Right')[0][0] - half[0]],
                        [bounds('Front')[1][1] + half[1], bounds('Back')[0][1] - half[1]]]
        settled_z = floor_hi[2] + half[2]
        # Single-object Demo 1: choose an interior spot toward the base rather
        # than the farther tray centre. IK still preflights every endpoint.
        centre = 0.5 * (floor_lo[:2] + floor_hi[:2])
        limits = np.asarray(valid_bounds)
        near = np.clip(robot.data.root_pos_w[0,:2].cpu().numpy(), limits[:,0] + .002, limits[:,1] - .002)
        place_pos = [*(0.5 * (centre + near)), settled_z + .005]
        controller = PickPlace(robot, objects[0], objects[0].data.root_pos_w[0].cpu().numpy(),
                               place_pos, sim.get_physics_dt(), place_bounds=valid_bounds, settled_z=settled_z)
    steps = 0
    while app.is_running() and (args.steps == 0 or steps < args.steps):
        if controller:
            controller.update()
            if controller.finished:
                break
        robot.write_data_to_sim()
        sim.step(render=not args.headless)
        robot.update(sim.get_physics_dt())
        for obj in objects:
            obj.update(sim.get_physics_dt())
        steps += 1
    if args.steps and steps != args.steps and not (controller and controller.finished):
        raise RuntimeError(f"Application closed early: {steps}/{args.steps} steps")
    if controller and not controller.finished:
        controller.finish(False, "Run ended before completion")
    for obj in objects:
        print(f'OBJECT_POSITION: {obj.cfg.prim_path}: {obj.data.root_pos_w.tolist()}', flush=True)
        assert obj.data.root_pos_w[0, 2] > 0.04, 'Object fell through table'
    print(f"SIMULATION_OK: {steps} steps; rendered={not args.headless}", flush=True)
except Exception:
    import traceback
    import sys
    traceback.print_exc(file=sys.stdout)
    sys.stdout.flush()
    raise
finally:
    app.close(skip_cleanup=True)
