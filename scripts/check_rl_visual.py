"""Capture the RL scene and report composed robot meshes for display diagnostics."""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--usd-clone', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.kit_args += ' --/app/vulkan=false --/renderer/multiGpu/enabled=false'
app = AppLauncher(vars(args), width=800, height=600).app
try:
    import json
    from pxr import Usd, UsdGeom
    from so101_pick_place_env import SO101PickPlaceEnv, SO101PickPlaceEnvCfg
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    cfg = SO101PickPlaceEnvCfg()
    cfg.scene.num_envs = 1
    cfg.scene.clone_in_fabric = not args.usd_clone
    cfg.viewer.eye = (0.78, -0.65, 0.75)
    cfg.viewer.lookat = (0.18, 0.0, 0.12)
    env = SO101PickPlaceEnv(cfg)
    env.reset()
    root = env.sim.stage.GetPrimAtPath('/World/envs/env_0/SO101')
    meshes = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    print('ROBOT_VISUAL', json.dumps({'root_valid': bool(root), 'meshes': len(meshes),
          'visible_meshes': sum(UsdGeom.Imageable(p).ComputeVisibility() != 'invisible' for p in meshes),
          'root_pos': env._robot.data.root_pos_w.tolist()}), flush=True)
    for _ in range(60):
        env.sim.render()
    suffix = 'usd' if args.usd_clone else 'fabric'
    import asyncio
    capture = capture_viewport_to_file(get_active_viewport(), str(Path(__file__).resolve().parents[1] / 'logs' / f'rl_visual_{suffix}.png'))
    task = asyncio.ensure_future(capture.wait_for_result())
    for _ in range(300):
        env.sim.render()
        if task.done():
            print('CAPTURE_RESULT', task.result(), flush=True)
            break
    print('VISUAL_CHECK_DONE', flush=True)
    env.close()
finally:
    app.close(skip_cleanup=True)
