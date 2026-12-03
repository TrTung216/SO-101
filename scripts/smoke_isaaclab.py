from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True, device="cuda:0")
app = launcher.app
try:
    from isaaclab.sim import SimulationCfg, SimulationContext
    sim = SimulationContext(SimulationCfg(dt=0.01, device="cuda:0"))
    sim.reset()
    for _ in range(10):
        sim.step(render=False)
    print("ISAACLAB_SMOKE_TEST_OK", flush=True)
finally:
    app.close(skip_cleanup=True)
