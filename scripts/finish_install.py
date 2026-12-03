import os, pathlib, subprocess, sys, time
root = pathlib.Path(__file__).resolve().parents[1]
os.chdir(root)
python = str(root / '.venv/Scripts/python.exe')
env = os.environ.copy()
env['TEMP'] = env['TMP'] = str(root / '.tmp')
env['PIP_DISABLE_PIP_VERSION_CHECK'] = '1'
env['OMNI_KIT_ACCEPT_EULA'] = 'YES'
env['VIRTUAL_ENV'] = str(root / '.venv')
status = root / 'logs/install-status.txt'
def report(text):
    status.write_text(text, encoding='utf-8')
    print(text, flush=True)
def run(name, args, timeout=None):
    report(name)
    with (root / f'logs/{name}.log').open('w', encoding='utf-8') as out:
        result = subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'{name} failed with exit code {result.returncode}; see logs/{name}.log')
try:
    report('Waiting for verified NVIDIA wheel and PyTorch download')
    deadline = time.monotonic() + 7200
    while True:
        kit = (root / 'logs/download-kit.log').read_text(errors='replace')
        torch = (root / 'logs/download-torch.log').read_text(errors='replace')
        # PowerShell can write redirected output as UTF-16.
        kit = kit.replace('\x00', '')
        torch = torch.replace('\x00', '')
        if 'VERIFIED_SHA256' in kit:
            break
        if 'Traceback (most recent call last)' in kit or 'ERROR:' in torch:
            raise RuntimeError('A download failed; inspect download logs')
        if time.monotonic() > deadline:
            raise TimeoutError('Downloads did not complete in two hours')
        time.sleep(10)
    common = [python, '-m', 'pip', 'install', '--no-cache-dir', '--progress-bar', 'off']
    compat_wheel = 'wheels/isaacsim_kernel-5.1.0.0+fastapi1204-cp311-none-win_amd64.whl'
    if not (root / compat_wheel).exists():
        run('build-kernel-compat', [python, 'scripts/build_kernel_compat.py'])
    run('install-sim-final', common + ['wheels/isaacsim_extscache_kit-5.1.0.0-cp311-none-win_amd64.whl', compat_wheel, 'isaacsim[all,extscache]==5.1.0', '--extra-index-url', 'https://pypi.nvidia.com', '--no-build-isolation'])
    report('Waiting for PyTorch download')
    while True:
        torch = (root / 'logs/download-torch.log').read_text(errors='replace').replace('\x00', '')
        if 'Successfully downloaded' in torch:
            break
        if 'ERROR:' in torch or time.monotonic() > deadline:
            raise RuntimeError('PyTorch download failed or timed out')
        time.sleep(10)
    run('install-torch', common + ['torch==2.7.0+cu128', 'torchvision==0.22.0+cu128', '--no-index', '--find-links', 'wheels'])
    args = common + ['--no-build-isolation', '-c', 'constraints-isaaclab.txt']
    for name in ['isaaclab', 'isaaclab_assets', 'isaaclab_tasks', 'isaaclab_rl', 'isaaclab_mimic']:
        args += ['-e', f'IsaacLab/source/{name}']
    run('install-lab', args)
    run('install-web-test', common + ['httpx==0.28.1', '-c', 'constraints-isaaclab.txt'])
    run('verify-requirements', [python, '-m', 'pip', 'check'])
    run('verify-web-compat', [python, 'scripts/verify_web_compat.py'])
    run('verify-cuda', [python, '-c', 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); print((torch.ones(3, device="cuda")*2).cpu())'])
    run('verify-simulation', [python, 'scripts/smoke_isaaclab.py'], timeout=300)
    report('COMPLETE: packages installed and headless smoke test passed')
except Exception as e:
    report('STOPPED: ' + str(e))
    sys.exit(1)
