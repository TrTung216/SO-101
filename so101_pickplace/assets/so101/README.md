# SO-101 Assets

- Place `so101_new_calib.urdf` + `meshes/` here and convert to `assets/so101/so101.usd` if using a fresh URDF:
  ```powershell
  d:\SO-101\.venv\Scripts\python.exe d:\SO-101\IsaacLab\scripts\tools\convert_urdf.py `
    assets/so101/so101_new_calib.urdf assets/so101/so101.usd `
    --fix-base --joint-stiffness 0.0 --joint-damping 0.0 --joint-target-type none
  ```
- If `assets/so101/so101.usd` is not present, `so101_lab.assets.so101` automatically falls back to `d:/SO-101/assets/robots/so101_follower.usd`.
