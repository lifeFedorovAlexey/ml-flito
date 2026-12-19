# Experimental Windows inference port

This is the first milestone, not a working FLiTo release. A Windows-only
environment avoids changing the upstream Linux/macOS lockfile. Use Pixi 0.82.0.

From the repo root in PowerShell:

```powershell
pixi install --manifest-path env/windows/pixi.toml
pixi run --manifest-path env/windows/pixi.toml python -m pip install -r env/windows/requirements-cuda.txt
pixi run --manifest-path env/windows/pixi.toml python env/windows/smoke_cuda.py
```

This only validates native Python and CUDA tensors, not FLiTo. Next milestones:
audit required native extension imports (PyTorch3D, Open3D, sparse operations);
prove checkpoint load, one-step generation and valid PLY/SPZ; separately prove
SDF/GLB export. Start single-model, with SDF/PBR disabled and Windows eager
mode. Record peak VRAM and errors; never report GPU smoke as model inference.
Preserve Apple's LICENSE and LICENSE_MODEL: model use remains restricted to research.
