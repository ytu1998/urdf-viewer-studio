# URDF Viewer

Windows utility for quickly opening robot description files and checking models in 3D.

## Supported Inputs

- URDF (`.urdf`)
- XACRO (`.xacro`)
- XML based robot files:
  - URDF-like XML
  - MJCF / MuJoCo XML (`<mujoco ...>`)

## Current Features

- Clean 3-panel UI:
  - Left: link/joint tree + compact event log
  - Center: interactive 3D viewport
  - Right: XYZ transform + joint controls
- Mesh rendering (`.stl`, `.obj`)
- Joint control:
  - slider control
  - direct numeric input
- Robot world transform (X/Y/Z in meters):
  - slider control
  - direct numeric input
- Collision display toggle
- AABB collision pair detection log
- XACRO fallback handling (precompiled URDF fallback if needed)

## Run

```powershell
cd urdf-viewer
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

## Viewport Controls

- Left drag: orbit
- Mouse wheel: zoom
- Right drag: pan
