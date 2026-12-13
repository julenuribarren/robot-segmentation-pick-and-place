# Trying GrabCut in a pick-and-place simulation

This MuJoCo demo uses a UR5e to find rectangular plates that are 60 × 42 mm, with a centered 16 mm hole and a height of 24 mm. An RGB-D camera locates the parts on the table. GrabCut refines their masks. The script compares each outline to `plate.dxf` in millimeters and checks its measured height against the configured value.

## Setup

On Windows, use Python 3.12 and `uv`. The script expects MuJoCo Menagerie in a sibling directory. If you already have a checkout containing the UR5e model, you can reuse it. The commands below pin the version used in the demo.

```powershell
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git ..\mujoco_menagerie
git -C ..\mujoco_menagerie sparse-checkout set universal_robots_ur5e
git -C ..\mujoco_menagerie checkout 526cc497b73413ecd990200b926be9357c6e6b26
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe -r .\requirements.txt
```

## Run the demo

```powershell
.\.venv\Scripts\python.exe .\pick_by_shape.py
```

The scene contains two matching plates in different colors and orientations. Three other plates are rejected because of their height, the size of their hole, or the absence of a hole. The arm picks up both matches and places them in separate destinations.

The script writes an annotated overhead image, a depth preview, a segmentation mask, an animation, and measurements for each part to `outputs/cad/`. If `plate.dxf` is missing, the script generates it. The drawing contains a closed rectangular outline and a centered circle in millimeters. The nominal height is set separately in `HEIGHT_MM`.

Run with `--without-target` to verify that the arm stays put when none of the parts match. The results go to `outputs/cad-no-target/`. The RGB-D camera and suction grip are simulated.
