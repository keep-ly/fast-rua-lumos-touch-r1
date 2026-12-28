# StarTouch SDK, assembled for PEAR on the RDK X5

This directory is one SDK tree that runs on the RDK X5 (aarch64, Ubuntu 22.04) with PEAR's station environment
(CPython 3.12). It was assembled from the vendor's `charliearm` branch, whose `src/libstartouch.so.arm22` is the build
linked against Ubuntu 22.04's yaml-cpp 0.7 / orocos-kdl 1.5 / tinyxml2 9; the other branches' arm64 library was linked
against 0.5-era SONAMEs and fails at construction on this board.

## What is in it

| Path | What it is |
| --- | --- |
| `src/libstartouch.so` | the `charliearm` branch's `libstartouch.so.arm22`: aarch64, yaml-cpp 0.7 / orocos-kdl 1.5 / tinyxml2 9 |
| `src/libstartouch.so.arm20`, `.arm24`, `.arm64`, `.so.20/22/24` | the vendor's other runtimes, kept as shipped |
| `src/config/robot_kinematics.yaml`, `FastTouchV2.SLDASM.urdf` | the controller's own configuration and the arm's description |
| `src/param_csv_gripper/*.csv` | the identification tables the controller loads |
| `interface_py/startouchclass.py` | the vendor's Python wrapper, 0.1.7 |
| `interface_py/startouch.cpython-312-aarch64-linux-gnu.so` | the extension built for the station's CPython 3.12, from this tree's `src/pybind_0825testfast.cpp` |
| `CMakeLists.txt` | selects `.arm22` on Ubuntu 22.04 aarch64 and can rebuild the extension for another Python |

The wrapper's own CSV lookup expects `param_csv_gripper/` beside `interface_py/`'s parent; PEAR's driver points it at
`src/param_csv_gripper` itself, so no copy is needed. A symlink `param_csv_gripper -> src/param_csv_gripper` at this
level does the same for the vendor's scripts.

## Use it with PEAR

Unpack it under the name `startouch_sdk`: the controller resolves its own `robot_kinematics.yaml` only under a
directory with exactly that name (it checks `<cwd>/../startouch_sdk/src/config` and
`<lib>/../startouch_sdk/src/config`), so a tree called anything else fails at construction with "Failed to locate
config file 'robot_kinematics.yaml'".

```bash
mkdir -p /root/startouch_sdk && tar -xzf startouch_sdk-arm22-aarch64-py312.tar.gz -C /root/startouch_sdk
ln -sfn src/param_csv_gripper /root/startouch_sdk/param_csv_gripper
```

```yaml
robot:
  hardware:
    channel: can1
    sdk_root: /root/startouch_sdk
```

Nothing else is needed at run time: the library's dependencies are Ubuntu 22.04's own. (The earlier tree needed a
`LD_LIBRARY_PATH` to a hand-built yaml-cpp; this one does not.)

## Rebuild the extension for another Python

```bash
PY=/path/to/venv/bin/python
"$PY" -m pip install pybind11        # or: uv pip install --python "$PY" pybind11
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DPYTHON_EXECUTABLE="$PY" -Dpybind11_DIR="$("$PY" -m pybind11 --cmakedir)"
cmake --build build -j4
# writes interface_py/startouch.cpython-<version>-aarch64-linux-gnu.so
```

## Check it without the arm

```bash
PY=/root/Qwen3.8-27B-PEAR/work_dir/envs/station/bin/python
"$PY" - <<'PY'
import sys, time
sys.path.insert(0, "interface_py")
import startouchclass
arm = startouchclass.SingleArm(can_interface_="can1", gripper=True, enable_fd_=False, dry_run=True)
time.sleep(0.5)
print(arm.get_joint_positions())
arm.cleanup()
PY
```

A dry run prints six zeros and the SDK's end-effector pose at zero (30.08, 0, 17.6 cm), which matches this checkout's
URDF tool frame — the two kinematic models agree.
