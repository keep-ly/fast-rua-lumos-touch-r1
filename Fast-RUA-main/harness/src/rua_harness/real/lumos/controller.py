"""Bounded StarTouch SDK access for the Lumos R1 arm; read-only by default.

The adapter drives the arm through ``startouchclass.SingleArm`` (the Lumos R1
vendor wrapper around ``startouch.ArmController``).  The SDK is imported at
runtime; the launcher (``examples/eval/eval_lumos_real.sh``) puts
``<vendor>/native`` on ``PYTHONPATH`` and the compat libraries on
``LD_LIBRARY_PATH``.

Geometry / conventions
----------------------
* The SDK reports the tool pose with ``get_ee_pose_euler()``: position in
  metres and ``[roll, pitch, yaw]`` in radians, with
  ``base_T_tool = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.  That is exactly
  :func:`rua_harness.benches.pose.rotation_of(pitch, yaw, roll)`, so the
  harness ``pitch``/``yaw``/``roll`` convention (columns
  ``[approach, finger_line, approach x finger_line]``) applies unchanged.
* The tool frame is translated ``tool.xyz`` ahead of the flange in
  ``robot_kinematics.yaml``.  For the TypeLJ gripper on AGX the deployed copy
  must have ``tool.xyz: [0.17334, 0.0, 0.0]`` so the reported tool origin is
  the TCP (centre between the open finger pads).  ``inspect_tool_config``
  reads the deployed yaml (when present) and reports whether the offset
  matches; a mismatch is a warning, not a refusal.
* Gripper opening commands are ``0..1`` (``0`` closed, ``1`` open), matching
  ``SingleArm.setGripperPosition``.  The gap is read from
  ``get_gripper_distance()`` (metres; nominal 8 cm stroke).

Safety rails
------------
* ``allow_motion=False`` by default: every write raises :class:`MotionDisabled`
  below the host API.
* ``table_guard`` (TCP z floor) and an axis-aligned ``workspace`` box are
  checked before any motion command.
* The requested speed is clamped to ``[0.01, min(config, 0.15)]`` m/s and
  durations are derived from speed plus a capped angular speed.
* ``fcntl.flock`` on ``~/.local/state/rua_harness/lumos.lock`` (same-process
  re-entry is ref-counted so the session and controller can share it).
* ``SingleArm.move_p`` is a blocking call: Ctrl+C / ``q`` is observed between
  SDK calls, not inside one.  Hold the hardware E-stop during bring-up; the
  limitation is reported by :meth:`stop_owned_execution`.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from ...benches.pose import rotation_of
from ...geometry import angle_between, exp_so3, log_so3, rot_x, rot_y, rot_z

try:  # POSIX only; the harness targets Linux (AGX Orin)
    import fcntl
except ImportError:  # pragma: no cover - local Windows syntax checks
    fcntl = None

#: hard translation speed ceiling (m/s); the operator config must stay at or below it
HARD_MAX_SPEED_M_S = 0.15
MIN_SPEED_M_S = 0.01
#: default lock shared with the session entry point
DEFAULT_LOCK_PATH = "~/.local/state/rua_harness/lumos.lock"
#: Default TypeLJ pad-centre offset expected in robot_kinematics.yaml ``tool.xyz``.
#: The real expected value comes from harness/calibration/robot.yaml ``tool.xyz_m``
#: (merged into the config as ``expected_tool_xyz_m`` by config.load_robot_config).
EXPECTED_TOOL_XYZ_M = (0.17334, 0.0, 0.0)
#: vendor trees tried when LUMOS_VENDOR / config ``sdk_vendor`` do not name an existing directory.
#: ``/home/lumos/lumos_vendor_tcp`` is the patched copy (tool.xyz = [0.17334, 0, 0]) so the SDK's
#: reported EE pose IS the pad-centre TCP; the product tree keeps tool.xyz = [0, 0, 0] (flange).
VENDOR_CANDIDATES = ("/home/lumos/lumos_vendor_tcp",
                     "/home/lumos/lumos_r1_leader/teleoperation/vendor")


class MotionDisabled(RuntimeError):
    """A write or motion was refused before any hardware command was sent."""


def _finite(value, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    if positive and v <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and v < 0:
        raise ValueError(f"{name} must be nonnegative")
    return v


def rigid(value, name: str = "pose") -> np.ndarray:
    """A finite rigid 4x4 transform in metres."""
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 4x4 transform") from None
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0.0, 0.0, 0.0, 1.0], atol=1e-7)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1.0, atol=1e-5)):
        raise ValueError(f"{name} must be a finite rigid 4x4 transform (rotation + translation in metres)")
    return a.copy()


def rpy_of(rot) -> tuple[float, float, float]:
    """``(roll, pitch, yaw)`` radians of ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``.

    ``pitch`` lies in ``[-pi/2, pi/2]``; the SDK accepts Euler angles beyond
    that (a hand tipped past straight down), see :func:`rpy_continuous`.
    """
    r = np.asarray(rot, dtype=float)
    approach = r[:, 0]
    pitch = math.asin(max(-1.0, min(1.0, -float(approach[2]))))
    if math.hypot(float(approach[0]), float(approach[1])) < 1e-6:
        fingers = r[:, 1]
        return 0.0, pitch, math.atan2(-float(fingers[0]), float(fingers[1]))
    yaw = math.atan2(float(approach[1]), float(approach[0]))
    rest = (rot_z(yaw) @ rot_y(pitch)).T @ r
    roll = math.atan2(float(rest[2, 1]), float(rest[1, 1]))
    return roll, pitch, yaw


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def rpy_continuous(rot, previous: tuple[float, float, float] | None = None):
    """The Euler triple of ``rot`` nearest ``previous`` (unwrapped, radians).

    Two triples describe every rotation: ``(r, p, y)`` and
    ``(r + pi, pi - p, y + pi)``.  Choosing the one nearer ``previous`` and
    unwrapping each angle by a multiple of ``2*pi`` keeps a Cartesian path's
    waypoints continuous even when it passes near a wrist singularity, so the
    SDK interpolates the hand along the intended rotation instead of spinning.
    """
    roll, pitch, yaw = rpy_of(rot)
    if previous is None:
        return (roll, pitch, yaw)
    candidates = ((roll, pitch, yaw), (roll + math.pi, math.pi - pitch, yaw + math.pi))

    def distance(c):
        return sum(abs(_wrap_pi(c[i] - previous[i])) for i in range(3))

    best = min(candidates, key=distance)
    return tuple(previous[i] + _wrap_pi(best[i] - previous[i]) for i in range(3))


def matrix_to_quat_wxyz(rot) -> np.ndarray:
    """Unit quaternion ``[w, x, y, z]`` (``w >= 0``) of a rotation matrix."""
    r = np.asarray(rot, dtype=float)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    q = q / n
    return -q if q[0] < 0 else q


# -- calibration / safety helpers ----------------------------------------------------------------
def resolve_sdk_vendor(config: dict) -> str:
    """The StarTouch vendor tree to use: ``LUMOS_VENDOR`` env, then config ``sdk_vendor``, then defaults.

    Only an existing directory is accepted; if none exists the env/config value is returned so the
    caller can report it (the import itself may still work through PYTHONPATH).
    """
    env = os.environ.get("LUMOS_VENDOR")
    configured = config.get("sdk_vendor")
    seen = set()
    for candidate in (env, configured, *VENDOR_CANDIDATES):
        if not candidate:
            continue
        p = Path(str(candidate)).expanduser()
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if p.is_dir():
            return key
    return str(Path(str(env or configured or VENDOR_CANDIDATES[0])).expanduser())


def inspect_tool_config(config: dict, sdk_vendor: str = "") -> dict:
    """Read the deployed ``robot_kinematics.yaml`` and report its ``tool.xyz``.

    This is a read-only sanity check for the TCP definition: with the TypeLJ
    gripper the deployed copy must say ``tool.xyz: [0.17334, 0.0, 0.0]``.
    The expected offset is ``config['expected_tool_xyz_m']`` (from
    harness/calibration/robot.yaml); the constant is only the legacy default.
    """
    expected_raw = config.get("expected_tool_xyz_m") or EXPECTED_TOOL_XYZ_M
    try:
        expected = tuple(float(v) for v in expected_raw)
    except (TypeError, ValueError):
        expected = EXPECTED_TOOL_XYZ_M
    if len(expected) != 3 or not all(math.isfinite(v) for v in expected):
        expected = EXPECTED_TOOL_XYZ_M
    configured = config.get("kinematics_yaml")
    candidates = []
    if sdk_vendor:
        # the vendor tree the SDK will actually load comes first: its yaml is the one the native
        # library reads (tool.xyz), so a stale configured path must not hide a mismatch
        candidates.append(Path(str(sdk_vendor)).expanduser() / "startouch_sdk" / "src" / "config" / "robot_kinematics.yaml")
        # The public standalone SDK bundled with this repository keeps the same runtime file at
        # <sdk>/src/config/robot_kinematics.yaml instead of <vendor>/startouch_sdk/src/....
        candidates.append(Path(str(sdk_vendor)).expanduser() / "src" / "config" / "robot_kinematics.yaml")
    if configured:
        candidates.append(Path(str(configured)).expanduser())
    path = next((p for p in candidates if p.is_file()), None)
    result = {
        "path": None if path is None else str(path),
        "tool_xyz_m": None,
        "expected_tool_xyz_m": list(expected),
        "matches_expected": None,
        "note": "robot_kinematics.yaml not found; cannot verify the SDK tool frame offset",
    }
    if path is None:
        return result
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        result["note"] = f"robot_kinematics.yaml not readable: {exc}"
        return result
    in_tool = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not in_tool:
            if re.match(r"^tool:\s*$", stripped):
                in_tool = True
            continue
        match = re.match(r"^xyz:\s*\[([^\]]*)\]", stripped)
        if match:
            try:
                xyz = [float(v) for v in match.group(1).split(",")]
            except ValueError:
                xyz = None
            if xyz is not None and len(xyz) == 3 and all(math.isfinite(v) for v in xyz):
                result["tool_xyz_m"] = xyz
                result["matches_expected"] = bool(
                    np.allclose(xyz, expected, atol=1e-4, rtol=0.0))
                if result["matches_expected"]:
                    result["note"] = (f"tool.xyz matches the expected pad-centre offset {list(expected)} "
                                      "(harness/calibration/robot.yaml tool.xyz_m); get_ee_pose_euler() reports the TCP")
                else:
                    result["note"] = (f"tool.xyz is {xyz}, expected {list(expected)}; the reported "
                                      "pose is the FLANGE, not the pad-centre TCP, until the deployed yaml is "
                                      "updated (robot_kinematics.yaml tool.xyz)")
            break
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*:\s*$", stripped):
            break
    if result["tool_xyz_m"] is None:
        result["note"] = "tool.xyz not found in robot_kinematics.yaml"
    return result


class LumosTableGuard:
    """TCP z floor in the robot base frame (not a scene collision model)."""

    def __init__(self, config=None):
        cfg = dict(config or {})
        default_enabled = "table_z_m" in cfg
        enabled = cfg.get("enabled", default_enabled)
        if type(enabled) is not bool:
            raise ValueError("table_guard.enabled must be a boolean")
        self.enabled = enabled
        self.table_z = self.clearance = self.radius = self.minimum_tcp_z = None
        self.geometry_verified = cfg.get("geometry_verified", False) is True
        self.geometry_note = str(cfg.get("geometry_note", ""))
        self.scope = str(cfg.get("scope", "tcp_point_only"))
        if not enabled:
            return
        if "table_z_m" not in cfg:
            raise ValueError("table_guard.table_z_m is required when table_guard is enabled")
        self.table_z = _finite(cfg["table_z_m"], "table_guard.table_z_m")
        self.clearance = _finite(cfg.get("clearance_m", 0.0), "table_guard.clearance_m", nonnegative=True)
        self.radius = _finite(cfg.get("tool_radius_m", 0.0), "table_guard.tool_radius_m", nonnegative=True)
        self.minimum_tcp_z = self.table_z + self.clearance + self.radius

    def check(self, position) -> tuple[bool, str]:
        if not self.enabled:
            return True, ""
        z = float(np.asarray(position, dtype=float).reshape(-1)[2])
        if z < self.minimum_tcp_z - 1e-9:
            return False, (f"table guard: target TCP z={z:.4f} m is below the minimum {self.minimum_tcp_z:.4f} m "
                           f"(table_z={self.table_z:.4f} + clearance={self.clearance:.4f} + "
                           f"tool_radius={self.radius:.4f})")
        return True, ""

    def describe(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "frame": "robot_base",
            "scope": self.scope,
            "table_z_m": self.table_z,
            "clearance_m": self.clearance,
            "tool_radius_m": self.radius,
            "minimum_tcp_z_m": self.minimum_tcp_z,
            "geometry_verified": self.geometry_verified,
            "geometry_note": self.geometry_note,
            "envelope_policy": ("TCP point only; fingertips and the wrist can extend below / beyond the TCP. "
                                "Set clearance_m to cover the gripper. No arm-link or obstacle checks."),
            "joint_paths_supported": False,
            "limitation": ("Only the configured TCP z floor. No collision model, no fingertip or arm-link "
                           "checks, and no path check between sampled waypoints."),
        }


class LumosWorkspace:
    """Axis-aligned TCP box in the robot base frame."""

    def __init__(self, config=None):
        cfg = dict(config or {})
        default_enabled = any(k in cfg for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"))
        enabled = cfg.get("enabled", default_enabled)
        if type(enabled) is not bool:
            raise ValueError("workspace.enabled must be a boolean")
        self.enabled = enabled
        self.bounds = None
        if not enabled:
            return
        keys = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
        missing = [k for k in keys if k not in cfg]
        if missing:
            raise ValueError(f"workspace is missing {', '.join(missing)}")
        bounds = {k: _finite(cfg[k], f"workspace.{k}") for k in keys}
        for axis in ("x", "y", "z"):
            if not bounds[f"{axis}_min"] < bounds[f"{axis}_max"]:
                raise ValueError(f"workspace.{axis}_min must be below workspace.{axis}_max")
        self.bounds = bounds

    def check(self, position) -> tuple[bool, str]:
        if not self.enabled:
            return True, ""
        p = np.asarray(position, dtype=float).reshape(-1)
        for i, axis in enumerate(("x", "y", "z")):
            lo, hi = self.bounds[f"{axis}_min"], self.bounds[f"{axis}_max"]
            if not lo - 1e-9 <= float(p[i]) <= hi + 1e-9:
                return False, (f"workspace: target {axis}={float(p[i]):.4f} m is outside the allowed "
                               f"[{lo:.4f}, {hi:.4f}] m box")
        return True, ""

    def describe(self) -> dict:
        return {"enabled": bool(self.enabled), "frame": "robot_base", "bounds_m": dict(self.bounds or {})}


# -- process lock ----------------------------------------------------------------------------------
class _Lock:
    """Reference-counted flock; the same process may acquire the same path twice."""

    def __init__(self, path: str):
        self.path = path
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        entry = _HELD_LOCKS.get(self.path)
        if entry is None:
            return
        entry["refs"] -= 1
        if entry["refs"] > 0:
            return
        _HELD_LOCKS.pop(self.path, None)
        handle = entry.get("handle")
        if handle is None:
            return
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            handle.close()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False


_HELD_LOCKS: dict[str, dict] = {}


def acquire_lock(path=DEFAULT_LOCK_PATH, *, log=None) -> _Lock:
    """Acquire the single-process robot lock (shared, ref-counted, per process)."""
    log = log or (lambda event: None)
    resolved = str(Path(str(path)).expanduser().resolve())
    if resolved in _HELD_LOCKS:
        _HELD_LOCKS[resolved]["refs"] += 1
        return _Lock(resolved)
    if fcntl is None:
        log({"kind": "lumos_lock_unavailable", "path": resolved,
             "note": "fcntl is unavailable on this platform; the robot lock is a no-op"})
        _HELD_LOCKS[resolved] = {"refs": 1, "handle": None}
        return _Lock(resolved)
    p = Path(resolved)
    p.parent.mkdir(parents=True, exist_ok=True)
    handle = p.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError(
            f"Another Lumos process holds the robot lock {resolved}; stop it first or configure a different "
            f"lock_path ({exc})") from None
    _HELD_LOCKS[resolved] = {"refs": 1, "handle": handle}
    log({"kind": "lumos_lock_acquired", "path": resolved})
    return _Lock(resolved)


# -- controller ------------------------------------------------------------------------------------
class LumosController:
    """Read-only-by-default driver around the StarTouch ``SingleArm`` SDK."""

    def __init__(self, config, *, allow_motion=False, log=lambda event: None, arm=None,
                 take_lock=True, lock_path=None, stop_request=None, clock=time.monotonic, sleep=time.sleep):
        self.config = dict(config or {})
        self.allow_motion = bool(allow_motion)
        self.log = log or (lambda event: None)
        self.clock, self.sleep = clock, sleep
        self.stop_request = stop_request
        self.write_calls = 0
        self.write_in_flight = False
        self.gripper_in_flight = False
        self.arm_moves_done = 0
        self.closed = False
        self.connected = False
        self.arm = arm
        self.home_tcp = None
        #: ``config`` when harness/calibration/robot.yaml provides home.tcp, else ``connect_time``
        self.home_source = "connect_time"
        self.configured_home = None
        self.lock = None
        self._warned_width = False

        # -- motion profile ---------------------------------------------------------------------
        self.motion_speed_m_s = _finite(self.config.get("motion_speed_m_s", 0.05), "motion_speed_m_s", positive=True)
        if not MIN_SPEED_M_S <= self.motion_speed_m_s <= HARD_MAX_SPEED_M_S:
            raise ValueError(f"motion_speed_m_s must be within {MIN_SPEED_M_S}..{HARD_MAX_SPEED_M_S} m/s, "
                             f"not {self.motion_speed_m_s}")
        self.motion_angular_speed_rad_s = _finite(self.config.get("motion_angular_speed_rad_s", 0.5),
                                                  "motion_angular_speed_rad_s", positive=True)
        self.min_move_s = _finite(self.config.get("motion_min_duration_s", 0.6), "motion_min_duration_s",
                                  nonnegative=True)
        self.max_chunk_s = _finite(self.config.get("motion_max_chunk_s", 8.0), "motion_max_chunk_s", positive=True)
        # StarTouch solve_ik is a local solver (it enforces a max joint step from the seed), so
        # Cartesian paths must be sampled finely (1 cm / 2 deg) for both preflight and move_p's
        # internal densification to chain through.  Coarser sampling makes the preflight refuse
        # otherwise reachable targets.
        self.max_waypoint_step_m = _finite(self.config.get("motion_waypoint_step_m", 0.01),
                                           "motion_waypoint_step_m", positive=True)
        self.max_waypoint_deg = _finite(self.config.get("motion_waypoint_deg", 2.0),
                                        "motion_waypoint_deg", positive=True)
        self.pos_tol_m = _finite(self.config.get("motion_position_tolerance_m", 0.008),
                                 "motion_position_tolerance_m", positive=True)
        self.rot_tol_deg = _finite(self.config.get("motion_orientation_tolerance_deg", 3.0),
                                   "motion_orientation_tolerance_deg", positive=True)
        self.ik_preflight = self.config.get("motion_ik_preflight", True)
        if type(self.ik_preflight) is not bool:
            raise ValueError("motion_ik_preflight must be a boolean")
        self.blend_radius_m = _finite(self.config.get("motion_blend_radius_m", 0.002),
                                      "motion_blend_radius_m", nonnegative=True)
        self.sdk_pos_tol_m = _finite(self.config.get("sdk_position_tolerance_m", 0.003),
                                     "sdk_position_tolerance_m", positive=True)
        self.sdk_rot_tol_rad = _finite(self.config.get("sdk_orientation_tolerance_rad", 0.05),
                                       "sdk_orientation_tolerance_rad", positive=True)
        # Optional mode for only the first arm move and the return-home paths.  "time" keeps
        # the existing time-mode move_p; "speed" uses move_p's speed planner; "joint" sends
        # the high-level route through the SDK joint waypoint planner in one call.
        special = self.config.get("motion_first_move_and_auto_home") or {}
        if not isinstance(special, dict):
            raise ValueError("motion_first_move_and_auto_home must be an object")
        mode = str(special.get("mode", "time")).strip().lower()
        if mode not in ("time", "speed", "joint"):
            raise ValueError("motion_first_move_and_auto_home.mode must be 'time', 'speed' or 'joint'")
        self.first_home_mode = mode
        self.first_home_speed_percent = _finite(
            special.get("speed_percent", 0.05),
            "motion_first_move_and_auto_home.speed_percent", positive=True)
        if self.first_home_speed_percent > 1.0:
            raise ValueError("motion_first_move_and_auto_home.speed_percent must be within (0, 1]")

        # -- gripper ----------------------------------------------------------------------------
        self.gripper_stroke_m = _finite(self.config.get("gripper_stroke_m", 0.08), "gripper_stroke_m", positive=True)
        if not 0.02 <= self.gripper_stroke_m <= 0.20:
            raise ValueError("gripper_stroke_m must be within 0.02..0.20 m")
        self.gripper_settle_s = _finite(self.config.get("gripper_settle_s", 1.5), "gripper_settle_s",
                                        nonnegative=True)
        self.gripper_min_settle_s = _finite(self.config.get("gripper_min_settle_s", 0.2),
                                            "gripper_min_settle_s", nonnegative=True)
        self.gripper_poll_s = _finite(self.config.get("gripper_poll_s", 0.05), "gripper_poll_s", positive=True)

        # -- safety -----------------------------------------------------------------------------
        self.table_guard = LumosTableGuard(self.config.get("table_guard"))
        self.workspace = LumosWorkspace(self.config.get("workspace"))
        self.can_interface = os.environ.get("LUMOS_CAN") or str(self.config.get("can_interface") or "can0")
        self.enable_fd = bool(self.config.get("enable_fd", False))
        self.sdk_vendor = resolve_sdk_vendor(self.config)
        self.tool_check = inspect_tool_config(self.config, self.sdk_vendor)
        # Calibrated home / reference zero pose (harness/calibration/robot.yaml home.tcp).
        # When absent (legacy/synthetic configs) fall back to the pose at connect time.
        if self.config.get("home_pose") is not None:
            self.configured_home = rigid(self.config["home_pose"], "home_pose")

        if take_lock:
            self.lock = acquire_lock(lock_path or self.config.get("lock_path") or DEFAULT_LOCK_PATH, log=self.log)
        try:
            if self.arm is None:
                self._import_and_connect()
            else:
                self.connected = True
            self._require_open()
            s = self.snapshot(idle=True)
            self.home_tcp = s["tcp"].copy()
            if self.configured_home is not None:
                self.home_tcp = self.configured_home.copy()
                self.home_source = "config/home_pose"
            self.log({"kind": "lumos_controller_ready", "can_interface": self.can_interface,
                      "read_only": not self.allow_motion, "tcp": s["tcp"].tolist(),
                      "width_m": s["width"], "opening": s["opening"],
                      "tool_check": self.tool_check, "sdk_vendor": self.sdk_vendor,
                      "home_source": self.home_source,
                      "home_tcp": None if self.home_tcp is None else self.home_tcp.tolist()})
        except BaseException:
            try:
                self.close()
            except Exception:  # noqa: BLE001 - never mask the original error
                pass
            raise

    # -- lifecycle ------------------------------------------------------------------------------
    def _import_and_connect(self):
        vendor = Path(self.sdk_vendor) if self.sdk_vendor else None
        if vendor is not None and vendor.is_dir():
            for p in (str(vendor), str(vendor / "native")):
                if p not in sys.path:
                    sys.path.insert(0, p)
        try:
            from startouchclass import SingleArm  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Cannot import the StarTouch SDK (startouchclass). Run through examples/eval/eval_lumos_real.sh "
                "or set PYTHONPATH to <vendor>/native:<vendor> and LD_LIBRARY_PATH to "
                "<vendor>/native:<vendor>/compat/focal-arm64/usr/lib:"
                "<vendor>/compat/focal-arm64/usr/lib/aarch64-linux-gnu. "
                f"Original error: {type(exc).__name__}: {exc}") from exc
        try:
            self.arm = SingleArm(can_interface_=self.can_interface, gripper=True, enable_fd_=self.enable_fd)
        except Exception as exc:  # noqa: BLE001
            self.arm = None
            raise RuntimeError(
                f"StarTouch SDK could not open CAN interface {self.can_interface!r}: {type(exc).__name__}: {exc}. "
                "Check that the interface is up (ip -br link), the PCAN driver is loaded, the arm is powered and "
                "wired, and that LUMOS_CAN / can_interface names the right interface.") from exc
        self.connected = True

    def _require_open(self):
        if self.closed or self.arm is None:
            raise RuntimeError("LumosController is not connected (closed or never opened)")

    def close(self):
        """Release the SDK and the lock; never sends a robot command."""
        if self.closed and self.arm is None:
            if self.lock is not None:
                try:
                    self.lock.release()
                except Exception:  # noqa: BLE001
                    pass
                self.lock = None
            return
        self.closed = True
        self.connected = False
        arm, self.arm = self.arm, None
        if arm is not None:
            try:
                cleanup = getattr(arm, "cleanup", None)
                if callable(cleanup):
                    cleanup()
            except Exception as exc:  # noqa: BLE001
                self.log({"kind": "lumos_cleanup_error", "error": f"{type(exc).__name__}: {exc}"})
        if self.lock is not None:
            try:
                self.lock.release()
            except Exception:  # noqa: BLE001
                pass
            self.lock = None

    def stop_owned_execution(self) -> dict:
        """What a manual stop can confirm for this blocking SDK.

        ``move_p`` is a single blocking call; the SDK wrapper exposes no
        independent stop RPC, so a stop requested while a motion is in flight
        cannot be confirmed to have halted the arm.  Use the hardware E-stop.
        """
        if self.write_in_flight:
            return {"status": "blocking_sdk_motion", "confirmed": False, "stop_sent": False,
                    "detail": ("StarTouch move_p runs as one blocking SDK call with no independent stop RPC; "
                               "the stop request is observed when the call returns. Use the hardware E-stop.")}
        return {"status": "no_motion_in_flight", "confirmed": True, "stop_sent": False,
                "detail": "No blocking SDK motion was in flight."}

    # -- reading --------------------------------------------------------------------------------
    def _read_gripper(self):
        try:
            opening = float(self.arm.get_gripper_position())
        except Exception:  # noqa: BLE001
            opening = float("nan")
        if not math.isfinite(opening):
            opening = float("nan")
        try:
            distance = float(self.arm.get_gripper_distance())
        except Exception:  # noqa: BLE001
            distance = float("nan")
        distance_ok = math.isfinite(distance) and 0.0 <= distance <= 0.20
        # A reading that contradicts the reported opening (wide open but ~0 m) is not metres; fall back.
        contradictory = (math.isfinite(opening) and opening > 0.2 and distance_ok and distance < 0.005)
        if distance_ok and not contradictory:
            width = distance
        else:
            if not self._warned_width:
                self._warned_width = True
                self.log({"kind": "lumos_gripper_width_fallback", "raw_distance": distance,
                          "raw_opening": opening,
                          "note": "get_gripper_distance() outside 0..0.20 m; using opening * gripper_stroke_m"})
            base = opening if math.isfinite(opening) else 0.0
            width = max(0.0, min(self.gripper_stroke_m, base * self.gripper_stroke_m))
        if not math.isfinite(opening):
            opening = max(0.0, min(1.0, width / max(self.gripper_stroke_m, 1e-6)))
        return float(max(0.0, min(1.0, opening))), float(max(0.0, width))

    def snapshot(self, idle=False) -> dict:
        """Current TCP pose, joints and gripper state (read-only)."""
        self._require_open()
        try:
            pos, rpy = self.arm.get_ee_pose_euler()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"StarTouch get_ee_pose_euler() failed: {type(exc).__name__}: {exc}") from exc
        pos = np.asarray(pos, dtype=float).reshape(-1)
        rpy = np.asarray(rpy, dtype=float).reshape(-1)
        if (pos.size != 3 or rpy.size != 3
                or not np.isfinite(np.concatenate([pos, rpy])).all()):
            raise RuntimeError(f"StarTouch returned an invalid end-effector pose: pos={pos!r}, rpy={rpy!r}")
        roll, pitch, yaw = (float(v) for v in rpy)
        tcp = np.eye(4)
        # The SDK reports radians; benches.pose.rotation_of() takes degrees.
        tcp[:3, :3] = rotation_of(pitch=math.degrees(pitch), yaw=math.degrees(yaw),
                                  roll=math.degrees(roll))
        tcp[:3, 3] = pos
        try:
            q = np.asarray(self.arm.get_joint_positions(), dtype=float).reshape(-1)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"StarTouch get_joint_positions() failed: {type(exc).__name__}: {exc}") from exc
        if q.size < 6 or not np.isfinite(q).all():
            raise RuntimeError(f"StarTouch returned invalid joint positions: {q!r}")
        q = q[:6].copy()
        try:
            dq = np.asarray(self.arm.get_joint_velocities(), dtype=float).reshape(-1)
            if dq.size < 6 or not np.isfinite(dq).all():
                dq = np.zeros(6)
        except Exception:  # noqa: BLE001
            dq = np.zeros(6)
        opening, width = self._read_gripper()
        return {"tcp": tcp, "q": q, "dq": dq[:6].copy(), "opening": opening, "width": width,
                "rpy": np.array([roll, pitch, yaw]), "read_only": not self.allow_motion,
                "monotonic": float(self.clock())}

    def home_pose(self) -> np.ndarray:
        self._require_open()
        return self.home_tcp.copy()

    def describe(self) -> dict:
        return {"sdk": "StarTouch SingleArm", "can_interface": self.can_interface,
                "sdk_vendor": self.sdk_vendor, "read_only": not self.allow_motion,
                "write_calls": self.write_calls, "motion_speed_m_s": self.motion_speed_m_s,
                "motion_angular_speed_rad_s": self.motion_angular_speed_rad_s,
                "position_tolerance_m": self.pos_tol_m, "orientation_tolerance_deg": self.rot_tol_deg,
                "ik_preflight": self.ik_preflight, "gripper_stroke_m": self.gripper_stroke_m,
                "tool_check": self.tool_check,
                "home_source": self.home_source,
                "home_tcp": None if self.home_tcp is None else self.home_tcp.tolist(),
                "table_guard": self.table_guard.describe(), "workspace": self.workspace.describe()}

    # -- planning (read-only) -------------------------------------------------------------------
    def clamp_speed(self, speed=None) -> float:
        cap = float(self.motion_speed_m_s)
        if speed is None:
            return cap
        v = _finite(speed, "speed", positive=True)
        return min(max(v, MIN_SPEED_M_S), cap)

    def _segments(self, start: np.ndarray, waypoints, speed: float) -> tuple[list, float, float, float]:
        """Sample->chunk the drafted motion.  Returns ``(segments, duration_s, distance_m, angle_rad)``."""
        prev = start
        raw, total_angle, total_distance = [], 0.0, 0.0
        for w in waypoints:
            d = float(np.linalg.norm(w[:3, 3] - prev[:3, 3]))
            a = float(angle_between(prev[:3, :3], w[:3, :3]))
            total_distance += d
            total_angle += a
            raw.append(max(d / speed, a / self.motion_angular_speed_rad_s))
            prev = w
        total = sum(raw)
        if total > 0 and total < self.min_move_s:
            scale = self.min_move_s / total
            raw = [r * scale for r in raw]
            total = self.min_move_s
        segments, current, current_duration = [], [], 0.0
        for w, duration in zip(waypoints, raw):
            if current and (current_duration + duration > self.max_chunk_s or len(current) >= 32):
                segments.append({"waypoints": current, "duration_s": current_duration})
                current, current_duration = [], 0.0
            current.append(w)
            current_duration += duration
        if current:
            segments.append({"waypoints": current, "duration_s": current_duration})
        return segments, float(total), total_distance, total_angle

    def _plan(self, op: str, start: np.ndarray, waypoints: list[np.ndarray], speed: float) -> dict:
        waypoints = [rigid(w, "waypoint") for w in waypoints]
        segments, duration, distance, angle = self._segments(start, waypoints, speed)
        target = start.copy() if not waypoints else waypoints[-1].copy()
        return {"op": op, "start": start.copy(), "target": target, "waypoints": waypoints,
                "segments": segments, "duration_s": duration, "distance_m": distance,
                "angle_rad": angle, "speed": speed}

    def plan_goto(self, target, speed=None) -> dict:
        """Plan a sampled straight-line TCP motion (no hardware write)."""
        self._require_open()
        target = rigid(target, "target pose")
        speed = self.clamp_speed(speed)
        start = self.snapshot(idle=True)["tcp"]
        sampled = self._line(start, target)
        plan = self._plan("goto", start, sampled, speed)
        # The special first-move mode uses the final TCP target as one high-level
        # joint target.  Regular Cartesian execution still uses every sampled point.
        plan["joint_route"] = [target.copy()]
        plan["joint_route_counts"] = [len(sampled)]
        return plan

    def _line(self, start, target) -> list[np.ndarray]:
        distance = float(np.linalg.norm(target[:3, 3] - start[:3, 3]))
        angle_deg = math.degrees(angle_between(start[:3, :3], target[:3, :3]))
        n = 1
        if distance > 0:
            n = max(n, int(math.ceil(distance / self.max_waypoint_step_m)))
        if angle_deg > 0:
            n = max(n, int(math.ceil(angle_deg / self.max_waypoint_deg)))
        n = max(1, min(n, 250))
        waypoints = []
        if distance > 1e-9 or angle_deg > 1e-9:
            rotvec = log_so3(start[:3, :3].T @ target[:3, :3])
            delta = target[:3, 3] - start[:3, 3]
            for i in range(1, n + 1):
                t = i / n
                w = np.eye(4)
                w[:3, :3] = start[:3, :3] @ exp_so3(t * rotvec)
                w[:3, 3] = start[:3, 3] + t * delta
                waypoints.append(w)
        return waypoints

    def plan_arc(self, center, axis, angle, speed=None) -> dict:
        """Plan a sampled circular TCP motion about ``axis`` through ``center`` (radians)."""
        self._require_open()
        center = np.asarray(center, dtype=float).reshape(-1)
        if center.size != 3 or not np.isfinite(center).all():
            raise ValueError("arc center must be three finite numbers (m)")
        axis = np.asarray(axis, dtype=float).reshape(-1)
        if axis.size != 3 or not np.isfinite(axis).all() or float(np.linalg.norm(axis)) < 1e-9:
            raise ValueError("arc axis must be a nonzero direction")
        axis = axis / float(np.linalg.norm(axis))
        angle = float(angle)
        if not math.isfinite(angle) or angle == 0.0:
            raise ValueError("arc angle must be a nonzero number of radians")
        if abs(angle) > math.pi + 1e-6:
            raise ValueError("arc angle must be within -180..180 degrees")
        speed = self.clamp_speed(speed)
        start = self.snapshot(idle=True)["tcp"]
        # fine sampling for the same reason as plan_goto: each waypoint must be a small IK step
        n = max(2, min(180, int(math.ceil(abs(math.degrees(angle)) / self.max_waypoint_deg))))
        waypoints = []
        for i in range(1, n + 1):
            r = exp_so3(axis * (angle * i / n))
            w = start.copy()
            w[:3, :3] = r @ start[:3, :3]
            w[:3, 3] = center + r @ (start[:3, 3] - center)
            waypoints.append(w)
        return self._plan("arc", start, waypoints, speed)

    def plan_home(self, speed=None) -> dict:
        return self.plan_goto(self.home_tcp, speed)

    def return_home(self) -> dict:
        """Park after a live task, outside its step budget and before SDK cleanup."""
        self._require_write("automatic home")
        if self.write_in_flight or self.gripper_in_flight:
            raise MotionDisabled("SDK command still in flight")
        if self.configured_home is None:
            raise MotionDisabled("No calibrated home_pose")
        goal = self.home_pose()
        tol_m = _finite(self.config.get("home_tolerance_m", .003), "home_tolerance_m", positive=True)
        tol_deg = _finite(self.config.get("home_tolerance_deg", 1.5), "home_tolerance_deg", positive=True)

        def measure(tcp):
            m = float(np.linalg.norm(tcp[:3, 3] - goal[:3, 3]))
            deg = math.degrees(angle_between(tcp[:3, :3], goal[:3, :3]))
            return {"reached": m <= tol_m and deg <= tol_deg, "err_m": m, "err_deg": deg}

        start = self.snapshot(idle=True)["tcp"]
        before = measure(start)
        if before["reached"]:
            return {"moved": False, **before}
        if self.tool_check["matches_expected"] is not True:
            raise MotionDisabled(self.tool_check["note"])
        if not (self.workspace.enabled and self.table_guard.enabled and self.ik_preflight
                and callable(getattr(self.arm, "solve_ik", None))):
            raise MotionDisabled("Automatic home requires workspace, table guard and IK preflight")

        # Lift before lateral travel near the table. Check the entire route before the first write.
        via = []
        if np.linalg.norm(start[:2, 3] - goal[:2, 3]) > .03:
            above = goal.copy()
            above[2, 3] += .03
            if start[2, 3] < above[2, 3]:
                lift = start.copy()
                lift[2, 3] = above[2, 3]
                via.append(lift)
            via.append(above)
        points = []
        route_counts = []
        prev = start
        for target in [*via, goal]:
            segment_points = self._line(prev, target)
            points.extend(segment_points)
            route_counts.append(len(segment_points))
            prev = target
        route_targets = [*via, goal]
        plan = self._plan("auto_home", start, points, self.clamp_speed(None))
        # Preserve the lift/above/home safety route while avoiding the 1 cm / 2 deg
        # Cartesian waypoint sequence in the special joint mode.
        plan["joint_route"] = [target.copy() for target in route_targets]
        plan["joint_route_counts"] = route_counts
        ok, why = self.check_plan(plan)
        self.log({"kind": "lumos_preflight", "op": "auto_home", "ok": ok, "why": why,
                  "duration_s": plan["duration_s"], "target_xyz": goal[:3, 3].tolist()})
        if not ok:
            raise MotionDisabled(why)
        elapsed = self.execute_plan(plan)
        return {"moved": True, "elapsed_s": elapsed, **measure(self.snapshot(idle=True)["tcp"])}

    # -- IK preflight ---------------------------------------------------------------------------
    def _solve_ik(self, target: np.ndarray, q_seed=None) -> tuple[bool, np.ndarray | None, str]:
        """(ok, q, why).  ``ok=True`` with ``q=None`` means IK preflight was unavailable."""
        if not hasattr(self.arm, "solve_ik"):
            return True, None, "solve_ik is not available on this SDK object"
        pos = [float(v) for v in target[:3, 3]]
        quat = [float(v) for v in matrix_to_quat_wxyz(target[:3, :3])]
        try:
            try:
                if q_seed is not None:
                    q, ok = self.arm.solve_ik(pos, quat, [float(v) for v in q_seed])
                else:
                    q, ok = self.arm.solve_ik(pos, quat)
            except TypeError:
                q, ok = self.arm.solve_ik(pos, quat)
        except Exception as exc:  # noqa: BLE001 - a solver failure is treated as a failed preflight
            return False, None, f"IK preflight raised {type(exc).__name__}: {exc}"
        if not ok:
            return False, None, "no IK solution for the target pose"
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.size < 6 or not np.isfinite(q).all():
            return False, None, "IK solver returned an invalid joint vector"
        return True, q[:6].copy(), ""

    def check_plan(self, plan: dict) -> tuple[bool, str]:
        """Workspace, table floor and (when enabled) IK preflight over the sampled waypoints."""
        waypoints = plan.get("waypoints") or []
        if not waypoints:
            return True, "no motion needed (already at the target pose)"
        for i, w in enumerate(waypoints):
            pos = w[:3, 3]
            if not np.isfinite(pos).all():
                return False, f"waypoint {i + 1}/{len(waypoints)} has a non-finite position"
            ok, why = self.workspace.check(pos)
            if not ok:
                return False, f"waypoint {i + 1}/{len(waypoints)}: {why}"
            ok, why = self.table_guard.check(pos)
            if not ok:
                return False, f"waypoint {i + 1}/{len(waypoints)}: {why}"
        if not self.ik_preflight:
            return True, "workspace and table guard OK (IK preflight disabled by configuration)"
        notes = []
        q_seed = None
        try:
            q_seed = self.snapshot(idle=True)["q"]
        except Exception:  # noqa: BLE001
            q_seed = None
        for i, w in enumerate(waypoints):
            ok, q, why = self._solve_ik(w, q_seed)
            if not ok:
                return False, (f"IK preflight failed at waypoint {i + 1}/{len(waypoints)} "
                               f"(TCP {np.round(w[:3, 3], 4).tolist()}): {why}")
            if q is not None:
                q_seed = q
            elif why and not notes:
                notes.append(why)
        why = "workspace, table guard and IK preflight OK"
        if notes:
            why += f" ({'; '.join(notes)})"
        return True, why

    # -- execution ------------------------------------------------------------------------------
    def _require_write(self, what: str):
        self._require_open()
        if not self.allow_motion:
            raise MotionDisabled(f"Read-only session: {what} is disabled (arm and gripper commands are refused)")

    def _send_gripper(self, opening: float):
        if opening <= 0.02 and callable(getattr(self.arm, "closeGripper", None)):
            self.arm.closeGripper()
        elif opening >= 0.98 and callable(getattr(self.arm, "openGripper", None)):
            self.arm.openGripper()
        else:
            self.arm.setGripperPosition(float(opening))

    def _command_gripper(self, opening: float):
        self.write_calls += 1
        self.log({"kind": "lumos_gripper_command", "opening": round(float(opening), 3)})
        self._send_gripper(float(opening))

    def _settle_gripper(self):
        if not callable(getattr(self.arm, "get_gripper_position", None)):
            return
        started = self.clock()
        last, stable = None, 0
        while True:
            self.sleep(float(self.gripper_poll_s))
            try:
                pos = float(self.arm.get_gripper_position())
            except Exception:  # noqa: BLE001
                pos = None
            try:
                dist = float(self.arm.get_gripper_distance())
            except Exception:  # noqa: BLE001
                dist = None
            if pos is not None and math.isfinite(pos):
                sample = (pos, dist if dist is not None and math.isfinite(dist) else None)
                if last is not None and abs(sample[0] - last[0]) <= 0.01 and (
                        sample[1] is None or last[1] is None or abs(sample[1] - last[1]) <= 0.001):
                    stable += 1
                else:
                    stable = 0
                last = sample
            elapsed = self.clock() - started
            if elapsed >= self.gripper_min_settle_s and stable >= 2:
                return
            if elapsed >= self.gripper_settle_s:
                return

    def _joint_route(self, plan: dict) -> list[list[float]]:
        """Resolve route targets through the same continuous IK chain as preflight."""
        route = plan.get("joint_route") or [plan["target"]]
        counts = [int(value) for value in (plan.get("joint_route_counts") or [])]
        sampled_waypoints = plan.get("waypoints") or []
        if len(counts) != len(route) or any(value <= 0 for value in counts):
            raise MotionDisabled("joint motion is missing a valid sampled IK route")
        if sum(counts) != len(sampled_waypoints):
            raise MotionDisabled("joint motion sampled IK route does not match the Cartesian plan")
        q_seed = self.snapshot(idle=True)["q"]
        result = []
        route_index = 0
        route_end = counts[0]
        for waypoint_index, target in enumerate(sampled_waypoints, start=1):
            ok, q, why = self._solve_ik(target, q_seed)
            if not ok or q is None:
                detail = why or "IK solver did not return a joint target"
                raise MotionDisabled(
                    f"joint motion IK failed at sampled waypoint {waypoint_index}/{len(sampled_waypoints)} "
                    f"on route target {route_index + 1}/{len(route)}: {detail}")
            q = np.asarray(q, dtype=float).reshape(-1)
            if q.size < 6 or not np.isfinite(q[:6]).all():
                raise MotionDisabled(f"joint motion IK returned an invalid target at sampled waypoint {waypoint_index}")
            q = q[:6].copy()
            q_seed = q
            if waypoint_index == route_end:
                result.append([float(value) for value in q])
                route_index += 1
                if route_index < len(counts):
                    route_end += counts[route_index]
        if len(result) != len(route):
            raise MotionDisabled("joint motion did not resolve every high-level route target")
        return result

    def execute_plan(self, plan: dict, *, grip: float | None = None) -> float:
        """Send a planned motion to the SDK (blocking).  Returns elapsed seconds."""
        self._require_write("arm motion")
        if self.write_in_flight:
            raise MotionDisabled("Another blocking SDK motion is already in flight")
        self.write_in_flight = True
        try:
            special_path = plan.get("op") in ("home", "auto_home") or self.arm_moves_done == 0
            joint_mode = self.first_home_mode == "joint" and special_path
            speed_mode = self.first_home_mode == "speed" and special_path
            joint_waypoints = self._joint_route(plan) if joint_mode else None
            if grip is not None:
                self.gripper_in_flight = True
                self._command_gripper(float(grip))
            started = self.clock()
            if joint_mode:
                move_joint_waypoints = getattr(self.arm, "move_joint_waypoints", None)
                if not callable(move_joint_waypoints):
                    move_joint_waypoints = getattr(self.arm, "set_joint_waypoints", None)
                if not callable(move_joint_waypoints):
                    raise MotionDisabled("joint mode requires SDK move_joint_waypoints() or set_joint_waypoints()")
                self.write_calls += 1
                self.log({"kind": "lumos_move_joint_waypoints", "op": plan.get("op"),
                          "waypoints": len(joint_waypoints), "speed_percent": self.first_home_speed_percent,
                          "grip": grip})
                move_joint_waypoints(joint_waypoints, speed_percent=float(self.first_home_speed_percent))
            else:
                previous_rpy = rpy_continuous(plan["start"][:3, :3], None)
                for seg in plan["segments"]:
                    if self.stop_request is not None:
                        self.stop_request.check()
                    poses = []
                    for w in seg["waypoints"]:
                        rpy = rpy_continuous(w[:3, :3], previous_rpy)
                        previous_rpy = rpy
                        poses.append([float(w[0, 3]), float(w[1, 3]), float(w[2, 3]),
                                      float(rpy[0]), float(rpy[1]), float(rpy[2])])
                    duration = max(float(seg["duration_s"]), 0.05)
                    self.write_calls += 1
                    self.log({"kind": "lumos_move_p", "op": plan.get("op"), "poses": len(poses),
                              "duration_s": round(duration, 3), "grip": grip,
                              "mode": "speed_percent" if speed_mode else "time"})
                    kwargs = dict(
                        blend_radius_m=float(self.blend_radius_m),
                        position_tolerance_m=float(self.sdk_pos_tol_m),
                        orientation_tolerance_rad=float(self.sdk_rot_tol_rad),
                    )
                    if speed_mode:
                        kwargs["speed_percent"] = float(self.first_home_speed_percent)
                    else:
                        kwargs["time_sec"] = duration
                    self.arm.move_p(poses, **kwargs)
                    if plan["op"] == "auto_home" and seg is not plan["segments"][-1]:
                        actual = self.snapshot(idle=True)["tcp"]
                        expected = seg["waypoints"][-1]
                        if (np.linalg.norm(actual[:3, 3] - expected[:3, 3]) > self.pos_tol_m or
                                math.degrees(angle_between(actual[:3, :3], expected[:3, :3])) > self.rot_tol_deg):
                            raise RuntimeError("Automatic home stopped short of an intermediate waypoint")
            if plan["segments"]:
                self.arm_moves_done += 1
            elapsed = float(self.clock() - started)
            if grip is not None:
                self.gripper_in_flight = False
            return elapsed
        finally:
            self.write_in_flight = False

    def set_gripper(self, opening: float, *, settle: bool = True) -> dict:
        """Command the gripper opening (0 closed .. 1 open), settle and return the new snapshot."""
        self._require_write("gripper motion")
        opening = float(opening)
        if not math.isfinite(opening) or not 0.0 <= opening <= 1.0:
            raise ValueError("gripper opening must be within 0..1")
        self.gripper_in_flight = True
        self._command_gripper(opening)
        if settle:
            self._settle_gripper()
        self.gripper_in_flight = False
        return self.snapshot(idle=True)
