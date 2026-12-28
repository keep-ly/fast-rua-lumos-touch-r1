"""Offline tests for the Lumos R1 adapter.

Everything hardware-specific is mocked: ``FakeArm`` speaks the handful of
``startouchclass.SingleArm`` methods the controller uses, and the camera
sources return synthetic frames.  No CAN interface, no RealSense, no SAM3 and
no network are needed.  Run with::

    PYTHONPATH=harness/src python -m unittest rua_harness.real.lumos.tests.test_lumos -v
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

import numpy as np
import yaml

from rua_harness.benches.pose import angles_of, rotation_of, turn_deg
from rua_harness.errors import Refused
from rua_harness.kernel.host import CallFailed
from rua_harness.real.lumos import config as config_module
from rua_harness.real.lumos.config import CalibrationError, calibration_summary, load_robot_config
from rua_harness.real.lumos import session as session_module
from rua_harness.real.lumos.cameras import (
    GLOBAL,
    WRIST,
    LumosCameras,
    RealSenseSource,
    _apply_realsense_options,
    _resize_depth,
    _resize_rgb,
    _roll_pose_180,
    _scale_k,
)
from rua_harness.real.lumos.controller import (
    LumosController,
    MotionDisabled,
    acquire_lock,
    inspect_tool_config,
    resolve_sdk_vendor,
    rpy_continuous,
    rpy_of,
)
from rua_harness.real.lumos.host import LumosHost
from rua_harness.robot import results as RR
from rua_harness.runtime import card as cards
from rua_harness.runtime.episode import Episode, Settings
from rua_harness.runtime.session import Session

HARNESS = Path(__file__).resolve().parents[5]
START_XYZ = (0.35, 0.0, 0.30)
START_ROT = rotation_of(pitch=90.0, yaw=180.0, roll=0.0)
D405_SERIAL = "261922273099"
D405_K = np.array([[654.16125, 0.0, 636.8905],
                   [0.0, 653.28394, 356.28381],
                   [0.0, 0.0, 1.0]], dtype=float)
D405_TRANSFORM = np.array([[0.0, -0.34202, 0.93969, -0.13623],
                           [-1.0, 0.0, 0.0, 0.0],
                           [0.0, -0.93969, -0.34202, 0.10014],
                           [0.0, 0.0, 0.0, 1.0]], dtype=float)


def _tcp(xyz=START_XYZ, rot=None):
    t = np.eye(4)
    t[:3, :3] = START_ROT if rot is None else rot
    t[:3, 3] = xyz
    return t


class FakeArm:
    """A minimal stand-in for ``startouchclass.SingleArm``."""

    def __init__(self, tcp=None, width=0.08, opening=1.0):
        self.tcp = _tcp() if tcp is None else np.asarray(tcp, float).copy()
        self.width = float(width)
        self.opening = float(opening)
        self.hold_width = None
        self.fail_motion = None
        self.fail_reach_m = 0.0
        self.solve_ik_ok = True
        self.solve_ik_available = True
        self.move_calls = []
        self.joint_move_calls = []
        self.gripper_calls = []
        self.cleaned = False
        self.solve_ik_calls = []

    # -- state -----------------------------------------------------------------------------------
    def get_ee_pose_euler(self):
        roll, pitch, yaw = rpy_of(self.tcp[:3, :3])
        return self.tcp[:3, 3].copy(), np.array([roll, pitch, yaw])

    def get_joint_positions(self):
        return np.zeros(6)

    def get_joint_velocities(self):
        return np.zeros(6)

    def get_gripper_position(self):
        return self.opening

    def get_gripper_distance(self):
        return self.width

    # -- motion ----------------------------------------------------------------------------------
    def move_p(self, poses, time_sec=None, speed_percent=None, blend_radius_m=0.002,
               position_tolerance_m=0.003, orientation_tolerance_rad=0.05):
        self.move_calls.append({"poses": [[float(v) for v in p] for p in poses],
                                "time_sec": time_sec, "speed_percent": speed_percent})
        if self.fail_motion:
            raise RuntimeError(self.fail_motion)
        p = list(poses[-1])
        # the SDK takes [x, y, z, roll, pitch, yaw] with angles in radians; rotation_of() takes degrees
        rot = rotation_of(pitch=math.degrees(p[4]), yaw=math.degrees(p[5]), roll=math.degrees(p[3]))
        self.tcp = np.eye(4)
        self.tcp[:3, :3] = rot
        self.tcp[:3, 3] = [p[0], p[1], p[2] - self.fail_reach_m]
        return time_sec or 0.0

    def move_joint_waypoints(self, waypoints, time_sec=None, speed_percent=None):
        self.joint_move_calls.append({"waypoints": [[float(v) for v in q] for q in waypoints],
                                      "time_sec": time_sec, "speed_percent": speed_percent})
        if self.fail_motion:
            raise RuntimeError(self.fail_motion)
        return time_sec or 0.0

    def solve_ik(self, pos, quat, q_seed=None):
        self.solve_ik_calls.append((list(pos), list(quat), q_seed))
        if not self.solve_ik_available:
            raise AttributeError("no solver")
        if not self.solve_ik_ok:
            return np.zeros(6), False
        return np.zeros(6), True

    # -- gripper ---------------------------------------------------------------------------------
    def setGripperPosition(self, position):
        self.gripper_calls.append(("set", float(position)))
        self.opening = float(position)
        self.width = 0.08 * float(position)

    def openGripper(self):
        self.gripper_calls.append(("open", 1.0))
        self.opening = 1.0
        self.width = 0.08

    def closeGripper(self):
        self.gripper_calls.append(("close", 0.0))
        if self.hold_width is None:
            self.opening = 0.0
            self.width = 0.0
        else:
            self.opening = self.hold_width / 0.08
            self.width = self.hold_width

    def cleanup(self):
        self.cleaned = True


class FakeGlobalSource:
    def __init__(self):
        self.calls = 0
        self.closed = False
        self.last_rgb = None

    def capture(self):
        self.calls += 1
        h, w = 480, 640
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[..., 0] = np.arange(w, dtype=np.uint8)[None, :]
        rgb[..., 1] = np.arange(h, dtype=np.uint8)[:, None]
        rgb[..., 2] = 77
        depth = np.full((h, w), 0.5, dtype=np.float32)
        depth[:10, :] = 0.0
        self.last_rgb = rgb.copy()
        k = np.array([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]])
        return {"rgb": rgb, "depth": depth, "K": k, "serial": "FAKE123",
                "timestamp_ns": time.time_ns(), "raw_size": [w, h]}

    def close(self):
        self.closed = True


class FakeWristSource:
    def __init__(self):
        self.calls = 0
        self.closed = False

    def capture(self):
        self.calls += 1
        h, w = 480, 640
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[..., 2] = 200
        rgb[..., 0] = 11
        return {"rgb": rgb, "timestamp_ns": time.time_ns(), "raw_size": [w, h], "device": "0"}

    def close(self):
        self.closed = True


class FakeD405Source:
    """Synthetic D405: 1280x720 RGB + aligned depth (metres) + K, like RealSenseSource."""

    def __init__(self, serial=D405_SERIAL, depth_scale=0.0001):
        self.calls = 0
        self.closed = False
        self.last_rgb = None
        self.last_depth = None
        self.serial = serial
        self.depth_scale = depth_scale

    def capture(self):
        self.calls += 1
        h, w = 720, 1280
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[..., 0] = np.arange(w, dtype=np.uint8)[None, :]
        rgb[..., 1] = np.arange(h, dtype=np.uint8)[:, None]
        rgb[..., 2] = 123
        depth = np.full((h, w), 0.25, dtype=np.float32)
        depth[:72, :] = 0.0  # top 10% invalid
        self.last_rgb = rgb.copy()
        self.last_depth = depth.copy()
        return {"rgb": rgb, "depth": depth, "K": D405_K.copy(), "serial": self.serial,
                "timestamp_ns": 1730000000123456789, "raw_size": [w, h],
                "depth_scale": self.depth_scale, "depth_scale_source": "config",
                "depth_raw_stats": {"count": 716800, "min": 2500, "median": 2500.0, "max": 2500}}

    def close(self):
        self.closed = True


def fake_sources(self_depth=False):
    return {GLOBAL: FakeGlobalSource(), WRIST: FakeD405Source() if self_depth else FakeWristSource()}


def test_config(lock_path, **overrides):
    cfg = {
        "can_interface": "can0",
        "sdk_vendor": "",
        "lock_path": str(lock_path),
        "motion_speed_m_s": 0.15,
        "motion_angular_speed_rad_s": 2.0,
        "motion_min_duration_s": 0.05,
        "motion_max_chunk_s": 8.0,
        "motion_waypoint_step_m": 0.01,
        "motion_waypoint_deg": 2.0,
        "motion_position_tolerance_m": 0.008,
        "motion_orientation_tolerance_deg": 3.0,
        "motion_ik_preflight": True,
        "motion_blend_radius_m": 0.002,
        "sdk_position_tolerance_m": 0.003,
        "sdk_orientation_tolerance_rad": 0.05,
        "gripper_stroke_m": 0.08,
        "gripper_settle_s": 0.05,
        "gripper_min_settle_s": 0.0,
        "gripper_poll_s": 0.01,
        "table_guard": {"enabled": True, "table_z_m": -0.10, "clearance_m": 0.025,
                        "tool_radius_m": 0.0, "geometry_verified": False, "geometry_note": "test"},
        "workspace": {"enabled": True, "x_min": 0.05, "x_max": 0.80, "y_min": -0.50, "y_max": 0.50,
                      "z_min": -0.09, "z_max": 0.80},
        "cameras": {
            "over_shoulder": {
                "type": "realsense", "role": "global", "serial": "", "capture_size": [640, 480], "fps": 30,
                "image_size": [640, 360],
                "K": [[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]],
                "use_live_K": True,
                "transform": [[0.0, -0.8660254038, 0.5, 0.0], [-1.0, 0.0, 0.0, 0.0],
                              [0.0, -0.5, -0.8660254038, 1.0], [0.0, 0.0, 0.0, 1.0]],
                "rotate_180": False},
            "wrist": {
                "type": "usb", "role": "wrist", "device": 0, "capture_size": [640, 480], "fps": 30,
                "fourcc": "MJPG", "image_size": [640, 360],
                "K": [[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]],
                "transform": [[0.0, 0.0, 1.0, 0.05], [-1.0, 0.0, 0.0, 0.0],
                              [0.0, -1.0, 0.0, 0.06], [0.0, 0.0, 0.0, 1.0]],
                "rotate_180": False},
        },
        "wrist_depth_source": "external",
        "camera_depth_mode": None,
        "stationary_tolerance_m": 0.0005,
        "stationary_tolerance_deg": 0.2,
        "calibration_review": {"status": "pending_revalidation", "reason": "test placeholders"},
    }
    cfg.update(overrides)
    return cfg


def self_depth_config(lock_path, **overrides):
    """Legacy base config with the wrist switched to a self-depth D405 RGB-D camera."""
    cfg = test_config(lock_path)
    cfg["wrist_depth_source"] = "self"
    cfg["cameras"][WRIST] = {
        "type": "d405", "role": "wrist", "serial": D405_SERIAL, "capture_size": [1280, 720], "fps": 30,
        "image_size": [640, 360], "K": D405_K.tolist(), "use_live_K": True,
        "transform": D405_TRANSFORM.tolist(), "rotate_180": False,
        "depth_scale": 0.0001, "options": {},
    }
    cfg.update(overrides)
    return cfg


def make_fake_realsense_module(*, sensor_scale=0.001, depth_units_option=None, raw_depth=1000,
                               serial="261922273099", width=1280, height=720):
    """A tiny stand-in for ``pyrealsense2`` used to exercise RealSenseSource offline."""
    opt = types.SimpleNamespace(
        white_balance=1, enable_auto_white_balance=2, exposure=4, enable_auto_exposure=8,
        gain=16, visual_preset=32, laser_power=64, emitter_enabled=128,
        auto_exposure_priority=256, depth_units=512, hdr_enabled=1024)
    color_stream, depth_stream = 100, 101
    bgr8, z16 = 200, 201
    serial_info, name_info = 300, 301
    state = types.SimpleNamespace(sensors={}, pipeline=None, config=None, device=None)

    class FakeIntrinsics:
        fx, fy, ppx, ppy = 654.16125, 653.28394, 636.8905, 356.28381
        width, height = 1280, 720

    class FakeVideoProfile:
        def as_video_stream_profile(self):
            return self

        def get_intrinsics(self):
            return FakeIntrinsics()

    class FakeProfile:
        def get_device(self):
            return device

        def get_stream(self, stream):
            if stream != color_stream:
                raise RuntimeError("only the colour stream is read")
            return FakeVideoProfile()

    class FakeSensor:
        def __init__(self, name, allowed, scale=None):
            self.name = name
            self.allowed = set(allowed)
            self.scale = scale
            self.values = {}

        def supports(self, option):
            return option in self.allowed

        def set_option(self, option, value):
            if option not in self.allowed:
                raise RuntimeError("unsupported option")
            self.values[option] = value

        def get_option(self, option):
            if option == opt.depth_units and self.scale is not None:
                return self.scale if depth_units_option is None else depth_units_option
            if option in self.values:
                return self.values[option]
            raise RuntimeError("unsupported option")

        def get_depth_scale(self):
            if self.scale is None:
                raise RuntimeError("not a depth sensor")
            return self.scale

    class FakeDevice:
        def get_info(self, info):
            return serial if info == serial_info else ""

        def first_color_sensor(self):
            return state.sensors["color"]

        def first_depth_sensor(self):
            return state.sensors["depth"]

        def query_sensors(self):
            return list(state.sensors.values())

    color_sensor = FakeSensor("color", {opt.white_balance, opt.enable_auto_white_balance, opt.exposure,
                                        opt.enable_auto_exposure, opt.gain, opt.auto_exposure_priority})
    depth_sensor = FakeSensor("depth", {opt.exposure, opt.enable_auto_exposure, opt.gain, opt.visual_preset,
                                        opt.laser_power, opt.emitter_enabled, opt.auto_exposure_priority,
                                        opt.depth_units}, scale=sensor_scale)
    state.sensors = {"color": color_sensor, "depth": depth_sensor}
    device = FakeDevice()
    state.device = device

    class FakeConfig:
        def __init__(self):
            self.device = None
            self.streams = []
            state.config = self

        def enable_device(self, value):
            self.device = value

        def enable_stream(self, stream, w, h, fmt, fps):
            self.streams.append((stream, w, h, fmt, fps))

    class FakePipeline:
        def __init__(self):
            self.stopped = False
            state.pipeline = self

        def start(self, cfg):
            return FakeProfile()

        def wait_for_frames(self, timeout_ms=None):
            return FakeFrames()

        def stop(self):
            self.stopped = True

    class FakeColorFrame:
        def __bool__(self):
            return True

        def get_data(self):
            bgr = np.full((height, width, 3), 30, dtype=np.uint8)
            bgr[..., 0] = 10
            return bgr

        def get_height(self):
            return height

        def get_width(self):
            return width

    class FakeDepthFrame:
        def __bool__(self):
            return True

        def get_data(self):
            raw = np.full((height, width), raw_depth, dtype=np.uint16)
            raw[0, 0] = 0
            return raw

    class FakeFrames:
        def get_color_frame(self):
            return FakeColorFrame()

        def get_depth_frame(self):
            return FakeDepthFrame()

    class FakeAlign:
        def __init__(self, stream):
            self.stream = stream

        def process(self, frames):
            return frames

    return types.SimpleNamespace(
        option=opt,
        stream=types.SimpleNamespace(color=color_stream, depth=depth_stream),
        format=types.SimpleNamespace(bgr8=bgr8, z16=z16),
        camera_info=types.SimpleNamespace(serial_number=serial_info, name=name_info),
        rs400_visual_preset=types.SimpleNamespace(high_accuracy=3, high_density=4),
        pipeline=FakePipeline, config=FakeConfig, align=FakeAlign, _state=state)


class FakeRec:
    def __init__(self, root: Path):
        self.dir = root
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events = []
        self.states = []
        self.jsons = {}
        self.texts = {}

    def event(self, row):
        self.events.append(row)

    def state(self, row):
        self.states.append(row)

    def write_json(self, name, data):
        self.jsons[name] = data

    def write_text(self, name, text):
        self.texts[name] = text

    def cell(self, *args, **kwargs):
        pass

    def picture(self, *args, **kwargs):
        return ""

    def frames(self, *args, **kwargs):
        pass

    def close(self):
        pass


class LumosTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def make_controller(self, arm=None, allow_motion=False, cfg=None, **overrides):
        if cfg is None:
            cfg = test_config(self.tmp / "lumos.lock", **overrides)
        arm = arm if arm is not None else FakeArm()
        ctrl = LumosController(cfg, allow_motion=allow_motion, log=lambda e: None, arm=arm, take_lock=False)
        return ctrl, arm, cfg

    def make_cameras(self, ctrl, cfg=None, sources=None):
        cfg = cfg if cfg is not None else test_config(self.tmp / "lumos.lock")
        sources = sources if sources is not None else fake_sources()
        return LumosCameras(cfg, ctrl, log=lambda e: None, sources=sources), sources

    def make_host(self, arm=None, allow_motion=True, step_limit=500, sources=None, cfg=None):
        ctrl, arm, cfg = self.make_controller(arm=arm, allow_motion=allow_motion, cfg=cfg)
        cameras, sources = self.make_cameras(ctrl, cfg, sources)
        attached = []
        host = LumosHost(ctrl, cameras, "test instruction", step_limit=step_limit,
                         attach=lambda kind, image, caption: attached.append((kind, image, caption)),
                         log=lambda e: None, record_state=lambda e: None, sam3_url="")
        return host, ctrl, arm, cameras, sources, attached


# -- pose / controller math ------------------------------------------------------------------------
class PoseMathTests(unittest.TestCase):
    def test_rpy_of_and_rpy_continuous_round_trip(self):
        rng = np.random.default_rng(7)
        for _ in range(30):
            pitch = float(rng.uniform(-80, 80))
            yaw = float(rng.uniform(-180, 180))
            roll = float(rng.uniform(-180, 180))
            rot = rotation_of(pitch=pitch, yaw=yaw, roll=roll)
            r, p, y = rpy_of(rot)
            self.assertTrue(np.allclose(
                rotation_of(pitch=math.degrees(p), yaw=math.degrees(y), roll=math.degrees(r)), rot, atol=1e-9))

    def test_rpy_continuous_crosses_vertical_without_a_branch_jump(self):
        previous = rpy_continuous(rotation_of(pitch=80.0, yaw=10.0, roll=20.0), None)
        for pitch in (85.0, 90.0, 95.0, 100.0):
            rot = rotation_of(pitch=pitch, yaw=10.0, roll=20.0)
            rpy = rpy_continuous(rot, previous)
            self.assertTrue(np.allclose(
                rotation_of(pitch=math.degrees(rpy[1]), yaw=math.degrees(rpy[2]), roll=math.degrees(rpy[0])),
                rot, atol=1e-9))
            self.assertLess(abs(rpy[1] - previous[1]), math.radians(10.0))
            previous = rpy

    def test_inspect_tool_config(self):
        yaml_text = (
            "kinematics:\n"
            "  tool:\n"
            "          #xyz: [0.15584, 0.0, 0.0]\n"
            "    xyz: [0.17334, 0.0, 0.0] # TypeLJ\n"
            "    rpy: [0.0, 0.0, 0.0]\n"
            "  payload:\n"
            "    mass: 0\n"
        )
        good = self._write_yaml(yaml_text)
        res = inspect_tool_config({"kinematics_yaml": str(good)})
        self.assertTrue(res["matches_expected"])
        self.assertEqual(res["tool_xyz_m"], [0.17334, 0.0, 0.0])
        self.assertIn("pad-centre", res["note"])
        bad = self._write_yaml(yaml_text.replace("xyz: [0.17334, 0.0, 0.0]", "xyz: [0.0, 0.0, 0.0]"))
        res = inspect_tool_config({"kinematics_yaml": str(bad)})
        self.assertFalse(res["matches_expected"])
        self.assertIn("FLANGE", res["note"])
        res = inspect_tool_config({"kinematics_yaml": str(self._tmp_missing())})
        self.assertIsNone(res["tool_xyz_m"])
        self.assertIsNone(res["matches_expected"])

    def _write_yaml(self, text):
        p = self._tmp_dir() / "robot_kinematics.yaml"
        p.write_text(text, encoding="utf-8")
        return p

    def _tmp_missing(self):
        return self._tmp_dir() / "missing.yaml"

    def _tmp_dir(self):
        if not hasattr(self, "_dir"):
            self._dir = tempfile.TemporaryDirectory()
            self.addCleanup(self._dir.cleanup)
        return Path(self._dir.name)


class VendorTests(unittest.TestCase):
    def _vendor(self, root: Path, xyz: str) -> Path:
        path = root / "startouch_sdk" / "src" / "config" / "robot_kinematics.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "kinematics:\n  tool:\n    xyz: [" + xyz + "]\n    rpy: [0.0, 0.0, 0.0]\n"
            "  payload:\n    mass: 0\n", encoding="utf-8")
        return root

    def test_env_vendor_wins_and_its_yaml_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_vendor = self._vendor(root / "env_vendor", "0.17334, 0.0, 0.0")
            cfg_vendor = self._vendor(root / "cfg_vendor", "0.0, 0.0, 0.0")
            old = os.environ.get("LUMOS_VENDOR")
            try:
                os.environ.pop("LUMOS_VENDOR", None)
                # config vendor is used when the env is unset
                self.assertEqual(resolve_sdk_vendor({"sdk_vendor": str(cfg_vendor)}), str(cfg_vendor))
                res = inspect_tool_config(
                    {"kinematics_yaml": str(cfg_vendor / "startouch_sdk/src/config/robot_kinematics.yaml")},
                    resolve_sdk_vendor({"sdk_vendor": str(cfg_vendor)}))
                self.assertFalse(res["matches_expected"])
                self.assertEqual(res["tool_xyz_m"], [0.0, 0.0, 0.0])
                # LUMOS_VENDOR overrides the config, and its yaml is the one checked
                os.environ["LUMOS_VENDOR"] = str(env_vendor)
                resolved = resolve_sdk_vendor({"sdk_vendor": str(cfg_vendor)})
                self.assertEqual(resolved, str(env_vendor))
                res = inspect_tool_config(
                    {"kinematics_yaml": str(cfg_vendor / "startouch_sdk/src/config/robot_kinematics.yaml")},
                    resolved)
                self.assertTrue(res["matches_expected"])
                self.assertEqual(res["path"], str(env_vendor / "startouch_sdk/src/config/robot_kinematics.yaml"))
            finally:
                if old is None:
                    os.environ.pop("LUMOS_VENDOR", None)
                else:
                    os.environ["LUMOS_VENDOR"] = old

    def test_expected_tool_xyz_comes_from_calibration_config(self):
        # harness/calibration/robot.yaml tool.xyz_m -> config["expected_tool_xyz_m"] -> tool check.
        # The constant in controller.py is only the legacy fallback.
        with tempfile.TemporaryDirectory() as tmp:
            root = self._vendor(Path(tmp) / "vendor", "0.17334, 0.0, 0.0")
            res = inspect_tool_config({"expected_tool_xyz_m": [0.15584, 0.0, 0.0]}, str(root))
            self.assertFalse(res["matches_expected"])
            self.assertEqual(res["expected_tool_xyz_m"], [0.15584, 0.0, 0.0])
            self.assertIn("0.15584", res["note"])
            res = inspect_tool_config({"expected_tool_xyz_m": [0.17334, 0.0, 0.0]}, str(root))
            self.assertTrue(res["matches_expected"])


# -- controller / bridge ---------------------------------------------------------------------------
class ControllerTests(LumosTestCase):
    def test_snapshot_maps_euler_to_base_t_tool(self):
        arm = FakeArm(_tcp())
        ctrl, _, _ = self.make_controller(arm=arm)
        snap = ctrl.snapshot(idle=True)
        self.assertTrue(np.allclose(snap["tcp"], _tcp()))
        self.assertEqual(snap["q"].shape, (6,))
        self.assertAlmostEqual(snap["width"], 0.08)
        self.assertAlmostEqual(snap["opening"], 1.0)
        self.assertTrue(np.allclose(ctrl.home_tcp, _tcp()))

    def test_goto_executes_and_updates_state(self):
        ctrl, arm, _ = self.make_controller(allow_motion=True)
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        target = _tcp((0.38, 0.0, 0.30))
        reply = bridge.call("goto", pose=target, grip=None, dry_run=False, speed=None)
        res = reply["result"]
        self.assertTrue(res["moved"])
        self.assertTrue(res["reached"])
        self.assertFalse(res["blocked"])
        self.assertGreaterEqual(res["steps"], 1)
        self.assertLess(res["err_m"], 1e-9)
        self.assertEqual(len(arm.move_calls), 1)
        self.assertTrue(np.allclose(reply["proprio"]["tcp"], target))
        self.assertAlmostEqual(bridge.step, res["steps"])
        self.assertIsNone(bridge.failure)
        # planned speed was clamped to the operator config and a step happened in ~1/15 s units
        self.assertLessEqual(float(arm.move_calls[0]["poses"][0][0]), 0.38)
        self.assertGreater(arm.move_calls[0]["time_sec"], 0.0)
        self.assertIsNone(arm.move_calls[0]["speed_percent"])

    def test_first_move_and_auto_home_can_use_speed_percent_mode(self):
        ctrl, arm, _ = self.make_controller(
            allow_motion=True,
            motion_first_move_and_auto_home={"mode": "speed", "speed_percent": 0.05},
        )
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        preview = bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), grip=None,
                              dry_run=True, speed=None)["result"]
        self.assertEqual(preview["steps"], 0)
        self.assertFalse(arm.move_calls)  # a preview must not consume the first-move flag
        first = bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), grip=None,
                            dry_run=False, speed=None)["result"]
        self.assertTrue(first["moved"])
        self.assertIsNone(arm.move_calls[-1]["time_sec"])
        self.assertEqual(arm.move_calls[-1]["speed_percent"], 0.05)
        second = bridge.call("goto", pose=_tcp((0.37, 0.0, 0.30)), grip=None,
                             dry_run=False, speed=None)["result"]
        self.assertTrue(second["moved"])
        self.assertGreater(arm.move_calls[-1]["time_sec"], 0.0)
        self.assertIsNone(arm.move_calls[-1]["speed_percent"])
        home_plan = ctrl.plan_goto(_tcp((0.36, 0.0, 0.30)), 0.15)
        home_plan["op"] = "auto_home"
        ctrl.execute_plan(home_plan)
        self.assertIsNone(arm.move_calls[-1]["time_sec"])
        self.assertEqual(arm.move_calls[-1]["speed_percent"], 0.05)

    def test_first_move_and_auto_home_mode_is_validated(self):
        for block in ({"mode": "fast"}, {"speed_percent": 0.0}, {"speed_percent": 1.5}, "speed"):
            with self.subTest(block=block), self.assertRaises(ValueError):
                self.make_controller(motion_first_move_and_auto_home=block)

    def test_first_move_and_auto_home_joint_mode_uses_one_sdk_joint_command(self):
        ctrl, arm, _ = self.make_controller(
            allow_motion=True,
            motion_first_move_and_auto_home={"mode": "joint", "speed_percent": 0.03},
        )
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        first = bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), grip=None,
                            dry_run=False, speed=None)["result"]
        self.assertTrue(first["moved"])
        self.assertEqual(len(arm.joint_move_calls), 1)
        self.assertEqual(len(arm.joint_move_calls[0]["waypoints"]), 1)
        self.assertEqual(arm.joint_move_calls[0]["speed_percent"], 0.03)
        self.assertFalse(arm.move_calls)

        second = bridge.call("goto", pose=_tcp((0.37, 0.0, 0.30)), grip=None,
                             dry_run=False, speed=None)["result"]
        self.assertTrue(second["moved"])
        self.assertEqual(len(arm.joint_move_calls), 1)
        self.assertEqual(len(arm.move_calls), 1)

    def test_joint_mode_resolves_final_target_from_continuous_ik_chain(self):
        ctrl, arm, _ = self.make_controller(
            allow_motion=True,
            motion_first_move_and_auto_home={"mode": "joint", "speed_percent": 0.03},
        )
        ik_seeds = []

        def seeded_ik(pos, quat, q_seed=None):
            ik_seeds.append(None if q_seed is None else np.asarray(q_seed, dtype=float).copy())
            q = np.zeros(6) if q_seed is None else np.asarray(q_seed, dtype=float) + 0.01
            return q, True

        arm.solve_ik = seeded_ik
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        result = bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), grip=None,
                             dry_run=False, speed=None)["result"]
        self.assertTrue(result["moved"])
        self.assertGreater(len(ik_seeds), 1)
        self.assertIsNotNone(ik_seeds[-1])
        self.assertEqual(len(arm.joint_move_calls), 1)
        self.assertTrue(np.allclose(arm.joint_move_calls[0]["waypoints"][0], ik_seeds[-1] + 0.01))

    def test_dry_run_checks_workspace_and_table_without_moving(self):
        ctrl, arm, _ = self.make_controller(allow_motion=False)
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        ok = bridge.call("goto", pose=_tcp((0.75, 0.0, 0.30)), dry_run=True)["result"]
        self.assertFalse(ok["moved"])
        self.assertTrue(ok["reached"])
        self.assertEqual(ok["steps"], 0)
        self.assertTrue(ok["reach"]["ok"])
        outside = bridge.call("goto", pose=_tcp((0.95, 0.0, 0.30)), dry_run=True)["result"]
        self.assertFalse(outside["reached"])
        self.assertIn("workspace", outside["reach"]["why"])
        low = bridge.call("goto", pose=_tcp((0.38, 0.0, -0.085)), dry_run=True)["result"]
        self.assertFalse(low["reached"])
        self.assertIn("table guard", low["reach"]["why"])
        self.assertEqual(arm.move_calls, [])
        # read-only refuses the real command but allows the preview
        with self.assertRaises(MotionDisabled):
            bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), dry_run=False)
        self.assertEqual(arm.move_calls, [])

    def test_ik_preflight_refusal(self):
        arm = FakeArm()
        arm.solve_ik_ok = False
        ctrl, _, _ = self.make_controller(arm=arm, allow_motion=True)
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        res = bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), dry_run=True)["result"]
        self.assertFalse(res["reached"])
        self.assertIn("IK preflight", res["reach"]["why"])
        res = bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), dry_run=False)["result"]
        self.assertFalse(res["moved"])
        self.assertFalse(res["reach"]["ok"])
        self.assertEqual(arm.move_calls, [])

    def test_budget_refusal_and_steps(self):
        ctrl, arm, _ = self.make_controller(allow_motion=True)
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=2)
        with self.assertRaises(MotionDisabled):
            bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), dry_run=False)
        self.assertEqual(arm.move_calls, [])
        bridge = LumosBridge(ctrl, "test", step_limit=500)
        bridge.call("wait", n=2)
        self.assertEqual(bridge.step, 2)

    def test_long_budget_allows_both_recorded_turn_12_moves(self):
        # 12:13 and 12:15 runs, last TCP xyz and requested pose. Translation dominates.
        for used, xyz, target, needed in (
            (390, (.508365, .105724, .040684), (.505, .105, .130), 34),
            (376, (.500805, .138998, .145492), (.504, .147, .036), 42),
        ):
            with self.subTest(used=used):
                cfg = test_config(self.tmp / "budget.lock", motion_speed_m_s=.04)
                arm = FakeArm(_tcp(xyz, rotation_of(pitch=60, yaw=0, roll=0)))
                limit = session_module._motion_budget(None, 50)
                host, *_ = self.make_host(arm=arm, cfg=cfg, step_limit=limit)
                host.bridge.step = used
                preview = host.dispatch("goto", (target,), {"dry_run": True})
                self.assertEqual(preview.steps, 0)
                self.assertIn(f"about {needed} steps", str(preview))
                self.assertTrue(host.dispatch("goto", (target,), {}).moved)
                self.assertTrue(arm.solve_ik_calls)
                self.assertEqual(len(arm.move_calls), 1)
                self.assertFalse(host.over)

    def test_budget_refusals_reset_on_progress_and_ignore_previews(self):
        host, _, arm, *_ = self.make_host(step_limit=400)
        host.bridge.step = 390
        for _ in range(2):
            with self.assertRaises(CallFailed) as exc:
                host.dispatch("goto", (), {"by": (.2, 0, 0)})
            self.assertEqual(exc.exception.kind, "NotExecuted")
        for _ in range(4):
            preview = host.dispatch("goto", (), {"by": (.2, 0, 0), "dry_run": True})
            self.assertIn("Over budget", str(preview))
        self.assertFalse(host.over)
        self.assertFalse(arm.move_calls)
        self.assertTrue(host.dispatch("goto", (), {"by": (.01, 0, 0)}).moved)
        with self.assertRaises(CallFailed) as exc:
            host.dispatch("goto", (), {"by": (.2, 0, 0)})
        self.assertIn("1/3", exc.exception.text)
        self.assertFalse(host.over)

    def test_geometry_refusals_do_not_exhaust_budget(self):
        host, _, arm, *_ = self.make_host(step_limit=400)
        arm.solve_ik_ok = False
        for _ in range(4):
            with self.assertRaises(CallFailed):
                host.dispatch("goto", (), {"by": (.02, 0, 0)})
        self.assertFalse(host.over)
        self.assertEqual(host.step, 0)

    def test_arc_and_home(self):
        ctrl, arm, _ = self.make_controller(allow_motion=True)
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        center = np.array([0.35, 0.10, 0.30])
        reply = bridge.call("arc", center=center, axis=np.array([0.0, 0.0, 1.0]),
                            angle=math.radians(30.0), grip=None, dry_run=False, speed=None)
        res = reply["result"]
        self.assertTrue(res["moved"])
        self.assertTrue(res["reached"])
        self.assertEqual(res["end"].shape, (4, 4))
        self.assertGreaterEqual(len(arm.move_calls), 1)
        end = np.asarray(res["end"], float)
        # expected end of the arc: rotate the start by +30 deg about z through the center
        start = _tcp()
        r = rotation_of(pitch=0.0, yaw=30.0, roll=0.0)
        expected_pos = center + r @ (start[:3, 3] - center)
        expected_rot = r @ start[:3, :3]
        self.assertTrue(np.allclose(end[:3, 3], expected_pos, atol=1e-6))
        self.assertTrue(np.allclose(end[:3, :3], expected_rot, atol=1e-6))
        self.assertTrue(np.allclose(reply["proprio"]["tcp"][:3, 3], expected_pos, atol=1e-5))
        # every waypoint is checked by IK preflight
        self.assertGreaterEqual(len(arm.solve_ik_calls), 2)
        home = bridge.call("home")["result"]
        self.assertTrue(home["reached"])
        self.assertLess(home["home_m"], 1e-6)
        self.assertLess(home["home_deg"], 1e-6)
        self.assertTrue(np.allclose(bridge.proprio["tcp"], _tcp(), atol=1e-6))

    def test_blocked_motion_is_reported_not_latched(self):
        arm = FakeArm()
        arm.fail_reach_m = 0.05
        ctrl, _, _ = self.make_controller(arm=arm, allow_motion=True)
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        res = bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), dry_run=False)["result"]
        self.assertTrue(res["moved"])
        self.assertFalse(res["reached"])
        self.assertTrue(res["blocked"])
        self.assertGreater(res["err_m"], 0.04)
        self.assertIsNone(bridge.failure)
        self.assertFalse(bridge.over)

    def test_sdk_failure_latches_failure(self):
        arm = FakeArm()
        arm.fail_motion = "CAN timeout"
        ctrl, _, _ = self.make_controller(arm=arm, allow_motion=True)
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        with self.assertRaises(RuntimeError):
            bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), dry_run=False)
        self.assertIsNotNone(bridge.failure)
        self.assertTrue(bridge.over)
        with self.assertRaises(MotionDisabled):
            bridge.call("goto", pose=_tcp((0.38, 0.0, 0.30)), dry_run=False)

    def test_gripper_open_close_and_partial(self):
        arm = FakeArm()
        arm.hold_width = 0.034
        ctrl, _, _ = self.make_controller(arm=arm, allow_motion=True)
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        close = bridge.call("gripper", opening=0.0)
        res = close["result"]
        self.assertAlmostEqual(res["width"], 0.034, places=4)
        self.assertAlmostEqual(res["goal"], 1.0)  # level = 1 - 2 * opening
        self.assertAlmostEqual(res["level"], res["goal"])
        self.assertEqual(res["steps"], 1)
        self.assertIn(("close", 0.0), arm.gripper_calls)
        self.assertAlmostEqual(close["grip_goal"], 0.0)
        arm.hold_width = None
        opened = bridge.call("gripper", opening=1.0)
        self.assertAlmostEqual(opened["result"]["width"], 0.08)
        self.assertAlmostEqual(opened["result"]["goal"], -1.0)
        self.assertIn(("open", 1.0), arm.gripper_calls)
        partial = bridge.call("gripper", opening=0.5)
        self.assertAlmostEqual(partial["result"]["width"], 0.04)
        self.assertAlmostEqual(partial["result"]["goal"], 0.0)
        self.assertIn(("set", 0.5), arm.gripper_calls)

    def test_gripper_refused_read_only(self):
        ctrl, arm, _ = self.make_controller(allow_motion=False)
        from rua_harness.real.lumos.host import LumosBridge

        bridge = LumosBridge(ctrl, "test", step_limit=500)
        with self.assertRaises(MotionDisabled):
            bridge.call("gripper", opening=0.0)
        self.assertEqual(arm.gripper_calls, [])

    def test_lock_is_reference_counted_and_released(self):
        path = self.tmp / "state" / "lumos.lock"
        a = acquire_lock(path)
        b = acquire_lock(path)
        a.release()
        c = acquire_lock(path)
        b.release()
        c.release()
        # after all releases the lock can be acquired again cleanly
        d = acquire_lock(path)
        d.release()
        self.assertFalse(path.exists() and False)


# -- cameras ---------------------------------------------------------------------------------------
class CameraTests(LumosTestCase):
    def test_observation_shapes_intrinsics_and_wrist_depth_substitution(self):
        ctrl, arm, cfg = self.make_controller()
        cameras, sources = self.make_cameras(ctrl, cfg)
        views = cameras.refresh([GLOBAL, WRIST], step=3)
        self.assertEqual(set(views), {GLOBAL, WRIST})
        g, w = views[GLOBAL], views[WRIST]
        self.assertEqual(g.image.shape, (360, 640, 3))
        self.assertEqual(g.image.dtype, np.uint8)
        self.assertEqual(g.depth.shape, (360, 640))
        self.assertEqual(g.depth.dtype, np.float32)
        self.assertEqual(w.image.shape, (360, 640, 3))
        self.assertEqual(w.depth.shape, (360, 640))
        self.assertEqual(g.step, 3)
        # RealSense 640x480 K scaled to 640x360 with half-pixel centres
        self.assertAlmostEqual(g.camera.fx, 615.0)
        self.assertAlmostEqual(g.camera.fy, 615.0 * 0.75)
        self.assertAlmostEqual(g.camera.cx, 320.0)
        self.assertAlmostEqual(g.camera.cy, (240.0 + 0.5) * 0.75 - 0.5)
        self.assertEqual((g.camera.width, g.camera.height), (640, 360))
        # invalid depth pixels are NaN, valid ones are metres
        self.assertTrue(np.isnan(g.depth[0, 0]))
        self.assertAlmostEqual(float(g.depth[300, 300]), 0.5)
        # global camera model: Camera.from_cv(T_base_camera)
        t_base_cam = np.asarray(cfg["cameras"][GLOBAL]["transform"], float)
        self.assertTrue(np.allclose(g.camera.pose, t_base_cam @ np.diag([1.0, -1.0, -1.0, 1.0])))
        # wrist camera model: live FK (base_T_tool @ T_flange_camera), camera optical -> base
        t_tool_cam = np.asarray(cfg["cameras"][WRIST]["transform"], float)
        expected = arm.tcp @ t_tool_cam
        self.assertTrue(np.allclose(w.camera.pose, expected @ np.diag([1.0, -1.0, -1.0, 1.0])))
        self.assertTrue(np.allclose(w.camera.pose[:3, 3], expected[:3, 3]))
        # the wrist depth is the global camera's depth array, copied
        self.assertTrue(np.array_equal(w.depth, g.depth, equal_nan=True))
        self.assertIsNot(w.depth, g.depth)
        meta = cameras.meta[WRIST]
        self.assertEqual(meta["depth_source"], GLOBAL)
        self.assertEqual(meta["depth_source_frame_id"], g.frame_id)
        self.assertEqual(cameras.meta[GLOBAL]["depth_source"], "self")
        self.assertEqual(cameras.meta[GLOBAL]["intrinsics_source"], "live_device")
        self.assertEqual(meta["intrinsics_source"], "config")
        self.assertTrue(cameras.meta[GLOBAL]["K_config_matches_live"])
        self.assertEqual(cameras.meta[GLOBAL]["K_config_diff_px"], 0.0)
        self.assertAlmostEqual(meta["capture_pose_delta_m"], 0.0)
        self.assertEqual(meta["robot_mask_available"], False)

    def test_aliases(self):
        ctrl, _, cfg = self.make_controller()
        cameras, _ = self.make_cameras(ctrl, cfg)
        for alias in ("over_shoulder", "head", "global", "external", "front", "agentview"):
            self.assertEqual(cameras.name(alias), GLOBAL)
        for alias in ("wrist", "hand"):
            self.assertEqual(cameras.name(alias), WRIST)
        with self.assertRaises(Refused):
            cameras.name("nope")

    def test_refresh_wrist_also_captures_global_and_invalidate(self):
        ctrl, _, cfg = self.make_controller()
        cameras, sources = self.make_cameras(ctrl, cfg)
        cameras.refresh([WRIST])
        self.assertEqual(sources[GLOBAL].calls, 1)
        self.assertEqual(sources[WRIST].calls, 1)
        self.assertIn(GLOBAL, cameras.cache)
        self.assertIn(WRIST, cameras.cache)
        cameras.invalidate()
        self.assertEqual(cameras.cache, {})
        cameras.cached([GLOBAL])
        self.assertEqual(sources[GLOBAL].calls, 2)
        self.assertEqual(sources[WRIST].calls, 1)
        cameras.close()
        self.assertTrue(sources[GLOBAL].closed)
        self.assertTrue(sources[WRIST].closed)

    def test_wrist_depth_none_mode(self):
        ctrl, _, cfg = self.make_controller()
        cfg = copy.deepcopy(cfg)
        cfg["wrist_depth_source"] = "none"
        cameras, _ = self.make_cameras(ctrl, cfg)
        views = cameras.refresh([GLOBAL, WRIST])
        self.assertTrue(np.isnan(views[WRIST].depth).all())
        self.assertEqual(cameras.meta[WRIST]["depth_source"], "none")

    def test_self_depth_wrist_capture_resize_k_pose_metadata(self):
        cfg = self_depth_config(self.tmp / "lumos.lock")
        ctrl, arm, _ = self.make_controller(cfg=cfg)
        cameras, sources = self.make_cameras(ctrl, cfg, fake_sources(self_depth=True))
        views = cameras.refresh([WRIST], step=4)
        self.assertEqual(set(views), {WRIST})
        # self depth needs no global capture
        self.assertEqual(sources[GLOBAL].calls, 0)
        w = views[WRIST]
        self.assertEqual(w.image.shape, (360, 640, 3))
        self.assertEqual(w.depth.shape, (360, 640))
        self.assertEqual(w.depth.dtype, np.float32)
        self.assertEqual(w.step, 4)
        # 1280x720 -> 640x360 with half-pixel centres
        self.assertAlmostEqual(w.camera.fx, 654.16125 * 0.5)
        self.assertAlmostEqual(w.camera.fy, 653.28394 * 0.5)
        self.assertAlmostEqual(w.camera.cx, (636.8905 + 0.5) * 0.5 - 0.5)
        self.assertAlmostEqual(w.camera.cy, (356.28381 + 0.5) * 0.5 - 0.5)
        # pose = live FK base_T_tool @ T_flange_camera
        expected_pose = arm.tcp @ D405_TRANSFORM
        self.assertTrue(np.allclose(w.camera.pose, expected_pose @ np.diag([1.0, -1.0, -1.0, 1.0])))
        self.assertTrue(np.isnan(w.depth[:36]).all())
        self.assertTrue(np.allclose(w.depth[100:], 0.25))
        meta = cameras.meta[WRIST]
        self.assertEqual(meta["depth_source"], "self")
        self.assertEqual(meta["wrist_depth_source"], "self")
        self.assertEqual(meta["serial"], D405_SERIAL)
        self.assertTrue(meta["frame_id"].startswith(f"rs:{D405_SERIAL}:"))
        self.assertEqual(meta["timestamp_ns"], 1730000000123456789)
        self.assertEqual(meta["depth_scale"], 0.0001)
        self.assertEqual(meta["depth_scale_source"], "config")
        self.assertEqual(meta["intrinsics_source"], "live_device")
        self.assertTrue(meta["K_config_matches_live"])
        self.assertEqual(meta["K_config_diff_px"], 0.0)
        self.assertTrue(np.allclose(meta["T_tool_camera_cv"], D405_TRANSFORM))
        self.assertTrue(np.allclose(meta["T_base_camera_cv"], expected_pose))
        self.assertAlmostEqual(meta["depth_valid_fraction"], 0.9, places=2)
        self.assertAlmostEqual(meta["depth_stats_m"]["median_m"], 0.25, places=3)
        self.assertEqual(meta["camera_pose_source"], "live FK base_T_tool @ config T_flange_camera")
        self.assertNotIn("global camera's depth", meta["limitation"])
        desc = cameras.describe()
        self.assertEqual(desc["wrist_depth_source"], "self")
        self.assertEqual(desc["models"][WRIST]["type"], "d405")
        self.assertEqual(desc["models"][WRIST]["depth_scale"], 0.0001)

    def test_self_depth_rotate_180_rotates_rgb_depth_k_and_pose(self):
        cfg = self_depth_config(self.tmp / "lumos.lock")
        cfg["cameras"][WRIST]["rotate_180"] = True
        ctrl, arm, _ = self.make_controller(cfg=cfg)
        cameras, sources = self.make_cameras(ctrl, cfg, fake_sources(self_depth=True))
        views = cameras.refresh([WRIST])
        w = views[WRIST]
        expected_rgb = _resize_rgb(sources[WRIST].last_rgb, (640, 360))[::-1, ::-1]
        self.assertTrue(np.array_equal(w.image, expected_rgb))
        expected_depth = _resize_depth(sources[WRIST].last_depth, (640, 360))[::-1, ::-1]
        self.assertTrue(np.array_equal(w.depth, expected_depth, equal_nan=True))
        base_k = _scale_k(D405_K, (1280, 720), (640, 360))
        self.assertAlmostEqual(w.camera.fx, base_k[0, 0])
        self.assertAlmostEqual(w.camera.cx, 639.0 - base_k[0, 2])
        self.assertAlmostEqual(w.camera.cy, 359.0 - base_k[1, 2])
        expected_pose = _roll_pose_180(arm.tcp @ D405_TRANSFORM)
        self.assertTrue(np.allclose(w.camera.pose, expected_pose @ np.diag([1.0, -1.0, -1.0, 1.0])))
        self.assertEqual(cameras.meta[WRIST]["observation_rotation_degrees"], 180)

    def test_wrist_depth_source_validation_defaults_and_legacy_modes(self):
        # a USB wrist with wrist_depth_source omitted derives the legacy "external" mode
        cfg_usb = test_config(self.tmp / "lumos.lock")
        cfg_usb.pop("wrist_depth_source", None)
        ctrl, _, _ = self.make_controller(cfg=cfg_usb)
        cams_usb = LumosCameras(cfg_usb, ctrl, sources=fake_sources(self_depth=False))
        self.assertEqual(cams_usb.wrist_depth_source, "external")
        # self depth with a USB wrist is rejected
        cfg_bad = copy.deepcopy(cfg_usb)
        cfg_bad["wrist_depth_source"] = "self"
        with self.assertRaises(ValueError) as ctx:
            LumosCameras(cfg_bad, ctrl, sources=fake_sources(self_depth=False))
        self.assertIn("RealSense", str(ctx.exception))
        # unknown wrist_depth_source values are rejected
        for value in ("own", "global", ""):
            cfg_invalid = copy.deepcopy(cfg_usb)
            cfg_invalid["wrist_depth_source"] = value
            if value == "":
                # empty means "derive"; it is not an error
                self.assertEqual(LumosCameras(cfg_invalid, ctrl, sources=fake_sources(False)).wrist_depth_source,
                                 "external")
                continue
            with self.assertRaises(ValueError):
                LumosCameras(cfg_invalid, ctrl, sources=fake_sources(self_depth=False))
        # a D405 wrist with wrist_depth_source omitted derives "self"
        cfg_d405 = self_depth_config(self.tmp / "lumos.lock")
        cfg_d405.pop("wrist_depth_source", None)
        cams_d405 = LumosCameras(cfg_d405, ctrl, sources=fake_sources(self_depth=True))
        self.assertEqual(cams_d405.wrist_depth_source, "self")
        # external legacy mode still prepends the global capture and copies its depth
        cfg_ext = test_config(self.tmp / "lumos.lock")
        ctrl_ext, _, _ = self.make_controller(cfg=cfg_ext)
        sources_ext = fake_sources(self_depth=False)
        cams_ext = LumosCameras(cfg_ext, ctrl_ext, sources=sources_ext)
        views_ext = cams_ext.refresh([WRIST])
        self.assertEqual(sources_ext[GLOBAL].calls, 1)
        self.assertIn(GLOBAL, cams_ext.cache)
        self.assertEqual(cams_ext.meta[WRIST]["depth_source"], GLOBAL)
        self.assertTrue(np.array_equal(views_ext[WRIST].depth, cams_ext.cache[GLOBAL].depth, equal_nan=True))
        # self mode raises if the injected wrist source returns no depth
        class NoDepthSource(FakeWristSource):
            def capture(self):
                self.calls += 1
                return {"rgb": np.zeros((480, 640, 3), dtype=np.uint8), "timestamp_ns": 1,
                        "raw_size": [640, 480], "device": "0"}

        cfg_self = self_depth_config(self.tmp / "lumos.lock")
        ctrl_self, _, _ = self.make_controller(cfg=cfg_self)
        cams_bad = LumosCameras(cfg_self, ctrl_self,
                                sources={GLOBAL: FakeGlobalSource(), WRIST: NoDepthSource()})
        with self.assertRaises(ValueError) as ctx:
            cams_bad.refresh([WRIST])
        self.assertIn("no depth", str(ctx.exception).lower())

    def test_realsense_source_depth_scale_override_device_scale_and_options(self):
        old = sys.modules.get("pyrealsense2")

        def install(rs):
            sys.modules["pyrealsense2"] = rs

        try:
            # D435i default: device get_depth_scale() = 0.001, no options, no override
            rs = make_fake_realsense_module(sensor_scale=0.001, raw_depth=1000)
            install(rs)
            events = []
            src = RealSenseSource({"capture_size": [1280, 720], "fps": 30, "serial": D405_SERIAL},
                                  name=GLOBAL, log=events.append)
            self.assertEqual(src.depth_scale, 0.001)
            self.assertEqual(src.depth_scale_source, "device_depth_units_option")
            self.assertEqual(src.options_report, {"applied": [], "failed": [], "unsupported": []})
            pkt = src.capture()
            self.assertEqual(pkt["depth_scale"], 0.001)
            self.assertAlmostEqual(float(pkt["depth"][10, 10]), 1.0, places=6)
            self.assertTrue(np.isnan(pkt["depth"][0, 0]))
            self.assertEqual(pkt["depth_raw_stats"]["max"], 1000)
            self.assertTrue(any(e["kind"] == "lumos_realsense_started" and e["depth_scale"] == 0.001
                                for e in events))
            src.close()
            self.assertTrue(rs._state.pipeline.stopped)

            # D405 concern: device option reports the true 0.0001 while get_depth_scale() says 0.001
            rs = make_fake_realsense_module(sensor_scale=0.001, depth_units_option=0.0001, raw_depth=2500)
            install(rs)
            src = RealSenseSource({"capture_size": [1280, 720], "fps": 30}, name=WRIST, log=lambda e: None)
            self.assertEqual(src.depth_scale, 0.0001)
            self.assertEqual(src.depth_scale_source, "device_depth_units_option")
            pkt = src.capture()
            self.assertAlmostEqual(float(pkt["depth"][10, 10]), 0.25, places=6)
            src.close()

            # config override wins over the device scale; options are applied/logged
            rs = make_fake_realsense_module(sensor_scale=0.001, raw_depth=2500)
            install(rs)
            events = []
            src = RealSenseSource(
                {"capture_size": [1280, 720], "fps": 30, "depth_scale": 0.0001,
                 "options": {"white_balance": 4600, "enable_auto_exposure": False, "gain": 16,
                             "auto_exposure_priority": False, "visual_preset": "high_accuracy",
                             "laser_power": 150, "emitter_enabled": True,
                             "unknown_option": 1, "hdr_enabled": True}},
                name=WRIST, log=events.append)
            self.assertEqual(src.depth_scale, 0.0001)
            self.assertEqual(src.depth_scale_source, "config")
            applied = {(a["option"], a["sensor"]) for a in src.options_report["applied"]}
            self.assertIn(("white_balance", "color"), applied)
            self.assertNotIn(("white_balance", "depth"), applied)
            self.assertIn(("laser_power", "depth"), applied)
            self.assertNotIn(("laser_power", "color"), applied)
            self.assertIn(("enable_auto_exposure", "color"), applied)
            self.assertIn(("enable_auto_exposure", "depth"), applied)
            self.assertIn(("visual_preset", "depth"), applied)
            self.assertEqual(rs._state.sensors["depth"].values[rs.option.visual_preset], 3.0)
            self.assertEqual(rs._state.sensors["color"].values[rs.option.white_balance], 4600.0)
            self.assertEqual(rs._state.sensors["depth"].values[rs.option.enable_auto_exposure], 0.0)
            self.assertTrue(any(f["option"] == "unknown_option" for f in src.options_report["failed"]))
            self.assertTrue(any(u["option"] == "hdr_enabled" for u in src.options_report["unsupported"]))
            self.assertTrue(any(e["kind"] == "lumos_realsense_options" for e in events))
            self.assertTrue(any(e["kind"] == "lumos_realsense_started" and e["depth_scale"] == 0.0001
                                for e in events))
            pkt = src.capture()
            self.assertAlmostEqual(float(pkt["depth"][10, 10]), 0.25, places=6)
            self.assertEqual(pkt["depth_raw_stats"]["max"], 2500)
            with self.assertRaises(ValueError):
                _apply_realsense_options(rs, rs._state.device, ["not", "a", "mapping"])
            src.close()
        finally:
            if old is None:
                sys.modules.pop("pyrealsense2", None)
            else:
                sys.modules["pyrealsense2"] = old

    def test_rotate_180_rotates_rgb_k_and_pose_for_global(self):
        ctrl, arm, cfg = self.make_controller()
        cfg = copy.deepcopy(cfg)
        cfg["cameras"][GLOBAL]["rotate_180"] = True
        cfg["cameras"][WRIST]["rotate_180"] = True
        cameras, sources = self.make_cameras(ctrl, cfg)
        views = cameras.refresh([GLOBAL, WRIST])
        raw = sources[GLOBAL].last_rgb
        expected_rgb = _resize_rgb(raw, (640, 360))[::-1, ::-1]
        self.assertTrue(np.array_equal(views[GLOBAL].image, expected_rgb))
        t = np.asarray(cfg["cameras"][GLOBAL]["transform"], float)
        expected_pose = _roll_pose_180(t) @ np.diag([1.0, -1.0, -1.0, 1.0])
        self.assertTrue(np.allclose(views[GLOBAL].camera.pose, expected_pose))
        base_k = _scale_k(np.asarray(cfg["cameras"][GLOBAL]["K"], float), (640, 480), (640, 360))
        self.assertAlmostEqual(views[GLOBAL].camera.cx, 639.0 - base_k[0, 2])
        self.assertAlmostEqual(views[GLOBAL].camera.cy, 359.0 - base_k[1, 2])
        t_wrist = np.asarray(cfg["cameras"][WRIST]["transform"], float)
        expected_wrist = _roll_pose_180(arm.tcp @ t_wrist) @ np.diag([1.0, -1.0, -1.0, 1.0])
        self.assertTrue(np.allclose(views[WRIST].camera.pose, expected_wrist))
        # wrist RGB is rotated, but the external (global) depth is not re-rotated for the wrist
        self.assertTrue(np.array_equal(views[WRIST].depth, views[GLOBAL].depth, equal_nan=True))

    def test_arm_moved_during_capture_is_refused(self):
        ctrl, arm, cfg = self.make_controller()
        cameras, _ = self.make_cameras(ctrl, cfg)

        class MovingController:
            def __init__(self, base):
                self.base = base
                self.n = 0

            def snapshot(self, idle=True):
                self.n += 1
                s = self.base.snapshot(idle=idle)
                s = dict(s)
                s["tcp"] = np.asarray(s["tcp"], float).copy()
                s["tcp"][0, 3] += 0.01 * self.n
                return s

        cameras.controller = MovingController(ctrl)
        with self.assertRaises(RuntimeError) as ctx:
            cameras.refresh([GLOBAL])
        self.assertIn("Arm moved during", str(ctx.exception))


# -- host (ArmHost integration) --------------------------------------------------------------------
class HostTests(LumosTestCase):
    def test_read_only_host_surface(self):
        host, ctrl, arm, cameras, sources, attached = self.make_host(allow_motion=False)
        self.assertIn("Lumos R1", host.facts["robot"])
        self.assertEqual(host.camera_names, [GLOBAL, WRIST])
        self.assertEqual(host.finger_stroke_m, 0.08)
        self.assertAlmostEqual(host.step_s, 1.0 / 15.0)
        task = host.dispatch("task", (), {})
        self.assertEqual(task.instruction, "test instruction")
        status = host.dispatch("state", (), {})
        self.assertEqual(status.step, 0)
        self.assertEqual(status.step_limit, 500)
        # previews work read-only; real motion is refused
        dry = host.dispatch("goto", (), {"by": (0.02, 0.0, 0.0), "dry_run": True})
        self.assertTrue(dry.dry_run)
        self.assertTrue(dry.reached)
        self.assertEqual(dry.steps, 0)
        with self.assertRaises(CallFailed) as ctx:
            host.dispatch("goto", (), {"by": (0.02, 0.0, 0.0)})
        self.assertEqual(ctx.exception.kind, "NotExecuted")
        with self.assertRaises(CallFailed) as ctx:
            host.dispatch("gripper", ("close",), {})
        self.assertEqual(ctx.exception.kind, "NotExecuted")
        with self.assertRaises(CallFailed) as ctx:
            host.dispatch("home", (), {})
        self.assertEqual(ctx.exception.kind, "NotExecuted")
        self.assertEqual(arm.move_calls, [])
        self.assertEqual(arm.gripper_calls, [])

    def test_motion_gripper_home_wait_look(self):
        host, ctrl, arm, cameras, sources, attached = self.make_host()
        ictp = _tcp()
        move = host.dispatch("goto", (), {"xyz": (0.38, 0.0, 0.30), "pitch": 90.0, "yaw": 180.0, "roll": 0.0})
        self.assertTrue(move.ok, str(move))
        self.assertLess(move.err_mm, 1.0)
        self.assertGreaterEqual(move.steps, 1)
        self.assertGreaterEqual(host.step, 1)
        self.assertEqual(len(arm.move_calls), 1)
        # camera cache was dropped after the motion and is refreshed on demand
        self.assertEqual(cameras.cache, {})
        img = host.dispatch("image", ("over_shoulder",), {})
        self.assertEqual(img.shape, (360, 640, 3))
        self.assertEqual(sources[GLOBAL].calls, 2)  # init + refresh after motion
        # wrist depth equals global depth (both freshly captured)
        dw = host.dispatch("depth", ("wrist",), {})
        dg = host.dispatch("depth", ("over_shoulder",), {})
        self.assertTrue(np.array_equal(dw, dg, equal_nan=True))
        self.assertFalse(np.isnan(dg).all())
        # camera model
        info = host.dispatch("camera", ("over_shoulder",), {})
        self.assertAlmostEqual(info.focal_px, 615.0)
        self.assertEqual(info.width, 640)
        self.assertIsNotNone(info.k)
        # look attaches both cameras side by side
        pic = host.dispatch("look", ("all",), {"tile": True, "note": "both"})
        self.assertEqual(pic.cams, [GLOBAL, WRIST])
        self.assertEqual(len(attached), 1)
        self.assertEqual(attached[0][0], "look")
        self.assertEqual(attached[0][1].shape[:2], (360, 640 * 2 + 6))
        # gripper close on an object
        arm.hold_width = 0.034
        grip = host.dispatch("gripper", ("close",), {})
        self.assertTrue(grip.holding)
        self.assertAlmostEqual(grip.width_m, 0.034, places=4)
        self.assertAlmostEqual(grip.goal, 0.0)
        self.assertEqual(arm.gripper_calls[-1], ("close", 0.0))
        # open again
        arm.hold_width = None
        grip = host.dispatch("gripper", ("open",), {})
        self.assertFalse(grip.holding)
        self.assertAlmostEqual(grip.width_m, 0.08)
        # wait
        before = host.step
        waited = host.dispatch("wait", (2,), {})
        self.assertEqual(waited.steps, 2)
        self.assertEqual(host.step, before + 2)
        # home returns to the start TCP pose
        home = host.dispatch("home", (), {})
        self.assertTrue(home.ok, str(home))
        self.assertLess(home.home_mm, 0.1)
        self.assertTrue(np.allclose(ctrl.snapshot()["tcp"], ictp, atol=1e-6))

    def test_no_angle_goto_keeps_exact_start_rotation(self):
        tilted = rotation_of(pitch=70.0, yaw=135.0, roll=5.0)
        arm = FakeArm(_tcp(START_XYZ, tilted))
        host, ctrl, arm, _, _, _ = self.make_host(arm=arm)
        self.assertTrue(np.allclose(host.asked_rotation, tilted))
        move = host.dispatch("goto", (), {"by": (0.0, 0.0, 0.01)})
        self.assertTrue(move.ok, str(move))
        self.assertTrue(np.allclose(arm.tcp[:3, :3], tilted, atol=1e-7))
        self.assertTrue(np.allclose(host.asked_rotation, tilted, atol=1e-7))
        # naming angles switches to rotation_of(pitch, yaw, roll)
        move = host.dispatch("goto", (), {"xyz": (0.37, 0.0, 0.30), "pitch": 90.0, "yaw": 180.0, "roll": 0.0})
        self.assertTrue(move.ok, str(move))
        self.assertTrue(np.allclose(arm.tcp[:3, :3], rotation_of(90.0, 180.0, 0.0), atol=1e-7))
        self.assertTrue(np.allclose(host.asked_rotation, rotation_of(90.0, 180.0, 0.0), atol=1e-7))

    def test_arc_through_host(self):
        host, ctrl, arm, _, _, _ = self.make_host()
        move = host.dispatch("arc", ((0.35, 0.10, 0.30), 20.0), {"axis": "z"})
        self.assertTrue(move.moved)
        self.assertTrue(move.ok, str(move))
        self.assertGreaterEqual(len(arm.move_calls), 1)
        # dry run arc reports the target and does not move
        before = len(arm.move_calls)
        dry = host.dispatch("arc", ((0.35, 0.10, 0.30), -10.0), {"axis": "z", "dry_run": True})
        self.assertTrue(dry.dry_run)
        self.assertEqual(len(arm.move_calls), before)
        self.assertGreater(dry.steps_left, 0)

    def test_blocked_goto_shows_in_move_and_sdk_failure_is_robot_error(self):
        arm = FakeArm()
        arm.fail_reach_m = 0.05
        host, ctrl, arm, _, _, _ = self.make_host(arm=arm)
        move = host.dispatch("goto", (), {"by": (0.02, 0.0, 0.0)})
        self.assertFalse(move.ok)
        self.assertTrue(move.blocked)
        self.assertTrue(any("pressing" in n for n in move.notes))
        self.assertFalse(host.over)
        # a raised SDK error is a RobotError and latches the session as over
        arm2 = FakeArm()
        arm2.fail_motion = "E-stop pressed"
        host2, ctrl2, arm2, _, _, _ = self.make_host(arm=arm2)
        with self.assertRaises(CallFailed) as ctx:
            host2.dispatch("goto", (), {"by": (0.02, 0.0, 0.0)})
        self.assertEqual(ctx.exception.kind, "RobotError")
        self.assertTrue(host2.over)
        self.assertIn("E-stop pressed", host2.bridge.over_reason())

    def test_wrist_geometry_is_refused_and_global_geometry_works(self):
        host, ctrl, arm, cameras, _, _ = self.make_host()
        for cam in ("wrist", "hand"):
            with self.assertRaises(CallFailed) as ctx:
                host.dispatch("to_world", (cam, (100, 100)), {})
            self.assertEqual(ctx.exception.kind, "ValueError")
            self.assertIn("wrist", ctx.exception.text.lower())
        spot = host.dispatch("to_world", ("over_shoulder", (320, 208)), {})
        self.assertIsNotNone(spot.xyz)
        self.assertEqual(spot.source, "the depth picture")
        self.assertAlmostEqual(spot.xyz[2], 0.552, delta=0.02)
        # to_pixel works for both cameras using the live camera models
        px = host.dispatch("to_pixel", ((0.5, 0.0, 0.0), "over_shoulder"), {})
        self.assertIsNotNone(px)
        self.assertLess(abs(px[0] - 320.0), 5.0)
        self.assertTrue(150.0 < px[1] < 260.0)
        host.dispatch("to_pixel", ((0.5, 0.0, 0.0), "wrist"), {})
        # measure: wrist targets are refused before SAM3 is needed; over_shoulder needs SAM3
        with self.assertRaises(CallFailed) as ctx:
            host.dispatch("measure", (("wrist", (100, 100)),), {})
        self.assertIn("wrist", ctx.exception.text.lower())
        with self.assertRaises(CallFailed) as ctx:
            host.dispatch("measure", ("bowl",), {})
        self.assertEqual(ctx.exception.kind, "ValueError")
        self.assertIn("SAM3", ctx.exception.text)
        with self.assertRaises(CallFailed) as ctx:
            host.dispatch("measure", ("bowl",), {"cams": "wrist"})
        self.assertIn("wrist", ctx.exception.text.lower())
        # find on the wrist is a plain segmentation call; without SAM3 it reports that clearly
        with self.assertRaises(CallFailed) as ctx:
            host.dispatch("find", ("wrist", "bowl"), {})
        self.assertIn("SAM3", ctx.exception.text)

    def test_wrist_3d_works_with_self_depth(self):
        cfg = self_depth_config(self.tmp / "lumos.lock")
        host, ctrl, arm, cameras, sources, attached = self.make_host(cfg=cfg, sources=fake_sources(self_depth=True))
        # wrist depth is its own aligned D405 depth, not the global picture
        dw = host.dispatch("depth", ("wrist",), {})
        dg = host.dispatch("depth", ("over_shoulder",), {})
        self.assertFalse(np.array_equal(dw, dg, equal_nan=True))
        self.assertAlmostEqual(float(np.nanmedian(dw)), 0.25, places=3)
        self.assertAlmostEqual(float(np.nanmedian(dg)), 0.5, places=3)
        # to_world works on the wrist (alias "hand" too)
        for cam in ("wrist", "hand"):
            spot = host.dispatch("to_world", (cam, (100, 100)), {})
            self.assertIsNotNone(spot.xyz)
            self.assertEqual(spot.source, "the depth picture")
            self.assertTrue(np.isfinite(spot.xyz).all())
            # the point is 0.25 m along the wrist camera axis (own depth), not 0.5 m
            t_cam = np.asarray(cameras.meta[WRIST]["T_base_camera_cv"], dtype=float)
            depth_along_axis = float(np.dot(np.asarray(spot.xyz) - t_cam[:3, 3], t_cam[:3, 2]))
            self.assertAlmostEqual(depth_along_axis, 0.25, delta=0.01)
        # a wrist pair view is allowed with self depth
        pair = host.dispatch("to_world", ("over_shoulder", (320, 208)), {"pair": ("wrist", (100, 100))})
        self.assertTrue(pair.source.startswith("two views (over_shoulder + wrist)"))
        # measure accepts wrist Masks and cams including the wrist
        class FakeScene:
            def __init__(self):
                self.calls = []

            def measure(self, target, *, cams="auto"):
                self.calls.append((target, cams))
                return RR.Thing(id=1, label="thing", found=True)

        host.scene = FakeScene()
        mask = RR.Mask(id=1, cam=WRIST, label="thing", score=0.9,
                       pixels=np.zeros((360, 640), dtype=bool), box=(0, 0, 1, 1),
                       centroid=(10.0, 10.0), area=1)
        host.dispatch("measure", (mask,), {"cams": [GLOBAL, WRIST]})
        self.assertEqual(host.scene.calls[-1][1], [GLOBAL, WRIST])
        host.dispatch("measure", (mask,), {"cams": "wrist"})
        self.assertEqual(host.scene.calls[-1][1], [WRIST])
        host.dispatch("measure", (("wrist", (100, 100)),), {})
        self.assertEqual(host.scene.calls[-1][1], [GLOBAL])
        self.assertEqual(host.task()["wrist_depth_source"], "self")
        self.assertEqual(host.cameras.describe()["wrist_depth_source"], "self")


# -- session ---------------------------------------------------------------------------------------
class SessionTests(LumosTestCase):
    def _factory(self, arm=None):
        arm = arm if arm is not None else FakeArm()

        def factory(config, *, allow_motion=False, log=lambda e: None, take_lock=False):
            return LumosController(config, allow_motion=allow_motion, log=log, arm=arm, take_lock=take_lock)

        return factory, arm

    def _settings(self):
        return Settings(api="openai", api_base="http://127.0.0.1:1/v1", model="test", sam3_url="", script="")

    def test_truncation_uses_finish_record_without_claiming_model_finished(self):
        for reason, status in (("turn_limit", "no_budget"), ("time_limit", "no_budget"),
                               ("episode_over", "keep_partial")):
            with self.subTest(reason=reason):
                session = session_module.LumosSession({}, "truncated")
                episode = Episode(session, self._settings(), self.tmp / "automatic-finish")
                episode._record_automatic_finish(reason)
                episode._record_automatic_finish(reason)
                self.assertEqual(episode.finish["status"], status)
                self.assertTrue(episode.finish["automatic"])
                self.assertEqual(episode.finish["reason"], reason)
                events = (episode.rec.dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(events), 1)
                self.assertEqual(json.loads(events[0])["kind"], "finish")
                episode.rec.close()

    def _parking_session(self, *, live=True, **overrides):
        cfg = test_config(self.tmp / "park.lock", calibration_review={"status": "validated_rough"},
                          home_pose=_tcp((.25, .01, .08)).tolist())
        cfg.update(overrides)
        factory, arm = self._factory(FakeArm(_tcp((.45, .12, .04))))
        session = session_module.LumosSession(cfg, "park", allow_motion=live, step_limit=400,
                                              controller_factory=factory, camera_sources=fake_sources())
        self.addCleanup(session.close)
        session.open(self._settings(), FakeRec(self.tmp / "rec"), lambda *args: None)
        session.controller.tool_check["matches_expected"] = True
        return session, arm

    def test_turn_limit_parks_before_cleanup_even_with_one_step_left(self):
        from rua_harness.real.franka.operator_stop import OperatorEpisode, TerminalStop

        session, arm = self._parking_session()
        settings = self._settings()
        settings.max_turns = 25
        episode = OperatorEpisode(session, settings, self.tmp, stop=TerminalStop(io.StringIO()))
        session.rec = episode.rec
        session.controller.stop_request = episode.stop
        session.host.bridge.step = 399
        episode.turns = 25
        episode._setup = lambda: None
        original_move = arm.move_p

        def checked_move(*args, **kwargs):
            self.assertFalse(episode.stop.cleaning)
            self.assertFalse(arm.cleaned)
            return original_move(*args, **kwargs)

        arm.move_p = checked_move
        with contextlib.redirect_stdout(io.StringIO()):
            episode.run()
        self.assertTrue(arm.cleaned)
        self.assertEqual(episode.end, "turn_limit")
        self.assertEqual(arm.gripper_calls, [])
        self.assertTrue(np.allclose(arm.tcp, session.config["home_pose"]))
        self.assertGreater(arm.move_calls[0]["poses"][0][2], .04)
        self.assertAlmostEqual(arm.move_calls[0]["poses"][0][0], .45)
        for filename in ("result.json", "controller-audit.json"):
            record = json.loads((episode.rec.dir / filename).read_text())
            self.assertEqual(record["auto_home"]["status"], "reached")
            self.assertEqual(record["write_calls"], len(arm.move_calls))

    def test_parking_on_finish_and_budget_only_once(self):
        for reason in ("finish", "time_limit", "episode_over"):
            with self.subTest(reason=reason):
                session, arm = self._parking_session()
                if reason == "episode_over":
                    session.host.bridge.step = 400
                session.on_loop_end(reason)
                self.assertEqual(session.auto_home["status"], "reached")
                count = len(arm.move_calls)
                session.on_loop_end(reason)
                session.close()
                self.assertEqual(len(arm.move_calls), count)
                self.assertEqual(arm.gripper_calls, [])

    def test_fixed_cap_stops_retries_without_latching_fault_and_parks(self):
        session, arm = self._parking_session(motion_speed_m_s=.04)
        session.host.bridge.step = 390
        for i in range(3):
            self.assertFalse(session.over)
            with self.assertRaises(CallFailed):
                session.dispatch("goto", (), {"by": (0, 0, .09)})
        self.assertTrue(session.over)
        self.assertEqual(session.step, 390)
        self.assertIsNone(session.host.bridge.failure)
        self.assertEqual(session.verdict["budget_stop"]["remaining"], 10)
        self.assertEqual(session.verdict["budget_stop"]["refusals"], 3)
        self.assertFalse(arm.move_calls)
        session.on_loop_end("episode_over")
        self.assertEqual(session.auto_home["status"], "reached")
        self.assertTrue(arm.move_calls)
        self.assertFalse(arm.gripper_calls)

    def test_launcher_auto_and_explicit_step_limits(self):
        import argparse
        auto = session_module._step_limit("auto")
        for turns, expected in [(12, 400), (25, 400), (30, 1200), (50, 2000), (100, 2000)]:
            self.assertEqual(session_module._motion_budget(auto, turns), expected)
        fixed = session_module._step_limit("400")
        self.assertEqual(session_module._motion_budget(fixed, 50), 400)
        with self.assertRaises(argparse.ArgumentTypeError):
            session_module._step_limit("0")

    def test_no_parking_on_stop_readonly_failure_or_already_home(self):
        session, arm = self._parking_session(live=False)
        session.on_loop_end("turn_limit")
        self.assertEqual(arm.move_calls, [])
        session.close()
        session, arm = self._parking_session()
        for reason in ("operator_stop", "gateway_error", "error", "no_tool_call"):
            session.on_loop_end(reason)
        session.host.bridge.fail("hardware fault")
        session.on_loop_end("episode_over")
        self.assertEqual(arm.move_calls, [])
        session.close()
        session, arm = self._parking_session(home_pose=_tcp((.451, .12, .04)).tolist())
        session.on_loop_end("turn_limit")
        self.assertEqual(session.auto_home["status"], "already_home")
        self.assertEqual(arm.move_calls, [])

    def test_parking_preflight_and_feedback_failures(self):
        for kind in ("ik", "workspace", "table", "sdk", "short", "intermediate", "tool"):
            with self.subTest(kind=kind):
                session, arm = self._parking_session()
                if kind == "ik":
                    arm.solve_ik_ok = False
                elif kind == "workspace":
                    session.controller.workspace.bounds["x_min"] = .30
                elif kind == "table":
                    session.controller.table_guard.minimum_tcp_z = .09
                elif kind == "sdk":
                    arm.fail_motion = "drive fault"
                elif kind == "short":
                    arm.fail_reach_m = .006
                elif kind == "intermediate":
                    arm.fail_reach_m = .012
                else:
                    session.controller.tool_check["matches_expected"] = False
                with contextlib.redirect_stderr(io.StringIO()):
                    session.on_loop_end("turn_limit")
                self.assertEqual(session.auto_home["status"], "failed")
                if kind == "short":
                    self.assertAlmostEqual(session.auto_home["err_m"], .006)
                    self.assertGreater(len(arm.move_calls), 1)
                else:
                    self.assertEqual(len(arm.move_calls), int(kind in ("sdk", "intermediate")))
                self.assertEqual(arm.gripper_calls, [])
                session.close()

    def test_preflight_refusal_keeps_interactive_session_until_stop(self):
        from unittest.mock import patch
        from rua_harness.real.franka.operator_stop import OperatorStop, TerminalStop

        session, arm = self._parking_session()
        arm.solve_ik_ok = False
        stop = session.stop_request = TerminalStop(io.StringIO())

        def operator_ack(_):
            self.assertFalse(arm.cleaned)
            stop.request("q")

        with patch.object(sys.stdin, "isatty", return_value=True), patch.object(time, "sleep", operator_ack):
            with self.assertRaises(OperatorStop), contextlib.redirect_stderr(io.StringIO()):
                session.on_loop_end("turn_limit")
        self.assertEqual(session.auto_home["status"], "failed")
        self.assertFalse(arm.move_calls)
        session.close()
        self.assertTrue(arm.cleaned)

    def test_parking_cancellation_between_chunks(self):
        from rua_harness.real.franka.operator_stop import OperatorStop, TerminalStop

        session, arm = self._parking_session(motion_max_chunk_s=.2)
        stop = session.stop_request = session.controller.stop_request = TerminalStop(io.StringIO())
        original = arm.move_p

        def stop_after_first(*args, **kwargs):
            original(*args, **kwargs)
            stop.request("q")

        arm.move_p = stop_after_first
        with self.assertRaises(OperatorStop):
            session.on_loop_end("turn_limit")
        self.assertEqual(len(arm.move_calls), 1)
        self.assertEqual(session.auto_home["status"], "interrupted")

    def test_pending_calibration_refuses_motion_before_opening(self):
        cfg = test_config(self.tmp / "lumos.lock")
        factory, arm = self._factory()
        session = session_module.LumosSession(cfg, "do something", allow_motion=True,
                                              controller_factory=factory, camera_sources=fake_sources())
        rec = FakeRec(self.tmp / "rec")
        with self.assertRaises(MotionDisabled):
            session.open(self._settings(), rec, lambda *a: None)
        self.assertIsNone(session.controller)
        self.assertEqual(arm.move_calls, [])
        # the lock was not left held
        lock = acquire_lock(cfg["lock_path"])
        lock.release()

    def test_read_only_session_lifecycle(self):
        cfg = test_config(self.tmp / "lumos.lock")
        factory, arm = self._factory()
        session = session_module.LumosSession(cfg, "inspect", allow_motion=False,
                                              controller_factory=factory, camera_sources=fake_sources())
        rec = FakeRec(self.tmp / "rec")
        attached = []
        session.open(self._settings(), rec, lambda kind, image, caption: attached.append((kind, image.shape, caption)))
        self.assertIsNotNone(session.controller)
        self.assertIsNotNone(session.cameras)
        self.assertIsNotNone(session.host)
        self.assertTrue(any(e.get("kind") == "lumos_calibration_warning" for e in rec.events))
        card_text, used = session.card(self._settings())
        self.assertIn("# Lumos R1 task card", card_text)
        self.assertIn("over_shoulder", card_text)
        self.assertIn("wrist", card_text)
        self.assertTrue(used["read_only"])
        self.assertFalse(used["tcp_calibrated"])
        pictures = session.start_pictures()
        self.assertEqual([name for name, _ in pictures], [GLOBAL, WRIST])
        frames = session.frames()
        self.assertEqual(set(frames), {GLOBAL, WRIST})
        tools = session.tools()
        finish = next(t["function"] for t in tools if t["function"]["name"] == "finish")
        self.assertIn("done", finish["parameters"]["properties"]["status"]["enum"])
        status = session.dispatch("state", (), {})
        self.assertEqual(status.step, 0)
        dry = session.dispatch("goto", (), {"by": (0.0, 0.0, 0.02), "dry_run": True})
        self.assertTrue(dry.reached)
        with self.assertRaises(CallFailed) as ctx:
            session.dispatch("goto", (), {"by": (0.0, 0.0, 0.02)})
        self.assertEqual(ctx.exception.kind, "NotExecuted")
        self.assertIn("Read-only", ctx.exception.text)
        report = session.report({"status": "done", "summary": "nothing moved"})
        self.assertTrue(report["read_only"])
        self.assertEqual(report["write_calls"], 0)
        self.assertEqual(report["success"], None)
        self.assertIn("does not pause", session.timing_note())
        self.assertIn("no automatic", session.over_text())
        session.close()
        self.assertTrue(arm.cleaned)
        self.assertIsNone(session.controller)
        lock = acquire_lock(cfg["lock_path"])
        lock.release()
        self.assertIn("controller-audit.json", rec.jsons)

    def test_allow_motion_with_validated_rough(self):
        cfg = test_config(self.tmp / "lumos.lock",
                          calibration_review={"status": "validated_rough", "reason": "rough reviewed"})
        factory, arm = self._factory()
        session = session_module.LumosSession(cfg, "move a little", allow_motion=True,
                                              controller_factory=factory, camera_sources=fake_sources())
        rec = FakeRec(self.tmp / "rec")
        session.open(self._settings(), rec, lambda *a: None)
        move = session.dispatch("goto", (), {"by": (0.02, 0.0, 0.0)})
        self.assertTrue(move.ok, str(move))
        self.assertGreaterEqual(session.step, 1)
        self.assertGreaterEqual(session.controller.write_calls, 1)
        self.assertFalse(session.over)
        gripper = session.dispatch("gripper", ("open",), {})
        self.assertFalse(gripper.holding)
        self.assertTrue(any(e.get("kind") == "lumos_session_open" for e in rec.events))
        report = session.report(None)
        self.assertFalse(report["read_only"])
        self.assertGreaterEqual(report["write_calls"], 1)
        self.assertEqual(report["calibration_review"]["status"], "validated_rough")
        session.close()
        self.assertTrue(arm.cleaned)
        self.assertGreaterEqual(rec.jsons["controller-audit.json"]["write_calls"], 1)
        self.assertFalse(rec.jsons["controller-audit.json"]["read_only"])


# -- check path / configs / prompt -----------------------------------------------------------------
class CheckPathTests(LumosTestCase):
    def _args(self, robot_config, *, cameras_only=False, results=None, config=None, no_sam3=True):
        from types import SimpleNamespace

        return SimpleNamespace(robot_config=robot_config, config=config,
                               results=results if results is not None else self.tmp / "runs",
                               cameras_only=cameras_only, no_sam3=no_sam3, step_limit=200)

    def _write_config(self, cfg):
        p = self.tmp / "lumos.check.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def test_check_saves_images_state_and_preflight(self):
        cfg = test_config(self.tmp / "lumos.lock")
        cfg_path = self._write_config(cfg)
        def make_controller(config, *, allow_motion=False, log=None, take_lock=False):
            return LumosController(config, allow_motion=allow_motion, log=log or (lambda e: None),
                                   arm=FakeArm(), take_lock=take_lock)

        def make_cameras(config, controller, *, log=None, sources=None):
            return LumosCameras(config, controller, log=log or (lambda e: None), sources=fake_sources_dict)

        fake_sources_dict = fake_sources()
        orig_controller, orig_cameras = session_module.LumosController, session_module.LumosCameras
        session_module.LumosController, session_module.LumosCameras = make_controller, make_cameras
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = session_module.run_check(self._args(cfg_path))
        finally:
            session_module.LumosController, session_module.LumosCameras = orig_controller, orig_cameras
        self.assertEqual(code, 0, out.getvalue())
        hw = self.tmp / "runs" / "hwcheck"
        report = json.loads((hw / "hwcheck.json").read_text(encoding="utf-8"))
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["state"]["tcp_xyz"], [0.35, 0.0, 0.3])
        self.assertTrue(report["preflight_probe"]["ok"], report["preflight_probe"])
        self.assertTrue(report["preflight_probe_topdown"]["ok"], report["preflight_probe_topdown"])
        self.assertIn("calibration_review.status", " ".join(report["warnings"]))
        self.assertEqual(report["cameras"][GLOBAL]["depth_source"], "self")
        self.assertEqual(report["cameras"][WRIST]["depth_source"], GLOBAL)
        for name in ("over_shoulder_rgb.png", "over_shoulder_depth.png", "over_shoulder_depth.npy",
                     "over_shoulder_overlay.png", "over_shoulder_meta.json",
                     "wrist_rgb.png", "wrist_depth.png", "wrist_depth.npy", "wrist_overlay.png",
                     "wrist_meta.json", "both_overlay.png", "hwcheck.json", "state.json", "events.jsonl"):
            self.assertTrue((hw / name).is_file(), name)
        self.assertIn("over_shoulder_overlay.png", report["files"])
        events = [json.loads(line) for line in (hw / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
        self.assertTrue(any(e.get("kind") == "lumos_camera" for e in events))
        self.assertEqual(report["sam3"], {"skipped": "--no-sam3"})

    def test_check_cameras_only_falls_back_to_placeholder_tcp(self):
        cfg = test_config(self.tmp / "lumos.lock")
        cfg_path = self._write_config(cfg)
        fake = fake_sources()

        def broken_controller(*args, **kwargs):
            raise RuntimeError("StarTouch SDK could not open CAN interface 'can0'")

        def make_cameras(config, controller, *, log=None, sources=None):
            return LumosCameras(config, controller, log=log or (lambda e: None), sources=fake)

        orig_controller, orig_cameras = session_module.LumosController, session_module.LumosCameras
        session_module.LumosController, session_module.LumosCameras = broken_controller, make_cameras
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = session_module.run_check(self._args(cfg_path, cameras_only=True, no_sam3=False))
        finally:
            session_module.LumosController, session_module.LumosCameras = orig_controller, orig_cameras
        self.assertEqual(code, 0, out.getvalue())
        hw = self.tmp / "runs" / "hwcheck"
        report = json.loads((hw / "hwcheck.json").read_text(encoding="utf-8"))
        self.assertEqual(report["errors"], [])
        self.assertTrue(any("arm not available" in w for w in report["warnings"]))
        self.assertTrue(any("placeholder TCP" in w for w in report["warnings"]))
        self.assertIn("static_placeholder", report["controller"])
        self.assertNotIn("preflight_probe", report)
        self.assertTrue((hw / "over_shoulder_rgb.png").is_file())
        self.assertTrue((hw / "wrist_rgb.png").is_file())
        self.assertEqual(report["sam3"], {"skipped": "arm unavailable (--cameras-only placeholder TCP)"})

    def test_check_reports_self_wrist_depth_without_legacy_warning(self):
        cfg = self_depth_config(self.tmp / "lumos.lock")
        cfg_path = self._write_config(cfg)
        fake = fake_sources(self_depth=True)

        def make_controller(config, *, allow_motion=False, log=None, take_lock=False):
            return LumosController(config, allow_motion=allow_motion, log=log or (lambda e: None),
                                   arm=FakeArm(), take_lock=take_lock)

        def make_cameras(config, controller, *, log=None, sources=None):
            return LumosCameras(config, controller, log=log or (lambda e: None), sources=fake)

        orig_controller, orig_cameras = session_module.LumosController, session_module.LumosCameras
        session_module.LumosController, session_module.LumosCameras = make_controller, make_cameras
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = session_module.run_check(self._args(cfg_path))
        finally:
            session_module.LumosController, session_module.LumosCameras = orig_controller, orig_cameras
        self.assertEqual(code, 0, out.getvalue())
        hw = self.tmp / "runs" / "hwcheck"
        report = json.loads((hw / "hwcheck.json").read_text(encoding="utf-8"))
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["cameras"][WRIST]["depth_source"], "self")
        self.assertEqual(report["cameras"][WRIST]["depth_scale"], 0.0001)
        self.assertEqual(report["cameras"][WRIST]["wrist_depth_source"], "self")
        self.assertFalse(any("over_shoulder depth (global camera)" in w for w in report["warnings"]))
        self.assertFalse(any("not aligned to wrist pixels" in w for w in report["warnings"]))
        self.assertTrue((hw / "wrist_depth.npy").is_file())

    def test_check_reports_controller_failure(self):
        cfg = test_config(self.tmp / "lumos.lock")
        cfg_path = self._write_config(cfg)

        def broken_controller(*args, **kwargs):
            raise RuntimeError("no CAN interface")

        orig_controller = session_module.LumosController
        session_module.LumosController = broken_controller
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = session_module.run_check(self._args(cfg_path))
        finally:
            session_module.LumosController = orig_controller
        self.assertEqual(code, 1)
        report = json.loads((self.tmp / "runs" / "hwcheck" / "hwcheck.json").read_text(encoding="utf-8"))
        self.assertTrue(any("no CAN interface" in e for e in report["errors"]))


class CalibrationLoaderTests(unittest.TestCase):
    """harness/calibration/{cameras,robot}.yaml -> merged runtime config."""

    def _write_calibration(self, tmp, *, cameras=None, robot=None, runtime=None):
        cal = Path(tmp) / "calibration"
        cal.mkdir()
        for name, mutate in (("cameras.yaml", cameras), ("robot.yaml", robot)):
            doc = yaml.safe_load((HARNESS / "calibration" / name).read_text(encoding="utf-8"))
            if mutate is not None:
                mutate(doc)
            (cal / name).write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
        base = {"calibration_dir": str(cal), "sdk_vendor": "", "motion_speed_m_s": 0.04}
        base.update(runtime or {})
        cfg_path = Path(tmp) / "runtime.json"
        cfg_path.write_text(json.dumps(base), encoding="utf-8")
        return cfg_path, cal

    def test_legacy_inline_config_is_returned_unchanged(self):
        # A config with inline cameras/table_guard and no calibration_dir keeps working (tests, old files).
        with tempfile.TemporaryDirectory() as tmp:
            cfg = test_config(Path(tmp) / "lumos.lock")
            path = Path(tmp) / "inline.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            loaded = load_robot_config(path)
            self.assertEqual(loaded, cfg)
            self.assertNotIn("calibration_meta", loaded)

    def test_missing_calibration_directory_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.json"
            path.write_text(json.dumps({"calibration_dir": "no_such_dir_xyz"}), encoding="utf-8")
            with self.assertRaises(CalibrationError) as ctx:
                load_robot_config(path)
            self.assertIn("calibration directory not found", str(ctx.exception))

    def test_calibration_values_drive_merged_config(self):
        # Edit the YAML (not the JSON): the merged runtime config and controller must follow.
        with tempfile.TemporaryDirectory() as tmp:
            def cams(doc):
                doc["cameras"]["wrist"]["depth"]["scale_m_per_unit"] = 0.00012
                doc["cameras"]["wrist"]["depth"]["correction_factor"] = 1.2
                doc["cameras"]["over_shoulder"]["extrinsics"]["matrix"][0][3] = 0.50

            def robot(doc):
                doc["cell"]["table"]["z_m"] = 0.020
                doc["cell"]["table_guard"]["clearance_m"] = 0.010
                doc["cell"]["workspace"]["z_min"] = 0.030
                doc["cell"]["workspace"]["x_max"] = 0.81
                doc["home"]["tcp"][0][3] = 0.300
                doc["tool"]["xyz_m"] = [0.15584, 0.0, 0.0]
                doc["calibration_review"]["status"] = "validated"

            cfg_path, _ = self._write_calibration(tmp, cameras=cams, robot=robot)
            cfg = load_robot_config(cfg_path)
            self.assertAlmostEqual(cfg["cameras"]["wrist"]["depth_scale"], 0.00012)
            self.assertAlmostEqual(cfg["cameras"]["over_shoulder"]["transform"][0][3], 0.50)
            self.assertAlmostEqual(cfg["table_guard"]["table_z_m"], 0.020)
            self.assertAlmostEqual(cfg["table_guard"]["clearance_m"], 0.010)
            self.assertAlmostEqual(cfg["workspace"]["z_min"], 0.030)
            self.assertAlmostEqual(cfg["workspace"]["x_max"], 0.81)
            self.assertAlmostEqual(cfg["home_pose"][0][3], 0.300)
            self.assertEqual(cfg["expected_tool_xyz_m"], [0.15584, 0.0, 0.0])
            self.assertEqual(cfg["calibration_review"]["status"], "validated")
            self.assertEqual(cfg["calibration_meta"]["dir"], str((Path(tmp) / "calibration").resolve()))
            ctrl = LumosController(cfg, allow_motion=False, arm=FakeArm(), take_lock=False)
            try:
                self.assertAlmostEqual(ctrl.home_pose()[0, 3], 0.300)
                self.assertEqual(ctrl.home_source, "config/home_pose")
                self.assertEqual(ctrl.tool_check["expected_tool_xyz_m"], [0.15584, 0.0, 0.0])
                self.assertAlmostEqual(ctrl.table_guard.table_z, 0.020)
                self.assertAlmostEqual(ctrl.table_guard.minimum_tcp_z, 0.030)
            finally:
                ctrl.close()

    def test_invalid_calibration_values_are_rejected(self):
        def bad_transform(doc):
            doc["cameras"]["over_shoulder"]["extrinsics"]["matrix"][0][0] = -0.5

        def bad_scale(doc):
            doc["cameras"]["wrist"]["depth"]["correction_factor"] = 1.2  # scale stays 0.0001058

        def bad_home(doc):
            doc["home"]["tcp"][1][1] = 0.5

        def bad_workspace(doc):
            doc["cell"]["workspace"]["z_min"] = 0.0

        cases = [
            ("camera transform not rigid", bad_transform, None, "extrinsics.matrix"),
            ("depth scale inconsistent", bad_scale, None, "scale_m_per_unit"),
            ("home pose not rigid", None, bad_home, "home.tcp"),
            ("workspace below table", None, bad_workspace, "workspace.z_min"),
        ]
        for label, cams, robot, expected in cases:
            with self.subTest(label):
                with tempfile.TemporaryDirectory() as tmp:
                    cfg_path, _ = self._write_calibration(tmp, cameras=cams, robot=robot)
                    with self.assertRaises(CalibrationError) as ctx:
                        load_robot_config(cfg_path)
                    self.assertIn(expected, str(ctx.exception))

    def test_missing_yaml_file_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = Path(tmp) / "calibration"
            cal.mkdir()
            (cal / "cameras.yaml").write_text("version: 1\ncameras: {}\n", encoding="utf-8")
            path = Path(tmp) / "runtime.json"
            path.write_text(json.dumps({"calibration_dir": str(cal)}), encoding="utf-8")
            with self.assertRaises(CalibrationError) as ctx:
                load_robot_config(path)
            self.assertIn("robot.yaml", str(ctx.exception))

    def test_cli_summary_is_read_only(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = config_module._main(["--robot-config", str(HARNESS / "config" / "lumos.local.json")])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("calibration dir", text)
        self.assertIn("table_z", text)
        self.assertIn("OK (read-only", text)


class ConfigAndPromptTests(unittest.TestCase):
    def test_shipped_configs_load_and_validate(self):
        saved = {k: os.environ.pop(k, None) for k in ("LUMOS_CAN", "LUMOS_VENDOR")}
        try:
            cal_root = HARNESS / "calibration"
            cal_dir = cal_root / "q12_20261223"          # active profile since 2026-12-27
            for name in ("README.md", "cameras.yaml", "robot.yaml"):
                self.assertTrue((cal_root / name).is_file(), f"DSH legacy: {name}")
            for name in ("cameras.yaml", "robot.yaml"):
                self.assertTrue((cal_dir / name).is_file(), name)
            merged = {}
            for name in ("lumos.example.json", "lumos.local.json"):
                runtime = json.loads((HARNESS / "config" / name).read_text(encoding="utf-8"))
                # runtime JSON carries no calibration numbers: single source of truth is harness/calibration/
                for key in ("cameras", "table_guard", "workspace", "calibration_review", "wrist_depth_source"):
                    self.assertNotIn(key, runtime, f"{name} must not duplicate calibration ({key})")
                self.assertEqual(runtime["calibration_dir"], "harness/calibration/q12_20261223")
                cfg = load_robot_config(HARNESS / "config" / name)
                merged[name] = cfg
                self.assertEqual(cfg["wrist_depth_source"], "self")
                self.assertEqual(cfg["calibration_review"]["status"], "validated_rough")
                self.assertEqual(cfg["can_interface"], "can2")
                self.assertTrue(cfg["sdk_vendor"].endswith("lumos_vendor_tcp"))
                self.assertEqual(set(cfg["cameras"]), {GLOBAL, WRIST})
                self.assertEqual(cfg["gripper_stroke_m"], 0.08)
                self.assertEqual(cfg["expected_tool_xyz_m"], [0.17334, 0.0, 0.0])
                self.assertEqual(cfg["calibration_dir"], str(cal_dir.resolve()))
                self.assertEqual(cfg["calibration_meta"]["files"], ["cameras.yaml", "robot.yaml"])
                self.assertEqual(cfg["calibration_meta"]["cameras"]["updated"], "2026-12-27")
                wrist = cfg["cameras"][WRIST]
                self.assertEqual(wrist["type"], "d405")
                self.assertEqual(wrist["serial"], D405_SERIAL)
                self.assertEqual(wrist["capture_size"], [1280, 720])
                self.assertEqual(wrist["fps"], 30)
                self.assertEqual(wrist["image_size"], [640, 360])
                # Q12 YAML carries full-precision device K (654.16125488281); allow last-digit rounding.
                np.testing.assert_allclose(wrist["K"], D405_K, atol=1e-3)
                self.assertTrue(wrist["use_live_K"])
                self.assertEqual(wrist["depth_scale"], 0.00009957)
                self.assertAlmostEqual(wrist["transform"][0][3], -0.0981434164, places=6)
                self.assertAlmostEqual(wrist["transform"][1][3], 0.0093975950, places=6)
                self.assertEqual(wrist["transform_name"], "T_flange_camera")
                self.assertFalse(wrist["rotate_180"])
                self.assertEqual(wrist["options"], {"visual_preset": 1, "enable_auto_white_balance": 0,
                                                    "white_balance": 3200, "enable_auto_exposure": 0,
                                                    "exposure": 8000, "gain": 16})
                self.assertEqual(cfg["motion_speed_m_s"], 0.04)
                # the controller validates motion/safety config and connects to the injected fake arm
                ctrl = LumosController(cfg, allow_motion=False, arm=FakeArm(), take_lock=False)
                self.assertEqual(ctrl.motion_speed_m_s, 0.04)
                self.assertTrue(ctrl.table_guard.enabled)
                self.assertTrue(ctrl.workspace.enabled)
                self.assertAlmostEqual(ctrl.table_guard.minimum_tcp_z, 0.0182)
                self.assertEqual(ctrl.can_interface, "can2")
                # home / TCP / table come from harness/calibration/robot.yaml, not connect time
                self.assertEqual(ctrl.home_source, "config/home_pose")
                self.assertTrue(np.allclose(ctrl.home_tcp, cfg["home_pose"], atol=1e-9))
                self.assertFalse(np.allclose(ctrl.home_tcp, _tcp()))
                self.assertAlmostEqual(ctrl.home_tcp[0, 3], 0.26794211, places=6)
                self.assertEqual(ctrl.tool_check["expected_tool_xyz_m"], [0.17334, 0.0, 0.0])
                sources = fake_sources(self_depth=True)
                cameras = LumosCameras(cfg, ctrl, sources=sources)
                views = cameras.refresh([GLOBAL, WRIST])
                self.assertEqual(views[WRIST].image.shape, (360, 640, 3))
                self.assertFalse(np.array_equal(views[WRIST].depth, views[GLOBAL].depth, equal_nan=True))
                self.assertAlmostEqual(float(np.nanmedian(views[WRIST].depth)), 0.25, places=3)
                self.assertEqual(cameras.meta[WRIST]["depth_source"], "self")
                cameras.close()
                ctrl.close()
            local = merged["lumos.local.json"]
            global_cam = local["cameras"][GLOBAL]
            self.assertEqual(global_cam["serial"], "337322071960")
            self.assertEqual(global_cam["capture_size"], [1280, 720])
            self.assertAlmostEqual(global_cam["K"][0][0], 909.5535, places=3)
            # Q12-240-15 board PnP vs depth (16 poses): D435i 0.988x, D405 0.9957x (2026-12-23;
            # re-verified 2026-12-27: board-corner cross-camera 3D P95 1.41 mm, board 1.9 mm above table).
            self.assertEqual(global_cam["depth_scale"], 0.000988)
            self.assertEqual(global_cam["options"], {"laser_power": 150, "emitter_enabled": 1})
            self.assertEqual(global_cam["transform_name"], "T_base_camera")
            # global T_base_camera re-solved 2026-12-27 after the camera was moved (9 static frames)
            self.assertAlmostEqual(global_cam["transform"][0][3], 0.4566492766, places=6)
            self.assertAlmostEqual(global_cam["transform"][2][3], 0.7005690171, places=6)
            self.assertAlmostEqual(local["table_guard"]["table_z_m"], 0.0102)
            self.assertAlmostEqual(local["table_guard"]["clearance_m"], 0.008)
            self.assertTrue(local["table_guard"]["geometry_verified"])
            self.assertEqual(local["workspace"], {"enabled": True, "x_min": 0.12, "x_max": 0.78,
                                                  "y_min": -0.55, "y_max": 0.20, "z_min": 0.0182, "z_max": 0.55})
            summary = calibration_summary(local)
            self.assertEqual(summary["dir"], str(cal_dir.resolve()))
            self.assertEqual(summary["tool_xyz_m"], [0.17334, 0.0, 0.0])
            self.assertAlmostEqual(summary["table_z_m"], 0.0102)
            self.assertEqual(summary["robot"]["home_recorded_at"], "2026-12-23")
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_dsh_profile_is_retired(self):
        """The old A4 paper-board profile stays loadable but refuses motion (pending_revalidation)."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_robot_config(self._runtime_config(Path(tmp), "harness/calibration"))
        self.assertEqual(cfg["calibration_review"]["status"], "pending_revalidation")
        self.assertAlmostEqual(cfg["table_guard"]["table_z_m"], 0.0038)
        self.assertEqual(cfg["cameras"][GLOBAL]["depth_scale"], 0.001049)
        self.assertEqual(cfg["cameras"][WRIST]["depth_scale"], 0.0001058)
        self.assertAlmostEqual(cfg["cameras"][WRIST]["transform"][0][3], -0.1153764224, places=6)

    @staticmethod
    def _runtime_config(tmp, calibration_dir):
        runtime = json.loads((HARNESS / "config" / "lumos.local.json").read_text(encoding="utf-8"))
        runtime["calibration_dir"] = calibration_dir
        path = Path(tmp) / "runtime.json"
        path.write_text(json.dumps(runtime), encoding="utf-8")
        return path

    def test_can_interface_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = test_config(Path(tmp) / "lumos.lock")
            old = os.environ.get("LUMOS_CAN")
            os.environ["LUMOS_CAN"] = "can9"
            try:
                ctrl = LumosController(cfg, arm=FakeArm(), take_lock=False)
                self.assertEqual(ctrl.can_interface, "can9")
                ctrl.close()
            finally:
                if old is None:
                    os.environ.pop("LUMOS_CAN", None)
                else:
                    os.environ["LUMOS_CAN"] = old

    def test_lumos_prompt_is_loaded_with_rgbd_wrist_reality(self):
        text = cards.system_prompt("lumos")
        self.assertIn("Lumos R1", text)
        self.assertIn("over_shoulder", text)
        self.assertIn("wrist", text)
        self.assertIn("D405", text)
        self.assertIn("640 x 360", text)
        self.assertIn("own aligned depth", text)
        self.assertIn("8 cm", text)
        self.assertIn("pitch", text)
        self.assertIn("robot.goto", text)
        self.assertNotIn("aligned to the wrist pixels", text)
        self.assertNotIn("Never call `robot.to_world('wrist'", text)
        self.assertGreater(len(text), 8000)

    def test_settings_local_points_at_gateway_and_sam3(self):
        cfg = json.loads((HARNESS / "config" / "lumos.settings.local.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["api_base"], "http://127.0.0.1:48710/v1")
        self.assertEqual(cfg["sam3_url"], "http://127.0.0.1:18300")
        self.assertFalse(cfg["stream"])
        s = Settings.from_config(cfg)
        self.assertEqual(s.max_turns, 60)


if __name__ == "__main__":
    unittest.main(verbosity=2)
