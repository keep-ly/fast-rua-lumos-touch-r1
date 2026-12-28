"""RuaHarness episode integration and the native Lumos R1 command line.

``LumosSession`` is modeled on :class:`~rua_harness.real.franka.session.FrankaSession`
but self-contained: it opens the StarTouch controller and the RealSense
cameras (D435i global + D405 wrist, or a legacy USB wrist), builds a
:class:`~rua_harness.real.lumos.host.LumosHost`, and answers
the benchmark's ``robot.*`` API.  ``--check`` runs a read-only hardware/camera
check without any model API key.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from ...runtime.session import Session
from ...runtime.episode import Episode, Settings
from .config import (CalibrationError, MOTION_CALIBRATION_STATUSES, calibration_summary,
                     load_robot_config)
from .controller import DEFAULT_LOCK_PATH, LumosController, MotionDisabled, acquire_lock
from .cameras import GLOBAL, WRIST, LumosCameras
from .host import LumosHost

#: ``calibration_review.status`` values that allow ``--allow-motion`` (see config.py).
#: Calibration lives in harness/calibration/ (cameras.yaml + robot.yaml); its review status is
#: robot.yaml ``calibration_review``.  Anything else refuses motion.


class LumosSession(Session):
    bench = "lumos"
    proxy = "rua_harness.real.lumos.proxy"
    deadline_budgets = 1

    def __init__(self, config, instruction, *, name="inspect", allow_motion=False, step_limit=2000,
                 controller_factory=None, camera_sources=None):
        super().__init__({"task_name": name})
        self.config = config
        self._instruction = instruction
        self.allow_motion = bool(allow_motion)
        self._step_limit = step_limit
        self.controller_factory = controller_factory
        self.camera_sources = camera_sources
        self.controller = self.cameras = self.host = self.rec = self.lock = None
        self.stop_request = None
        self.operator_stop = None
        self.auto_home = None
        self._write_calls = 0

    # -- names -----------------------------------------------------------------------------------
    def record_name(self):
        return f"lumos-{self.info['task_name']}"

    def prompt_folder(self):
        return "lumos"

    def prompt_variant(self):
        return None

    # -- lifetime --------------------------------------------------------------------------------
    def _calibration_gate(self):
        review = self.config.get("calibration_review") or {}
        status = str(review.get("status", "")).strip().lower()
        if self.allow_motion and status not in MOTION_CALIBRATION_STATUSES:
            raise MotionDisabled(
                f"Camera/TCP calibration review has status {status or 'missing'!r}: motion is refused until "
                f"calibration_review.status is set to one of {', '.join(MOTION_CALIBRATION_STATUSES)} after "
                f"reviewing harness/calibration/cameras.yaml and robot.yaml (cameras, TCP offset, home pose, "
                f"table_z). Reason: {review.get('reason', '')}")
        return review

    def open(self, settings, rec, attach):
        self.rec = rec
        review = self._calibration_gate()
        lock_path = self.config.get("lock_path") or DEFAULT_LOCK_PATH
        self.lock = acquire_lock(lock_path, log=rec.event)
        try:
            factory = self.controller_factory or LumosController
            ctx = self.stop_request.defer() if self.stop_request is not None else nullcontext()
            with ctx:
                self.controller = factory(self.config, allow_motion=self.allow_motion, log=rec.event,
                                          take_lock=False)
            self.controller.stop_request = self.stop_request
            self.controller.snapshot(idle=True)
            self.cameras = LumosCameras(self.config, self.controller, log=rec.event, sources=self.camera_sources)
            self.host = LumosHost(self.controller, self.cameras, self.instruction, step_limit=self.step_limit,
                                  attach=attach, log=rec.event, record_state=rec.state,
                                  sam3_url=settings.sam3_url)
        except BaseException:
            try:
                self.close()
            except Exception:  # noqa: BLE001 - never mask the original failure
                pass
            raise
        rec.event({"kind": "lumos_session_open", "read_only": not self.allow_motion,
                   "calibration_review": review,
                   "calibration": self.config.get("calibration_meta"),
                   "controller": self.controller.describe() if hasattr(self.controller, "describe") else None,
                   "cameras": self.cameras.describe() if self.cameras is not None else None})
        if str(review.get("status", "")).strip().lower() not in MOTION_CALIBRATION_STATUSES:
            rec.event({"kind": "lumos_calibration_warning", "status": review.get("status"),
                       "read_only": not self.allow_motion, "reason": review.get("reason", "")})

    def on_loop_end(self, reason):
        # The action budget belongs to the model. Parking is owned by the live session.
        if self.host is not None and self.host.bridge.budget_stop:
            b = self.host.bridge.budget_stop
            print(f"[budget] 动作预算连续不足 {b['refusals']} 次，结束任务。"
                  f"已用 {b['step']}/{self.step_limit} 步，{b['op']} 需 {b['needed']} 步，"
                  f"剩余 {b['remaining']} 步。", flush=True)
        if (not self.allow_motion or self.auto_home is not None or self.operator_stop is not None
                or self.controller is None or self.host is None or self.host.bridge.failure is not None
                or reason not in ("turn_limit", "finish", "time_limit", "episode_over")):
            return
        if self.stop_request is not None:
            self.stop_request.check()
        self.auto_home = {"reason": reason, "status": "interrupted"}
        self.rec.event({"kind": "lumos_auto_home_start", "reason": reason})
        print(f"[auto-home] {reason}，准备返回标定 home，保持夹爪开度。", flush=True)
        try:
            self._calibration_gate()
            result = self.controller.return_home()
            self.auto_home.update(result)
            err = f"{result['err_m'] * 1000:.1f} mm / {result['err_deg']:.2f}°"
            if not result["reached"]:
                raise RuntimeError(f"回位后超出 home 容差，偏差 {err}")
            self.auto_home["status"] = "reached" if result["moved"] else "already_home"
            print(f"[auto-home] 已在 home，偏差 {err}。", flush=True)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.auto_home.update(status="failed", error=message)
            self.errors.append(f"auto_home: {message}")
            print(f"[auto-home] 回位失败，释放 SDK 后机械臂可能下坠。{message}", file=sys.stderr, flush=True)
        self.rec.event({"kind": "lumos_auto_home", **self.auto_home})
        if self.auto_home["status"] == "failed" and self.stop_request is not None and sys.stdin.isatty():
            # Keep the live SDK connection in an attended terminal. Never retry a failed move.
            print("[auto-home] 保留连接，未确认到位。现场确认可失能后按 q 或 Ctrl+C 退出。", flush=True)
            while True:
                self.stop_request.check()
                time.sleep(.1)

    def close(self):
        try:
            if self.host is not None and getattr(self.host, "scene", None) is not None:
                try:
                    self.host.scene.close()
                except Exception:  # noqa: BLE001
                    pass
            if self.cameras is not None:
                try:
                    self.cameras.close()
                except Exception:  # noqa: BLE001
                    pass
        finally:
            try:
                if self.controller is not None:
                    self._write_calls = int(getattr(self.controller, "write_calls", 0))
                    if self.rec is not None:
                        try:
                            self.rec.write_json("controller-audit.json", {
                                "read_only": not self.allow_motion,
                                "write_calls": self._write_calls,
                                "auto_home": self.auto_home,
                                "sdk": "StarTouch SingleArm",
                                "close_sends_robot_commands": False,
                                "tool_check": getattr(self.controller, "tool_check", None),
                                "description": (self.controller.describe()
                                                if hasattr(self.controller, "describe") else None)})
                        except Exception:  # noqa: BLE001 - audit must not break shutdown
                            pass
                    try:
                        self.controller.close()
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                self.host = self.cameras = self.controller = None
                if self.lock is not None:
                    try:
                        self.lock.release()
                    except Exception:  # noqa: BLE001
                        pass
                    self.lock = None

    def conclude(self, timeout_s):
        return self.verdict

    # -- during the episode ----------------------------------------------------------------------
    @property
    def step(self):
        return 0 if self.host is None else self.host.step

    @property
    def step_limit(self):
        return self._step_limit

    @property
    def instruction(self):
        return self._instruction

    @property
    def over(self):
        return self.host is not None and self.host.over

    @property
    def verdict(self):
        return {"success": None, "step": self.step, "step_limit": self.step_limit,
                "budget_stop": self.host.bridge.budget_stop if self.host is not None else None}

    def dispatch(self, name, args, kwargs):
        if self.stop_request is not None:
            self.stop_request.check()
        return self.host.dispatch(name, args, kwargs)

    def card(self, settings):
        facts = self.host.facts
        review = facts.get("calibration_review") or {}
        status = str(review.get("status", "")).strip().lower()
        calibrated = status in MOTION_CALIBRATION_STATUSES
        cal_dir = (self.config.get("calibration_meta") or {}).get("dir") or self.config.get("calibration_dir",
                                                                                        "harness/calibration")
        wrist_self = self.cameras is not None and self.cameras.wrist_depth_source == "self"
        if wrist_self:
            cameras_line = (
                "Cameras: over_shoulder (fixed global D435i RGB-D, 640x360) and wrist (hand-mounted D405 "
                "RGB-D, 640x360, with its own colour-aligned depth). Both give 3-D geometry; use "
                "over_shoulder for the overview and the wrist for close-up/grasp measurement.")
        else:
            cameras_line = (
                "Cameras: over_shoulder (fixed global RGB-D, 640x360) and wrist (hand-mounted RGB, 640x360). "
                "The wrist depth picture is the global camera's depth, not aligned to wrist pixels: use "
                "over_shoulder for find/measure/to_world geometry and the wrist for close-up RGB.")
        lines = [
            "# Lumos R1 task card",
            "",
            f"Instruction (authoritative): {self.instruction!r}",
            f"Robot: {facts.get('robot')}; native step budget: {self.step_limit}.",
            f"Start TCP pose: {self.host._state()}",
            "",
            cameras_line,
            "Initial images: over_shoulder, wrist.",
            f"Calibration: camera intrinsics/extrinsics, depth scales, TCP offset, home pose and table height are "
            f"loaded from {cal_dir} (review status: {status or 'missing'}). " + (
                "Calibrated but guarded: residual ~1-2 cm; verify each grasp with a fresh measurement and a "
                "dry-run before low moves." if calibrated else
                "Not reviewed yet: treat poses/measurements as rough and verify before any low or fast move."),
            "No object ground truth or task-specific solution is exposed.",
            "Physical success is judged by the operator; q / Ctrl+C stops the session.",
        ]
        return ("\n".join(lines), {
            "task": self.info["task_name"], "read_only": not self.allow_motion,
            "control_profile": "lumos", "tcp_calibrated": calibrated,
            "calibration_review": review,
            "cameras": list(self.host.camera_names)})

    def start_pictures(self):
        return [(name, view.image) for name, view in self.host.views(self.host.camera_names).items()]

    def frames(self):
        return {name: view.image for name, view in self.host.views(self.host.camera_names).items()}

    def tools(self):
        tools = copy.deepcopy(super().tools())
        finish = next(t["function"] for t in tools if t["function"]["name"] == "finish")
        finish["parameters"]["properties"]["status"]["enum"].append("done")
        finish["description"] = "End the session and report observed results; no automatic physical success judge."
        return tools

    def report(self, finish):
        review = self.config.get("calibration_review") or {}
        calibrated = str(review.get("status", "")).strip().lower() in MOTION_CALIBRATION_STATUSES
        return {"agent_report": finish, "success": None, "evaluation": {"source": "none"},
                "operator_stop": self.operator_stop,
                "read_only": not self.allow_motion,
                "write_calls": int(getattr(self.controller, "write_calls", self._write_calls)),
                "auto_home": self.auto_home,
                "tcp_calibrated": calibrated,
                "calibration_review": review}

    def over_text(self):
        if self.host is not None and self.host.bridge.budget_stop:
            return self.host.bridge.over_reason()
        return "Session action budget exhausted; no automatic result evaluation."

    def timing_note(self):
        return ("The real world does not pause. Read-only sessions never command arm or gripper motion; "
                "one step is 1/15 s of real time.")

    def finished_text(self):
        return ("Live session finished. A checked return to calibrated home follows, keeping the gripper unchanged."
                if self.allow_motion else "Read-only session finished. No motion commanded.")


# -- read-only hardware / camera check -------------------------------------------------------------
class _StaticController:
    """Placeholder pose source for ``--check --cameras-only`` when the arm cannot be opened."""

    def __init__(self, config):
        tcp = (config or {}).get("cameras_only_tcp")
        if tcp is None:
            self.tcp = np.eye(4)
            self.placeholder = True
        else:
            a = np.asarray(tcp, dtype=float)
            if (a.shape != (4, 4) or not np.isfinite(a).all()
                    or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-7)
                    or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)):
                raise ValueError("cameras_only_tcp must be a finite rigid 4x4 transform")
            self.tcp = a.copy()
            self.placeholder = False
        self.allow_motion = False
        self.write_calls = 0
        self.stop_request = None
        self.config = dict(config or {})

    def snapshot(self, idle=False):
        return {"tcp": self.tcp.copy(), "q": np.zeros(6), "dq": np.zeros(6), "opening": 1.0,
                "width": 0.08, "rpy": np.zeros(3), "read_only": True, "monotonic": time.monotonic()}

    def describe(self):
        return {"static_placeholder": True, "read_only": True, "tcp": self.tcp.tolist(),
                "note": ("arm unavailable; TCP used for the wrist-camera pose is a placeholder"
                         if self.placeholder else "arm unavailable; TCP is cameras_only_tcp from the config")}

    def close(self):
        pass


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return repr(value)


def _write_png(path: Path, image) -> None:
    from PIL import Image

    arr = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    Image.fromarray(arr, "RGB").save(str(path))


def _depth_png(depth) -> np.ndarray:
    import cv2

    d = np.asarray(depth, dtype=float)
    invalid = ~np.isfinite(d) | (d <= 0)
    norm = np.clip((np.where(invalid, 0.0, d) - 0.1) / 1.4, 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    color[invalid] = 0
    return color


def _print_check(report: dict, out: Path) -> None:
    print(f"[hwcheck] Lumos R1 read-only hardware check -> {out}", flush=True)
    cal = report.get("calibration") or {}
    if cal:
        cver = cal.get("cameras") or {}
        rver = cal.get("robot") or {}
        print(f"[hwcheck] calibration: dir={cal.get('dir')} "
              f"cameras=v{cver.get('version')} ({cver.get('updated')}) "
              f"robot=v{rver.get('version')} ({rver.get('updated')}) "
              f"review={(cal.get('calibration_review') or {}).get('status')}", flush=True)
        for name, cam in (cal.get("camera_details") or {}).items():
            k = cam.get("K") or [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            print(f"[hwcheck] calibration/{name}: {cam.get('type')} serial={cam.get('serial')} "
                  f"K(fx,fy)=({k[0][0]:.2f},{k[1][1]:.2f}) depth_scale={cam.get('depth_scale')} "
                  f"{cam.get('transform_name')} origin={cam.get('transform_origin_m')}", flush=True)
    state = report.get("state") or {}
    if state:
        print(f"[hwcheck] TCP xyz {state.get('tcp_xyz')} m; angles (pitch, yaw, roll) {state.get('angles_deg')} deg; "
              f"joints {state.get('joints_rad')}", flush=True)
        print(f"[hwcheck] gripper width {state.get('gripper_width_m')} m, opening {state.get('gripper_opening')}",
              flush=True)
    if report.get("controller"):
        print(f"[hwcheck] controller: {json.dumps(_jsonable(report['controller']), ensure_ascii=False)}", flush=True)
    for name, meta in (report.get("cameras") or {}).items():
        k = meta.get("K") or [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        print(f"[hwcheck] {name}: RGB {meta.get('image_size')}, K fx={k[0][0]:.2f} fy={k[1][1]:.2f} "
              f"cx={k[0][2]:.2f} cy={k[1][2]:.2f} ({meta.get('intrinsics_source')}), "
              f"depth source {meta.get('depth_source')}, depth scale {meta.get('depth_scale')}, "
              f"valid {100 * float(meta.get('depth_valid_fraction') or 0):.1f}%, "
              f"pose delta {1000 * float(meta.get('capture_pose_delta_m') or 0):.2f} mm", flush=True)
        cam_pos = np.asarray(meta.get("T_base_camera_cv"))[:3, 3]
        print(f"[hwcheck] {name}: camera position in base frame {np.round(cam_pos, 3).tolist()} m; "
              f"T_base_camera_cv translation from {meta.get('camera_pose_source')}", flush=True)
        notes = meta.get("overlay_notes") or []
        if notes:
            print(f"[hwcheck] {name}: overlay notes: {notes}", flush=True)
    if report.get("preflight_probe"):
        print(f"[hwcheck] dry-run +2 cm preflight: {json.dumps(_jsonable(report['preflight_probe']), ensure_ascii=False)}",
              flush=True)
    if report.get("preflight_probe_topdown"):
        print(f"[hwcheck] dry-run top-down (pitch 90 yaw 180 roll 0) preflight: "
              f"{json.dumps(_jsonable(report['preflight_probe_topdown']), ensure_ascii=False)}", flush=True)
    if report.get("sam3"):
        print(f"[hwcheck] SAM3: {json.dumps(_jsonable(report['sam3']), ensure_ascii=False)}", flush=True)
    for warning in report.get("warnings", []):
        print(f"[hwcheck] WARNING: {warning}", flush=True)
    for error in report.get("errors", []):
        print(f"[hwcheck] ERROR: {error}", flush=True)
    files = report.get("files") or []
    if files:
        print(f"[hwcheck] saved {len(files)} file(s) under {out}: {', '.join(files)}", flush=True)
    print(f"[hwcheck] {'OK' if not report.get('errors') else 'FAILED'}", flush=True)


def run_check(args) -> int:
    """Read-only hardware/camera check: no model API key, no motion commands."""
    try:
        robot_config = load_robot_config(args.robot_config)
    except CalibrationError as exc:
        print(f"[hwcheck] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    config = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    settings = Settings.from_config(config)
    out = Path(args.results) / "hwcheck"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "check": "lumos_readonly_hwcheck",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "read_only": True,
        "allow_motion": False,
        "robot_config": str(args.robot_config),
        "cameras_only": bool(args.cameras_only),
        "calibration": calibration_summary(robot_config),
        "errors": [], "warnings": [], "files": [],
    }
    events: list[dict] = []

    def event(row):
        events.append(row)

    lock = controller = cameras = host = None
    static = False
    code = 0
    try:
        review = robot_config.get("calibration_review") or {}
        report["calibration_review"] = review
        status = str(review.get("status", "")).strip().lower()
        if status not in MOTION_CALIBRATION_STATUSES:
            report["warnings"].append(
                f"calibration_review.status={status or 'missing'!r}: --allow-motion stays refused until the "
                f"calibration review is set to validated_rough/validated ({review.get('reason', '')})")
        lock = acquire_lock(robot_config.get("lock_path") or DEFAULT_LOCK_PATH, log=event)
        if args.cameras_only:
            try:
                controller = LumosController(robot_config, allow_motion=False, log=event, take_lock=False)
            except Exception as exc:  # noqa: BLE001 - degraded camera-only check
                report["warnings"].append(
                    f"arm not available ({type(exc).__name__}: {exc}); --cameras-only uses a placeholder TCP for "
                    "the wrist-camera pose - do not trust wrist geometry")
                controller = _StaticController(robot_config)
                static = True
        else:
            controller = LumosController(robot_config, allow_motion=False, log=event, take_lock=False)
        report["controller"] = (controller.describe() if hasattr(controller, "describe")
                                else {"static_placeholder": True})
        state = controller.snapshot(idle=True)
        tcp = np.asarray(state["tcp"], dtype=float)
        from ...benches.pose import angles_of

        pitch, yaw, roll = angles_of(tcp[:3, :3])
        report["state"] = {
            "tcp": tcp.tolist(),
            "tcp_xyz": np.round(tcp[:3, 3], 5).tolist(),
            "angles_deg": {"pitch": round(float(pitch), 2), "yaw": round(float(yaw), 2),
                           "roll": round(float(roll), 2)},
            "joints_rad": np.asarray(state.get("q", []), dtype=float).round(5).tolist(),
            "joint_velocities_rad_s": np.asarray(state.get("dq", []), dtype=float).round(5).tolist(),
            "gripper_width_m": float(state.get("width", float("nan"))),
            "gripper_opening": float(state.get("opening", float("nan"))),
            "read_only": True,
        }
        tool_check = getattr(controller, "tool_check", None)
        report["tool_check"] = tool_check
        if tool_check and tool_check.get("matches_expected") is False:
            report["warnings"].append(
                "TCP offset check: " + str(tool_check.get("note", "robot_kinematics.yaml tool.xyz mismatch")))
        if not static:
            try:
                probe = tcp.copy()
                probe[2, 3] += 0.02
                plan = controller.plan_goto(probe, controller.motion_speed_m_s)
                ok, why = controller.check_plan(plan)
                report["preflight_probe"] = {
                    "op": "goto", "target_xyz": np.round(probe[:3, 3], 5).tolist(), "ok": bool(ok), "why": why,
                    "duration_s": round(float(plan.get("duration_s", 0.0)), 3),
                    "planned_steps": int(math.ceil(float(plan.get("duration_s", 0.0)) * 15.0))}
                if not ok:
                    report["warnings"].append("dry-run +2 cm preflight failed (no motion was sent): " + str(why))
            except Exception as exc:  # noqa: BLE001
                report["preflight_probe"] = {"op": "goto", "ok": False,
                                             "why": f"{type(exc).__name__}: {exc}"}
                report["warnings"].append(f"dry-run preflight probe failed: {type(exc).__name__}: {exc}")
            try:
                # A typical first grasp is top-down.  StarTouch solve_ik is a local solver, so the
                # plan is sampled at 1 cm / 2 deg and the IK seeds are chained along it; probe a few
                # plausible top-down targets (the start pose points forward, not down).
                from ...benches.pose import rotation_of

                start_xyz = [float(v) for v in tcp[:3, 3]]
                raised = [start_xyz[0] + 0.05, start_xyz[1], start_xyz[2] + 0.10]
                variants = [("start_pos_yaw180", start_xyz, 180.0), ("start_pos_yaw0", start_xyz, 0.0),
                            ("raised_yaw180", raised, 180.0), ("raised_yaw0", raised, 0.0)]
                results = []
                for label, xyz, yaw in variants:
                    target = np.eye(4)
                    target[:3, :3] = rotation_of(pitch=90.0, yaw=yaw, roll=0.0)
                    target[:3, 3] = xyz
                    try:
                        plan = controller.plan_goto(target, controller.motion_speed_m_s)
                        ok, why = controller.check_plan(plan)
                        results.append({
                            "label": label, "target_xyz": np.round(xyz, 5).tolist(),
                            "target_rotation": f"pitch 90 yaw {yaw:.0f} roll 0", "ok": bool(ok), "why": why,
                            "waypoints": len(plan.get("waypoints") or []),
                            "duration_s": round(float(plan.get("duration_s", 0.0)), 3),
                            "planned_steps": int(math.ceil(float(plan.get("duration_s", 0.0)) * 15.0))})
                    except Exception as exc:  # noqa: BLE001
                        results.append({"label": label, "target_xyz": np.round(xyz, 5).tolist(),
                                        "target_rotation": f"pitch 90 yaw {yaw:.0f} roll 0", "ok": False,
                                        "why": f"{type(exc).__name__}: {exc}"})
                report["preflight_probe_topdown"] = {
                    "op": "goto", "ok": any(r["ok"] for r in results), "variants": results}
                if not report["preflight_probe_topdown"]["ok"]:
                    reasons = "; ".join(f"{r['label']}: {r['why']}" for r in results)
                    report["warnings"].append(
                        "dry-run top-down preflight failed for every probe (no motion was sent): " + reasons)
            except Exception as exc:  # noqa: BLE001
                report["preflight_probe_topdown"] = {"op": "goto", "ok": False,
                                                     "why": f"{type(exc).__name__}: {exc}"}
                report["warnings"].append(f"dry-run top-down probe failed: {type(exc).__name__}: {exc}")

        # -- cameras ----------------------------------------------------------------------------
        cameras = LumosCameras(robot_config, controller, log=event)
        views = cameras.refresh(cameras.cams, step=0)
        report["cameras"] = {}
        from ...vision import overlay

        overlay_images = []
        for name in cameras.cams:
            view = views[name]
            meta = dict(cameras.meta[name])
            report["cameras"][name] = meta
            rgb_name = f"{name}_rgb.png"
            depth_name = f"{name}_depth.png"
            npy_name = f"{name}_depth.npy"
            overlay_name = f"{name}_overlay.png"
            meta_name = f"{name}_meta.json"
            _write_png(out / rgb_name, view.image)
            _write_png(out / depth_name, _depth_png(view.depth))
            np.save(out / npy_name, view.depth)
            try:
                marks = [("world", tcp[:3, 3], "TCP"),
                         ("world", tcp[:3, 3] + 0.05 * tcp[:3, 0], "approach+5cm")]
                img, notes = overlay.render(view.image, cam=name, grid=True, marks=marks,
                                            project=lambda p, c=view.camera: c.pixel(p))
                _write_png(out / overlay_name, img)
                overlay_images.append(img)
                meta["overlay_notes"] = notes
            except Exception as exc:  # noqa: BLE001 - an overlay failure must not hide the pictures
                report["warnings"].append(f"{name}: overlay rendering failed: {type(exc).__name__}: {exc}")
            (out / meta_name).write_text(json.dumps(_jsonable(meta), indent=1), encoding="utf-8")
            report["files"] += [rgb_name, depth_name, npy_name, overlay_name, meta_name]
            if meta.get("intrinsics_source") == "live_device" and meta.get("K_config_matches_live") is False:
                report["warnings"].append(
                    f"{name}: config K differs from the live RealSense K by up to {meta.get('K_config_diff_px')} "
                    "px; the live K is used - update the config K for reference")
            if name == WRIST and meta.get("raw_size") != meta.get("capture_size"):
                report["warnings"].append(
                    f"wrist: camera returned {meta.get('raw_size')} instead of capture_size "
                    f"{meta.get('capture_size')}; frames are resized to image_size and the config K is assumed "
                    "to describe capture_size - verify the wrist intrinsics")
            if name == WRIST and cameras.wrist_depth_source == "external":
                report["warnings"].append(
                    "wrist: wrist_depth_source='external': the wrist depth picture is the over_shoulder depth "
                    "(global camera), not aligned to wrist pixels - use over_shoulder for 3-D geometry")
            if name == WRIST and cameras.wrist_depth_source == "self":
                if not float(meta.get("depth_valid_fraction") or 0.0) > 0.0:
                    report["warnings"].append(
                        "wrist: wrist_depth_source='self' but no valid wrist depth pixels were returned - check "
                        "cameras.wrist options/depth_scale and the D405 connection")
            if name == WRIST and static:
                report["warnings"].append(
                    "wrist: camera pose uses a placeholder TCP (no arm FK); wrist overlays/geometry are not valid")
        if len(overlay_images) == 2:
            try:
                _write_png(out / "both_overlay.png", overlay.side_by_side(overlay_images))
                report["files"].append("both_overlay.png")
            except Exception as exc:  # noqa: BLE001
                report["warnings"].append(f"side-by-side overlay failed: {type(exc).__name__}: {exc}")

        # -- optional SAM3 perception ------------------------------------------------------------
        sam3_url = settings.sam3_url
        if args.no_sam3:
            report["sam3"] = {"skipped": "--no-sam3"}
        elif static:
            report["sam3"] = {"skipped": "arm unavailable (--cameras-only placeholder TCP)"}
        elif not sam3_url:
            report["sam3"] = {"skipped": "no SAM3 URL configured (set sam3_url in --config / RUA_HARNESS_SAM3_URL)"}
        else:
            try:
                captured: list[dict] = []

                def attach(kind, image, caption):
                    idx = len(captured)
                    fname = f"sam3_{idx:02d}_{kind}.png"
                    _write_png(out / fname, image)
                    captured.append({"file": fname, "caption": str(caption)})
                    report["files"].append(fname)

                host = LumosHost(controller, cameras, "read-only hardware check", step_limit=args.step_limit,
                                 attach=attach, log=event, record_state=lambda row: None, sam3_url=sam3_url)
                text = os.environ.get("LUMOS_CHECK_TEXT", "object")
                summary: dict = {"url": sam3_url, "text": text}
                masks = host.dispatch("find", (GLOBAL, text), {})
                summary["n_masks"] = len(masks)
                if masks:
                    summary["masks"] = [{"id": m.id, "label": m.label, "score": m.score,
                                         "centroid": list(m.centroid), "box": list(m.box), "area": m.area}
                                        for m in masks[:8]]
                    thing = host.dispatch("measure", (masks[0],), {})
                    summary["measure"] = {"found": bool(thing.found), "label": thing.label,
                                          "center": list(thing.center_xyz) if thing.center_xyz else None,
                                          "top": thing.top, "size": list(thing.size) if thing.size else None,
                                          "views": list(thing.views), "warning": thing.warning,
                                          "notes": list(thing.notes)}
                    host.dispatch("look", (GLOBAL,), {"masks": masks, "note": f"SAM3 '{text}'"})
                else:
                    px = host.dispatch("to_pixel", (tcp[:3, 3], GLOBAL), {})
                    summary["tcp_pixel"] = None if px is None else list(px)
                    if px is not None:
                        masks2 = host.dispatch("find", (GLOBAL,), {"at": px})
                        summary["n_masks_at_tcp"] = len(masks2)
                        if masks2:
                            thing = host.dispatch("measure", (masks2[0],), {})
                            summary["measure_at_tcp"] = {
                                "found": bool(thing.found), "label": thing.label,
                                "center": list(thing.center_xyz) if thing.center_xyz else None,
                                "top": thing.top, "size": list(thing.size) if thing.size else None,
                                "views": list(thing.views), "warning": thing.warning}
                            host.dispatch("look", (GLOBAL,), {"masks": masks2, "note": "SAM3 at TCP pixel"})
                if cameras.wrist_depth_source == "self":
                    try:
                        wmasks = host.dispatch("find", (WRIST, text), {})
                        wsummary = {"text": text, "n_masks": len(wmasks)}
                        if wmasks:
                            wsummary["masks"] = [
                                {"id": m.id, "label": m.label, "score": m.score,
                                 "centroid": list(m.centroid), "box": list(m.box), "area": m.area}
                                for m in wmasks[:8]]
                            wthing = host.dispatch("measure", (wmasks[0],), {"cams": WRIST})
                            wsummary["measure"] = {
                                "found": bool(wthing.found), "label": wthing.label,
                                "center": list(wthing.center_xyz) if wthing.center_xyz else None,
                                "top": wthing.top, "size": list(wthing.size) if wthing.size else None,
                                "views": list(wthing.views), "warning": wthing.warning,
                                "notes": list(wthing.notes)}
                            host.dispatch("look", (WRIST,), {"masks": wmasks, "note": f"SAM3 wrist '{text}'"})
                        summary["wrist"] = wsummary
                    except Exception as exc:  # noqa: BLE001 - wrist SAM3 is optional
                        summary["wrist"] = {"error": f"{type(exc).__name__}: {exc}"}
                summary["attached"] = captured
                report["sam3"] = summary
                if not masks and not summary.get("n_masks_at_tcp"):
                    report["warnings"].append(
                        f"SAM3 is reachable but outlined nothing for text={text!r}; set LUMOS_CHECK_TEXT to a "
                        "visible object to exercise find/measure")
            except Exception as exc:  # noqa: BLE001 - SAM3 is optional in the check
                report["warnings"].append(f"SAM3 check skipped: {type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - report, then exit nonzero
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
        code = 1
    finally:
        try:
            if host is not None and getattr(host, "scene", None) is not None:
                try:
                    host.scene.close()
                except Exception:  # noqa: BLE001
                    pass
            if cameras is not None:
                try:
                    cameras.close()
                except Exception:  # noqa: BLE001
                    pass
            if controller is not None:
                try:
                    controller.close()
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if lock is not None:
                try:
                    lock.release()
                except Exception:  # noqa: BLE001
                    pass
        report["events_count"] = len(events)
        try:
            lines = "\n".join(json.dumps(_jsonable(e), ensure_ascii=False) for e in events)
            (out / "events.jsonl").write_text(lines + ("\n" if lines else ""), encoding="utf-8")
            (out / "state.json").write_text(json.dumps(_jsonable(report.get("state") or {}), indent=1),
                                            encoding="utf-8")
            (out / "hwcheck.json").write_text(json.dumps(_jsonable(report), indent=1, ensure_ascii=False),
                                              encoding="utf-8")
            report["files"] += ["hwcheck.json", "state.json", "events.jsonl"]
        except Exception as exc:  # noqa: BLE001
            print(f"[hwcheck] could not write the report: {type(exc).__name__}: {exc}", flush=True)
            code = 1
        report["errors"] = report.get("errors", [])
        _print_check(report, out)
    if report.get("errors"):
        code = 1
    return code


# -- command line ----------------------------------------------------------------------------------
def _step_limit(value: str) -> int | None:
    if value == "auto":
        return None
    limit = int(value)
    if limit < 1:
        raise argparse.ArgumentTypeError("step limit must be positive or 'auto'")
    return limit


def _motion_budget(limit: int | None, turns: int) -> int:
    if limit is not None:
        return limit
    # Keep the short launcher profile. The two 50-turn stacking runs used 34–36
    # steps/reply before stalling. Allow 40, capped at the native CLI default.
    return 400 if turns <= 25 else min(2000, turns * 40)


def main(argv=None):
    root = Path(__file__).resolve().parents[4]
    ap = argparse.ArgumentParser(description="Native Lumos R1 / StarTouch backend; read-only by default")
    ap.add_argument("--robot-config", type=Path, default=root / "config/lumos.local.json",
                    help="Runtime config JSON; calibration_dir points at harness/calibration/*.yaml "
                         "(see harness/config/lumos.example.json and harness/calibration/README.md)")
    ap.add_argument("--config", type=Path, help="RuaHarness model settings JSON; key stays in a private file/env")
    ap.add_argument("--task", default="Inspect both cameras and the robot state without moving anything.")
    ap.add_argument("--name", default="inspect")
    ap.add_argument("--script", type=Path, help="Scripted cells; no model key or network model call needed")
    ap.add_argument("--check", action="store_true", help="Run the read-only hardware/camera check (no model key)")
    ap.add_argument("--cameras-only", action="store_true",
                    help="With --check: if the arm cannot be opened, capture cameras with a placeholder TCP")
    ap.add_argument("--no-sam3", action="store_true", help="With --check: skip the SAM3 perception check")
    ap.add_argument("--results", type=Path, default=root / "results")
    ap.add_argument("--step-limit", type=_step_limit, default=2000,
                    help="Positive motion budget, or auto for the launcher's turn-based budget")
    ap.add_argument("--manual-stop", action="store_true", help="q / Ctrl+C: stop this task and save its records")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--read-only", action="store_true", help="Explicit default; arm and gripper writes refused")
    mode.add_argument("--allow-motion", action="store_true", help="Enable controller writes (needs calibration review)")
    args = ap.parse_args(argv)
    if args.cameras_only and not args.check:
        ap.error("--cameras-only requires --check")
    if args.no_sam3 and not args.check:
        ap.error("--no-sam3 requires --check")
    if args.check and (args.allow_motion or args.script):
        ap.error("--check cannot be combined with --allow-motion or --script")
    if not args.robot_config.exists():
        print(f"Missing robot config: {args.robot_config}\nCopy harness/config/lumos.example.json -> "
              f"harness/config/lumos.local.json; calibration (cameras/robot) lives in harness/calibration/.",
              file=sys.stderr)
        return 2
    if args.config is not None and not args.config.exists():
        print(f"Missing settings config: {args.config}", file=sys.stderr)
        return 2
    if args.check:
        if args.step_limit is None:
            args.step_limit = 2000
        return run_check(args)
    try:
        robot_config = load_robot_config(args.robot_config)
    except CalibrationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if args.script:
        config["script"] = str(args.script.resolve())
    settings = Settings.from_config(config)
    if not settings.script:
        if settings.api_base == "https://api.example.com/v1":
            ap.error("Model endpoint is not configured. Use --check, --script or --config.")
        settings.api_key()  # Validate before opening cameras; never print the credential.
    limit = _motion_budget(args.step_limit, settings.max_turns)
    source = "auto" if args.step_limit is None else "fixed"
    print(f"[budget] MAX_TURNS={settings.max_turns} STEP_LIMIT={limit} ({source}, "
          f"约 {limit / 15:.1f} 秒动作) BUDGET_S={settings.budget_s:g}", flush=True)
    if args.step_limit is not None and limit < _motion_budget(None, settings.max_turns):
        print("[budget] 固定步数低于自动预算，动作可能提前受限。需要自动预算时设置 STEP_LIMIT=auto。", flush=True)
    session = LumosSession(robot_config, args.task, name=args.name, allow_motion=args.allow_motion,
                           step_limit=limit)
    if args.manual_stop:
        from ..franka.operator_stop import OperatorEpisode

        episode = OperatorEpisode(session, settings, args.results)
    else:
        episode = Episode(session, settings, args.results)
    episode.run()
    print(episode.rec.dir)
    # Cell errors must make a scripted smoke check fail, even when its gateway subsequently finishes.
    failed_cell = False
    cells = episode.rec.dir / "cells.jsonl"
    if cells.exists():
        failed_cell = any(json.loads(line).get("error") for line in cells.read_text().splitlines())
    if session.auto_home and session.auto_home["status"] == "failed":
        return 1
    if episode.end == "operator_stop":
        return 2 if (session.operator_stop is None
                     or session.operator_stop["arm"].get("confirmed") is False
                     or episode.errors) else 130
    return int(episode.end in ("error", "gateway_error") or bool(failed_cell))
