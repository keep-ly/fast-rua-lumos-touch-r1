"""RoboLab's one-arm ``robot.*`` API over the physical Lumos R1 and its cameras.

``LumosBridge`` is the transport/state layer the benchmark's :class:`ArmHost`
expects (``call(op, **args)``, ``step``, ``step_limit``, ``over``,
``over_reason()``, ``fail()``).  ``LumosHost(ArmHost)`` inherits the whole
``robot.*`` surface (``goto``/``arc``/``gripper``/``home``/``wait``/``find``/
``measure``/``to_world``/``to_pixel``/``look``/``image``/``depth``/``camera``/
``task``/``state``/``things``) and answers it from real cameras and the
StarTouch arm.

Geometry note: with ``wrist_depth_source: "self"`` the wrist camera is a
RealSense D405 with its own colour-aligned depth and live-FK pose, so wrist
``to_world``, ``measure`` and ``depth`` carry real 3-D geometry (``measure``
still defaults to ``over_shoulder`` for an overview).  With the legacy
``"external"`` mode the wrist ``DepthView`` carries the global camera's depth
picture (see ``cameras.py``), which is not aligned to wrist pixels or pose, so
this host refuses wrist 3-D geometry with a clear error; ``"none"`` has no
depth.  The system prompt tells the model the same.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ...benches.armhost import (
    ARM_CALLS,
    ArmHost,
    HOLD_MIN_M,
    brief,
    no_roll,
    opening_of,
    point_of,
    speed_of,
    vector_of,
)
from ...benches.pose import rotation_of, shown_angles, shown_near, turn_deg
from ...errors import Refused
from ...kernel.host import CallFailed
from ...robot import results as RR
from ...vision.rgbd import DepthScene, spot
from .cameras import DEFAULT_ALIASES, GLOBAL, WRIST
from .config import MOTION_CALIBRATION_STATUSES
from .controller import MotionDisabled

#: the op names the host (and the benchmark's ``robot`` proxy) uses
CALLS = ARM_CALLS
MOTIONS = ("goto", "arc", "gripper", "home")
WAIT_MAX = 400
BUDGET_REFUSAL_LIMIT = 3
GRIP_WORDS = {"open": 1.0, "opened": 1.0, "close": 0.0, "closed": 0.0, "shut": 0.0}


def _rigid_pose(value, name: str = "pose") -> np.ndarray:
    """A finite rigid 4x4 pose; ``Refused`` (a model-facing ValueError) otherwise."""
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise Refused(f"{name} must be a 4x4 transform in metres") from None
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0.0, 0.0, 0.0, 1.0], atol=1e-7)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1.0, atol=1e-5)):
        raise Refused(f"{name} must be a finite rigid 4x4 transform (rotation + translation in metres)")
    return a.copy()


def _point3(value, name: str) -> np.ndarray:
    try:
        p = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise Refused(f"{name} must be three numbers (x, y, z) in metres") from None
    if p.size != 3 or not np.isfinite(p).all():
        raise Refused(f"{name} must be three numbers (x, y, z) in metres")
    return p


class LumosBridge:
    """The session object :class:`~rua_harness.benches.armhost.ArmHost` talks to.

    Implements the five native ops the host sends (``goto``, ``arc``,
    ``gripper``, ``home``, ``wait``) plus ``state`` and the harness's
    ``over``/``over_reason``/``fail``/``step``/``step_limit`` protocol.
    Replies have the benchmark shape::

        {"result": {...}, "proprio": {"tcp": 4x4 m, "width": m},
         "level": 1 - 2 * grip, "grip_goal": grip, "log": []}

    ``result`` fields follow what ``ArmHost`` reads:

    * goto:  moved, reached, blocked, steps, err_m, err_deg, reach{ok, why}
    * arc:   moved, reached, blocked, steps, err_m, err_deg, end (4x4), reach{ok, why}
    * gripper: width, level, goal, steps
    * home:  goal (4x4), home_m, home_deg, steps, blocked
    * wait:  steps
    """

    def __init__(self, controller, instruction, step_limit=2000, *, log=lambda event: None):
        self.controller = controller
        self.instruction = str(instruction or "")
        self.step = 0
        self.step_limit = step_limit
        self.failure: str | None = None
        self._refused_step = None
        self._budget_refusals = 0
        self.budget_stop: dict | None = None
        self.log = log or (lambda event: None)
        self.snapshot: dict = {}
        self.proprio: dict = {}
        self.command_opening = 0.0
        self.refresh()
        self.home_tcp = np.asarray(getattr(controller, "home_tcp", None)
                                   if getattr(controller, "home_tcp", None) is not None
                                   else self.proprio["tcp"], dtype=float).copy()
        self.command_opening = float(np.clip(float(self.snapshot.get("opening", 0.0)), 0.0, 1.0))
        try:
            table_z = controller.table_guard.table_z
        except Exception:  # noqa: BLE001
            table_z = None
        review = dict((getattr(controller, "config", {}) or {}).get("calibration_review") or {})
        calibrated = str(review.get("status", "")).strip().lower() in MOTION_CALIBRATION_STATUSES
        self.facts = {
            "instruction": self.instruction,
            "robot": "Lumos R1 / StarTouch 6-DOF arm + 8 cm parallel gripper",
            "frame": "robot_base",
            "base": "fixed",
            "control_profile": "lumos",
            "tcp": "StarTouch tool frame; pad-centre TCP when robot_kinematics tool.xyz = [0.17334, 0, 0]",
            "tcp_calibrated": calibrated,
            "calibration_dir": (getattr(controller, "config", {}) or {}).get("calibration_dir"),
            "tcp_offset_check": getattr(controller, "tool_check", None),
            "gripper": "parallel gripper, 8 cm nominal stroke, opening command 0..1 (1 = open), width from distance feedback",
            "finger_stroke_m": float(getattr(controller, "gripper_stroke_m", 0.08)),
            "width_source": "get_gripper_distance() feedback (nominal metres; not independently calibrated)",
            "motion_speed_m_s": float(getattr(controller, "motion_speed_m_s", 0.05)),
            "motion_angular_speed_rad_s": float(getattr(controller, "motion_angular_speed_rad_s", 0.5)),
            "motion_speed_source": "operator configuration; a requested speed is clamped to [0.01, config] m/s",
            "motion_control": "StarTouch move_p (blocking Cartesian waypoints); arcs sampled; no force/compliance feedback",
            "step_s": 1.0 / 15.0,
            "table_height_m": table_z,
            "table_guard": controller.table_guard.describe() if hasattr(controller, "table_guard") else None,
            "workspace": controller.workspace.describe() if hasattr(controller, "workspace") else None,
            "calibration_review": review,
            "limits": ("workspace box, TCP z floor, speed cap and IK preflight; no collision model; blocking SDK "
                       "calls are not interruptible mid-move; hold the hardware E-stop"),
            "physical_success_judge": "operator",
        }

    # -- protocol --------------------------------------------------------------------------------
    @property
    def over(self) -> bool:
        return (self.failure is not None or self.budget_stop is not None
                or (self.step_limit is not None and self.step >= self.step_limit))

    def over_reason(self) -> str:
        if self.budget_stop is not None:
            return (f"Action budget too small for {self._budget_refusals} requests without progress "
                    f"({self.budget_stop['remaining']} steps left). Ending the episode.")
        return self.failure or "Action budget exhausted; success is judged by the operator"

    def fail(self, reason: str) -> None:
        self.failure = str(reason)

    def refresh(self) -> dict:
        s = self.controller.snapshot(idle=True)
        self.snapshot = s
        self.proprio = {"tcp": np.asarray(s["tcp"], dtype=float), "width": float(s["width"])}
        return self.proprio

    def reply(self, result=None) -> dict:
        self.refresh()
        return {"result": result, "proprio": self.proprio,
                "level": 1.0 - 2.0 * self.command_opening, "grip_goal": self.command_opening, "log": []}

    # -- argument parsing ------------------------------------------------------------------------
    def _speed(self, speed) -> float:
        cap = float(self.controller.motion_speed_m_s)
        if speed is None:
            return cap
        try:
            v = float(speed)
        except (TypeError, ValueError):
            raise Refused("speed is a number of metres per second") from None
        if not math.isfinite(v) or v <= 0:
            raise Refused("speed is a positive number of metres per second")
        return min(max(v, 0.01), cap)

    def _opening(self, value):
        if value is None:
            return None
        if isinstance(value, str):
            word = value.strip().lower()
            if word not in GRIP_WORDS:
                raise Refused(f"gripper opening must be 0..1, 'open' or 'close', not {value!r}")
            return GRIP_WORDS[word]
        try:
            g = float(value)
        except (TypeError, ValueError):
            raise Refused(f"gripper opening must be 0..1, 'open' or 'close', not {value!r}") from None
        if not (0.0 <= g <= 1.0):
            raise Refused(f"gripper opening must be between 0 (closed) and 1 (open), not {value}")
        return g

    def _motion_gate(self, what: str = "arm motion"):
        if self.failure:
            raise MotionDisabled(f"Previous motion failed; no further motion in this session ({self.failure})")
        if not self.controller.allow_motion:
            raise MotionDisabled(f"Read-only session: {what} is disabled")
        if self.over:
            raise MotionDisabled(self.over_reason())

    @staticmethod
    def _cost(plan: dict) -> int:
        return math.ceil(plan["duration_s"] * 15)

    def _check_budget(self, op: str, cost: int):
        if self.step_limit is None or self.step + cost <= self.step_limit:
            return
        # Only committed actions count. Observations and previews neither spend
        # steps nor hide repeated budget rejections at the same physical state.
        if self._refused_step != self.step:
            self._refused_step = self.step
            self._budget_refusals = 0
        self._budget_refusals += 1
        remaining = max(0, self.step_limit - self.step)
        detail = {"op": op, "step": self.step, "needed": cost, "remaining": remaining,
                  "refusals": self._budget_refusals}
        if self._budget_refusals >= BUDGET_REFUSAL_LIMIT:
            # Budget termination must keep the normal parking path, unlike an SDK fault.
            self.budget_stop = detail
        self.log({"kind": "lumos_budget_refused", **detail, "ending": self.budget_stop is not None})
        hint = (self.over_reason() if self.budget_stop else
                "Do not repeat this command. Choose a shorter safe action or finish with the observed result.")
        raise MotionDisabled(f"{op} needs about {cost} steps but only {remaining} remain "
                             f"({self._budget_refusals}/{BUDGET_REFUSAL_LIMIT} budget refusals). {hint}")

    def _dry(self, ok: bool, why: str, plan: dict, *, end=None) -> dict:
        res = {"moved": False, "reached": bool(ok), "blocked": False, "steps": 0,
               "estimated_steps": self._cost(plan),
               "err_m": 0.0, "err_deg": 0.0, "reach": {"ok": bool(ok), "why": str(why)}}
        if end is not None:
            res["end"] = np.asarray(end, dtype=float)
        return self.reply(res)

    def _refuse(self, why: str, *, end=None) -> dict:
        res = {"moved": False, "reached": False, "blocked": False, "steps": 0,
               "err_m": 0.0, "err_deg": 0.0, "reach": {"ok": False, "why": str(why)}}
        if end is not None:
            res["end"] = np.asarray(end, dtype=float)
        return self.reply(res)

    def _execute(self, plan: dict, grip=None) -> float:
        try:
            elapsed = self.controller.execute_plan(plan, grip=grip)
        except BaseException as exc:
            self.failure = f"StarTouch motion failed: {type(exc).__name__}: {exc}"
            try:
                self.refresh()
            except Exception:  # noqa: BLE001 - keep the original failure
                pass
            self.log({"kind": "lumos_motion_failed", "error": f"{type(exc).__name__}: {exc}"})
            if isinstance(exc, Exception):
                raise RuntimeError(self.failure) from exc
            raise
        return float(elapsed)

    def _steps(self, elapsed: float, plan: dict, grip) -> int:
        if float(plan.get("duration_s", 0.0)) <= 0.0 and float(elapsed) <= 0.02 and grip is None:
            return 0
        return max(1, int(math.ceil(max(float(elapsed), 0.0) * 15.0)))

    def _result_after_motion(self, plan: dict, *, end: np.ndarray, elapsed: float, grip, why: str) -> dict:
        self.refresh()
        actual = self.proprio["tcp"]
        target = np.asarray(end, dtype=float)
        err_m = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
        err_deg = float(turn_deg(actual[:3, :3], target[:3, :3]))
        tol_m = float(getattr(self.controller, "pos_tol_m", 0.008))
        tol_deg = float(getattr(self.controller, "rot_tol_deg", 3.0))
        reached = bool(err_m <= tol_m and err_deg <= tol_deg)
        steps = self._steps(elapsed, plan, grip)
        self.step += steps
        if grip is not None:
            self.command_opening = float(grip)
        return {"moved": True, "reached": reached, "blocked": not reached, "steps": steps,
                "err_m": err_m, "err_deg": err_deg, "reach": {"ok": True, "why": why},
                "stalled": False, "jammed": False, "stretched": False, "at_limit": None,
                "effective_target": target[:3, 3].tolist(), "elapsed_s": round(float(elapsed), 3)}

    # -- ops -------------------------------------------------------------------------------------
    def call(self, op, **args):
        if op == "state":
            return self.reply()
        if op == "goto":
            return self.goto(**args)
        if op == "arc":
            return self.arc(**args)
        if op == "gripper":
            return self.gripper(**args)
        if op == "home":
            return self.home()
        if op == "wait":
            return self.wait(**args)
        if op == "observe":
            raise Refused("observe is not available on the real Lumos host; pictures come from the cameras")
        raise Refused(f"Unknown native operation {op}")

    def goto(self, pose, grip=None, dry_run=False, speed=None):
        target = _rigid_pose(pose, "target pose")
        speed_v = self._speed(speed)
        opening = self._opening(grip)
        dry_run = bool(dry_run)
        if not dry_run:
            self._motion_gate("arm motion")
        plan = self.controller.plan_goto(target, speed_v)
        if dry_run:
            ok, why = self.controller.check_plan(plan)
            self.log({"kind": "lumos_preflight", "op": "goto", "dry_run": True, "ok": bool(ok), "why": why,
                      "target_tcp": np.round(target[:3, 3], 5).tolist(), "speed_m_s": speed_v,
                      "duration_s": round(float(plan.get("duration_s", 0.0)), 3)})
            return self._dry(ok, why, plan)
        self._check_budget("goto", self._cost(plan))
        ok, why = self.controller.check_plan(plan)
        if not ok:
            self.log({"kind": "lumos_preflight", "op": "goto", "dry_run": False, "ok": False, "why": why})
            return self._refuse(why)
        self.log({"kind": "lumos_preflight", "op": "goto", "ok": True, "why": why,
                  "duration_s": round(float(plan.get("duration_s", 0.0)), 3)})
        elapsed = self._execute(plan, opening)
        res = self._result_after_motion(plan, end=target, elapsed=elapsed, grip=opening,
                                        why="StarTouch move_p executed (workspace/table/IK preflight OK)")
        self.log({"kind": "lumos_goto", "target": np.round(target[:3, 3], 5).tolist(), "steps": res["steps"],
                  "reached": res["reached"], "blocked": res["blocked"], "err_m": round(res["err_m"], 5),
                  "err_deg": round(res["err_deg"], 2), "grip": opening, "speed_m_s": speed_v})
        return self.reply(res)

    def arc(self, center, axis, angle, grip=None, dry_run=False, speed=None):
        c = _point3(center, "arc center")
        a = _point3(axis, "arc axis")
        norm = float(np.linalg.norm(a))
        if norm < 1e-9:
            raise Refused("arc axis must be a nonzero direction")
        a = a / norm
        try:
            angle = float(angle)
        except (TypeError, ValueError):
            raise Refused("arc angle is a number of radians") from None
        if not math.isfinite(angle) or angle == 0.0 or abs(angle) > math.pi + 1e-6:
            raise Refused("arc angle is between -180 and 180 degrees (not 0); turn further in a second arc")
        speed_v = self._speed(speed)
        opening = self._opening(grip)
        dry_run = bool(dry_run)
        if not dry_run:
            self._motion_gate("arm motion")
        plan = self.controller.plan_arc(c, a, angle, speed_v)
        end = plan["target"]
        if dry_run:
            ok, why = self.controller.check_plan(plan)
            self.log({"kind": "lumos_preflight", "op": "arc", "dry_run": True, "ok": bool(ok), "why": why,
                      "angle_deg": round(math.degrees(angle), 2), "speed_m_s": speed_v})
            return self._dry(ok, why, plan, end=end)
        self._check_budget("arc", self._cost(plan))
        ok, why = self.controller.check_plan(plan)
        if not ok:
            self.log({"kind": "lumos_preflight", "op": "arc", "dry_run": False, "ok": False, "why": why})
            return self._refuse(why, end=end)
        self.log({"kind": "lumos_preflight", "op": "arc", "ok": True, "why": why,
                  "angle_deg": round(math.degrees(angle), 2)})
        elapsed = self._execute(plan, opening)
        res = self._result_after_motion(plan, end=end, elapsed=elapsed, grip=opening,
                                        why="StarTouch move_p executed the sampled arc (preflight OK)")
        res["end"] = np.asarray(end, dtype=float)
        res["angle_deg"] = round(math.degrees(angle), 2)
        res["center"] = c.tolist()
        res["axis"] = a.tolist()
        self.log({"kind": "lumos_arc", "center": c.tolist(), "axis": a.tolist(),
                  "angle_deg": round(math.degrees(angle), 2), "steps": res["steps"], "reached": res["reached"],
                  "blocked": res["blocked"], "err_m": round(res["err_m"], 5), "err_deg": round(res["err_deg"], 2)})
        return self.reply(res)

    def gripper(self, opening):
        g = self._opening(opening)
        if g is None:
            raise Refused("gripper opening is 0..1, 'open' or 'close'")
        self._motion_gate("gripper motion")
        if self.step_limit is not None and self.step >= self.step_limit:
            raise MotionDisabled("Gripper command exceeds the remaining action budget")
        before = self._width()
        started = time.monotonic()
        try:
            self.controller.set_gripper(g)
        except BaseException as exc:
            self.failure = f"StarTouch gripper command failed: {type(exc).__name__}: {exc}"
            try:
                self.refresh()
            except Exception:  # noqa: BLE001
                pass
            self.log({"kind": "lumos_gripper_failed", "opening": g, "error": f"{type(exc).__name__}: {exc}"})
            if isinstance(exc, Exception):
                raise RuntimeError(self.failure) from exc
            raise
        elapsed = time.monotonic() - started
        self.command_opening = float(g)
        self.refresh()
        width = float(self.proprio["width"])
        steps = max(1, int(math.ceil(elapsed * 15.0)))
        if self.step_limit is not None:
            steps = min(steps, max(1, int(self.step_limit) - self.step))
        self.step += steps
        # ``level`` is the target level (as the benchmark's robot backend reports a completed command):
        # holding is inferred by ArmHost from the measured width.  ``goal`` is in level space too
        # (level = 1 - 2 * opening, so an opening of 0 gives goal +1; 1 gives goal -1).
        level = 1.0 - 2.0 * g
        res = {"width": width, "level": level, "goal": level, "steps": steps,
               "before_width_m": round(before, 4),
               "measured_opening": float(self.snapshot.get("opening", 0.0)),
               "elapsed_s": round(elapsed, 3)}
        self.log({"kind": "lumos_gripper", "opening": g, "width_m": round(width, 4), "steps": steps,
                  "elapsed_s": round(elapsed, 3)})
        return self.reply(res)

    def home(self):
        self._motion_gate("arm motion")
        goal = np.asarray(self.home_tcp, dtype=float).copy()
        speed_v = self._speed(None)
        plan = self.controller.plan_goto(goal, speed_v)
        # Explicit home() belongs to the same special departure/parking policy as
        # the live-session auto-home path.
        plan["op"] = "home"
        ok, why = self.controller.check_plan(plan)
        if not ok:
            self.log({"kind": "lumos_preflight", "op": "home", "ok": False, "why": why})
            self.refresh()
            actual = self.proprio["tcp"]
            err_m = float(np.linalg.norm(actual[:3, 3] - goal[:3, 3]))
            err_deg = float(turn_deg(actual[:3, :3], goal[:3, :3]))
            res = {"moved": False, "reached": False, "blocked": True, "steps": 0, "err_m": err_m,
                   "err_deg": err_deg, "reach": {"ok": False, "why": why}, "goal": goal,
                   "home_m": err_m, "home_deg": err_deg}
            return self.reply(res)
        self._check_budget("home", self._cost(plan))
        self.log({"kind": "lumos_preflight", "op": "home", "ok": True, "why": why,
                  "duration_s": round(float(plan.get("duration_s", 0.0)), 3)})
        elapsed = self._execute(plan, None)
        res = self._result_after_motion(plan, end=goal, elapsed=elapsed, grip=None,
                                        why="StarTouch move_p returned to the start pose (preflight OK)")
        res.update({"goal": goal, "home_m": res["err_m"], "home_deg": res["err_deg"]})
        self.log({"kind": "lumos_home", "steps": res["steps"], "reached": res["reached"],
                  "blocked": res["blocked"], "home_m": round(res["home_m"], 5),
                  "home_deg": round(res["home_deg"], 2)})
        return self.reply(res)

    def wait(self, n):
        if isinstance(n, bool) or not isinstance(n, (int, float)) or int(n) != n:
            raise Refused(f"wait(n): n is a whole number of steps, 1..{WAIT_MAX}")
        n = int(n)
        if not 1 <= n <= WAIT_MAX:
            raise Refused(f"wait(n): n is a whole number of steps, 1..{WAIT_MAX}")
        self._check_budget("wait", n)
        for _ in range(n):
            stop = getattr(self.controller, "stop_request", None)
            if stop is not None:
                stop.check()
            time.sleep(1.0 / 15.0)
            self.step += 1
        return self.reply({"steps": n})

    # -- helpers used by ArmHost -----------------------------------------------------------------
    def _width(self) -> float:
        return float(self.proprio["width"])


class LumosHost(ArmHost):
    """``ArmHost`` over a real Lumos R1, a D435i global camera and a D405 wrist camera."""

    public = CALLS
    cams = (GLOBAL, WRIST)
    aliases = dict(DEFAULT_ALIASES)
    #: 8 cm nominal parallel-gripper stroke (opening 1 -> 0.08 m between the pads)
    finger_stroke_m = 0.08
    #: one budget step = 1/15 s of real time
    step_s = 1.0 / 15.0
    unreachable_note = ("from here the arm cannot get there: ask for another pitch, height or approach, or move "
                        "to a free-space waypoint first")
    home_note = "robot.home() first, then the same move: from the start pose the arm gets there"
    stalled_advice = "ask for another pitch or height, or approach from another side"
    stretched_advice = "ask for another pitch or height"

    def __init__(self, controller, cameras, instruction, *, step_limit=2000, attach=lambda *a: None,
                 log=lambda event: None, record_state=lambda event: None, sam3_url=""):
        self.controller = controller
        self.cameras = cameras
        self.record_state = record_state or (lambda event: None)
        self.bridge = LumosBridge(controller, instruction, step_limit, log=log)
        cameras.step = 0
        cameras.refresh(self.cams, step=0)
        scene = None
        if sam3_url:
            scene = DepthScene(sam3_url, cams=list(self.cams), check_cam=cameras.name, log=log)
        opened = {"facts": self.bridge.facts, "start": self.bridge.proprio,
                  "level": 1.0 - 2.0 * self.bridge.command_opening}
        super().__init__(self.bridge, opened, scene=scene, attach=attach, log=log)
        self.camera_names = list(self.cams)
        # Exact rotation kept for gotos that do not name angles (the start pose need not be top-down).
        self.asked_rotation = self.start_tcp[:3, :3].copy()
        width = self._width()
        if self.bridge.command_opening <= 0.02:
            self.holding = width > HOLD_MIN_M
            self.held_width = self.grasp_width = width if self.holding else None

    # -- state / dispatch ------------------------------------------------------------------------
    @property
    def step(self):
        return self.bridge.step

    @property
    def over(self):
        return self.bridge.over

    def dispatch(self, name, args, kwargs):
        self.cameras.step = self.step
        try:
            result = super().dispatch(name, args, kwargs)
        except MotionDisabled as exc:
            raise CallFailed("NotExecuted", str(exc)) from exc
        except (RuntimeError, TimeoutError) as exc:
            raise CallFailed("RobotError", str(exc)) from exc
        except ValueError as exc:
            raise CallFailed("ValueError", str(exc)) from exc
        if name in MOTIONS and not kwargs.get("dry_run"):
            self.cameras.invalidate()
            self._record()
        elif name in ("state", "wait"):
            self._record()
        return result

    def _record(self):
        try:
            s = self.controller.snapshot()
        except Exception:  # noqa: BLE001 - recording must never break a call
            return
        row = {"profile": "lumos", "step": self.step, "step_limit": self.bridge.step_limit,
               "T_base_tcp": np.asarray(s["tcp"], dtype=float).tolist(),
               "joints_rad": np.asarray(s["q"], dtype=float).tolist(),
               "joint_velocities_rad_s": np.asarray(s["dq"], dtype=float).tolist(),
               "gripper_width_m": float(s["width"]), "gripper_opening": float(s["opening"]),
               "read_only": not self.controller.allow_motion,
               "write_calls": int(getattr(self.controller, "write_calls", 0))}
        try:
            self.record_state(row)
        except Exception:  # noqa: BLE001
            pass

    # -- pictures --------------------------------------------------------------------------------
    def views(self, cams=None):
        names = list(self.cams) if cams is None else ([cams] if isinstance(cams, str) else list(cams))
        return self.cameras.cached(names, step=self.step)

    def pictures(self):
        return {cam: view.image for cam, view in self.views().items()}

    def _look(self, cams="all", **kwargs):
        names = list(self.cams) if cams in ("all", None) else [cams] if isinstance(cams, str) else list(cams)
        names = [self.check_cam(c) for c in names]
        self.cameras.refresh(names, step=self.step)
        return super()._look(cams, **kwargs)

    def _image(self, cam):
        name = self.check_cam(cam)
        return self.cameras.refresh([name], step=self.step)[name].image.copy()

    def _depth(self, cam):
        name = self.check_cam(cam)
        return self.cameras.refresh([name], step=self.step)[name].depth.copy()

    def _camera(self, cam):
        name = self.check_cam(cam)
        return self.views([name])[name].camera.info()

    def _to_pixel(self, xyz, cam):
        name = self.check_cam(cam)
        px = self.views([name])[name].camera.pixel(point_of(xyz))
        return None if px is None else (round(px[0], 1), round(px[1], 1))

    def _to_world(self, cam, xy, *, z=None, pair=None):
        name = self.check_cam(cam)
        wrist_self = self.cameras.wrist_depth_source == "self"
        if name == WRIST and not wrist_self:
            raise Refused(
                "to_world: the wrist camera has no depth of its own (its depth picture is the global camera's, "
                "not aligned to wrist pixels or pose); use over_shoulder for 3-D points and the wrist for RGB")
        names = [name]
        if pair is not None:
            if not (isinstance(pair, (tuple, list)) and len(pair) == 2 and isinstance(pair[0], str)):
                raise Refused("to_world(pair=...): give (cam2, (x2, y2))")
            pair_cam = self.check_cam(pair[0])
            if pair_cam == WRIST and not wrist_self:
                raise Refused("to_world(pair=...): the wrist camera has no depth/geometry of its own; "
                              "use over_shoulder")
            names.append(pair_cam)
        return spot(self.views(names), name, xy, z=z, pair=pair, check_cam=self.check_cam)

    # -- measurement: 3-D geometry from any RGB-D camera (wrist only with self depth) --------------
    def _measure(self, target, *, cams="auto"):
        wrist_self = self.cameras.wrist_depth_source == "self"
        if cams in (None, "auto", "all"):
            allowed = [GLOBAL]
        else:
            requested = [cams] if isinstance(cams, str) else list(cams)
            allowed = []
            for c in requested:
                name = self.check_cam(c)
                if name not in allowed:
                    allowed.append(name)
            if WRIST in allowed and not wrist_self:
                raise Refused(
                    "measure: the wrist camera has no depth of its own (its depth picture is the global camera's, "
                    "not aligned to wrist pixels); measure from over_shoulder (cams='auto' does that) and use the "
                    "wrist for close-up RGB")
        if not wrist_self:
            wrist_message = (
                "measure: the wrist picture carries the global camera's depth, not a wrist depth map; "
                "measure the object from over_shoulder (robot.find('over_shoulder', ...))")
            if isinstance(target, (tuple, list)) and len(target) == 2 and isinstance(target[0], str):
                if self.check_cam(target[0]) == WRIST:
                    raise Refused(wrist_message)
            masks = []
            if isinstance(target, RR.Mask):
                masks = [target]
            elif isinstance(target, RR.Thing):
                masks = list((target.masks or {}).values())
            elif isinstance(target, (list, tuple)) and target and all(isinstance(m, RR.Mask) for m in target):
                masks = list(target)
            if any(getattr(m, "cam", None) == WRIST for m in masks):
                raise Refused(wrist_message)
        return super()._measure(target, cams=allowed)

    # -- motion: preserve the exact orientation when no angles are named --------------------------
    def _move(self, res, target, angles, dry_run, rot=None):
        move = super()._move(res, target, angles, dry_run, rot=rot)
        if dry_run and move.steps_left is not None and "estimated_steps" in res:
            cost = res["estimated_steps"]
            note = f"Execution needs about {cost} steps, {move.steps_left} left."
            if cost > move.steps_left:
                note += " Over budget. Do not execute this plan."
            move.notes.append(note)
        return move

    def _goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None, dry_run=False):
        if any(a is not None for a in (pitch, yaw, roll)):
            move = super()._goto(xyz, by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip, speed=speed,
                                 dry_run=dry_run)
            if not dry_run and move.moved:
                # ArmHost updated self.asked to the requested angles; mirror the exact requested matrix.
                self.asked_rotation = rotation_of(*self.asked)
            return move
        tcp = self._tcp().copy()
        p = tcp[:3, 3].copy() if xyz is None else point_of(xyz)
        if by is not None:
            p = p + vector_of(by, "by")
        pose = tcp.copy()
        pose[:3, 3] = p
        pose[:3, :3] = self.asked_rotation
        opening = None if grip is None else opening_of(grip)
        v = speed_of(speed)
        res = self._call("goto", pose=pose, grip=opening, dry_run=bool(dry_run), speed=v)["result"]
        angles = shown_near(self.asked_rotation, self.asked)
        move = self._move(res, p, angles, bool(dry_run), rot=pose[:3, :3])
        self.log({"kind": "goto", "target": p, "angles": angles, "target_rotation": pose[:3, :3].copy(),
                  "grip": opening, "speed": v, "dry_run": bool(dry_run), "result": brief(res),
                  "exact_rotation": True})
        if res.get("moved"):
            if not dry_run and opening is not None:
                self._grip_asked(opening, tcp)
            if not dry_run:
                if move.reached and not move.blocked:
                    self.asked_rotation = pose[:3, :3].copy()
                else:
                    self.asked_rotation = self._tcp()[:3, :3].copy()
                self.asked = no_roll(shown_angles(self.asked_rotation))
        elif not dry_run:
            raise CallFailed("NotExecuted", str(move))
        return move

    def _arc(self, center, angle, *, axis=(0.0, 0.0, 1.0), grip=None, speed=None, dry_run=False):
        move = super()._arc(center, angle, axis=axis, grip=grip, speed=speed, dry_run=dry_run)
        if move.moved and not dry_run:
            actual = self._tcp()[:3, :3].copy()
            if move.reached and not move.blocked:
                self.asked_rotation = actual
            else:
                self.asked_rotation = actual
                self.asked = shown_angles(actual)
        return move

    def _home(self):
        out = super()._home()
        if out.blocked:
            self.asked_rotation = self._tcp()[:3, :3].copy()
            self.asked = no_roll(shown_angles(self.asked_rotation))
        else:
            self.asked_rotation = self.start_tcp[:3, :3].copy()
            self.asked = no_roll(shown_angles(self.asked_rotation))
        return out

    # -- facts / task ----------------------------------------------------------------------------
    def task(self):
        return dict(self.facts, read_only=not self.controller.allow_motion, step=self.step,
                    step_limit=self.bridge.step_limit, home_offset=self.home_offset(),
                    camera_names=list(self.cameras.host_names),
                    wrist_depth_source=self.cameras.wrist_depth_source)
