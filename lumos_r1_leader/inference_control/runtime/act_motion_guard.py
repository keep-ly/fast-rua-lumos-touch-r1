"""Shared command-position and command-rate bounds. No hardware imports."""
from product_paths import product_path as _product_path
import math
import re
from pathlib import Path
import numpy as np
MAX_VELOCITY_DEG_S = (300.0, 300.0, 300.0, 1000.0, 1000.0, 1000.0)
POSITION_MARGIN_DEG = 2.0

class ActMotionGuard:

    def __init__(self, limits_file=_product_path('inference_control/config/limits.json')):
        import json
        data = json.loads(Path(limits_file).read_text())
        rows = [(str(x['joint']), str(x['lower_deg']), str(x['upper_deg'])) for x in data['joints']]
        if [int(x[0]) for x in rows] != list(range(1, 7)):
            raise ValueError('Expected six measured follower limits')
        self.measured_lower = np.array([math.radians(float(x[1])) for x in rows] + [0.0])
        self.measured_upper = np.array([math.radians(float(x[2])) for x in rows] + [1.0])
        self.lower = self.measured_lower.copy()
        self.upper = self.measured_upper.copy()
        self.lower[:6] -= math.radians(POSITION_MARGIN_DEG)
        self.upper[:6] += math.radians(POSITION_MARGIN_DEG)
        self.max_velocity = np.deg2rad(MAX_VELOCITY_DEG_S)

    def apply(self, action, previous, dt):
        action = np.asarray(action, dtype=np.float64)
        previous = np.asarray(previous, dtype=np.float64)
        if action.shape != (7,) or previous.shape != (7,) or (not np.isfinite(action).all()) or (not np.isfinite(previous).all()):
            raise ValueError('Expected finite seven-channel action and previous target')
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Command period must be finite and positive')
        if np.any(previous[:6] < self.lower[:6] - 1e-09) or np.any(previous[:6] > self.upper[:6] + 1e-09):
            raise ValueError('Initial joint seed is outside measured bounds; cannot satisfy both bounds')
        positioned = np.clip(action, self.lower, self.upper)
        bounded = positioned.copy()
        step = self.max_velocity * dt
        bounded[:6] = previous[:6] + np.clip(positioned[:6] - previous[:6], -step, step)
        return (bounded, {'position_changed': (positioned != action).tolist(), 'velocity_changed': (bounded != positioned).tolist()})

class GuardedActDispatcher:
    """Adapter for an already-created official SingleArm. Never enables it.

    The owner must schedule send() at the control rate and manage lifecycle.
    Repeated/early calls are rejected, not queued or burst-dispatched.
    """

    def __init__(self, arm, initial_feedback, guard=None, rate_hz=50.0, clock=None, monitor=None):
        import time
        if not math.isfinite(rate_hz) or rate_hz <= 0:
            raise ValueError('Invalid control rate')
        self.arm = arm
        self.guard = guard or ActMotionGuard()
        self.period = 1.0 / rate_hz
        self.previous = np.asarray(initial_feedback, dtype=float).copy()
        self.guard.apply(self.previous, self.previous, self.period)
        self.clock = clock or time.monotonic
        self.last_send = None
        self.monitor = monitor

    def send(self, action):
        now = self.clock()
        if self.last_send is not None and now - self.last_send < self.period - 1e-09:
            raise ValueError('Dispatch faster than the configured control rate')
        bounded, changes = self.guard.apply(action, self.previous, self.period)
        result = self.arm.set_joint_raw(bounded[:6].tolist(), [0.0] * 6)
        if result is False:
            raise RuntimeError('Official joint dispatch reported failure')
        if self.monitor:
            self.monitor.event('sdk.joint_command_completed')
        self.previous = bounded.copy()
        self.last_send = self.clock()
        self.arm.setGripperPosition(float(bounded[6]))
        if self.monitor:
            self.monitor.event('sdk.gripper_command_completed')
            self.monitor.event('control.dispatch_completed')
        return (bounded, changes)
