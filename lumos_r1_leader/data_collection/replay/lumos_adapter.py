"""Product-local adapter between replay targets and the official Lumos SDK."""
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_ROOT = PROJECT_ROOT / "inference_control/runtime"
NATIVE_ROOT = PROJECT_ROOT / "teleoperation/vendor/native"
VENDOR_ROOT = PROJECT_ROOT / "teleoperation/vendor"


def load_guard(limits):
    sys.path.insert(0, str(RUNTIME_ROOT))
    sys.path.insert(0, str(PROJECT_ROOT / "inference_control"))
    from act_motion_guard import ActMotionGuard

    return ActMotionGuard(limits_file=limits)


class LumosAdapter:
    def __init__(self, guard):
        self.guard = guard
        self.arm = None
        self.dispatcher = None

    def connect(self, can_interface):
        sys.path[:0] = [str(NATIVE_ROOT), str(VENDOR_ROOT), str(RUNTIME_ROOT), str(PROJECT_ROOT / "inference_control")]
        from startouchclass import SingleArm
        from act_motion_guard import GuardedActDispatcher

        self.arm = SingleArm(can_interface_=can_interface, gripper=True, enable_fd_=False)
        time.sleep(2)
        state = self.feedback()
        self.dispatcher = GuardedActDispatcher(self.arm, state, guard=self.guard, rate_hz=50)
        return state

    def feedback(self):
        state = np.r_[self.arm.get_joint_positions(), self.arm.get_gripper_position()].astype(float)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise RuntimeError("SDK反馈不是有效的七维状态")
        return state

    def send(self, target):
        previous_send = self.dispatcher.last_send
        if previous_send is not None:
            time.sleep(max(0, previous_send + 0.02 - time.monotonic()))
        return self.dispatcher.send(target)

    def close(self):
        if self.arm is not None:
            self.arm.cleanup()
