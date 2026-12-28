"""Terminal keys, slow return reference and two-slot trajectory journal; no SDK imports."""
import json
import math
from pathlib import Path
import select
import sys
import termios
import time
import tty
import numpy as np


class TerminalKeys:
    def __enter__(self):
        if not sys.stdin.isatty():
            raise RuntimeError('Interactive test requires an SSH terminal (ssh -t)')
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)  # retain signals, no Enter required
        return self

    def poll(self):
        return sys.stdin.read(1).lower() if select.select([sys.stdin], [], [], 0)[0] else None

    def __exit__(self, *args):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)


def slow_return_step(previous, reference, period=.02, speed_deg_s=10):
    """Only joints return; keep current gripper command to avoid dropping an object."""
    previous = np.asarray(previous, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if previous.shape != (7,) or reference.shape != (7,) or not np.isfinite(previous).all() or not np.isfinite(reference).all():
        raise ValueError('Invalid return reference')
    target = previous.copy()
    budget = math.radians(speed_deg_s) * period
    target[:6] += np.clip(reference[:6] - previous[:6], -budget, budget)
    return target


class TrajectoryJournal:
    """Overwrite only two explicitly owned slots. Never delete trial/dataset folders."""
    def __init__(self, root, trial):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        slots = [self.root / f'trajectory_{i}.jsonl' for i in range(2)]
        self.path = next((p for p in slots if not p.exists()),
                         min(slots, key=lambda p: p.stat().st_mtime if p.exists() else -1))
        if self.path.is_symlink():
            raise ValueError('Refusing trajectory symlink')
        self.stream = self.path.open('w', encoding='utf8')
        self.count = 0
        self.bytes = 0
        self.first = self.last = None
        self.error_sum = np.zeros(6)
        self.error_max = np.zeros(6)
        self.previous = None
        self.peak_target_velocity = np.zeros(6)
        self.trial = str(trial)
        self.last_flush = time.monotonic()

    def write(self, row):
        encoded = json.dumps(row, ensure_ascii=False) + '\n'
        self.bytes += len(encoded.encode('utf8'))
        if self.bytes > 10 * 1024 * 1024:
            return  # bounded logging must not disable a supporting arm
        self.stream.write(encoded)
        now = time.monotonic()
        if now - self.last_flush >= 1.0:
            self.stream.flush()
            self.last_flush = now
        state = np.asarray(row['state'])
        sent = np.asarray(row['sent_action'])
        if self.first is None: self.first = state.copy()
        self.last = state.copy()
        error = np.abs(sent[:6] - state[:6])
        self.error_sum += error; self.error_max = np.maximum(self.error_max, error)
        if self.previous is not None:
            t, old = self.previous
            if row['t'] > t:
                self.peak_target_velocity = np.maximum(self.peak_target_velocity,
                    np.abs(sent[:6] - old[:6]) / (row['t'] - t))
        self.previous = (row['t'], sent)
        self.count += 1

    def close(self):
        self.stream.flush()
        self.stream.close()
        report = {'trial': self.trial, 'samples': self.count,
                  'mean_target_feedback_error_deg': np.rad2deg(self.error_sum / max(self.count, 1)).tolist(),
                  'max_target_feedback_error_deg': np.rad2deg(self.error_max).tolist(),
                  'peak_sent_target_velocity_deg_s': np.rad2deg(self.peak_target_velocity).tolist(),
                  'end_minus_initial_feedback_deg': None if self.first is None else np.rad2deg(self.last[:6]-self.first[:6]).tolist(),
                  'notes': ['Feedback is SDK cache, not guaranteed new CAN sample',
                            'Trajectory similarity does not establish task success']}
        destination = self.path.with_suffix('.analysis.json')
        if destination.is_symlink(): raise ValueError('Refusing analysis symlink')
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
