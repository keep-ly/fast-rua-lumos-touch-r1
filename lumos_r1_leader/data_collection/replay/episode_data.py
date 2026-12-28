"""Read-only LeRobot v3 episode reader used by the product replay entry."""
import json
from pathlib import Path

import numpy as np


EXPECTED_NAMES = [f"joint_{i}.position" for i in range(1, 7)] + ["gripper.position"]


def validate_episode(rows, fps):
    rows = sorted(rows, key=lambda row: int(row["frame_index"]))
    if not rows or not np.isfinite(fps) or fps <= 0:
        raise ValueError("数据组为空或FPS无效")
    if [int(row["frame_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError("Episode帧编号缺失或重复")
    times = np.asarray([row["timestamp"] for row in rows], dtype=float)
    actions = np.asarray([row["action"] for row in rows], dtype=float)
    states = np.asarray([row["observation.state"] for row in rows], dtype=float)
    if actions.shape != (len(rows), 7) or states.shape != actions.shape:
        raise ValueError("回放要求七维action和state")
    if not all(np.isfinite(value).all() for value in (times, actions, states)):
        raise ValueError("数据中存在非有限数值")
    if abs(times[0]) > 1e-5 or (len(times) > 1 and np.any(np.diff(times) <= 0)):
        raise ValueError("Episode时间必须从0开始并严格递增")
    if not np.allclose(times, np.arange(len(rows)) / fps, atol=1e-4, rtol=0):
        raise ValueError("Episode时间戳与元数据FPS不一致")
    if np.any((actions[:, 6] < 0) | (actions[:, 6] > 1)):
        raise ValueError("夹爪目标超出0～1接口范围")
    return times, actions, states


def load_episode(root, episode):
    import pyarrow.parquet as pq

    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise ValueError("只支持LeRobot v3.0数据集")
    for name in ("action", "observation.state"):
        if info["features"][name].get("names") != EXPECTED_NAMES:
            raise ValueError("关节或夹爪字段顺序与Lumos单臂格式不一致")
    if not 0 <= episode < int(info["total_episodes"]):
        raise ValueError("Episode编号超出数据集范围")
    rows = []
    for file in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(
            file,
            columns=["episode_index", "frame_index", "timestamp", "action", "observation.state"],
            filters=[("episode_index", "=", episode)],
        )
        rows.extend(table.to_pylist())
    times, actions, states = validate_episode(rows, float(info["fps"]))
    return info, times, actions, states


def sample_index(times, elapsed):
    return int(np.clip(np.searchsorted(times, elapsed, side="right") - 1, 0, len(times) - 1))
