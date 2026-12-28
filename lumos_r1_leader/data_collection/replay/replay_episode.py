"""LeRobot动作真机回放；默认仅预检，只有--execute才连接机械臂。"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from episode_data import load_episode, sample_index
from lumos_adapter import LumosAdapter, load_guard


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARRIVAL_TOLERANCE_DEG = 3.0


def slow_joint_target(previous, reference):
    target = previous.copy()
    target[:6] += np.clip(reference[:6] - previous[:6], -np.deg2rad(0.2), np.deg2rad(0.2))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--limits", default=str(PROJECT_ROOT / "inference_control/config/limits.json"))
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--can", default="can1")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm")
    parser.add_argument("--output")
    args = parser.parse_args()

    if not np.isfinite(args.speed) or not 0 < args.speed <= 1:
        parser.error("--speed必须大于0且不超过1")
    info, times, actions, states = load_episode(args.root, args.episode)
    guard = load_guard(args.limits)
    if np.any((actions[:, :6] < guard.lower[:6] - 1e-9) | (actions[:, :6] > guard.upper[:6] + 1e-9)):
        raise ValueError("记录动作超出当前从臂软件限位，拒绝回放")

    report = {
        "dataset": str(Path(args.root).resolve()),
        "episode": args.episode,
        "frames": len(times),
        "dataset_fps": info["fps"],
        "speed": args.speed,
        "source": "action",
        "first_action": actions[0].tolist(),
        "first_state": states[0].tolist(),
        "last_action": actions[-1].tolist(),
        "all_actions_within_joint_bounds": True,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        print("PRECHECK_OK：只读取并检查数据，未导入SDK、未使能、未运动。")
        return
    expected = f"REPLAY_EPISODE_{args.episode}"
    if args.confirm not in ("REPLAY_EPISODE", expected):
        parser.error(f"真机回放必须使用 --confirm REPLAY_EPISODE（或更严格的{expected}）")
    if not sys.stdin.isatty():
        parser.error("真机回放必须在交互式SSH终端运行")

    sys.path[:0] = [str(PROJECT_ROOT / "inference_control/runtime"), str(PROJECT_ROOT / "inference_control")]
    from act_trial_controls import TerminalKeys

    output = Path(args.output) if args.output else PROJECT_ROOT / "var/replay" / time.strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    (output / "preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    adapter = LumosAdapter(guard)
    status = "initializing"
    commands = 0
    trajectory = (output / "trajectory.jsonl").open("x", encoding="utf-8")
    try:
        print("SDK初始化将使能从臂。先支撑机械臂；初始化完成后按Space对齐首帧。", flush=True)
        startup = adapter.connect(args.can)
        target = startup.copy()
        mode = "hold"
        elapsed = 0.0
        frame_index = None
        move_started = 0.0
        with TerminalKeys() as keys:
            print("[Space]对齐/开始/续播；[s]暂停保持；[r]返回启动姿态；保持阶段[q]退出失能。", flush=True)
            while True:
                key = keys.poll()
                if key == "q" and mode in ("hold", "ready", "paused", "done"):
                    break
                if key == "s":
                    if mode == "playing":
                        elapsed = (time.monotonic() - anchor) * args.speed
                    mode = "paused"
                    target = adapter.feedback()
                    print("已暂停并保持使能。", flush=True)
                elif key == "r":
                    mode = "return"
                    move_started = time.monotonic()
                    print("正在缓慢返回本程序启动姿态；按s可中止并保持。", flush=True)
                elif key == " ":
                    if mode in ("hold", "done"):
                        mode = "align"
                        move_started = time.monotonic()
                        elapsed = 0.0
                        frame_index = None
                        print("正在缓慢对齐首个记录动作。", flush=True)
                    elif mode in ("ready", "paused"):
                        anchor = time.monotonic() - elapsed / args.speed
                        mode = "playing"
                        print("开始/继续回放。", flush=True)

                state = adapter.feedback()
                if mode in ("align", "return"):
                    reference = actions[0] if mode == "align" else startup
                    target = slow_joint_target(adapter.dispatcher.previous, reference)
                    if np.max(np.abs(state[:6] - reference[:6])) < np.deg2rad(ARRIVAL_TOLERANCE_DEG):
                        target = reference.copy()
                        if mode == "return":
                            target[6] = 0.0
                        mode = "ready" if mode == "align" else "hold"
                        print("对齐完成；按Space开始回放，或支撑后按q退出。", flush=True)
                    elif time.monotonic() - move_started > 60:
                        mode = "hold"
                        target = state.copy()
                        print("对齐超过60秒，已停止移动并保持使能。", flush=True)
                elif mode == "playing":
                    elapsed = (time.monotonic() - anchor) * args.speed
                    frame_index = sample_index(times, elapsed)
                    target = actions[frame_index].copy()
                    if elapsed >= times[-1] + 1 / float(info["fps"]):
                        mode = "done"
                        print("本组回放完成，保持末目标；按r归位或支撑后按q退出。", flush=True)

                sent, changes = adapter.send(target)
                commands += 1
                trajectory.write(json.dumps({
                    "host_time": time.monotonic(), "mode": mode,
                    "dataset_frame_index": frame_index, "dataset_elapsed": elapsed,
                    "state": state.tolist(), "requested_action": target.tolist(),
                    "sent_action": sent.tolist(), "guard": changes,
                }, ensure_ascii=False) + "\n")
                trajectory.flush()
        status = "completed"
    except BaseException as exc:
        status = f"failed: {type(exc).__name__}: {exc}"
        raise
    finally:
        trajectory.close()
        print("退出：调用官方cleanup，可能失能，请支撑机械臂。", flush=True)
        try:
            adapter.close()
        finally:
            (output / "summary.json").write_text(
                json.dumps({**report, "status": status, "commands": commands}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print("REPORT:", output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
