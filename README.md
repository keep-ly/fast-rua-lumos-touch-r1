# Fast-RUA + Lumos Touch R1

这是一个面向 Lumos Touch R1 机械臂的 Fast-RUA 部署包，包含已经完成适配的 Fast-RUA harness、StarTouch SDK、起步与归位运动优化，以及部署说明。

仓库适合在一台 AGX 负责相机和机械臂控制，在一台 RTX 5090 负责 Fast-RUA、vLLM 和 SAM3 的分体式部署。

## 仓库内容

```text
Fast-RUA-main/       Fast-RUA 源码和 Lumos R1 适配
startouch_sdk-ready/ StarTouch SDK 源码、Python 扩展和运行库
lumos_r1_leader/     主从臂工程源码中的可复用部分
deployment/          通用部署辅助脚本
docs/deployment/     部署 runbook
docs/reports/        适配与运动优化报告
```

## 未随仓库提供的现场文件

以下文件必须由每套新机械臂现场生成或自行准备。

- 相机内参、外参和深度尺度
- 机械臂 TCP、夹爪参数、home 位姿、桌面高度和工作空间
- 项目专用 URDF、相机支架和夹爪 CAD 文件
- Fast-RUA、SAM3 和其他模型权重
- 现场日志、运行结果和原始数据

SDK 的源码、Python 扩展和运行库保留在 `startouch_sdk-ready` 中。URDF 文件统一不随仓库上传，使用者需要从对应 SDK 发行包取得基础 URDF，项目专用 URDF 则由现场自行准备。项目专用 URDF 不会被当作通用标定结果使用。

## 快速开始

先克隆仓库并进入项目目录。

```bash
git clone git@github.com:keep-ly/fast-rua-lumos-touch-r1.git
cd fast-rua-lumos-touch-r1
```

在 AGX 上安装 SDK 依赖和 Fast-RUA 依赖。

```bash
cd startouch_sdk-ready
python3 -m pip install -r requirements.txt
cd ../Fast-RUA-main
python3 -m pip install -r requirements.txt
```

复制运行配置模板，并设置现场路径。

```bash
cp harness/config/lumos.public.example.json harness/config/lumos.local.json
cp harness/config/lumos.settings.example.json harness/config/lumos.settings.local.json
export LUMOS_VENDOR="$PWD/../startouch_sdk-ready"
```

然后按照 [部署 Runbook](docs/deployment/lumos_r1_runbook.md) 完成相机、TCP、home 位姿和工作空间标定。标定文件生成后放入 `Fast-RUA-main/harness/calibration/`，再执行只读检查。

```bash
cd Fast-RUA-main
ROBOT_CONFIG=harness/config/lumos.local.json \
LUMOS_VENDOR="$PWD/../startouch_sdk-ready" \
bash examples/eval/eval_lumos_real.sh
```

5090 侧请先下载模型权重和 SAM3 权重，再按 Runbook 启动推理服务。AGX 侧完成 SSH 隧道后，先进行只读检查，确认 TCP 投影、相机画面和 SDK 版本正确，再设置 `ALLOW_MOTION=1` 进行低速实测。

## 当前运动配置

起步和 `home()` / `finish()` 归位单独使用连续关节路径模式。

```json
"motion_angular_speed_rad_s": 0.15,
"motion_first_move_and_auto_home": {
  "mode": "joint",
  "speed_percent": 0.03
}
```

普通任务中的抓取与放置动作继续使用原有 Cartesian `move_p` 路径。当前参数优先降低电机和关节的卡顿声音，再通过实测逐步提高起步/归位的 `speed_percent`。

## 文档

- [部署 Runbook](docs/deployment/lumos_r1_runbook.md)
- [适配与优化报告](docs/reports/lumos_r1_fast_rua_optimization_report.md)
- [SDK 安装说明](startouch_sdk-ready/README_INSTALL.md)
- [Fast-RUA 适配配置](Fast-RUA-main/harness/config/lumos.public.example.json)

## 安全提醒

首次实机运行必须有人在机械臂旁边，保持急停可用。先执行只读检查，再用 `ALLOW_MOTION=1` 和低速参数进行单次起步、单次归位测试。任何 TCP、夹爪、相机安装或桌面结构变化都要重新标定并重新检查。

## SDK 许可

`startouch_sdk-ready` 按当前工作区提供的 SDK 包保留。该目录没有附带独立的许可证文件，使用者应确认自己拥有对应版本 SDK 的使用和再分发权。
