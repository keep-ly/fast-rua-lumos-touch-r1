# Lumos Touch R1 部署 Runbook

本文档用于在一套新的 Lumos Touch R1、AGX 和 RTX 5090 上部署本仓库。命令中的路径、用户名、IP 和设备节点都需要按现场修改。

## 1. 设备分工

```text
AGX
  RealSense 相机
  CAN 机械臂
  Fast-RUA harness
  连接 5090 的 SSH 隧道

RTX 5090
  vLLM
  SAM3
  Fast-RUA 模型权重
  OpenAI-compatible gateway
```

## 2. 克隆仓库

两台机器都拉取同一个仓库。AGX 主要使用 `Fast-RUA-main` 和 `startouch_sdk-ready`，5090 主要使用 `Fast-RUA-main/serving`、`Fast-RUA-main/harness/scripts` 和模型服务脚本。

```bash
git clone git@github.com:keep-ly/fast-rua-lumos-touch-r1.git
cd fast-rua-lumos-touch-r1
```

## 3. AGX 环境

建议使用 Ubuntu 22.04（建议JetPark 6.2.3）、aarch64 和 Python 3.10。SDK 安装依赖以 `startouch_sdk-ready/README_INSTALL.md` 为准。

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake pkg-config \
  libeigen3-dev libyaml-cpp-dev liborocos-kdl-dev \
  libtinyxml2-dev pybind11-dev

cd startouch_sdk-ready
python3 -m pip install -r requirements.txt
python3 -m pip install -e .

cd ../Fast-RUA-main
python3 -m pip install -r requirements.txt
```

如果现场 SDK 需要使用自带的 Python 扩展和运行库，可以直接设置：

```bash
export LUMOS_VENDOR="$PWD/../startouch_sdk-ready"
export PYTHONPATH="$LUMOS_VENDOR/interface_py:$PYTHONPATH"
export LD_LIBRARY_PATH="$LUMOS_VENDOR/src:$LD_LIBRARY_PATH"
```

CAN 设备节点按现场设置。当前验证路径使用经典 CAN。

```bash
sudo ip link set can2 up type can bitrate 1000000
```

## 4. 创建运行配置

```bash
cd Fast-RUA-main
cp harness/config/lumos.public.example.json harness/config/lumos.local.json
cp harness/config/lumos.settings.example.json harness/config/lumos.settings.local.json
```

修改 `lumos.local.json` 中的 CAN 接口、SDK 路径和锁文件路径。修改 `lumos.settings.local.json` 中的模型服务地址、模型名称和 SAM3 地址。

推荐初始运动配置如下。

```json
"motion_angular_speed_rad_s": 0.15,
"motion_first_move_and_auto_home": {
  "mode": "joint",
  "speed_percent": 0.03
}
```

## 5. 现场标定

仓库不提供 URDF 或任何一套机械臂的现场标定结果。SDK 基础 URDF 请从对应 SDK 发行包取得，项目专用 URDF 由现场自行准备。新设备必须自行完成以下标定项目，并把生成文件放入 `Fast-RUA-main/harness/calibration/`。

- D435i 和 D405 的彩色、深度内参
- 全局相机到 base 的外参
- 腕部相机到 flange 或 tool 的手眼外参
- 深度尺度和相机分辨率
- 夹爪 TCP 中心和夹爪行程
- home TCP 位姿与六轴角
- 桌面高度和安全工作空间
- `calibration_review.status`

目录最终至少应包含：

```text
harness/calibration/
├── cameras.yaml
└── robot.yaml
```

标定生成后先做离线格式检查。

```bash
PYTHONPATH=harness/src python3 -m rua_harness.real.lumos.config \
  --robot-config harness/config/lumos.local.json
```

修改夹爪、相机支架或 SDK `tool.xyz` 后，需要重新验证 TCP 投影。长而细的夹爪会改变抓取点和惯量，不能沿用上一套机械结构的 TCP 数值。

## 6. 只读检查

只读检查不允许机械臂运动。

```bash
ROBOT_CONFIG=harness/config/lumos.local.json \
LUMOS_VENDOR="$PWD/../startouch_sdk-ready" \
bash examples/eval/eval_lumos_real.sh
```

检查结果重点看以下项目。

- 两个相机都能打开，分辨率和序列号正确
- TCP 投影落在夹爪指尖中心
- SDK 的 `robot_kinematics.yaml` 中 `tool.xyz` 与 `robot.yaml` 的 TCP 一致
- 深度有效率正常
- 桌面高度和工作空间检查通过
- `calibration_review.status` 允许受控运动

## 7. 5090 推理服务

在 5090 上准备以下文件。

```text
<MODEL_PATH>/
<SAM3_CHECKPOINT_PATH>
```

启动 Fast-RUA 的统一服务脚本。建议实机先使用 `SPEC_METHOD=none`，先验证功能和稳定性。

```bash
cd Fast-RUA-main
MODEL_PATH=/path/to/Fast-RUA-checkpoint \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
SPEC_METHOD=none \
bash examples/eval/start_eval_server.sh
```

记录脚本输出的 gateway 端口和 SAM3 端口。AGX 通过 SSH 隧道访问它们。

```bash
ssh -N \
  -L 48710:127.0.0.1:48710 \
  -L 18300:127.0.0.1:18300 \
  <USER>@<5090_IP>
```

## 8. AGX 首次运动测试

第一次只测起步路径。

```bash
cd Fast-RUA-main
ROBOT_CONFIG=harness/config/lumos.local.json \
LUMOS_VENDOR="$PWD/../startouch_sdk-ready" \
ALLOW_MOTION=1 \
TASK="<simple test task>" \
API_BASE=http://127.0.0.1:48710/v1 \
SAM3_URL=http://127.0.0.1:18300 \
bash examples/eval/eval_lumos_real.sh
```

确认动作连续、没有异常噪声、TCP 不下穿桌面后，再测 `home()` / `finish()` 归位。出现卡顿时先停止任务并保留运行日志，不要直接提高速度。

## 9. 调参顺序

每次只改一个参数，每个参数至少连续实测三轮。

| 顺序 | 参数 | 建议值 |
|---|---|---|
| 1 | `motion_first_move_and_auto_home.speed_percent` | `0.03` → `0.05` |
| 2 | 同上 | `0.05` → `0.08` |
| 3 | `motion_angular_speed_rad_s` | 维持 `0.15`，确认无卡顿后再试 `0.20` |
| 4 | `motion_blend_radius_m` | 起步和归位使用 joint 模式时保持现值 |

`15 Hz` step 计费和 `30 Hz` 相机帧率不是机械臂轨迹控制频率。起步和归位的步伐感主要由逐 waypoint 的笛卡尔 time-mode 造成。当前 `joint` 模式把整条路线交给 SDK 的关节轨迹规划器，避免每个点重新减速和加速。

## 10. 常见问题

### 找不到 StarTouch SDK

确认 `LUMOS_VENDOR`、`PYTHONPATH` 和 `LD_LIBRARY_PATH` 指向同一套 SDK。然后执行：

```bash
python3 -c "from startouchclass import SingleArm; print('sdk import ok')"
```

### TCP 投影偏离指尖

检查 `robot.yaml` 的 TCP、SDK `robot_kinematics.yaml` 的 `tool.xyz`、腕部手眼外参和夹爪安装方向。更换长细夹爪后必须重新确认 TCP。

### 起步仍然一步一步

确认实际加载的配置中 `motion_first_move_and_auto_home.mode` 是 `joint`，并查看运行记录中是否出现 `lumos_move_joint_waypoints`。如果仍有明显抖动，先保持 `speed_percent=0.03`，再检查 TCP、IK 路径和机械安装刚度。

### 任务中途动作正常，起步和归位异常

这是典型的特殊路径规划问题。普通动作继续使用 Cartesian `move_p`，起步和归位单独走 `joint` 模式。不要通过降低全局主循环频率处理这个问题。

## 11. 交付前检查清单

- [ ] 现场标定文件已生成并只保存在目标设备
- [ ] 项目专用 URDF 与夹爪安装信息已按现场归档
- [ ] SDK 导入和 CAN 只读检查通过
- [ ] TCP 投影位于夹爪指尖中心
- [ ] 起步、抓取、放置、归位各完成三轮低速测试
- [ ] 起步和归位没有明显停顿、冲击或异常声音
- [ ] 5090 gateway、vLLM、SAM3 健康检查通过
- [ ] 运行日志和参数快照已保存到现场，不上传公共仓库
