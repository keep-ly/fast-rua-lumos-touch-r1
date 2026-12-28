# Lumos 主从臂 X5 产品工程

> **现场参数提醒：**文中的 IP、用户名、路径、端口和设备节点均为示例，请根据实际设备与网络修改。

这是 X5 端产品核心仓，覆盖主从臂遥操作、数据采集、数据同步、真机回放，以及连接外部 PC、5090 或 S100 推理服务的 X5 控制端。训练程序、PC 推理服务端和 S100 服务端不作为 X5 运行时代码放入本仓库；训练和部署手册包含完整的创建、配置和验证步骤。

按下面的职责分工使用：

| 阶段 | 设备 | 本仓库中的内容 | 权威手册 |
|---|---|---|---|
| 采集 | X5 | 遥操作、相机、CAN、LeRobot 数采、续采和保存回滚 | [X5新板从刷机到数采同步全流程.md](X5新板从刷机到数采同步全流程.md) |
| 同步 | X5 | 时间证据、离线同步、数据集校验 | [X5新板从刷机到数采同步全流程.md](X5新板从刷机到数采同步全流程.md) |
| 训练 | 5090/GPU 工作站 | 数据接收、环境创建、ACT 训练、进度和模型检查的手册代码 | [5090面包机模型训练全流程.md](5090面包机模型训练全流程.md) |
| PC/5090 推理 | PC 或 5090 | X5 端远程推理控制；服务端按部署手册创建 | [主从臂模型部署指南.md](主从臂模型部署指南.md) |
| S100 推理 | S100 + X5 | X5 控制端；S100 BPU 导出、编译、服务和有线部署步骤 | [主从臂模型部署指南.md](主从臂模型部署指南.md) |

完整顺序是：X5 刷机联网 → 克隆本仓并安装 → 检查相机/主臂/CAN → 校准 → 遥操作 → 数采 → 同步 → GPU 训练 → PC/5090 候选推理或 S100 BPU 部署推理。

## 1. 产品介绍

本工程运行在 D-Robotics RDK X5（Ubuntu 22.04、aarch64、Python 3.10）上，负责：

- Star Arm 102-HD 主臂到 Lumos 从臂的实时遥操作；
- HD 实体按钮悬停；
- 相机、从臂状态与主臂动作的 LeRobot v3 数据采集；
- 原始数据续采、时间证据记录、离线同步和完整性校验；
- 将相机与从臂状态发送给 S100，并在 X5 本地完成动作融合、安全限制和 50 Hz 控制。

当前产品链路为：

```text
X5：遥操作、数采、相机、CAN与真机控制
  ↓ LeRobot v3 原始数据、同步数据和时间证据
CUDA GPU 工作站：训练、评估和模型导出
  ↓ 经过验收的部署模型包
PC/5090：运行 PyTorch ACT 候选模型，或导出 S100 BPU 模型
S100：仅执行已验收的面包机 BPU 推理
  ↓ 100×7动作块
X5：temporal ensemble、限位/限速与50 Hz本地执行
```

X5 不承担正式模型训练或BPU推理；模型编译也不属于本手册范围。相机、Lumos CAN 和机械臂控制始终位于 X5，S100 不直接连接机械臂硬件。

## 2. 工程目录

仓库包含以下 X5 端功能：

- **遥操作**：连接主臂和从臂，进行校准、设备检查和主从臂控制。
- **数据采集与同步**：采集相机画面、机械臂状态和动作，保存 LeRobot 数据集，并进行时间同步、校验和真机回放。
- **推理控制**：在 X5 读取相机和机械臂状态，连接外部推理服务，处理返回的动作并控制从臂。模型训练和推理服务端程序不在本仓库中。

仓库根目录中的主要文件和文件夹：

```text
teleoperation/                 主从臂遥操作、校准、CAN 和主臂检查
data_collection/               数据采集、同步、校验与真机回放
inference_control/             X5 推理客户端、动作处理和机械臂控制
shared/                        共用依赖及版本清单
scripts/                       环境安装和 SDK 运行环境准备
tests/                         工程离线测试
X5新板从刷机到数采同步全流程.md  X5 现场操作主文档
5090面包机模型训练全流程.md     GPU 训练操作手册
主从臂模型部署指南.md           PC、5090、S100 推理部署手册
README.md                      工程介绍和补充操作说明
SOURCE_MANIFEST.json           代码来源、版本与文件记录
THIRD_PARTY_NOTICES.md         第三方组件及许可说明
.gitignore                     不纳入仓库的文件规则
```

运行或安装后，本机还会产生 `var/`（运行日志和结果）、`.venvs/`（Python 环境）和 `.cache/`（安装缓存）；这些目录不属于仓库源码。

日常操作只使用本手册给出的 `scripts/` 入口，不直接运行第三方 SDK 内部文件。

模块之间的关系如下：

```text
teleoperation/product_entry.py
  ├─ 主臂串口解析与端口自动发现
  ├─ CAN 配置、只读查询、校准和主从臂控制
  └─ calibration.json（遥操作、数采遥操作、推理归位共用）

data_collection/
  ├─ start_teleop.sh       启动数采使用的遥操作桥接
  ├─ record.sh              写入 LeRobot v3 原始数据和时间证据
  ├─ validate.sh            校验数据集结构和元数据
  ├─ sync.sh                根据独立时间证据生成同步数据集
  └─ replay.sh              只读预检或真机动作回放

inference_control/
  ├─ check_server.sh        检查外部推理服务和模型身份
  ├─ run_field_model.sh     X5 连接 PC/5090/S100 候选模型
  ├─ run_m2_2.sh            已验收的历史固定模型入口
  └─ runtime/               异步请求、时序融合、限位限速、归位和遥测

shared/ + scripts/
  └─ 锁定依赖、SDK 动态库运行时、一键环境安装和离线测试
```

X5 端的数据流是“相机帧 + 主臂动作 + 从臂反馈 → 原始 LeRobot 数据集 → 时间同步数据集”；推理流是“相机帧 + 从臂状态 → 外部推理服务 → 动作块 → X5 时序融合、限位限速和 CAN 下发”。训练和 BPU 编译产生的模型资产按模型 ID 单独保存，不覆盖 X5 的校准文件或已有模型。

## 3. 使用前注意事项

1. 同一时间只能运行一个遥操作、回放或推理控制进程。
2. 遥操作连接时会使能从臂；退出清理可能使从臂失能。退出前先可靠支撑机械臂。
3. 不在遥操作、回放或推理运行期间插拔 CAN、主臂串口或机械臂电源。
4. 日常使用不重新校准。只有更换主臂、改变机械安装关系或参考姿态失效时才重新校准。
5. 原始数据和同步数据使用不同目录。同步程序不得覆盖原始数据。
6. 同一数据集续采时必须保持相同的相机、分辨率、FPS、`repo-id` 和任务配置。
7. 数据仅保存在本机指定目录，不会自动上传 Hugging Face 或其他外部服务。
8. 任务语言标注、质量评分和数据集场景标签用途不同，不要混用。
9. 采集前确认相机实际帧率；不能只看命令中的名义 `--fps`。
10. `var/`、缓存和临时输出不属于产品源码；排查问题时保留对应运行记录即可。

## 4. 硬件连接

连接并上电：

- 主臂 USB Type-C 串口，或 X5 板载 UART（交叉连接 TX/RX，并共地）；
- Lumos 从臂 CAN；
- USB 相机；
- X5 网络和稳定电源。

当前已验收配置记录在：

```text
/userdata/lumos_x5/teleoperation/config/calibration.json
```

这是遥操作、数采遥操作共同使用的当前生效文件，也是推理启动时读取的归位参考。随包文件来自2026-10-19现场校准；现场重新校准后允许受控更新，不要求继续保持随包哈希。每次遥操作会把本次实际端口和CAN接口写入运行目录中的校准快照；运行快照只用于复盘，不会自动替代上面的生效文件。

日常脚本会先读取校准记录，再用只读 ping 自动确认主臂实际端口。支持 `/dev/serial/by-id/*`、`/dev/ttyUSB*`、`/dev/ttyACM*` 和 X5 板载 `/dev/ttyS1`。当前产品支持两种从臂链路：X5 板载 CAN 直连使用 `can0`，USB Type-C CAN 适配器使用 `can1`。只有一个 CAN 接口时脚本可自动选择；两个接口同时存在时应按实际接线显式指定，避免选错链路。

产品包含遥操作实际使用的 FashionStar UART SDK 运行子集和经过验收的主从臂入口，不复制主臂官方仓库中的全部示例。不要使用 `~/102SDK/.../check_connection.py` 这类外部历史路径；产品内检查入口见下一节。

## 5. 下载工程并首次安装环境

在 X5 完成联网后，通过 SSH 执行：

```bash
mkdir -p /root/projects
cd /root/projects
git clone https://gitee.com/zekeh/lumos_r1leader.git

mkdir -p /userdata/lumos_x5
cp -a /root/projects/lumos_r1leader/. /userdata/lumos_x5/
cd /userdata/lumos_x5
bash scripts/setup.sh all
```

安装和各运行入口都会检查 SDK 兼容库文件名，并在版本化库文件完整时自动重建所需软链接。因此重新克隆、复制工程或拉取更新后，不需要手工执行 `ln -s`；真实库文件缺失时程序会明确报出缺失路径并停止。

仓库根目录就是产品工程，不需要再进入第二层同名目录。已经完成部署、只需重新检查环境时执行：

```bash
cd /userdata/lumos_x5
bash scripts/setup.sh all
```

安装特点：

- Python 环境放在 `/userdata/lumos_x5/.venvs/`；
- pip 缓存放在 `/userdata/lumos_x5/.cache/`；
- 默认使用清华 PyPI 镜像；
- 安装完成后执行离线检查；
- 不会自动使能或运动机械臂。

安装成功后应出现：

```text
LUMOS_X5_ENVIRONMENT_READY
```

## 6. 每次使用前检查

### 6.1 检查主臂、CAN、校准和软件环境

```bash
cd /userdata/lumos_x5
bash teleoperation/scripts/doctor.sh
bash teleoperation/scripts/check_leader.sh
bash teleoperation/scripts/can_up.sh
bash teleoperation/scripts/check_can.sh
bash data_collection/scripts/doctor.sh
```

预期至少满足：

- 架构为 `aarch64`；
- Python 为 `3.10`；
- 官方遥操作代码和校准文件哈希通过；
- 主臂0～7号ID通过USB Type-C串口或板载UART的只读ping；
- 从臂1号电机通过只读参数查询返回 CAN 应答；
- `/dev/video0` 存在；
- 数采依赖版本全部显示 `[OK]`；
- 磁盘剩余空间不少于 5 GiB。

### 6.2 检查相机实际帧率

此命令只读取相机，不连接串口、CAN 或机械臂：

```bash
cd /userdata/lumos_x5
bash data_collection/scripts/camera_check.sh \
  --camera /dev/video0 \
  --width 640 \
  --height 480 \
  --fps 30 \
  --frames 300
```

预期输出：

```text
CAMERA CHECK OK
device=/dev/video0, shape=(480, 640, 3), ... measured_fps=...
```

正式按 30 FPS 采集前，建议 `measured_fps` 稳定在 28.5 FPS 以上。如果稳定在约 25 FPS，不要继续建立名义 30 FPS 的正式数据集，应先检查相机模式、USB 链路或改用经过统一验证的 FPS。

### 6.3 检查磁盘

```bash
df -h /userdata
du -sh /userdata/datasets 2>/dev/null || true
```

建议始终保留至少 10 GiB 空闲空间。采集程序不会自动删除旧数据；下面的正式命令也会在低于 10 GiB 时停止继续写入。

## 7. 遥操作测试

### 7.1 Windows 终端：连接 X5

```bash
ssh root@<X5_IP>
```

SSH 地址以当前网络中的 X5 实际地址为准。登录成功后，再执行下一组 X5 命令。

### 7.2 X5 终端：启动 CAN 和遥操作

确认从臂工作空间无人、路径无障碍并可随时支撑。先按实际接线选择一种命令。

X5 板载 CAN 直连：

```bash
cd /userdata/lumos_x5
export LUMOS_CAN=can0
bash teleoperation/scripts/can_up.sh "$LUMOS_CAN"
bash teleoperation/scripts/run.sh
```

USB Type-C CAN 适配器：

```bash
cd /userdata/lumos_x5
export LUMOS_CAN=can1
bash teleoperation/scripts/can_up.sh "$LUMOS_CAN"
bash teleoperation/scripts/run.sh
```

CAN 启动后预期看到接口状态 `UP`、`can state ERROR-ACTIVE` 和 `bitrate 1000000`。接口为 `UP` 只说明 CAN 控制器已经配置；只有遥操作启动后七个电机均返回有效反馈，才能证明从臂协议通信正常。

端口通常自动识别。需要人工指定时，只对当前终端设置环境变量：

```bash
export LUMOS_LEADER_PORT=/dev/ttyS1   # 板载UART；USB连接时改为实际ttyUSB/by-id路径
```

出现以下信息后，才表示从臂使能反馈通过：

```text
[enable] all motors enabled on attempt 1
```

小幅检查六个关节跟随方向、夹爪开合、HD 实体按钮悬停与释放，以及是否存在明显卡顿、抖动或持续错误帧。

### 7.3 结束遥操作

1. 先支撑机械臂；
2. 在遥操作终端按 `Ctrl+C`；
3. 等待官方清理路径完成并返回 Shell 提示符；
4. 不要直接关闭 SSH 窗口代替正常退出。

## 8. 正式数据采集

数采需要两个 SSH 终端。终端 1 负责官方遥操作和遥测，终端 2 负责相机与 LeRobot 数据写入。

### 8.1 终端 1：启动数采用遥操作

先在 Windows 终端连接 X5：

```bash
ssh root@<X5_IP>
```

登录成功后，在同一个 X5 终端连续启动 CAN 和数采用遥操作：

```bash
cd /userdata/lumos_x5
bash teleoperation/scripts/can_up.sh
bash data_collection/scripts/start_teleop.sh
```

等待七个电机使能反馈通过，再打开终端 2。

### 8.2 终端 2：启动采集

在第二个 Windows 终端单独连接 X5：

```bash
ssh root@<X5_IP>
```

登录成功后执行数采命令。下面以“面包片循环任务”、计划新增 50 组为例：

```bash
cd /userdata/lumos_x5
bash data_collection/scripts/record.sh \
  --root /userdata/datasets/bread_toaster_demo_raw \
  --repo-id local/bread_toaster_demo \
  --task "把面包片从筐中取出，放入面包机，按下开关，再取出放回筐中并归位" \
  --episodes 50 \
  --fps 30 \
  --camera /dev/video0 \
  --width 640 \
  --height 480 \
  --min-free-space-mb 10240
```

本命令不设置单组时长上限，由操作者主动结束每组。

### 8.3 采集按键

等待开始时：

- `Space`：开始当前 Episode；
- `j`：修改当前组语言标注；
- `q`：当前没有未保存数据，直接结束数采。

采集中：

- `Space`：结束当前组，进入评分；
- `q`：结束当前组，完成评分和保存后退出数采。

评分时：

- `1`～`5`：输入质量评分并自动保存；
- `j`：仅丢弃当前未保存组，使用原 Episode 编号重新采集。

一组保存后：

- `k`：下一组沿用上一组语言标注；
- `j`：为下一组输入自定义语言标注；
- `q`：退出，已经完成的 Episode 保留。

质量评分用于质检和筛选，不会自动改变动作或状态数据。

采集程序启动时会预热一次视频编码进程；X5 上首次进入采集界面前可能等待约
15～25 秒，之后每组保存会复用该进程，不再重复加载 LeRobot/PyAV。保存时终端会
显示本组帧数和实际耗时；视频仍使用与本数据集一致的官方 LeRobot v3 编码流程。

采集中若某一相机帧没有取得满足时限的新鲜机械臂样本，该相机帧不会写入数据集，
终端会显示“遥测抖动/恢复”及跳过数量。连续 2 秒仍未恢复时，程序只丢弃当前未保存
组并返回同一 Episode 编号重采，不退出整个记录器，也不影响之前已经保存的组。
不要通过放大 `--max-sample-age-ms` 来掩盖此提示，否则可能把错位样本写入数据集。

### 8.4 继续已有数据集

再次执行完全相同的命令即可自动续采。程序会检查现有数据和时间证据，并从下一个连续 Episode 编号开始，不覆盖已保存组。

不要对配置不同的数据集使用相同的 `--root`。不要为了绕过校验而手工修改 `meta/info.json`。

### 8.5 正常结束顺序

1. 在数采终端的下一组等待界面按 `q`；
2. 确认已经返回 Shell，且最后一组显示 `saved automatically`；
3. 支撑机械臂；
4. 在遥操作终端按 `Ctrl+C`，等待官方清理完成。

## 9. 中断或 SSH 断开后的处理

重新连接 X5 后先检查是否仍有进程：

```bash
pgrep -af 'record_lerobot_v3|official_teleop_recording|stararm102_lumos_teleop' || true
```

不要在旧控制进程仍运行时启动第二套遥操作。确认没有冲突进程后，对原始数据执行校验：

```bash
cd /userdata/lumos_x5
bash data_collection/scripts/validate.sh \
  --root /userdata/datasets/bread_toaster_demo_raw
```

已经完成 `save_episode()` 的组应保留；正在采集但尚未保存的当前组不能算作有效 Episode。确认数据结构正常后，使用第 8.2 节的原命令续采。

## 10. 时间同步与数据校验

采集结束后，原始数据保留不动，同步结果写入新目录：

```bash
cd /userdata/lumos_x5
bash data_collection/scripts/sync.sh \
  --root /userdata/datasets/bread_toaster_demo_raw \
  --output /userdata/datasets/bread_toaster_demo_sync
```

校验同步结果：

```bash
cd /userdata/lumos_x5
bash data_collection/scripts/validate.sh \
  --root /userdata/datasets/bread_toaster_demo_sync
```

向训练端交付时至少保留原始数据目录、同步数据目录、`timing_audit/` 时间证据、数据集 `meta/`，以及同步和校验报告。

### 10.1 数据预检与真机回放

先进行只读预检；该命令不会导入机械臂SDK、不会使能，也不会运动：

```bash
cd /userdata/lumos_x5
bash data_collection/scripts/replay.sh \
  --root /userdata/datasets/bread_toaster_demo_sync \
  --episode 0 \
  --can can1 \
  --speed 1
```

看到 `PRECHECK_OK` 后，停止遥操作和推理，支撑机械臂并清空工作区，再运行真机回放：

```bash
cd /userdata/lumos_x5
bash teleoperation/scripts/can_up.sh can1
bash data_collection/scripts/replay.sh \
  --root /userdata/datasets/bread_toaster_demo_sync \
  --episode 0 \
  --can can1 \
  --speed 1 \
  --execute \
  --confirm REPLAY_EPISODE_0
```

回放读取数据集中的 `action`，不使用 `observation.state` 代替动作。运行中按键为：`Space` 对齐/开始/续播，`s` 暂停保持，`r` 缓慢返回程序启动姿态，保持阶段支撑机械臂后按 `q` 清理退出。

## 11. 磁盘容量与数据管理

数据量取决于实际采集时长、相机内容和视频编码，不能只按 Episode 数量判断。建议先完成并保存 1～3 组代表性数据，再执行：

```bash
du -sh /userdata/datasets/bread_toaster_demo_raw
df -h /userdata
```

用实测平均每组大小乘以计划总组数，并额外预留至少 30% 空间。同步会生成另一份数据，因此规划空间时应同时计算原始数据和同步数据。

当前设备的现场参考值：一组 2733 帧、约 91.1 秒的数据，原始目录约 170 MiB，同步目录约 176 MiB。若后续 50 组的平均时长和内容接近，原始数据与同步副本合计约 17 GiB；加 30% 余量约需 23 GiB。该数值只用于本机容量规划，正式任务仍应按前 1～3 组的实测大小重新估算。

不得在采集过程中移动、删除或压缩当前数据目录。需要清理数据时先完成校验和备份，再明确核对目标目录。

## 12. 校准说明

当前生效校准文件：

```text
/userdata/lumos_x5/teleoperation/config/calibration.json
```

当前随包文件来自2026-10-19现场校准。日常使用不要重复校准；更换主臂、改变主从臂机械安装关系、需要改变参考姿态或原校准范围不足时，才进行现场校准。校准会连接并使能从臂，但不会主动下发与当前反馈不同的运动目标；开始前仍须支撑机械臂并确保工作区安全。

现场校准命令：

```bash
cd /userdata/lumos_x5
export LUMOS_CAN=can1
bash teleoperation/scripts/calibrate.sh
```

脚本启动时先把旧校准备份到 `/userdata/lumos_x5/var/calibration/`。校准时将主从臂摆到对应参考姿态；移动的是主臂六个关节，必须覆盖实际遥操作需要的完整活动范围；最后分别记录主臂夹爪完全闭合和完全打开位置。完整结果先写入 `/userdata/lumos_x5/var/calibration/candidates/`，校准结束后由操作者选择是否应用。只有选择应用并完成受控切换后，新结果才成为当前生效文件，并由后续新启动的遥操作、数采遥操作和推理进程加载。

主臂范围记录过小会限制后续从臂的有效遥操作范围，使正常硬件表现得像软件故障。

如果校准工具或人工复核已经生成了另一个最新校准文件，使用下面的受控切换命令，不要直接用 `cp` 覆盖：

```bash
cd /userdata/lumos_x5
bash teleoperation/scripts/activate_calibration.sh \
  /绝对路径/最新calibration.json
```

该命令先验证字段、六轴范围、夹爪范围和有限数值，再备份旧文件并原子切换，最后运行只读环境检查。成功输出包含 `CALIBRATION_ACTIVE` 和新文件SHA-256。

检查当前实际生效文件：

```bash
cd /userdata/lumos_x5
sha256sum teleoperation/config/calibration.json
cat var/calibration/active.json 2>/dev/null || true
bash teleoperation/scripts/doctor.sh
```

校准文件在进程启动时加载。切换或重新校准后必须正常结束旧的遥操作、数采遥操作或推理进程，再重新启动；不能指望已运行进程热更新。推理按 `r` 返回的是本次推理启动时加载的 `lumos_home_rad`，不是电机全零位。

## 13. 运行记录与问题复盘

主要证据位置：

```text
/userdata/lumos_x5/var/teleoperation/       遥操作运行记录
/userdata/lumos_x5/var/data_collection/     数采运行记录
<数据集>/timing_audit/                      相机、状态、动作配对证据
```

出现问题时记录完整启动命令、运行记录目录、数据集路径和 Episode 编号、相机实际帧率、CAN 接口状态、终端完整错误输出，以及是否有人为碰撞、移动物体或中途干预。

不要只截取最后一行错误，也不要把不同运行产生的日志混在同一目录。

## 14. S100远程推理与X5真机控制

### 14.1 前置条件

1. 相机和 Lumos CAN 连接 X5；S100 只连接电源和网络；
2. X5 `eth0` 与 S100 `eth1` 使用网线直连；固定地址分别为 `192.168.127.10/24` 和 `192.168.127.20/24`；
3. S100 已启动对应面包机模型的网络推理服务；
4. 不得同时运行遥操作、数采遥操作、回放或另一套推理控制。

两个直连网口不配置默认网关和 DNS，互联网及电脑到 X5 的 SSH 继续使用无线网络，因此更换无线网络不会改变 X5 与 S100 的直连地址。

#### 日常 SSH 用法

只操作 X5（遥操作、数采、相机或本地真机控制）时，在电脑终端连接 X5 当前可访问的无线／局域网地址：

```bash
ssh root@<X5当前可访问IP>
```

已经进入 X5、需要维护 S100 推理服务时，再从 X5 通过固定网线地址连接 S100：

```bash
ssh sunrise@192.168.127.20
```

只需要操作 S100 时，电脑可以使用 X5 作为 SSH 跳板，一条命令直接进入 S100：

```bash
ssh -J root@<X5当前可访问IP> sunrise@192.168.127.20
```

该命令会依次要求输入 X5 和 S100 的登录凭据。电脑没有配置额外路由时，不要直接运行 `ssh sunrise@192.168.127.20`；`192.168.127.20` 只在 X5 与 S100 的直连网段内可达。

### 14.2 检查CAN与S100服务

在 X5 SSH 终端先按实际接线设置 CAN 接口，再依次检查从臂通信和 S100 推理服务。当前已验收的 USB Type-C CAN 适配器使用 `can1`：

```bash
cd /userdata/lumos_x5
export LUMOS_CAN=can1
export S100_SERVER=192.168.127.20:50052
export FIELD_MODEL_ID=bread_toaster_demo_first30_r1
export LUMOS_MODEL_ID="$FIELD_MODEL_ID"

bash teleoperation/scripts/can_up.sh "$LUMOS_CAN"
bash teleoperation/scripts/check_can.sh "$LUMOS_CAN"
bash inference_control/scripts/doctor.sh
bash inference_control/scripts/check_server.sh
```

两条链路都正常时应分别显示：

```text
FOLLOWER_CAN_READY: can1
INFERENCE_SERVER_HANDSHAKE_OK: 192.168.127.20:50052 model_id=bread_toaster_demo_first30_r1
```

`check_can.sh` 会向从臂1号电机发送只读参数查询，用实际应答确认协议通信；它不使能电机、不发送运动目标、不写电机参数。仅看到 CAN 接口 `UP` 不能证明从臂已经通信。`doctor.sh` 和 `check_server.sh` 只做环境、文件和网络服务检查。任一检查未通过时不要启动真机推理。

### 14.3 启动真机推理

确认工作区无人、归位路径无障碍后，在同一 X5 终端执行：

```bash
cd /userdata/lumos_x5
export S100_SERVER=192.168.127.20:50052
export FIELD_MODEL_ID=bread_toaster_demo_first30_r1
export LUMOS_MODEL_ID="$FIELD_MODEL_ID"
export LUMOS_CAN=can1
export LUMOS_CAMERA=/dev/video0

bash inference_control/scripts/run_field_model.sh
```

使用 X5 板载 CAN 直连并完成该链路验收后，只把 `LUMOS_CAN` 改为 `can0`；其余推理接口不变。启动脚本会再次配置 CAN 并检查 S100 服务，随后使能并控制机械臂。

运行链路为：X5读取 RGB 相机帧与7维状态 → S100返回 `100×7` 动作块 → X5执行官方 temporal ensemble → X5限位/限速 → X5请求50 Hz下发。相机由 LeRobot `OpenCVCamera` 明确转换为 RGB；JPEG 只用于网络编码，S100 解码后恢复为 RGB 再送入模型。终端每5秒输出相机、网络推理往返、本地策略和实际控制频率；配置值不能代替实测值。

### 14.4 推理按键

- `r`：停止推理，先调用 SDK 预定义零位，再从零位以 10°/s 返回最新校准参考姿态；两段过程中保持当前夹爪命令，最终到位后夹爪目标设为 0；
- `n`：仅两段归位均完成后的保持阶段可用，清空旧动作并重新请求推理；
- `s`：停止推理或中止归位，保持当前反馈姿态并继续使能；
- `q`：仅保持阶段退出并进入SDK清理，按下前必须可靠支撑机械臂。

S100推理服务或直连网线中断时，X5停止采用旧预测，读取当前反馈并转入使能保持，不自动失能。网络恢复后先按 `r` 完成“SDK预定义零位 → 最新校准参考姿态”两段归位，再按 `n` 重新推理；如需结束，先可靠支撑机械臂，然后在保持阶段按 `q`，由X5执行官方清理并失能。停止S100服务本身不能使能、失能或控制机械臂。

网络请求编号、JPEG编码耗时、S100推理耗时、完整往返耗时、动作块、最终发送目标、关节反馈及CAN频率保存在 `var/inference/`。先在 X5 正常结束真机控制，再停止 S100 推理服务。

## 15. 当前验收状态

- X5 遥操作：跟随、夹爪和 HD 悬停已完成真机验收。
- X5 相机：640×480、目标 30 FPS、连续 300 帧实测 29.11 FPS。
- X5 数采功能链路：现场保存 1 组、2733 帧；原始数据和同步数据均通过结构校验，时间证据齐全。
- X5 数采时序质量：本次同步报告保留并标记 74 个指令更新停顿帧，另有 8 次等待间隔警告；功能链路已打通，但在正式批量采集前仍需结合遥操作日志复核这些间隔的来源。
- 模型训练：由 CUDA GPU 工作站负责。
- 模型推理：面包机模型可在已部署的 GPU 工作站、5090 或 S100 上推理；X5 负责观测、动作融合和真机执行。
- X5→S100 有线链路：固定地址与双向通信已验收，双向测试零丢包、往返延迟约0.2～0.5 ms，X5 已通过有线地址成功 SSH 登录 S100。
- X5→S100→X5 网络推理：2026-10-21 已完成首次真机任务闭环并实际完成任务。该轮相机约29.8～30.2 Hz、本地控制约46.6～47.4 Hz、六轴 CAN 反馈约396～400 Hz、夹爪反馈约198～200 Hz；117秒推理段没有位置限位触发，速度限制仅触发1次。远程动作块实测约9.4～9.6 Hz，网络往返近期P95约61 ms、完整策略近期P95约74 ms，尚未达到训练数据的30 Hz动作时间线；现场同时观察到机械臂轻微抖动和抓取／放置落点偏差，因此功能链路通过，但运行质量仍需专项优化后再作产品验收。
- X5 BPU 编译与推理：暂停，不属于当前产品交付范围。
- 板载 CAN 问题：暂缓处理；当前验收配置使用校准文件中记录的接口。

代码来源、提交身份和文件哈希见 `SOURCE_MANIFEST.json`。

## 16. 新现场完整采—训—推操作顺序

本节是跨设备总入口。详细交互和故障处理仍以前述对应章节为准。已经安装完成的设备从“每次到场检查”开始；首次安装只执行一次。本次只整理已经使用过的入口，没有重新进行整链仿真。

### 16.1 设备职责与现场变量

- X5：连接主臂串口、从臂 CAN 和相机，负责遥操作、数采、同步和真机控制；
- CUDA GPU 训练机：接收同步数据并训练 ACT；不连接机械臂；
- S100：运行已经编译和验收的面包机模型 BPU 服务；不连接相机或机械臂。

以下名称只示例一次新任务。实际使用时在每台设备自己的终端重新设置变量，Shell 变量不会跨 SSH 会话自动继承：

```bash
export DATASET=field_task_01
export TASK='填写本次任务的统一语言标注'
export X5_IP='<X5当前可访问IP>'
```

X5 与 S100 的专用网线固定地址为 `192.168.127.10` 和 `192.168.127.20`，不随现场无线网络变化。`X5_IP` 是电脑或 GPU 训练机访问 X5 的现场地址，换场地后可能变化。

### 16.2 X5首次安装与每次到场检查

X5 首次安装：

```bash
cd /userdata/lumos_x5
bash scripts/setup.sh all
```

每次接线和上电后执行；下面使用已经验收的 USB Type-C CAN `can1`：

```bash
cd /userdata/lumos_x5
export LUMOS_CAN=can1

bash teleoperation/scripts/can_up.sh "$LUMOS_CAN"
bash teleoperation/scripts/doctor.sh
bash data_collection/scripts/camera_check.sh \
  --camera /dev/video0 --width 640 --height 480 --fps 30 --frames 300
df -h /userdata
```

只有主臂、从臂只读 CAN 查询、校准文件、相机和磁盘检查都通过后才继续。更换主臂或机械安装关系后按第12节重新校准；单纯更换场地不自动重新校准。

本产品当前生效的遥操作校准文件固定为：

```text
/userdata/lumos_x5/teleoperation/config/calibration.json
```

随包文件来自2026-10-19现场校准。现场需要重做校准时执行：

```bash
cd /userdata/lumos_x5
export LUMOS_CAN=can1
bash teleoperation/scripts/calibrate.sh
```

校准完整成功后会先保留为候选文件，不会无确认地替换当前生效校准。确认候选文件无误后，使用受控切换接口，不要直接覆盖：

```bash
cd /userdata/lumos_x5
bash teleoperation/scripts/activate_calibration.sh \
  /绝对路径/最新calibration.json
```

切换后结束并重新启动遥操作、数采遥操作或推理进程。旧进程不会热加载新校准。

### 16.3 X5遥操作与数据采集

X5终端1：

```bash
cd /userdata/lumos_x5
export LUMOS_CAN=can1
bash teleoperation/scripts/can_up.sh "$LUMOS_CAN"
bash data_collection/scripts/start_teleop.sh
```

等待七个电机全部使能后，在X5终端2设置本次任务并开始采集：

```bash
cd /userdata/lumos_x5
export DATASET=field_task_01
export TASK='填写本次任务的统一语言标注'

bash data_collection/scripts/record.sh \
  --root "/userdata/datasets/${DATASET}_raw" \
  --repo-id "local/${DATASET}" \
  --task "$TASK" \
  --episodes 50 \
  --fps 30 \
  --camera /dev/video0 \
  --width 640 \
  --height 480 \
  --min-free-space-mb 10240
```

按键、续采和正常结束顺序见第8节。再次运行完全相同的命令会从下一个连续 Episode 续采，不覆盖已保存组。

### 16.4 X5同步与交付前校验

数采正常结束后，在X5执行：

```bash
cd /userdata/lumos_x5
export DATASET=field_task_01

bash data_collection/scripts/validate.sh \
  --root "/userdata/datasets/${DATASET}_raw"

bash data_collection/scripts/sync.sh \
  --root "/userdata/datasets/${DATASET}_raw" \
  --output "/userdata/datasets/${DATASET}_sync"

bash data_collection/scripts/validate.sh \
  --root "/userdata/datasets/${DATASET}_sync" \
  --repo-id "hxy/${DATASET}_sync"
```

只有出现 `VALID DATASET` 且同步报告中 `offline_synchronized=True` 才交给训练机。原始数据、同步数据和 `timing_audit/` 证据均保留。

### 16.5 GPU 训练与面包机推理

接收同步数据、校验和训练按 [5090面包机模型训练全流程.md](5090面包机模型训练全流程.md) 操作。面包机数据不随仓库提供，使用时填写自己的数据集和模型路径。

工作站、5090 和 S100 的面包机推理、网络与实测记录见 [主从臂模型部署指南.md](主从臂模型部署指南.md)。S100 新设备需要对应的厂商运行包、工具链及编译后的模型；模型推理连通不等于现场任务成功。
