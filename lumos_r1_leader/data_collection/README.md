# 数据采集模块

本模块来自 S100 已验收的 V2.2.9 数采主线，只包含当前运行所需的遥测桥接、LeRobot v3
记录、离线同步、校验和测试代码。历史数据、运行日志、停用备份及旧通信回退未迁移。

用户操作统一写在项目根目录 `README.md`；本文件只说明模块边界。

```text
src/       数采、同步和校验实现
scripts/   环境、相机、遥操作遥测、记录、同步和校验入口
tests/     不连接机械臂的离线回归测试
```

原始数据和同步结果必须使用不同目录；同步程序不就地修改原始数据。

## Episode 保存事务与断点恢复

记录器按 Episode 建立独立的 Parquet 和视频文件。只有 Parquet 可读、行数与本组帧数
一致且视频文件已经落盘后，才会原子写入该组的 `commit_*.json`。视频编码、磁盘写入或
进程退出发生在提交之前时，本次新增文件和元数据会自动回滚，已经提交的 Episode 不变。

保存期间若进程被强制结束或设备掉电，数据集根目录中的 `.save_transactions/` 会保留
恢复事务。下次对同一 `--root` 续采时，记录器会先恢复未提交事务，再执行现有数据与
时序提交的一致性检查。恢复结果记录在对应 `timing_audit` 会话的
`rollback_*.json` 中。不要手工删除事务目录，也不要把缺少提交记录的半成品交给同步程序。

该机制不能恢复正在保存的当前 Episode；它保证的是失败组被完整丢弃、原编号可以重采，
而此前成功保存的数据不被污染。

## 低负载保存候选模式

2026-10-22 根据 X5 保存 Episode 时出现的控制长间隔，增加了显式启用的候选模式：

- 编码器仍调用 LeRobot 0.4.1 官方 `encode_video_frames()`，可选择官方支持的 `h264`；
- 整个记录器（视频、Parquet、统计和元数据）可与编码工作进程限制在指定 CPU 集合，
  遥操作进程可限制在另一 CPU 集合；
- 默认仍为 `libsvtav1` 且不绑核，因此现有启动行为不变；
- 同一数据集禁止混用视频编码器。启用 `h264` 时必须使用新的原始数据目录；
- 离线单元测试通过不等于真机验收通过。正式使用前必须采一组短数据，核对保存耗时、
  控制周期最大间隔、电机使能状态、视频解码和数据集校验。

八核 X5 的候选分配是遥操作 `0-3`、编码 `4-7`。该分配只用于回归测试，尚未成为
日常默认入口。

连接机械臂前可执行只读预检：

```bash
cd /userdata/lumos_x5
bash data_collection/scripts/doctor.sh --low-load-video
```

只有 `8-core isolation`、`taskset` 和 `PyAV H.264 encoder` 均为 `[OK]` 才进入候选回归。

入口兼容关系：

- `teleoperation/scripts/run.sh` 是普通遥操作，不发布数采所需的本地遥测；
- `data_collection/scripts/start_teleop.sh` 是数采专用遥操作，记录器必须与它配套；
- 两个入口都复用同一校准、主臂端口解析和 CAN 选择逻辑，支持已配置的 USB/板载
  主臂串口以及 `can0`/`can1`；低负载保存参数不改变关节映射和CAN协议；
- 普通遥操作没有视频保存负载，不需要启用低负载保存模式；
- 现有 AV1 数据集继续使用默认模式。候选 H.264 模式只用于全新的数据集，并在以后
  续采时保持完全相同的编码参数。

现场可能遇到的“两种方式”要分开理解：

| 变量 | 方式A | 方式B | 对数采格式的影响 |
| --- | --- | --- | --- |
| 从臂 CAN | `can0`（X5板载直连） | `can1`（USB-CAN） | 无；只改变底层通信口 |
| 主臂串口 | 板载UART | USB串口 | 无；由端口解析器选择 |
| 遥操作入口 | `teleoperation/scripts/run.sh` | `data_collection/scripts/start_teleop.sh` | 只有后者可与记录器配套 |
| 视频保存 | 默认 `libsvtav1` | 候选 `h264` + CPU分区 | 有；不得在同一数据集混用 |

任何时候只能有一个遥操作或推理进程占用控制入口；切换CAN、主臂端口或
遥操作入口前，先支撑机械臂并正常结束上一个进程。

为节省现场时间，默认不做四种组合的重复长测：先分别用普通遥操作快速确认
`can0`/`can1`或两种主臂串口的跟随与夹爪，再在当天选定的稳定链路上做一组
H.264保存回归。如需对两条链路都做数采回归，每条只采一组10–20秒短数据，
使用不同 `--root` 和 `--repo-id`，不在验收前混入正式数据集。

候选回归命令（仅在上述预检通过后使用）：

终端1使用数采专用遥操作；`can1`可按实际验收链路改为`can0`，CPU策略不依赖CAN类型：

```bash
cd /userdata/lumos_x5
export LUMOS_CAN=can1
export LUMOS_TELEOP_CPUSET=0-3
bash teleoperation/scripts/can_up.sh "$LUMOS_CAN"
bash data_collection/scripts/start_teleop.sh
```

终端2只使用一个全新的原始数据目录：

```bash
cd /userdata/lumos_x5
export LUMOS_RECORD_CPUSET=4-7
bash data_collection/scripts/record.sh \
  --root /userdata/datasets/save_isolation_acceptance_raw \
  --repo-id local/save_isolation_acceptance \
  --task "低负载保存回归" \
  --episodes 1 --fps 30 --camera /dev/video0 --width 640 --height 480 \
  --video-codec h264 --video-worker-cpuset 4-7 --video-worker-nice 15
```

同一H.264数据集以后续采时必须保留上述三个`--video-*`参数。回归完成前不要把该命令
替换根README中的正式数采入口。

保存完成后立即运行只读验收：

```bash
cd /userdata/lumos_x5
bash data_collection/scripts/analyze_save_control.sh \
  --root /userdata/datasets/save_isolation_acceptance_raw
```

`PASS_HOST_TIMING`要求保存窗口内关节命令、夹爪命令和遥测的主机时间最大间隔均不超过
50 ms，三类证据均连续存在，且没有夹爪失能样本、夹爪非零错误码和新增UDP接收溢出。
该结果仍不是电机硬件时间戳或任务成功证明。
