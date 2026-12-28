# 主从臂遥操作

该模块只负责 Star Arm 102 主臂到 Lumos 从臂的校准、状态读取和实时跟随，不包含数据采集、训练或策略推理。

## 组成

```text
upstream/       官方平滑分支源码快照，保持原样
product_entry.py 项目适配入口，只设置已验证关节方向
config/         当前主从臂参考姿态
vendor/         遥操作所需最小SDK与兼容动态库
scripts/        环境、诊断、CAN、校准和遥操作入口
```

日常使用只执行 `scripts/` 下的入口，不直接修改或运行 `upstream/` 中的源文件。

## 按键和退出

- HD实体按钮：按官方实现控制主臂悬停/释放。
- `Ctrl+C`：停止前台遥操作并进入官方清理路径；清理可能使从臂失能，退出前需可靠支撑。
- 本模块不创建额外后台控制进程。

## 重新校准

只有机械安装关系或参考姿态确实变化时才重新校准。校准结果会先保存到 `var/calibration/candidates/`，结束时由操作者选择是否应用，不会无确认地覆盖当前 `config/calibration.json`。

```bash
cd /userdata/lumos_x5
bash teleoperation/scripts/calibrate.sh
```

校准时主臂六轴需要覆盖实际遥操作会用到的完整范围，否则后续映射范围会被人为缩小。交互校准结束后输入 `y` 应用新校准，输入 `n` 或直接回车保留当前校准；也可以使用 `LUMOS_CALIBRATION_ACTION=apply` 或 `LUMOS_CALIBRATION_ACTION=keep` 明确指定行为。确认候选文件后，用 `scripts/activate_calibration.sh` 受控切换，并重新启动遥操作、数采或推理进程。
