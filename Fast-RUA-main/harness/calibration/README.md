# Lumos Touch R1 现场标定目录

本目录只保存目标设备自己的标定结果，不从公共仓库复制旧设备的数值。运行配置只放部署参数和 `calibration_dir`。

完成现场标定后，至少生成以下两个文件。

```text
harness/calibration/cameras.yaml
harness/calibration/robot.yaml
```

`cameras.yaml` 应包含全局相机和腕部相机的内参、深度尺度与外参。`robot.yaml` 应包含 TCP、夹爪行程、home 位姿、桌面高度、工作空间和审核状态。

更换相机、相机支架、夹爪、TCP 或桌面结构后，需要重新验证对应标定项。长而细的夹爪不能直接沿用上一套夹爪的 TCP 和惯量参数。

推荐流程如下。

1. 记录机械臂型号、SDK 版本、相机序列号和安装方向。
2. 完成全局相机、腕部相机、TCP、home 和桌面标定。
3. 使用 `python -m rua_harness.real.lumos.config` 做离线格式检查。
4. 使用 `examples/eval/eval_lumos_real.sh` 做只读硬件检查。
5. 确认 TCP 投影、深度有效率、桌面高度和工作空间后，再允许低速运动。

标定文件属于现场部署资产，仓库的 `.gitignore` 会忽略 YAML 和 profile 子目录，避免把设备专用数据推送到公共仓库。

历史现场记录只保留在本机工作区，不作为公共仓库的默认标定配置。
