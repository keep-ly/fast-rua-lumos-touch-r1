# 通用部署辅助文件

公共仓库只保留可复用脚本和说明，不包含某台机器的 IP、账号、标定值、模型权重和运行结果。

## AGX

AGX 侧优先使用 `Fast-RUA-main/examples/eval/eval_lumos_real.sh`。它默认做只读检查，只有显式设置 `ALLOW_MOTION=1` 才会执行机械臂动作。

```bash
cd Fast-RUA-main
export LUMOS_VENDOR="$PWD/../startouch_sdk-ready"
ROBOT_CONFIG=harness/config/lumos.local.json \
bash examples/eval/eval_lumos_real.sh
```

## 5090

5090 侧使用 Fast-RUA 自带的统一服务脚本。

```bash
cd Fast-RUA-main
MODEL_PATH=/path/to/model \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
SPEC_METHOD=none \
bash examples/eval/start_eval_server.sh
```

模型路径和 SAM3 路径由部署者自行填写。
