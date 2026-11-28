# 在 LIBERO 中运行任务并回看录像

目标是在 LIBERO-PRO 场景中运行一次任务，找到录像、规划器对话和工具调用记录。需要 Linux、NVIDIA GPU、与驱动兼容的 PyTorch，以及能访问规划模型的 API 凭据。只想先熟悉工具参数时，可以做[离线练习](first_robot_tool.md)。

## 准备仿真环境

在仓库根目录执行：

```bash
uv venv --python 3.11
source .venv/bin/activate
```

按显卡驱动选择 PyTorch 2.7.1 和 torchvision 0.22.1 对应的 CUDA 构建，装入当前环境。[PyTorch 官方安装命令](https://pytorch.org/get-started/previous-versions/)

```bash
uv pip install -e ".[libero-pro]"
liberopro-download-assets --skip-existing
hvla --env libero --help
```

准备 LIBERO 任务适用的 Pi0.5 权重目录和 SAM3 的模型文件。将下面的路径改成机器上的实际位置。将 `PLANNER_MODEL` 设为你的 Anthropic 账户可以使用的模型，并在当前终端设置 `ANTHROPIC_API_KEY`。

```bash
export PI05_CHECKPOINT_PATH=/path/to/libero-pi05
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
export PLANNER_MODEL='填写你的模型标识'
harnessvla-check-llm --planner claude_code --model "$PLANNER_MODEL"
```

## 运行任务并查看结果

```bash
hvla --env libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model "$PLANNER_MODEL" --output-dir logs/first-libero
```

在 `logs/first-libero/` 打开 `episode.mp4` 回看动作，打开 `transcript_*.json` 查看规划器的公开回复和工具调用。检查最后一次环境观测中的 `terminated` 判断任务是否完成。排查启动错误时先看同目录下的 `run.log`。

## 查看工具调用

使用同一套环境变量启动中文 Dashboard：

```bash
hvla --env libero --libero-type pro --planner claude_code --model "$PLANNER_MODEL" \
  --dashboard --dashboard-language zh-cn
```

打开终端打印的网址，在网页输入框提交 `/harnessvla-task libero_object_swap 2 0`。服务就绪后，展开一次工具调用，查看它收到的参数、返回结果以及对应的相机画面。结束会话时在启动终端按 Ctrl+C。

## 导出训练数据

在已配置的环境里安装 `uv pip install -e ".[libero-pro,flywheel]"`。重新运行上面的普通任务命令，加上 `--record-trajectory`，并把输出目录改成 `logs/recorded-libero`。获得包含 VLA 动作样本的成功轨迹后执行：

```bash
harnessvla-flywheel --vla --input-root logs/recorded-libero --output-dir exports/first-libero
```

打开 `exports/first-libero/report.json` 核对样本数量。导出目录需使用尚未存在的路径。
