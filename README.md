<h1 align="center"><picture>
  <source media="(max-width: 600px)" srcset="assets/readme/harnessvla-overview-mobile.svg">
  <img src="assets/readme/harnessvla-overview.svg" width="100%" alt="HarnessVLA · 机器人任务执行框架。Agent 根据观测规划并调用工具。">
</picture></h1>

<p align="center">
  <a href="#quick-start"><strong>🚀 快速开始</strong></a>　·　
  <a href="#connect-arm">🦾 接入机械臂</a>　·　
  <a href="#agent-records">🔎 执行记录</a>　·　
  <a href="#robot-tools">🧩 扩展工具</a>
</p>

<p align="center"><strong>通过 Agent 规划、机器人工具和执行记录，组织仿真与真机任务。</strong></p>

<p align="center">
  <a href="pyproject.toml"><img src="assets/readme/python-version.svg" width="150" alt="Python 3.10–3.12"></a>
  <a href="LICENSE"><img src="assets/readme/license.svg" width="150" alt="Apache-2.0 license"></a>
  <a href="#quick-start"><img src="assets/readme/platform-linux.svg" width="150" alt="Linux platform"></a>
  <a href="#usage"><img src="assets/readme/tutorials.svg" width="150" alt="Usage guide"></a>
</p>

## 🎬 机器人执行演示

<p align="center">
  <a href="assets/readme/robodojo-camera-replay.webp"><img src="assets/readme/robodojo-camera-replay.webp" width="404" alt="RoboDojo 堆积木尝试中的头部与双腕相机同步回放"></a>
  <a href="assets/readme/robodojo-block-depth.webp"><img src="assets/readme/robodojo-block-depth.webp" width="404" alt="SAM3 标出的积木及同帧深度图，目标点深度为 0.613 米"></a><br>
  <sub>RoboDojo 实际仿真记录 · 三路相机回放 / RGB-D 定位 · 点击放大</sub>
</p>

HarnessVLA 将任务规划、设备控制、视觉观测和轨迹记录连接在同一执行流程中。支持已有机器人环境、自定义工具，以及 LeRobot 训练数据导出。

<a id="tutorials"></a>
<a id="usage"></a>

## 📖 使用说明

<p align="center">
  <a href="#quick-start"><img src="assets/readme/try-tools.svg" width="270" alt="安装与工具调用"></a>
  <a href="#simulation"><img src="assets/readme/run-simulation.svg" width="270" alt="仿真任务与执行记录"></a>
  <a href="#connect-arm"><img src="assets/readme/connect-arm.svg" width="270" alt="机械臂接入与配置"></a>
</p>

[安装](#quick-start) · [运行仿真](#simulation) · [查看执行过程](#agent-records) · [连接 Franka](#dual-franka) · [接入设备](#connect-arm) · [管理工具](#robot-tools) · [导出数据](#flywheel)

<a id="quick-start"></a>

## 🚀 安装

Linux · Python 3.10–3.12 · Git · [uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/ShunZuo-AI/HarnessVLA.git
cd HarnessVLA
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
hvla --env dual_franka --help
```

以下命令均在仓库根目录、已激活的 Python 环境中执行。仿真、设备驱动和模型依赖按对应环境安装。

**查看已有工具**

```bash
tools=environments.real_world.dual_franka.run_robot_tools_manually
python -m "$tools" --list-primitives
python -m "$tools" --schema open_gripper
python -m "$tools" --example open_gripper
```

分别列出工具、查询参数、打印请求示例。`--example` 不连接设备，返回：

```json
{"primitive": "open_gripper", "params": {"arm": "left"}}
```

<a id="simulation"></a>

## 🎮 运行仿真

以下使用 LIBERO-PRO、Pi0.5 和 SAM3，需要 NVIDIA GPU 与 Anthropic API 凭据。

### 安装环境

先安装与显卡驱动兼容的 PyTorch 2.7.1、torchvision 0.22.1：[官方安装命令](https://pytorch.org/get-started/previous-versions/)。随后安装仿真依赖与场景资源：

```bash
uv pip install -e ".[libero-pro]"
liberopro-download-assets --skip-existing
hvla --env libero --help
```

### 配置模型

**Pi0.5：** 使用适用于 LIBERO 的 PyTorch 权重及配套归一化参数。官方模型来源见 [OpenPI LIBERO](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md)，原始地址为 `gs://openpi-assets/checkpoints/pi05_libero/`。原始 JAX 权重需转换后使用；本页不含转换流程。

**SAM3：** 在 [Meta 模型页](https://huggingface.co/facebook/sam3)获得访问权限后，登录并下载：

```bash
uvx --from huggingface-hub hf auth login
uvx --from huggingface-hub hf download facebook/sam3 sam3.pt --local-dir models/sam3
```

替换 Pi0.5 路径和规划模型标识，设置 API 密钥并检查连接：

```bash
export PI05_CHECKPOINT_PATH=/path/to/libero-pi05
export SAM3_CHECKPOINT_PATH="$PWD/models/sam3/sam3.pt"
export PLANNER_MODEL='填写你的模型标识'
read -rsp 'Anthropic API key: ' ANTHROPIC_API_KEY
echo
export ANTHROPIC_API_KEY
harnessvla-check-llm --planner claude_code --model "$PLANNER_MODEL"
```

### 启动任务

```bash
hvla --env libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model "$PLANNER_MODEL" --output-dir logs/first-libero
```

| 参数 | 用途 |
| :--- | :--- |
| `--env` | 选择机器人或仿真环境。 |
| `--suite`、`--task` | 选择 LIBERO 任务集和任务编号。 |
| `--planner`、`--model` | 选择规划器及其模型。 |
| `--output-dir` | 设置本次任务的结果目录。 |

<a id="agent-records"></a>

## 🔎 查看执行过程

### 网页界面

沿用上述模型配置，启动中文 Dashboard：

```bash
hvla --env libero --libero-type pro --planner claude_code --model "$PLANNER_MODEL" \
  --dashboard --dashboard-language zh-cn
```

打开终端显示的网址，在输入框提交：

```text
/harnessvla-task libero_object_swap 2 0
```

展开工具调用可查看参数、返回值和相机画面。规划器输出的回复与计划会显示在会话中；内容取决于规划器。终端按 Ctrl+C 结束会话。

### 文件记录

普通任务的结果保存在 `--output-dir` 指定的目录中：

| 文件 | 内容 |
| :--- | :--- |
| `episode.mp4` | 执行动作录像。 |
| `transcript_*.json` | 规划器回复与工具调用。 |
| `states.json` | 每一步的环境状态和完成标记。 |
| `run.log` | 运行日志。 |

在 `states.json` 中查看 `steps` 最后一项的 `terminated`：`true` 表示环境判定成功。规划器调用 `finish` 表示结束规划，不能单独作为成功依据。

<a id="dual-franka"></a>

## 🦾 连接双臂 Franka

适用于已部署设备驱动、相机服务和双节点 Ray 集群的工作台。

### 设备配置

```bash
mkdir -p local-config
cp -n environments/real_world/dual_franka/robot_connection_and_control/robot_settings.example.yaml \
  local-config/dual-franka.yaml
```

编辑 `local-config/dual-franka.yaml`：

- **机械臂：** `robot.arms.left`、`robot.arms.right`，填写 IP、夹爪类型和串口。
- **相机：** `cameras.observation`、`cameras.perception.d455`，填写类型和序列号。
- **工作空间：** `workspace`，填写工作范围和复位位姿。
- **标定：** `perception.calibration`，按三维定位需要填写标定文件。

### 采集观测

在已安装设备依赖的环境中执行：

```bash
python -m environments.real_world.dual_franka.run_robot_tools_manually \
  --robot-config local-config/dual-franka.yaml \
  --primitive view_env_state --params '{"step":-1}' \
  --output-dir logs/first-observation
```

`logs/first-observation/result.json` 保存状态，相机画面保存为 PNG。没有画面时检查相机序列号和连接节点；服务未就绪时用 `ray status` 检查节点。

<a id="connect-arm"></a>

## 🔌 接入自己的设备

从 `examples/my_arm` 创建环境包，目标目录 `environments/real_world/my_arm` 须尚不存在。该示例提供关节状态读取；设备运动、相机和任务判定需按实际设备实现。

```bash
cp -rT --no-clobber examples/my_arm environments/real_world/my_arm
hvla --env my_arm --help
python -m environments.real_world.my_arm
```

默认读取样例数据，返回：

```json
{"joint": "elbow_joint", "angle_rad": 0.42, "source": "sample"}
```

**需要修改的文件**

- `robot_settings.yaml`：设备参数、关节名称和数据来源。
- `read_joint_position.py`：设备通信与关节读取。
- `register_robot_environment.py`：启动参数、工具注册和环境组装。

<a id="live-joint-state"></a>

### ROS 2 接口

启动设备驱动并加载其 ROS 2 环境，查询关节状态话题：

```bash
ros2 topic list -t
ros2 topic echo /joint_states sensor_msgs/msg/JointState --once
```

将实际话题和关节名写入 `robot_settings.yaml`：

```yaml
joint_name: elbow_joint
joint_state_topic: /joint_states
```

```bash
source .venv/bin/activate
python -m environments.real_world.my_arm --live
```

返回的 `source` 为 `ros2`，`angle_rad` 应与话题中该关节的 `position` 一致，单位为弧度。

### 厂商 SDK 接口

在 `read_joint_position.py` 中替换 `read_joint_state` 的真机读取分支，返回同序的关节名称与弧度值：

```python
{"name": ["shoulder_joint", "elbow_joint"], "position": [0.15, 0.42]}
```

将设备地址或串口放入 YAML，由 `register_robot_environment.py` 传给读取函数。真机来源改为 `sdk`，安装 SDK 后使用相同的 `--live` 命令运行。

### 动作、相机与任务

以双臂 Franka 的环境目录为参考：

- `robot_connection_and_control/`：设备连接与动作执行。
- `robot_observations/`：相机图像、状态和坐标系。
- `planner_tools/`：规划器可调用的工具。
- `robot_tasks/`、`planner_prompts/`：任务目标、成功条件和操作约束。

<a id="robot-tools"></a>

## 🧩 管理工具

在环境的工具集中定义方法，用 `add_tool` 注册。以下为 `my_arm` 增加可选单位的关节读取工具。

### 新增

在 `register_robot_environment.py` 顶部添加：

```python
import math
from typing import Literal
```

将方法加入 `JointToolkit` 类；SDK 接入沿用实际读取参数，并将真机来源改为 `sdk`。

```python
    @tool(readonly=True)
    def read_joint_angle(self, unit: Literal["rad", "deg"] = "rad") -> ToolResult:
        """读取配置中的关节，按指定单位返回角度。"""
        name = self.settings["joint_name"]
        state = read_joint_state(self.settings["joint_state_topic"], self.live)
        radians = joint_angle(state, name)
        angle = math.degrees(radians) if unit == "deg" else radians
        self.has_read_angle = True
        return ToolResult(data={"joint": name, "angle": round(angle, 4), "unit": unit, "source": "ros2" if self.live else "sample"})
```

在 `JointToolkit.__init__` 中注册：

```python
        self.add_tool(self.read_joint_angle)
```

`readonly=True` 声明只读工具；类型标注生成参数定义，方法名与文档字符串分别作为工具名和说明。

### 手动调用

以下命令加载 `my_arm` 并调用工具。样例配置使用 `joint_name: elbow_joint`；读取真机时，将 `parser.parse_args([])` 改为 `parser.parse_args(["--live"])`。

```bash
python - <<'PY'
import argparse
from contextlib import closing
from harnessvla.dashboard.dashboard_events import NullDashboardEventSink
from harnessvla.environment_runtime.discover_robot_environments import get_robot_spec, get_toolkit

spec = get_robot_spec("my_arm")
parser = argparse.ArgumentParser()
parser.add_argument("--output-dir")
spec.add_cli_args(parser, False)
args = parser.parse_args([])
config = spec.parse_config(args)
events = NullDashboardEventSink()
_, runtime = spec.init_runtime(args, config.output_dir, events, None)

with closing(get_toolkit("my_arm", runtime_kwargs=runtime, dashboard_events=events, config=config)) as toolkit:
    result = toolkit.execute_tool("read_joint_angle", {"unit": "deg"})
    print(result.to_text())
PY
```

样例返回 `angle: 24.0642`、`unit: deg`。参数改为 `{"unit": "rad"}` 时返回弧度。

### 修改与删除

修改方法后重新启动进程即可生效。运行中的工具集支持：

```python
toolkit.replace_tool(new_tool)
toolkit.remove_tool("read_joint_angle")
```

`replace_tool` 要求新旧工具同名。永久删除时移除 `self.add_tool(self.read_joint_angle)` 及不再使用的方法；再次调用会返回 `unknown tool`。

动作工具还需实现设备控制、动作后观测，以及取消、超时和设备错误处理。可参考双臂 Franka 的 [动作方法](environments/real_world/dual_franka/planner_tools/arm_actions_and_observations.py)、[工具注册](environments/real_world/dual_franka/planner_tools/planner_tool_registration.py)和[状态记录](environments/real_world/dual_franka/robot_observations/record_robot_state.py)。

<a id="flywheel"></a>

## 🔄 导出训练数据

在已配置的 LIBERO 环境中开启轨迹记录：

```bash
uv pip install -e ".[libero-pro,flywheel]"
hvla --env libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model "$PLANNER_MODEL" \
  --record-trajectory --output-dir logs/recorded-libero
```

将成功轨迹中的 VLA 动作样本导出为 LeRobot 数据集，输出目录须尚不存在：

```bash
harnessvla-flywheel --vla --input-root logs/recorded-libero --output-dir exports/first-libero
```

导出统计见 `exports/first-libero/report.json`。样本数为零时，检查任务成功状态、轨迹记录开关和 VLA 动作样本。

## 🌍 仿真与真实机器人

**🎮 仿真**　[LIBERO](environments/simulation/libero/) · [RoboDojo](environments/simulation/robodojo/) · [RoboCasa](environments/simulation/robocasa/) · [RoboTwin](environments/simulation/robotwin/) · [RoboLab](environments/simulation/robolab/) · [EFE](environments/simulation/efe/)

**🦾 真机**　[单臂 Franka](environments/real_world/franka/) · [双臂 Franka](environments/real_world/dual_franka/) · [YAM](environments/real_world/yam/)

各环境按设备、模型和相机分别配置。[双臂 Franka 配置示例](#dual-franka)

---

<p align="center">
  Python 3.10–3.12　·　<a href="LICENSE">Apache-2.0</a>　·　<a href="CONTRIBUTING_zh.md">🤝 参与贡献</a>　·　<a href="https://github.com/ShunZuo-AI/HarnessVLA/issues">💬 反馈问题</a>
</p>
