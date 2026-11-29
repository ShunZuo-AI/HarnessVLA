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

<p align="center"><strong>让 Agent 规划任务，让工具连接机器人，让每一步执行都有迹可循。</strong></p>

<p align="center">
  <a href="pyproject.toml"><img src="assets/readme/python-version.svg" width="150" alt="Python 3.10–3.12"></a>
  <a href="LICENSE"><img src="assets/readme/license.svg" width="150" alt="Apache-2.0 license"></a>
  <a href="#quick-start"><img src="assets/readme/platform-linux.svg" width="150" alt="Linux platform"></a>
  <a href="#tutorials"><img src="assets/readme/tutorials.svg" width="150" alt="Hands-on tutorials"></a>
</p>

## 🎬 看看机器人如何执行任务

<p align="center">
  <a href="assets/readme/robodojo-camera-replay.webp"><img src="assets/readme/robodojo-camera-replay.webp" width="404" alt="RoboDojo 堆积木尝试中的头部与双腕相机同步回放"></a>
  <a href="assets/readme/robodojo-block-depth.webp"><img src="assets/readme/robodojo-block-depth.webp" width="404" alt="SAM3 标出的积木及同帧深度图，目标点深度为 0.613 米"></a><br>
  <sub>RoboDojo 实际仿真记录 · 三路相机回放 / RGB-D 定位 · 点击放大</sub>
</p>

## ✨ 从规划到执行

🧠 **Agent 规划** — Agent 根据任务与观测选择工具；你可以查看回复与调用记录。  
🦾 **机器人接入** — 使用已有环境，或为自己的机械臂适配 ROS 2 / SDK。  
🧩 **工具扩展** — 按任务新增、修改和删除工具，手动验证参数与结果。  
🔄 **数据 Flywheel** — 记录执行轨迹，将成功的 VLA 动作样本导出为 LeRobot 数据集。

<a id="tutorials"></a>

## 📚 动手教程

所有教程都在本页。第一次使用从安装开始；已有环境后，按需要选择真机、工具或仿真章节。

<p align="center">
  <a href="#quick-start"><img src="assets/readme/try-tools.svg" width="270" alt="试用已有工具：离线查看夹爪参数，再采集观测"></a>
  <a href="#simulation"><img src="assets/readme/run-simulation.svg" width="270" alt="运行仿真任务：配置场景和策略并回看录像"></a>
  <a href="#connect-arm"><img src="assets/readme/connect-arm.svg" width="270" alt="接入自己的机械臂：读取关节角，适配 ROS 2 或 SDK"></a>
</p>

| 本页章节 | 完成后你能做什么 |
| :--- | :--- |
| 🚀 [01 · 安装与离线试用](#quick-start) | 安装框架，查看夹爪工具的调用参数。 |
| 🦾 [02 · 连接双臂 Franka](#dual-franka) | 填写设备配置，采集工作台观测。 |
| 🔌 [03 · 接入自己的机械臂](#connect-arm) | 注册环境，读取第一个真实关节角。 |
| 🧩 [04 · 新增、修改和删除工具](#robot-tools) | 编写工具，通过框架调用并验证结果。 |
| 🧠 [05 · 运行仿真与 Agent](#simulation) | 运行任务，查看回复、工具调用和录像。 |
| 🔄 [06 · 用 Flywheel 导出数据](#flywheel) | 将成功轨迹中的动作样本导出为训练数据。 |

<a id="quick-start"></a>

## 🚀 01 · 安装与离线试用

需要 Linux 和 Python 3.10–3.12；下面使用 Python 3.11。准备好 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在终端执行：

```bash
git clone https://github.com/ShunZuo-AI/HarnessVLA.git
cd HarnessVLA
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
hvla --env dual_franka --help
```

帮助中出现 `--robot-config` 和 `--task-id`，说明框架已找到双臂 Franka。后续命令都在仓库根目录和已激活的 Python 环境中执行。

### 查看夹爪的调用参数

```bash
tools=environments.real_world.dual_franka.run_robot_tools_manually
python -m "$tools" --list-primitives
python -m "$tools" --schema open_gripper
python -m "$tools" --example open_gripper
```

第一条 Python 命令列出可用工具。第二条显示 `arm` 是必填参数，可以选 `left` 或 `right`。第三条打印一份有效请求：

```json
{"primitive": "open_gripper", "params": {"arm": "left"}}
```

到这里已经完成离线练习。要查看其他工具，把最后一条命令里的 `open_gripper` 换成 `view_env_state`，观察读取状态需要哪些参数。

<a id="dual-franka"></a>

## 🦾 02 · 连接双臂 Franka

**1. 建立自己的配置。** 本节适用于已装好厂商驱动、相机服务和 Ray 集群的双节点工作台。在运行手动工具的控制节点上，进入仓库根目录，复制并编辑样例：

```bash
mkdir -p local-config
cp -n environments/real_world/dual_franka/robot_connection_and_control/robot_settings.example.yaml local-config/dual-franka.yaml
```

打开 `local-config/dual-franka.yaml`，按实物核对这些字段：

| 配置位置 | 填什么 |
| --- | --- |
| `robot.arms.left`、`robot.arms.right` | 各控制节点实际连接的机械臂 IP、夹爪类型和串口。 |
| `cameras.observation`、`cameras.perception.d455` | 按安装位置填写相机类型和序列号。 |
| `workspace`、`perception.calibration` | 按工作台实测值填写工作范围和复位位姿。使用像素转三维坐标时，填入标定文件路径。 |

**2. 采一帧观测。** 在完成部署的控制节点上，激活真机环境，在仓库根目录执行：

```bash
python -m environments.real_world.dual_franka.run_robot_tools_manually \
  --robot-config local-config/dual-franka.yaml \
  --primitive view_env_state --params '{"step":-1}' \
  --output-dir logs/first-observation
```

**3. 核对结果。** 打开 `logs/first-observation/result.json`，在 `result` 中查看最新状态，再打开输出目录里的 PNG。确认视角与实际安装位置一致。若相机画面缺失，先对照序列号和连接节点；若环境服务未就绪，在控制节点运行 `ray status`，检查两个节点是否均已加入集群。

<a id="connect-arm"></a>

## 🔌 03 · 接入自己的机械臂

本练习在框架里注册一台名为 `my_arm` 的机械臂，让工具返回一个旋转关节的名称、角度和数据来源。先用样例消息跑通，再接 ROS 2 的关节状态话题。只有厂商 SDK 的设备也可以复用同一个工具入口。

### 1. 注册机械臂示例

完成第一章的基础安装后，在同一终端复制并注册示例：

```bash
cp -rT --no-clobber examples/my_arm environments/real_world/my_arm
hvla --env my_arm --help
```

首次练习使用空闲的 `my_arm` 目录名。帮助中应出现 `--robot-config` 和 `--live`。

### 2. 用样例验证工具

```bash
python -m environments.real_world.my_arm
```

这条命令会通过框架调度一次 `read_joint_position`。样例消息里有两个关节，工具按名字查到肘关节，再返回：

```json
{"joint": "elbow_joint", "angle_rad": 0.42, "source": "sample"}
```

打开 `environments/real_world/my_arm/robot_settings.yaml`，把 `joint_name` 改成 `shoulder_joint`，再次运行应得到 `0.15`。这一步可以验证读取的是配置指定的关节。

<a id="live-joint-state"></a>

### 3. 换成自己的真机话题

在能运行设备驱动和 ROS 2 CLI 的终端加载该设备的 ROS 环境，启动厂商的状态发布程序。用实际话题名替换下例的 `/joint_states`：

```bash
ros2 topic list -t
ros2 topic echo /joint_states sensor_msgs/msg/JointState --once
```

选择类型为 `sensor_msgs/msg/JointState` 的话题，从消息的 `name` 数组抄下一个旋转关节的完整名称。在刚才的配置文件中填写它们：

```yaml
joint_name: elbow_joint
joint_state_topic: /joint_states
```

在同一终端进入 HarnessVLA 仓库根目录，激活 Python 环境，再读取一次：

```bash
source .venv/bin/activate
python -m environments.real_world.my_arm --live
```

返回值中的 `source` 应为 `ros2`。机械臂静止时，将 `angle_rad` 与 ROS 消息中该关节同一索引的 `position` 对照，单位是弧度。等待超时先检查驱动、话题名和 ROS 域；找不到关节名时，检查拼写和命名空间。

### 4. 只有厂商 SDK 时改哪里

打开示例中的 `read_joint_position.py`，替换 `read_joint_state` 的真机读取分支。在该分支连接厂商 SDK，读取一帧实测关节位置，按相同顺序返回关节名称和角度。如果 SDK 返回度数，先用 `math.radians` 转为弧度。例如某台设备读到两个关节时，适配函数应返回这种结构：

```python
{"name": ["shoulder_joint", "elbow_joint"], "position": [0.15, 0.42]}
```

把 SDK 需要的地址或串口加入自己的 YAML，在 `register_robot_environment.py` 的工具方法里传给读取函数，并把真机结果中的来源改为 `sdk`。安装对应的 SDK 后用同一个 `--live` 命令对照厂商控制台读数。至此，框架已经能读取自己设备上的一个真实关节。

### 从读取状态到执行任务

接下来按任务需要选择模块。以双臂 Franka 为例：

| 想增加什么 | 在环境包里看哪里 | 怎样验收 |
| --- | --- | --- |
| 控制夹爪 | `robot_connection_and_control/` 调用 SDK，`planner_tools/` 注册动作并采集执行后的状态。 | 发出一次张开指令，比较动作前后的实际开度，检查超时如何返回。 |
| 使用相机 | `robot_observations/` 保存图像、相机名和坐标系。 | 打开保存的首帧，核对相机方向；需要三维定位时，再检查标定结果。 |
| 让规划器执行任务 | `robot_tasks/` 定义目标与成功条件，`planner_prompts/` 写操作约束，在环境入口组装工具。 | 选择一个可测量的目标，把最终设备读数与成功条件对照。 |

[查看双臂 Franka 的完整实现](environments/real_world/dual_franka/)。

下一章为这个示例增加可选单位的关节读取工具。

<a id="robot-tools"></a>

## 🧩 04 · 新增、修改和删除工具

完成上一章的“注册机械臂示例”和“用样例验证工具”后，你已经有 `environments/real_world/my_arm/`，可以从样例消息中读出肘关节的 `0.42` 弧度。

这次增加一个可选单位的工具，再通过框架调用它。所有步骤都在仓库根目录和已激活的 Python 环境中完成。

### 1. 定义工具参数

打开 `environments/real_world/my_arm/register_robot_environment.py`。在文件顶部添加以下两个导入。

```python
import math
from typing import Literal
```

在 `JointToolkit` 类中添加下面的方法。它复用已存在的读数函数，将 `unit` 限定为弧度或角度。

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

`@tool` 会从类型标注生成调用参数定义。这里的 `readonly=True` 表示读取状态；工具名称来自方法名，功能描述来自方法的文档字符串。

### 2. 注册并调用

在 `JointToolkit.__init__` 中的 `self.add_tool(self.read_joint_position)` 后面加入一行。

```python
        self.add_tool(self.read_joint_angle)
```

确认 `robot_settings.yaml` 中的 `joint_name` 为 `elbow_joint`。随后在仓库根目录执行完整命令。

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
    assert not result.is_error
    assert result.data["angle"] == 24.0642
PY
```

终端应打印以下内容，两个断言通过后命令正常结束。

```json
{"joint": "elbow_joint", "angle": 24.0642, "unit": "deg", "source": "sample"}
```

把调用参数改为 `{"unit": "rad"}`，同时把断言中的预期角度改为 `0.42`，再次运行。将 `unit` 改为 `invalid` 时，返回结果会包含 `error`，提示参数不合法，后面的成功断言会失败。

### 3. 修改工具

直接编辑 `read_joint_angle` 的参数、返回值或实现，重新启动命令即可。比如想提高显示精度，把 `round(angle, 4)` 改为 `round(angle, 6)`，同时将验证值改成 `24.064227`。

需要在同一个工具集实例中替换实现时，使用 `toolkit.replace_tool(new_tool)`。传入的新工具需与已有工具同名；框架会替换其参数定义和处理函数。日常开发只需编辑方法并重新运行。

### 4. 删除工具

删除构造函数中的 `self.add_tool(self.read_joint_angle)`，该工具就不会注册。再次运行第二步的脚本，返回 `unknown tool: read_joint_angle`。确认没有其他调用后，再删除这个方法及不再使用的导入。

若要在运行中的工具集里移除工具，可在第二步脚本的 `execute_tool` 前加入 `toolkit.remove_tool("read_joint_angle")`，验证同样的结果。

### 5. 换成真实设备读数

如果做过删除练习，先恢复第 1、2 步的导入、方法和注册，并移除调用脚本中的 `remove_tool`。

按[连接真机话题的步骤](#live-joint-state)启动设备的 ROS 2 状态发布程序。在第二步脚本中把 `parser.parse_args([])` 改为 `parser.parse_args(["--live"])`，并移除固定样例值的断言。核对返回的 `source` 为 `ros2`，将角度与厂商控制台的同一关节对照。

### 6. 增加运动工具时接哪里

夹爪开合等动作工具使用 `@tool` 注册，由方法调用设备控制接口。工具集的 `get_env_state` 负责在动作后读取并保存新的观测。关节示例只实现了读取工具，新增运动前还需补齐这一方法以及取消、超时和设备错误的处理。

双臂 Franka 展示了这条完整调用路径。

1. 在[动作方法](environments/real_world/dual_franka/planner_tools/arm_actions_and_observations.py)中找到 `open_gripper`，查看参数怎样转为设备请求。
2. 在[工具注册](environments/real_world/dual_franka/planner_tools/planner_tool_registration.py)中查看工具集怎样组装。
3. 在[状态记录](environments/real_world/dual_franka/robot_observations/record_robot_state.py)中查看动作后的相机画面和读数怎样保存。

对自己的设备实现后，先手动调用一个动作，比较前后读数，再让规划器选择调用。

<a id="simulation"></a>

## 🧠 05 · 运行仿真与 Agent

目标是在 LIBERO-PRO 场景中运行一次任务，找到录像、规划器对话和工具调用记录。需要 Linux、NVIDIA GPU、与驱动兼容的 PyTorch，以及能访问规划模型的 API 凭据。

### 准备仿真环境

使用第一章创建的 Python 环境，在仓库根目录执行后续命令。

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

### 运行任务并查看结果

```bash
hvla --env libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model "$PLANNER_MODEL" --output-dir logs/first-libero
```

在 `logs/first-libero/` 打开 `episode.mp4` 回看动作，打开 `transcript_*.json` 查看规划器的公开回复和工具调用。检查最后一次环境观测中的 `terminated` 判断任务是否完成。排查启动错误时先看同目录下的 `run.log`。

<a id="agent-records"></a>

### 查看 Agent 回复与工具调用

使用同一套环境变量启动中文 Dashboard：

```bash
hvla --env libero --libero-type pro --planner claude_code --model "$PLANNER_MODEL" \
  --dashboard --dashboard-language zh-cn
```

打开终端打印的网址，在网页输入框提交 `/harnessvla-task libero_object_swap 2 0`。服务就绪后，展开一次工具调用，查看它收到的参数、返回结果以及对应的相机画面。结束会话时在启动终端按 Ctrl+C。

<a id="flywheel"></a>

## 🔄 06 · 用 Flywheel 导出训练数据

使用上一章配置好的仿真环境、模型路径和 API 凭据，安装导出依赖并记录一次任务：

```bash
uv pip install -e ".[libero-pro,flywheel]"
hvla --env libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model "$PLANNER_MODEL" \
  --record-trajectory --output-dir logs/recorded-libero
```

获得包含 VLA 动作样本的成功轨迹后执行：

```bash
harnessvla-flywheel --vla --input-root logs/recorded-libero --output-dir exports/first-libero
```

打开 `exports/first-libero/report.json` 核对样本数量。导出目录需使用尚未存在的路径。

## 🌍 仿真与真实机器人

**🎮 仿真**　[LIBERO](environments/simulation/libero/) · [RoboDojo](environments/simulation/robodojo/) · [RoboCasa](environments/simulation/robocasa/) · [RoboTwin](environments/simulation/robotwin/) · [RoboLab](environments/simulation/robolab/) · [EFE](environments/simulation/efe/)

**🦾 真机**　[单臂 Franka](environments/real_world/franka/) · [双臂 Franka](environments/real_world/dual_franka/) · [YAM](environments/real_world/yam/)

各环境按设备、模型和相机分别配置。[双臂 Franka 配置示例](#dual-franka)


---

<p align="center">
  Python 3.10–3.12　·　<a href="LICENSE">Apache-2.0</a>　·　<a href="CONTRIBUTING_zh.md">🤝 参与贡献</a>　·　<a href="https://github.com/ShunZuo-AI/HarnessVLA/issues">💬 反馈问题</a>
</p>
