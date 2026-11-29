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

你给出任务，**Agent** 负责决定下一步，**工具**负责读相机、查状态或控制机械臂。工具返回的画面与读数叫作**观测**，Agent 根据观测继续规划。

```mermaid
flowchart LR
    task[📝 你给出任务] --> agent[🧠 Agent 选择工具]
    agent --> robot[🦾 工具读取或控制机器人]
    robot --> observation[📷 返回画面与读数]
    observation --> agent
```

🧠 **Agent 规划** — Agent 根据任务与观测选择工具；你可以查看回复与调用记录。  
🦾 **机器人接入** — 使用已有环境，或为自己的机械臂适配 ROS 2 / SDK。  
🧩 **工具扩展** — 按任务新增、修改和删除工具，手动验证参数与结果。  
🔄 **数据 Flywheel** — 记录执行轨迹，将成功轨迹中由机器人动作模型（VLA）生成的动作样本导出为 LeRobot 数据集。

<a id="tutorials"></a>

## 📚 动手教程

所有教程都在本页，不必从头做完六章。先安装，再选择与你的设备对应的路线。

> [!TIP]
> **只有电脑：** 01 → 03 的前两步 → 04 的离线练习。  
> **已有双臂 Franka 工作台：** 01 → 02。  
> **想接入其他机械臂：** 01 → 03 → 04。  
> **有 NVIDIA 显卡，想跑仿真：** 01 → 05 → 06。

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

> **本章目标：** 装好框架，查看“打开左夹爪”需要传什么参数。无需机械臂、显卡或模型账号。

### 1. 安装框架

需要 Linux、Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。uv 用来安装 Python 和依赖；下面让它创建 Python 3.11 环境，项目支持 Python 3.10–3.12。

打开终端，把下面整段命令复制进去：

```bash
git clone https://github.com/ShunZuo-AI/HarnessVLA.git
cd HarnessVLA
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
hvla --env dual_franka --help
```

**✅ 检查结果：** 终端显示帮助，里面有 `--robot-config` 和 `--task-id`，说明安装成功，框架找到了双臂 Franka 环境。

后续命令都在 `HarnessVLA` 目录中运行。每次新开终端，先进入该目录，再执行 `source .venv/bin/activate`。`.venv` 是本项目的 Python 环境；`hvla` 是框架的启动命令。

### 2. 查看工具需要什么参数

```bash
tools=environments.real_world.dual_franka.run_robot_tools_manually
python -m "$tools" --list-primitives
python -m "$tools" --schema open_gripper
python -m "$tools" --example open_gripper
```

这三条 Python 命令依次做三件事：列出工具、查看 `open_gripper` 的参数要求、打印一份调用示例。`arm` 表示操作哪条机械臂，`left` 是左臂，`right` 是右臂。

**✅ 检查结果：** 最后一条命令打印：

```json
{"primitive": "open_gripper", "params": {"arm": "left"}}
```

这段结果的意思是“用 `open_gripper` 工具打开左夹爪”。`--example` 只打印示例，不会让机械臂动作。

想看其他工具，把最后一条命令里的 `open_gripper` 换成 `view_env_state`。它用于读取机器人状态和画面。

[📚 返回教程目录](#tutorials) · [🔌 继续：接入自己的机械臂](#connect-arm)

---

<a id="dual-franka"></a>

## 🦾 02 · 连接双臂 Franka

> **本章目标：** 用已经部署好的双臂 Franka 工作台，采集一帧相机画面和设备状态。

本章需要实际的双臂 Franka、相机，以及已安装的设备驱动、相机服务和 Ray 集群。Ray 在这里负责协调两台控制电脑。如果你还没有这套工作台，可以直接做第三章的离线示例。

### 1. 复制设备配置

在连接工作台的控制电脑上，进入仓库目录，复制配置文件：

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

### 2. 读取一次画面与状态

在已安装设备依赖的 Python 环境中执行。`--robot-config` 指向刚才的配置文件，`--output-dir` 指定结果保存位置。


```bash
python -m environments.real_world.dual_franka.run_robot_tools_manually \
  --robot-config local-config/dual-franka.yaml \
  --primitive view_env_state --params '{"step":-1}' \
  --output-dir logs/first-observation
```

### 3. 打开采集结果

**✅ 检查结果：** `logs/first-observation/` 中有 `result.json` 和相机 PNG 图片。打开 JSON 中的 `result` 查看状态，打开图片核对画面是否来自正确的相机。

| 遇到的问题 | 先检查哪里 |
| :--- | :--- |
| 没有相机画面 | 配置中的相机序列号，以及相机连接在哪台电脑上。 |
| 环境服务没有就绪 | 在控制电脑运行 `ray status`，确认两台电脑都已加入集群。 |

[📚 返回教程目录](#tutorials)

---

<a id="connect-arm"></a>

## 🔌 03 · 接入自己的机械臂

> **本章目标：** 让框架读出你的机械臂上一个关节的角度。前两步用样例数据，没有机械臂也能做。

这里用 `my_arm` 作为新设备的名字。先运行项目自带的例子，再把读数来源换成真实设备。设备提供 ROS 2 接口时做第 3 步；只提供厂商 SDK 时做第 4 步，二选一。

### 1. 注册机械臂示例

完成第一章的基础安装后，在同一终端复制并注册示例：

```bash
cp -rT --no-clobber examples/my_arm environments/real_world/my_arm
hvla --env my_arm --help
```

首次练习使用尚不存在的 `my_arm` 目录，避免与自己的代码混在一起。**✅ 检查结果：** 帮助中出现 `--robot-config` 和 `--live`。

打开复制出来的目录，先认识这三个文件：

| 文件 | 它负责什么 | 什么时候改 |
| :--- | :--- | :--- |
| `robot_settings.yaml` | 保存关节名称和数据来源。 | 换设备、关节或 ROS 2 话题时。 |
| `read_joint_position.py` | 从设备读取数据，按关节名找角度。 | 换厂商 SDK 或设备通信方式时。 |
| `register_robot_environment.py` | 把配置、读取函数和工具接到框架里。 | 增加工具或启动参数时。 |

### 2. 用样例验证工具

```bash
python -m environments.real_world.my_arm
```

这条命令调用 `read_joint_position` 工具，按配置读取肘关节。**✅ 检查结果：**

```json
{"joint": "elbow_joint", "angle_rad": 0.42, "source": "sample"}
```

`joint` 是关节名，`angle_rad` 是弧度值，`source: sample` 表示数据来自样例文件。

试着打开 `environments/real_world/my_arm/robot_settings.yaml`，把 `joint_name` 改成 `shoulder_joint`，再次运行应得到 `0.15`。验证后改回 `elbow_joint`，方便继续下一章。

<a id="live-joint-state"></a>

### 3. 换成自己的真机话题

ROS 2 的“话题”可以理解为一条有名字的数据通道。机械臂驱动持续向它发送关节状态，框架从中读取一条消息。

先按设备厂商的说明启动驱动，并在终端加载对应的 ROS 2 环境。列出话题，再查看一条关节消息；把 `/joint_states` 换成设备的实际话题名：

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

**✅ 检查结果：** 返回值的 `source` 为 `ros2`。让机械臂保持静止，对照消息中的 `name` 与 `position`：如果关节名在 `name` 的第 2 项，它的弧度值就在 `position` 的第 2 项，应与工具返回的 `angle_rad` 一致。

读数超时先检查设备驱动和话题名；找不到关节则检查 `joint_name` 是否与消息中的名字完全一致。

### 4. 只有厂商 SDK 时改哪里

SDK 就是厂商提供的编程接口，用它可以连接设备、读取状态或发送动作。

打开 `environments/real_world/my_arm/read_joint_position.py`，修改 `read_joint_state` 中读取真机的部分，保留读取样例文件的部分。在该分支连接厂商 SDK，读取一帧实测关节位置，按相同顺序返回关节名称和角度。如果 SDK 返回度数，先用 `math.radians` 转为弧度。例如某台设备读到两个关节时，适配函数应返回这种结构：

```python
{"name": ["shoulder_joint", "elbow_joint"], "position": [0.15, 0.42]}
```

把 SDK 需要的地址或串口加入自己的 YAML，在 `register_robot_environment.py` 的工具方法里传给读取函数，并把真机结果中的来源改为 `sdk`。安装对应的 SDK 后用同一个 `--live` 命令对照厂商控制台读数。**✅ 检查结果：** 返回的关节名称和角度与厂商控制台一致，来源为 `sdk`。

### 从读取状态到执行任务

接下来按任务需要选择模块。以双臂 Franka 为例：

| 想增加什么 | 在环境包里看哪里 | 怎样验收 |
| --- | --- | --- |
| 控制夹爪 | `robot_connection_and_control/` 调用 SDK，`planner_tools/` 注册动作并采集执行后的状态。 | 发出一次张开指令，比较动作前后的实际开度，检查超时如何返回。 |
| 使用相机 | `robot_observations/` 保存图像、相机名和坐标系。 | 打开保存的首帧，核对相机方向；需要三维定位时，再检查标定结果。 |
| 让规划器执行任务 | `robot_tasks/` 定义目标与成功条件，`planner_prompts/` 写操作约束，在环境入口组装工具。 | 选择一个可测量的目标，把最终设备读数与成功条件对照。 |

[查看双臂 Franka 的完整实现](environments/real_world/dual_franka/)。

[📚 返回教程目录](#tutorials) · [🧩 继续：给机械臂增加工具](#robot-tools)

---

<a id="robot-tools"></a>

## 🧩 04 · 新增、修改和删除工具

> **本章目标：** 写一个工具，让调用者选择返回弧度还是角度，再练习修改和删除它。离线部分只需要电脑。

先完成第三章的前两步，确认 `my_arm` 能返回 `0.42` 弧度。本章把它换算成 `24.0642` 度；一个“工具”就是框架能按名字调用的 Python 函数。

### 1. 定义工具参数

打开 `environments/real_world/my_arm/register_robot_environment.py`。在文件顶部添加以下两个导入。

```python
import math
from typing import Literal
```

如果第三章已改为厂商 SDK，下面的读取函数沿用你已验证的参数，真机来源写成 `sdk`。

找到 `class JointToolkit(Toolkit):`，把下面的方法放进这个类，与已有的 `read_joint_position` 方法对齐。`unit="rad"` 表示弧度，`unit="deg"` 表示角度。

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

`@tool` 把方法标记为工具，`readonly=True` 表示它只读取状态。框架会把方法名当作工具名，把三引号中的一句话当作工具说明；`Literal` 限定了 `unit` 的两个可选值。

### 2. 注册并调用

在 `JointToolkit.__init__` 中的 `self.add_tool(self.read_joint_position)` 后面加入一行。

```python
        self.add_tool(self.read_joint_angle)
```

确认 `robot_settings.yaml` 中的 `joint_name` 为 `elbow_joint`。把下面整段命令复制到终端，包括首行 `python -` 和最后一行 `PY`。它会加载 `my_arm`、调用新工具，再检查结果；重点看 `execute_tool` 这一行的工具名和参数。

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

**✅ 检查结果：** 终端打印下面的内容，命令正常结束。两个 `assert` 用来自动检查是否报错、角度是否正确。

```json
{"joint": "elbow_joint", "angle": 24.0642, "unit": "deg", "source": "sample"}
```

可以在同一个脚本里尝试两种参数：

| 传给 `execute_tool` 的参数 | 应看到什么 | 怎样检查 |
| :--- | :--- | :--- |
| `{"unit": "rad"}` | `angle` 为 `0.42`。 | 把最后一行断言中的 `24.0642` 改成 `0.42`。 |
| `{"unit": "invalid"}` | `error` 提示单位不合法。 | 此时成功断言会失败，这是预期结果。 |

练习后把参数与断言恢复为上面的角度示例。

### 3. 修改工具

直接编辑 `read_joint_angle` 的参数、返回值或实现，重新启动命令即可。比如想提高显示精度，把 `round(angle, 4)` 改为 `round(angle, 6)`，同时将验证值改成 `24.064227`。

**✅ 检查结果：** 再次执行调用脚本，角度变成 `24.064227`。

如果程序已经在运行，也可以用 `toolkit.replace_tool(new_tool)` 替换工具；新工具需与原工具同名。

### 4. 删除工具

删除构造函数中的 `self.add_tool(self.read_joint_angle)`，该工具就不会注册。再次运行第二步的脚本，返回 `unknown tool: read_joint_angle`，后面的成功断言会失败。这说明工具已经移除。确认没有其他调用后，再删除这个方法及不再使用的导入。

若要在运行中的工具集里移除工具，可在第二步脚本的 `execute_tool` 前加入 `toolkit.remove_tool("read_joint_angle")`，验证同样的结果。

### 5. 换成真实设备读数

如果做过删除练习，先恢复第 1、2 步的导入、方法和注册，并移除调用脚本中的 `remove_tool`。

ROS 2 设备按[连接真机话题的步骤](#live-joint-state)启动状态发布程序；SDK 设备沿用第三章验证过的连接配置。在第二步脚本中把 `parser.parse_args([])` 改为 `parser.parse_args(["--live"])`，并移除固定样例值的断言。核对 `source` 与接入方式一致：ROS 2 为 `ros2`，厂商 SDK 为 `sdk`。将角度与厂商控制台的同一关节对照。

### 6. 增加运动工具时接哪里

夹爪开合等动作工具使用 `@tool` 注册，由方法调用设备控制接口。工具集的 `get_env_state` 负责在动作后读取并保存新的观测。关节示例只实现了读取工具，新增运动前还需补齐这一方法以及取消、超时和设备错误的处理。

双臂 Franka 展示了这条完整调用路径。

1. 在[动作方法](environments/real_world/dual_franka/planner_tools/arm_actions_and_observations.py)中找到 `open_gripper`，查看参数怎样转为设备请求。
2. 在[工具注册](environments/real_world/dual_franka/planner_tools/planner_tool_registration.py)中查看工具集怎样组装。
3. 在[状态记录](environments/real_world/dual_franka/robot_observations/record_robot_state.py)中查看动作后的相机画面和读数怎样保存。

对自己的设备实现后，先手动调用一个动作，比较前后读数，再让规划器选择调用。

[📚 返回教程目录](#tutorials) · [🧠 继续：在仿真中运行 Agent](#simulation)

---

<a id="simulation"></a>

## 🧠 05 · 运行仿真与 Agent

> **本章目标：** 让 Agent 在虚拟场景里执行一次任务，随后回看动作、回复和工具调用。

需要 Linux、NVIDIA 显卡、兼容显卡驱动的 PyTorch，以及 Anthropic API 账号与密钥。还要准备两套模型文件：Pi0.5 是本例使用的 VLA，负责预测机器人动作，SAM3 负责图像分割。模型文件不包含在基础安装中。

### 1. 安装仿真环境

使用第一章创建的 Python 环境，在仓库根目录执行后续命令。

按显卡驱动选择 PyTorch 2.7.1 和 torchvision 0.22.1 对应的 CUDA 构建，装入当前环境。[PyTorch 官方安装命令](https://pytorch.org/get-started/previous-versions/)

```bash
uv pip install -e ".[libero-pro]"
liberopro-download-assets --skip-existing
hvla --env libero --help
```

### 2. 填写模型路径与账号信息

**Pi0.5：** 官方 LIBERO 权重来源见 [OpenPI 的 LIBERO 示例](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md)，发布位置为 `gs://openpi-assets/checkpoints/pi05_libero/`。当前推理后端需要已转换的 PyTorch 权重及配套的归一化参数；官方原始 JAX 目录不能直接作为本例的模型目录。本节从你已准备好兼容权重开始，尚未提供 JAX 权重的转换教程。

**SAM3：** 在 [Meta 的模型页面](https://huggingface.co/facebook/sam3)申请访问权限。获批后，使用该账号的 Hugging Face 令牌登录并下载：

```bash
uvx --from huggingface-hub hf auth login
uvx --from huggingface-hub hf download facebook/sam3 sam3.pt --local-dir models/sam3
```

下面的 Pi0.5 路径必须替换为你机器上的真实位置；SAM3 路径对应刚才的下载目录。

| 设置 | 填什么 |
| :--- | :--- |
| `PI05_CHECKPOINT_PATH` | Pi0.5 权重所在的文件夹。 |
| `SAM3_CHECKPOINT_PATH` | SAM3 模型文件的完整路径。 |
| `PLANNER_MODEL` | 你的 Anthropic 账号可用的模型标识。 |
| `ANTHROPIC_API_KEY` | 该账号的 API 密钥。 |

在当前终端输入这些设置，再检查能否连接规划模型：

```bash
export PI05_CHECKPOINT_PATH=/path/to/libero-pi05
export SAM3_CHECKPOINT_PATH="$PWD/models/sam3/sam3.pt"
export PLANNER_MODEL='填写你的模型标识'
read -rsp '输入 Anthropic API 密钥: ' ANTHROPIC_API_KEY
echo
export ANTHROPIC_API_KEY
harnessvla-check-llm --planner claude_code --model "$PLANNER_MODEL"
```

密钥输入时不会显示在终端里。连接检查通过后继续；如果报鉴权错误，先核对密钥和模型标识。

### 3. 运行一次任务

```bash
hvla --env libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model "$PLANNER_MODEL" --output-dir logs/first-libero
```

命令选择 `libero_object_swap` 场景集中的第 2 号任务，`--seed 0` 固定随机种子，结果保存到 `logs/first-libero/`。

### 4. 找到录像和执行记录

| 想看什么 | 打开哪个文件 |
| :--- | :--- |
| 机器人怎样运动 | `logs/first-libero/episode.mp4` |
| Agent 的回复、调用了什么工具 | 同目录下的 `transcript_*.json` |
| 为什么启动或执行失败 | 同目录下的 `run.log` |

**✅ 判断任务是否成功：** 打开 `logs/first-libero/states.json`，查看 `steps` 数组最后一项的 `terminated`。值为 `true` 表示环境判定成功，`false` 表示尚未成功。Agent 调用 `finish` 只表示它结束了规划，任务是否成功以环境结果为准。

<a id="agent-records"></a>

### 5. 在网页中查看 Agent 执行过程

Dashboard 是框架的网页界面。保持刚才的终端和模型设置，执行：

```bash
hvla --env libero --libero-type pro --planner claude_code --model "$PLANNER_MODEL" \
  --dashboard --dashboard-language zh-cn
```

1. 打开终端打印的网址。
2. 在网页输入框提交 `/harnessvla-task libero_object_swap 2 0`。
3. 服务就绪后，展开一条工具调用，查看输入参数、返回结果与相机画面。
4. 结束后，在启动终端按 Ctrl+C。

这里显示 Agent 对外输出的回复、计划和工具记录；是否有计划文字取决于所用规划器，不是模型内部的隐藏推理。

[📚 返回教程目录](#tutorials) · [🔄 继续：导出训练数据](#flywheel)

---

<a id="flywheel"></a>

## 🔄 06 · 用 Flywheel 导出训练数据

> **本章目标：** 把机器人执行任务的过程保存下来，转成可用于训练的数据。

Flywheel 是项目里的轨迹处理工具。这里会把成功轨迹中的 VLA 动作样本导出为 LeRobot 数据集。先完成第五章，确认仿真和模型能正常运行。

### 1. 记录一次任务

保持第五章的环境设置，安装依赖后运行：

```bash
uv pip install -e ".[libero-pro,flywheel]"
hvla --env libero --libero-type pro --suite libero_object_swap --task 2 --seed 0 \
  --planner claude_code --model "$PLANNER_MODEL" \
  --record-trajectory --output-dir logs/recorded-libero
```

`--record-trajectory` 会开启轨迹记录。等任务完成，确认环境判定成功，且执行过程中产生了 VLA 动作样本，再继续导出。

### 2. 导出为训练数据

使用尚不存在的输出目录，执行：

```bash
harnessvla-flywheel --vla --input-root logs/recorded-libero --output-dir exports/first-libero
```

### 3. 检查导出结果

**✅ 检查结果：** 打开 `exports/first-libero/report.json`，核对导出的样本数量。如果没有导出样本，先检查任务是否成功、是否加了 `--record-trajectory`，以及任务是否产生过 VLA 动作。

[📚 返回教程目录](#tutorials)

---

## 🌍 仿真与真实机器人

**🎮 仿真**　[LIBERO](environments/simulation/libero/) · [RoboDojo](environments/simulation/robodojo/) · [RoboCasa](environments/simulation/robocasa/) · [RoboTwin](environments/simulation/robotwin/) · [RoboLab](environments/simulation/robolab/) · [EFE](environments/simulation/efe/)

**🦾 真机**　[单臂 Franka](environments/real_world/franka/) · [双臂 Franka](environments/real_world/dual_franka/) · [YAM](environments/real_world/yam/)

各环境按设备、模型和相机分别配置。[双臂 Franka 配置示例](#dual-franka)


---

<p align="center">
  Python 3.10–3.12　·　<a href="LICENSE">Apache-2.0</a>　·　<a href="CONTRIBUTING_zh.md">🤝 参与贡献</a>　·　<a href="https://github.com/ShunZuo-AI/HarnessVLA/issues">💬 反馈问题</a>
</p>
