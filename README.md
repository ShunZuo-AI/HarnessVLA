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

## 🎬 机器人执行演示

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

**🦾 接入设备**　使用已有环境，或适配自己的机械臂。  
**🧩 扩展工具**　新增、修改和删除工具，手动验证结果。  
**🔄 积累数据**　将动作模型（VLA）生成的成功轨迹导出为训练数据。

<a id="tutorials"></a>

## 📚 动手教程

以下六章都在本页。先完成安装，再选择与你的设备对应的路线。

<p align="center">
  <a href="#quick-start"><img src="assets/readme/try-tools.svg" width="270" alt="试用已有工具：离线查看夹爪参数，再采集观测"></a>
  <a href="#simulation"><img src="assets/readme/run-simulation.svg" width="270" alt="运行仿真任务：配置场景和策略并回看录像"></a>
  <a href="#connect-arm"><img src="assets/readme/connect-arm.svg" width="270" alt="接入自己的机械臂：读取关节角，适配 ROS 2 或 SDK"></a>
</p>

**先选路线**

| 你准备了什么 | 建议阅读顺序 |
| :--- | :--- |
| 💻 只有电脑 | **01** 安装 → **03** 样例读数 → **04** 离线工具练习 |
| 🦾 双臂 Franka 工作台 | **01** 安装 → **02** 采集观测 |
| 🔌 其他机械臂 | **01** 安装 → **03** 设备接入 → **04** 扩展工具 |
| 🎮 NVIDIA 显卡与模型 | **01** 安装 → **05** 仿真 → **06** 数据导出 |

<p align="center">
  <a href="#quick-start">01 安装</a>　/　<a href="#dual-franka">02 Franka</a>　/　<a href="#connect-arm">03 接入设备</a><br>
  <a href="#robot-tools">04 扩展工具</a>　/　<a href="#simulation">05 运行 Agent</a>　/　<a href="#flywheel">06 导出数据</a>
</p>

---

<a id="quick-start"></a>

## 🚀 01 · 安装与离线试用

> [!NOTE]
> **完成这一章，你会：** 装好框架，查看“打开左夹爪”需要传什么参数。无需机械臂、显卡或模型账号。

### 1. 安装框架

**准备：** Linux · Git · [uv](https://docs.astral.sh/uv/getting-started/installation/)

uv 会创建独立的 Python 3.11 环境，并安装项目依赖。

打开终端，把下面整段命令复制进去：

```bash
git clone https://github.com/ShunZuo-AI/HarnessVLA.git
cd HarnessVLA
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
hvla --env dual_franka --help
```

> **✓ 成功标志**
> 帮助中出现 `--robot-config` 和 `--task-id`，说明框架已找到双臂 Franka。

后续命令都在 `HarnessVLA` 目录和已激活的 Python 环境中运行。

<details>
<summary><strong>💡 新开终端后，怎样继续？</strong></summary>

进入下载好的 `HarnessVLA` 目录，再执行：

```bash
source .venv/bin/activate
```

`.venv` 是本项目的 Python 环境，`hvla` 是框架的启动命令。

</details>

### 2. 查看工具需要什么参数

```bash
tools=environments.real_world.dual_franka.run_robot_tools_manually
python -m "$tools" --list-primitives
python -m "$tools" --schema open_gripper
python -m "$tools" --example open_gripper
```

三条命令依次是：**列出工具 → 查看参数 → 打印示例**。

`arm` 表示操作哪条机械臂：`left` 是左臂，`right` 是右臂。

**✓ 预期输出**

```json
{"primitive": "open_gripper", "params": {"arm": "left"}}
```

这段结果的意思是“用 `open_gripper` 工具打开左夹爪”。`--example` 只打印示例，不会让机械臂动作。

想看其他工具，把最后一条命令里的 `open_gripper` 换成 `view_env_state`。它用于读取机器人状态和画面。

[📚 返回教程目录](#tutorials) · [🔌 继续：接入自己的机械臂](#connect-arm)

---

<a id="dual-franka"></a>

## 🦾 02 · 连接双臂 Franka

> [!NOTE]
> **完成这一章，你会：** 用已经部署好的双臂 Franka 工作台，采集一帧相机画面和设备状态。

**准备：** 双臂 Franka · 相机 · 已部署的驱动和相机服务 · Ray 集群

Ray 负责协调两台控制电脑。没有这套工作台，直接做[第三章的离线示例](#connect-arm)。

### 1. 复制设备配置

在连接工作台的控制电脑上，进入仓库目录，复制配置文件：

```bash
mkdir -p local-config
cp -n environments/real_world/dual_franka/robot_connection_and_control/robot_settings.example.yaml \
  local-config/dual-franka.yaml
```

打开 `local-config/dual-franka.yaml`，按实物核对这些字段：

**① 机械臂与夹爪**  
`robot.arms.left` · `robot.arms.right`  
填写各控制电脑连接的机械臂 IP、夹爪类型和串口。

**② 相机**  
`cameras.observation` · `cameras.perception.d455`  
按安装位置填写相机类型和序列号。

**③ 工作空间与标定**  
`workspace` · `perception.calibration`  
填写实测工作范围和复位位姿。需要像素转三维坐标时，再填标定文件路径。

### 2. 读取一次画面与状态

在已安装设备依赖的 Python 环境中执行。`--robot-config` 指向刚才的配置文件，`--output-dir` 指定结果保存位置。

```bash
python -m environments.real_world.dual_franka.run_robot_tools_manually \
  --robot-config local-config/dual-franka.yaml \
  --primitive view_env_state --params '{"step":-1}' \
  --output-dir logs/first-observation
```

### 3. 打开采集结果

结果保存在 `logs/first-observation/`：

- **设备状态：** 打开 `result.json`，查看 `result`。
- **相机画面：** 打开 PNG，核对相机位置和视角。

> **✓ 成功标志**
> 能读到设备状态，并看到工作台的正确画面。

<details>
<summary><strong>🔧 读不到画面或服务没启动？</strong></summary>

| 遇到的问题 | 先检查哪里 |
| :--- | :--- |
| 没有相机画面 | 配置中的相机序列号，以及相机连接在哪台电脑上。 |
| 环境服务没有就绪 | 在控制电脑运行 `ray status`，确认两台电脑都已加入集群。 |

</details>

[📚 返回教程目录](#tutorials)

---

<a id="connect-arm"></a>

## 🔌 03 · 接入自己的机械臂

> [!NOTE]
> **完成这一章，你会：** 让框架读出你的机械臂上一个关节的角度。前两步用样例数据，没有机械臂也能做。

本章用 `my_arm` 作为新设备名。先跑样例，再换成真实读数。

**操作路线：** 复制示例 → 读取样例 → 选择 **ROS 2** 或 **厂商 SDK** 接入。

### 1. 注册机械臂示例

完成第一章的基础安装后，在同一终端复制并注册示例：

```bash
cp -rT --no-clobber examples/my_arm environments/real_world/my_arm
hvla --env my_arm --help
```

首次练习使用尚不存在的 `my_arm` 目录。

> **✓ 成功标志**
> 帮助中出现 `--robot-config` 和 `--live`。

打开复制出来的目录，先认识这三个文件：

**改关节名和数据来源**  
`robot_settings.yaml`

**改设备读取方式或厂商 SDK**  
`read_joint_position.py`

**增加工具或启动参数**  
`register_robot_environment.py`

### 2. 用样例验证工具

```bash
python -m environments.real_world.my_arm
```

这条命令调用 `read_joint_position`，按配置读取肘关节。

**✓ 预期输出**

```json
{"joint": "elbow_joint", "angle_rad": 0.42, "source": "sample"}
```

`joint` 是关节名，`angle_rad` 是弧度值，`source: sample` 表示数据来自样例文件。

> **动手试一下**
> 在 `robot_settings.yaml` 中把 `joint_name` 改成 `shoulder_joint`，再次运行应得到 `0.15`。验证后改回 `elbow_joint`。

<a id="live-joint-state"></a>

### 3. 连接真机 · ROS 2 路线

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

> **✓ 成功标志**
> 返回值的 `source` 为 `ros2`，`angle_rad` 与设备发布的角度一致。

让机械臂保持静止再核对读数。`name` 和 `position` 一一对应：关节名在第 2 项，角度也在第 2 项。

读数超时先检查设备驱动和话题名；找不到关节则检查 `joint_name` 是否与消息中的名字完全一致。

### 4. 连接真机 · 厂商 SDK 路线

SDK 就是厂商提供的编程接口，用它可以连接设备、读取状态或发送动作。

打开 `environments/real_world/my_arm/read_joint_position.py`，找到 `read_joint_state`。

1. 保留读取样例文件的部分。
2. 将真机读取部分改为调用厂商 SDK。
3. 返回关节名称和对应角度；若 SDK 返回度数，用 `math.radians` 转为弧度。

例如，读到两个关节后，应返回这样的结构：

```python
{"name": ["shoulder_joint", "elbow_joint"], "position": [0.15, 0.42]}
```

把设备地址或串口写入 `robot_settings.yaml`，在 `register_robot_environment.py` 中传给读取函数。将真机结果的 `source` 改为 `sdk`。

安装厂商 SDK 后，运行同一个 `--live` 命令。

> **✓ 成功标志**
> 关节名称和角度与厂商控制台一致，`source` 为 `sdk`。

<details>
<summary><strong>🦾 读到状态后，怎样增加相机和动作？</strong></summary>

以双臂 Franka 为例，按任务需要补齐以下模块：

**控制夹爪**  
在 `robot_connection_and_control/` 调用 SDK，在 `planner_tools/` 注册动作。先发一次张开指令，对照实际开度，并检查超时结果。

**接入相机**  
在 `robot_observations/` 保存图像、相机名和坐标系。先核对首帧方向；需要三维定位时，再检查标定结果。

**定义任务**  
在 `robot_tasks/` 定义目标和成功条件，在 `planner_prompts/` 写操作约束。用最终设备读数核对任务是否完成。

[查看双臂 Franka 实现](environments/real_world/dual_franka/)

</details>

[📚 返回教程目录](#tutorials) · [🧩 继续：给机械臂增加工具](#robot-tools)

---

<a id="robot-tools"></a>

## 🧩 04 · 新增、修改和删除工具

> [!NOTE]
> **完成这一章，你会：** 写一个工具，让调用者选择返回弧度还是角度，再练习修改和删除它。离线部分只需要电脑。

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

<details>
<summary><strong>💡 这几个标记是什么意思？</strong></summary>

- `@tool`：把方法标记为工具；再用 `add_tool` 加入工具集。
- `readonly=True`：声明这个工具只读取状态。
- `Literal["rad", "deg"]`：单位只能选弧度或角度。
- 方法名与三引号中的说明：告诉框架工具叫什么、做什么。

</details>

### 2. 注册并调用

在 `JointToolkit.__init__` 中的 `self.add_tool(self.read_joint_position)` 后面加入一行。

```python
        self.add_tool(self.read_joint_angle)
```

先确认 `robot_settings.yaml` 中的 `joint_name` 为 `elbow_joint`。

下面的脚本会**加载设备 → 调用工具 → 检查结果**。复制完整代码块，包括首尾的 `PY`；调用工具的是 `execute_tool` 那一行。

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

**✓ 预期输出**

两个 `assert` 自动检查是否报错、角度是否正确，通过后命令正常结束。

```json
{"joint": "elbow_joint", "angle": 24.0642, "unit": "deg", "source": "sample"}
```

<details>
<summary><strong>🧪 可选练习：换单位，或传一个错误参数</strong></summary>

**改为弧度**  
传入 `{"unit": "rad"}`，并把最后一行断言中的 `24.0642` 改成 `0.42`。结果的 `angle` 应为 `0.42`。

**试试错误参数**  
传入 `{"unit": "invalid"}`，结果会包含 `error`，成功断言也会失败。这是预期结果。

练习后恢复角度示例的参数与断言。

</details>

### 3. 修改工具

直接编辑 `read_joint_angle` 的参数、返回值或实现，重新启动命令即可。比如想提高显示精度，把 `round(angle, 4)` 改为 `round(angle, 6)`，同时将验证值改成 `24.064227`。

> **✓ 成功标志**
> 再次运行调用脚本，角度变成 `24.064227`。

如果程序已经在运行，也可以用 `toolkit.replace_tool(new_tool)` 替换工具；新工具需与原工具同名。

### 4. 删除工具

删除构造函数中的 `self.add_tool(self.read_joint_angle)`，再运行第 2 步的脚本。

> **✓ 成功标志**
> 返回 `unknown tool: read_joint_angle`，成功断言失败，说明工具已移除。

确认没有其他调用后，再删除方法和不再使用的导入。

若要在运行中的工具集里移除工具，可在第二步脚本的 `execute_tool` 前加入 `toolkit.remove_tool("read_joint_angle")`，验证同样的结果。

### 5. 换成真实设备读数

如果做过删除练习，先恢复第 1、2 步的导入、方法和注册，并移除调用脚本中的 `remove_tool`。

1. **连接设备：** ROS 2 设备按[真机读取步骤](#live-joint-state)启动驱动；SDK 设备沿用第三章的配置。
2. **开启真机读取：** 将第 2 步脚本中的 `parser.parse_args([])` 改为 `parser.parse_args(["--live"])`。
3. **核对读数：** 移除固定样例角度的断言，和厂商控制台对照同一关节。

> **✓ 成功标志**
> 角度与设备一致，来源与接口一致：ROS 2 为 `ros2`，厂商 SDK 为 `sdk`。

<details>
<summary><strong>🦾 进阶：增加夹爪开合等运动工具</strong></summary>

夹爪开合等动作工具使用 `@tool` 注册，由方法调用设备控制接口。工具集的 `get_env_state` 负责在动作后读取并保存新的观测。关节示例只实现了读取工具，新增运动前还需补齐这一方法以及取消、超时和设备错误的处理。

双臂 Franka 展示了这条完整调用路径。

1. 在[动作方法](environments/real_world/dual_franka/planner_tools/arm_actions_and_observations.py)中找到 `open_gripper`，查看参数怎样转为设备请求。
2. 在[工具注册](environments/real_world/dual_franka/planner_tools/planner_tool_registration.py)中查看工具集怎样组装。
3. 在[状态记录](environments/real_world/dual_franka/robot_observations/record_robot_state.py)中查看动作后的相机画面和读数怎样保存。

对自己的设备实现后，先手动调用一个动作，比较前后读数，再让规划器选择调用。

</details>

[📚 返回教程目录](#tutorials) · [🧠 继续：在仿真中运行 Agent](#simulation)

---

<a id="simulation"></a>

## 🧠 05 · 运行仿真与 Agent

> [!NOTE]
> **完成这一章，你会：** 让 Agent 在虚拟场景里执行一次任务，随后回看动作、回复和工具调用。

**准备：** Linux · NVIDIA 显卡 · 兼容的 PyTorch · Anthropic API 账号与密钥

还需要两套模型文件：**Pi0.5** 预测动作，**SAM3** 分割图像。它们不包含在基础安装中。

### 1. 安装仿真环境

使用第一章创建的 Python 环境，在仓库根目录执行后续命令。

按显卡驱动选择 PyTorch 2.7.1 和 torchvision 0.22.1 对应的 CUDA 构建，装入当前环境。[PyTorch 官方安装命令](https://pytorch.org/get-started/previous-versions/)

```bash
uv pip install -e ".[libero-pro]"
liberopro-download-assets --skip-existing
hvla --env libero --help
```

### 2. 填写模型路径与账号信息

**动作模型 · Pi0.5**

官方权重来源：[OpenPI LIBERO 示例](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md)，发布位置为 `gs://openpi-assets/checkpoints/pi05_libero/`。

> [!IMPORTANT]
> 本例需要已转换的 **PyTorch 权重及配套归一化参数**。原始 JAX 目录不能直接使用；本页尚未包含权重转换教程，请先准备兼容权重再继续。

**视觉模型 · SAM3**

在 [Meta 模型页面](https://huggingface.co/facebook/sam3)申请权限。获批后，用同一账号的 Hugging Face 令牌登录并下载：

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

**判断任务是否成功**

打开 `logs/first-libero/states.json`，找到 `steps` 数组最后一项的 `terminated`：

- `true`：环境判定成功。
- `false`：尚未成功。

Agent 调用 `finish` 表示结束规划；任务成功与否以环境结果为准。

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

> [!NOTE]
> **完成这一章，你会：** 把机器人执行任务的过程保存下来，转成可用于训练的数据。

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

> **✓ 成功标志**
> `exports/first-libero/report.json` 中记录了导出的样本数量。

如果样本数为零，依次检查：任务是否成功、是否开启 `--record-trajectory`、是否产生过 VLA 动作。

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
