<h1 align="center"><img src="assets/readme/harnessvla-robot-arm.webp" width="100%" alt="HarnessVLA · 机械臂概念插画"></h1>

<p align="center"><strong>让 Agent 观察、规划、调用工具，操作仿真与真实机械臂。</strong></p>

<p align="center">
  <a href="#开始使用"><img src="assets/readme/python-version.svg" alt="Python 3.10–3.12"></a>
  <a href="LICENSE"><img src="assets/readme/license.svg" alt="Apache-2.0 license"></a>
</p>

<p align="center">
  <a href="#演示效果">演示效果</a> ·
  <a href="#开始使用">开始使用</a> ·
  <a href="tutorials/connect_your_arm.md">接入机械臂</a> ·
  <a href="#支持的环境">支持的环境</a> ·
  <a href="tutorials/en/connect_your_arm.md">English tutorial</a>
</p>

## 演示效果

<p align="center">
  <a href="assets/readme/robodojo-camera-replay.webp"><img src="assets/readme/robodojo-camera-replay.webp" width="404" alt="RoboDojo 堆积木尝试中的头部和双腕相机同步回放"></a>
  <a href="assets/readme/robodojo-block-depth.webp"><img src="assets/readme/robodojo-block-depth.webp" width="404" alt="SAM3 积木分割结果与同帧深度图，选定点的深度为 0.613 米"></a><br>
  <em>RoboDojo 仿真记录 · 三路相机回放与积木深度测量 · 点击放大</em>
</p>

<table>
<tr>
<td width="50%" valign="top"><strong>实时查看执行</strong><br>对照 Agent 计划、工具参数和相机画面。<br><a href="tutorials/run_libero.md#查看工具调用">查看一次工具调用 →</a></td>
<td width="50%" valign="top"><strong>从图像到动作</strong><br>RGB-D 定位物体，调用策略或控制工具。<br><a href="tutorials/run_libero.md">运行一个仿真任务 →</a></td>
</tr>
<tr>
<td width="50%" valign="top"><strong>接入自己的机械臂</strong><br>配置设备，把 SDK 操作注册为工具。<br><a href="tutorials/connect_your_arm.md">从第一个关节角开始 →</a></td>
<td width="50%" valign="top"><strong>Flywheel 数据导出</strong><br>将成功轨迹中的 VLA 样本导出为 LeRobot 数据集。<br><a href="tutorials/run_libero.md#导出训练数据">采集与导出 →</a></td>
</tr>
</table>

## 开始使用

<p align="center">
  <a href="tutorials/first_robot_tool.md"><img src="assets/readme/start-with-tools.svg" width="404" alt="使用已有工具：离线查看夹爪参数，再采集双臂 Franka 的第一帧观测"></a>
  <a href="tutorials/connect_your_arm.md"><img src="assets/readme/connect-your-arm.svg" width="404" alt="接入自己的机械臂：先用样例消息跑通，再读取真机关节角"></a>
</p>

**先跑仿真？** 准备 NVIDIA GPU，按教程配置场景和模型，完成第一次任务并回看录像。[LIBERO 入门 →](tutorials/run_libero.md)

<details>
<summary><strong>展开安装命令 · 在电脑上离线试一个工具</strong></summary>

准备 Linux 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)，执行以下命令安装基础包。

```bash
git clone https://github.com/ShunZuo-AI/HarnessVLA.git
cd HarnessVLA
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
python -m environments.real_world.dual_franka.run_robot_tools_manually --example open_gripper
```

终端会返回 `{"primitive": "open_gripper", "params": {"arm": "left"}}`。这一步离线读取调用示例，无需连接机器人或配置模型密钥。

</details>

## 支持的环境

| 仿真 | 真机 |
| --- | --- |
| [LIBERO](environments/simulation/libero/) · [RoboCasa](environments/simulation/robocasa/) · [RoboTwin](environments/simulation/robotwin/) | [单臂 Franka](environments/real_world/franka/) · [双臂 Franka](environments/real_world/dual_franka/) |
| [RoboDojo](environments/simulation/robodojo/) · [RoboLab](environments/simulation/robolab/) · [EFE](environments/simulation/efe/) | [YAM](environments/real_world/yam/) |

各环境的设备依赖、模型和标定要求不同。[先查看工具，再配置双臂 Franka](tutorials/first_robot_tool.md#连接双臂-franka)。

---

[参与贡献](CONTRIBUTING_zh.md) · [报告问题](https://github.com/ShunZuo-AI/HarnessVLA/issues) · [Apache-2.0](LICENSE)
