<h1 align="center"><picture>
  <source media="(max-width: 600px)" srcset="assets/readme/harnessvla-overview-mobile.svg">
  <img src="assets/readme/harnessvla-overview.svg" width="100%" alt="HarnessVLA · 机器人任务执行框架。Agent 根据观测规划并调用工具。">
</picture></h1>

<p align="center">
  <a href="#开始使用"><strong>开始使用</strong></a>　·　
  <a href="tutorials/connect_your_arm.md">接入机械臂</a>　·　
  <a href="tutorials/run_libero.md#查看工具调用">执行记录</a>　·　
  <a href="tutorials/en/connect_your_arm.md">English</a>
</p>

<p align="center">让 Agent 读取观测、调用工具，完成机器人任务。</p>

<p align="center">
  <a href="assets/readme/robodojo-camera-replay.webp"><img src="assets/readme/robodojo-camera-replay.webp" width="404" alt="RoboDojo 堆积木尝试中的头部与双腕相机同步回放"></a>
  <a href="assets/readme/robodojo-block-depth.webp"><img src="assets/readme/robodojo-block-depth.webp" width="404" alt="SAM3 标出的积木及同帧深度图，目标点深度为 0.613 米"></a><br>
  <sub>RoboDojo 实际仿真记录 · 三路相机回放 / RGB-D 定位 · 点击放大</sub>
</p>

## 开始使用

从离线试用、仿真任务或自己的设备开始。

<p align="center">
  <a href="tutorials/first_robot_tool.md"><img src="assets/readme/try-tools.svg" width="270" alt="试用已有工具：离线查看夹爪参数，再采集观测"></a>
  <a href="tutorials/run_libero.md"><img src="assets/readme/run-simulation.svg" width="270" alt="运行仿真任务：需要 NVIDIA GPU，配置场景和策略并回看录像"></a>
  <a href="tutorials/connect_your_arm.md"><img src="assets/readme/connect-arm.svg" width="270" alt="接入自己的机械臂：先读出一个关节角，再适配 ROS 2 或 SDK"></a>
</p>

### 跟着教程做

1. [安装与离线试用](tutorials/first_robot_tool.md#安装基础包) — 安装框架，查看夹爪的调用参数。
2. [接入自己的机械臂](tutorials/connect_your_arm.md) — 配置设备，读出第一个真实关节角。
3. [新增、修改和删除工具](tutorials/manage_robot_tools.md) — 写一个带参数的工具，注册并验证结果。
4. [运行仿真并查看 Agent](tutorials/run_libero.md) — 准备场景和模型，查看计划、调用与录像。
5. [用 Flywheel 导出训练数据](tutorials/run_libero.md#导出训练数据) — 从成功轨迹生成 LeRobot 数据集。

<details>
<summary><strong>直接安装，离线试用夹爪工具</strong></summary>

在 Linux 上准备好 [uv](https://docs.astral.sh/uv/getting-started/installation/)，执行以下命令。

```bash
git clone https://github.com/ShunZuo-AI/HarnessVLA.git
cd HarnessVLA
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
python -m environments.real_world.dual_franka.run_robot_tools_manually --example open_gripper
```

返回 `{"primitive": "open_gripper", "params": {"arm": "left"}}` 即完成离线练习。这个命令读取工具参数示例，无需连接机械臂。

</details>

<details>
<summary><strong>查看已接入的仿真与真机</strong></summary>

**仿真**　[LIBERO](environments/simulation/libero/) · [RoboDojo](environments/simulation/robodojo/) · [RoboCasa](environments/simulation/robocasa/) · [RoboTwin](environments/simulation/robotwin/) · [RoboLab](environments/simulation/robolab/) · [EFE](environments/simulation/efe/)

**真机**　[单臂 Franka](environments/real_world/franka/) · [双臂 Franka](environments/real_world/dual_franka/) · [YAM](environments/real_world/yam/)

各环境按设备、模型和相机分别配置。[双臂 Franka 配置示例](tutorials/first_robot_tool.md#连接双臂-franka)

</details>

---

<p align="center">
  Python 3.10–3.12　·　<a href="LICENSE">Apache-2.0</a>　·　<a href="CONTRIBUTING_zh.md">参与贡献</a>　·　<a href="https://github.com/ShunZuo-AI/HarnessVLA/issues">反馈问题</a>
</p>
