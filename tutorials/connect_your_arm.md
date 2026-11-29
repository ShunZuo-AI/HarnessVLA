# 接入自己的机械臂，读出第一个关节角

本练习在框架里注册一台名为 `my_arm` 的机械臂，让工具返回一个旋转关节的名称、角度和数据来源。先用样例消息跑通，再接 ROS 2 的关节状态话题。只有厂商 SDK 的设备也可以复用同一个工具入口。

## 1. 安装并注册示例

准备好 [uv](https://docs.astral.sh/uv/getting-started/installation/)，在下载好的 HarnessVLA 仓库根目录打开 Linux 终端，执行：

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
cp -rT --no-clobber examples/my_arm environments/real_world/my_arm
hvla --env my_arm --help
```

已有基础环境可直接激活。首次练习使用空闲的 `my_arm` 目录名。帮助中应出现 `--robot-config` 和 `--live`。

## 2. 用样例验证工具

```bash
python -m environments.real_world.my_arm
```

这条命令会通过框架调度一次 `read_joint_position`。样例消息里有两个关节，工具按名字查到肘关节，再返回：

```json
{"joint": "elbow_joint", "angle_rad": 0.42, "source": "sample"}
```

打开 `environments/real_world/my_arm/robot_settings.yaml`，把 `joint_name` 改成 `shoulder_joint`，再次运行应得到 `0.15`。这一步可以验证读取的是配置指定的关节。

## 3. 换成自己的真机话题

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

## 4. 只有厂商 SDK 时改哪里

打开示例中的 `read_joint_position.py`，替换 `read_joint_state` 的真机读取分支。在该分支连接厂商 SDK，读取一帧实测关节位置，按相同顺序返回关节名称和角度。如果 SDK 返回度数，先用 `math.radians` 转为弧度。例如某台设备读到两个关节时，适配函数应返回这种结构：

```python
{"name": ["shoulder_joint", "elbow_joint"], "position": [0.15, 0.42]}
```

把 SDK 需要的地址或串口加入自己的 YAML，在 `register_robot_environment.py` 的工具方法里传给读取函数，并把真机结果中的来源改为 `sdk`。安装对应的 SDK 后用同一个 `--live` 命令对照厂商控制台读数。至此，框架已经能读取自己设备上的一个真实关节。

## 从读取状态到执行任务

接下来按任务需要选择模块。以双臂 Franka 为例：

| 想增加什么 | 在环境包里看哪里 | 怎样验收 |
| --- | --- | --- |
| 控制夹爪 | `robot_connection_and_control/` 调用 SDK，`planner_tools/` 注册动作并采集执行后的状态。 | 发出一次张开指令，比较动作前后的实际开度，检查超时如何返回。 |
| 使用相机 | `robot_observations/` 保存图像、相机名和坐标系。 | 打开保存的首帧，核对相机方向；需要三维定位时，再检查标定结果。 |
| 让规划器执行任务 | `robot_tasks/` 定义目标与成功条件，`planner_prompts/` 写操作约束，在环境入口组装工具。 | 选择一个可测量的目标，把最终设备读数与成功条件对照。 |

[查看双臂 Franka 的完整实现](../environments/real_world/dual_franka/)。

下一步可以跟着[新增、修改和删除工具](manage_robot_tools.md)，为这个示例增加可选单位的关节读取工具。
