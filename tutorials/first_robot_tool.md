# 试用已有工具，再连接双臂 Franka

只有电脑也能完成前两步，看到规划器调用夹爪时要传的参数。有双臂 Franka 的读者可以继续采集工作台画面。若想先让机器人在仿真里动起来，直接跟着 [LIBERO 运行步骤](run_libero.md) 完成安装、任务运行和录像回看。

## 安装基础包

在装有 uv 的 Linux 终端进入 HarnessVLA 仓库根目录，执行：

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
hvla --env dual_franka --help
```

帮助中出现 `--robot-config` 和 `--task-id`，说明框架已找到双臂 Franka。下面的命令请在同一终端运行。

## 查看夹爪的调用参数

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

## 连接双臂 Franka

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

[在仿真中查看 Agent 的计划和工具调用](run_libero.md#查看工具调用)。
