# 给自己的机械臂新增、修改和删除工具

本练习接着[机械臂接入教程](connect_your_arm.md)继续。完成前两步后，你已经有 `environments/real_world/my_arm/`，可以从样例消息中读出肘关节的 `0.42` 弧度。

这次增加一个可选单位的工具，再通过框架调用它。所有步骤都在仓库根目录和已激活的 Python 环境中完成。

## 1. 定义工具参数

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

## 2. 注册并调用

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

## 3. 修改工具

直接编辑 `read_joint_angle` 的参数、返回值或实现，重新启动命令即可。比如想提高显示精度，把 `round(angle, 4)` 改为 `round(angle, 6)`，同时将验证值改成 `24.064227`。

需要在同一个工具集实例中替换实现时，使用 `toolkit.replace_tool(new_tool)`。传入的新工具需与已有工具同名；框架会替换其参数定义和处理函数。日常开发只需编辑方法并重新运行。

## 4. 删除工具

删除构造函数中的 `self.add_tool(self.read_joint_angle)`，该工具就不会注册。再次运行第二步的脚本，返回 `unknown tool: read_joint_angle`。确认没有其他调用后，再删除这个方法及不再使用的导入。

若要在运行中的工具集里移除工具，可在第二步脚本的 `execute_tool` 前加入 `toolkit.remove_tool("read_joint_angle")`，验证同样的结果。

## 5. 换成真实设备读数

按[连接真机话题的步骤](connect_your_arm.md#3-换成自己的真机话题)启动设备的 ROS 2 状态发布程序。在第二步脚本中把 `parser.parse_args([])` 改为 `parser.parse_args(["--live"])`，并移除固定样例值的断言。核对返回的 `source` 为 `ros2`，将角度与厂商控制台的同一关节对照。

## 6. 增加运动工具时接哪里

夹爪开合等动作工具使用 `@tool` 注册，由方法调用设备控制接口。工具集的 `get_env_state` 负责在动作后读取并保存新的观测。关节示例只实现了读取工具，新增运动前还需补齐这一方法以及取消、超时和设备错误的处理。

双臂 Franka 展示了这条完整调用路径。

1. 在[动作方法](../environments/real_world/dual_franka/planner_tools/arm_actions_and_observations.py)中找到 `open_gripper`，查看参数怎样转为设备请求。
2. 在[工具注册](../environments/real_world/dual_franka/planner_tools/planner_tool_registration.py)中查看工具集怎样组装。
3. 在[状态记录](../environments/real_world/dual_franka/robot_observations/record_robot_state.py)中查看动作后的相机画面和读数怎样保存。

对自己的设备实现后，先手动调用一个动作，比较前后读数，再让规划器选择调用。

[返回首页](../README.md) · [接入自己的机械臂](connect_your_arm.md) · [查看规划器执行记录](run_libero.md#查看工具调用)
