# Read the first joint angle from your own arm

Register an environment called `my_arm` and read a revolute joint through the framework. The tool returns a name, angle and data source. Start with a sample message, then switch to a live ROS 2 topic or adapt the reader to a vendor SDK.

## 1. Install and register the example

Run these commands in a Linux shell at the HarnessVLA repository root:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
cp -rT --no-clobber examples/my_arm environments/real_world/my_arm
hvla --env my_arm --help
```

If you already installed the base package, activate that environment. Use an unused directory name of `my_arm` for this exercise. Look for `--robot-config` and `--live` in the help. The framework discovers the environment by its package name. Its initializer exports both the environment and toolkit factories.

## 2. Check the tool with sample data

```bash
python -m environments.real_world.my_arm
```

The framework dispatches `read_joint_position`. The sample contains two joints and the tool selects the elbow by name:

```json
{"joint": "elbow_joint", "angle_rad": 0.42, "source": "sample"}
```

In `environments/real_world/my_arm/robot_settings.yaml`, change `joint_name` to `shoulder_joint`. Run the command again and check that it returns `0.15`.

## 3. Read the robot's topic

Load the robot's ROS environment in a shell with the ROS 2 CLI and start the vendor's state publisher. Replace the topic in the second command with the name listed for your device:

```bash
ros2 topic list -t
ros2 topic echo /joint_states sensor_msgs/msg/JointState --once
```

Choose a topic of type `sensor_msgs/msg/JointState`. Copy one revolute joint name from the message into the same settings file:

```yaml
joint_name: elbow_joint
joint_state_topic: /joint_states
```

In that shell, go to the HarnessVLA repository root, activate the environment and read a fresh message:

```bash
source .venv/bin/activate
python -m environments.real_world.my_arm --live
```

Check that `source` is `ros2`. With the arm stationary, compare `angle_rad` with the matching entry of the ROS position array, in radians. On timeout, check the publisher, topic and ROS domain. For an unknown joint, check the spelling and namespace.

## 4. Adapt a vendor SDK

In the copied example, replace the live branch of `read_joint_state` in `read_joint_position.py`. Read a measured state from the SDK and return joint names and positions in matching order. If the SDK uses degrees, convert with `math.radians`. For example, the adapter may return:

```python
{"name": ["shoulder_joint", "elbow_joint"], "position": [0.15, 0.42]}
```

Add the device address or port to your YAML, pass it to the reader from the tool in `register_robot_environment.py`, and change the live result's source label to `sdk`. Install the vendor SDK and run the same command with `--live`. Compare the returned angle with the vendor console to verify the integration.

## From observation to action

Use the dual Franka environment as a reference for the next capability you need.

* **Operate a gripper.** Implement the SDK command in `robot_connection_and_control/` and register the tool in `planner_tools/`. Compare the measured opening before and after a command and check how timeouts are reported.
* **Add a camera.** Use `robot_observations/` to store images, camera names and frames. Open the first image to check its orientation. Verify calibration before using 3D coordinates.
* **Run a task.** Define the goal and success criterion in `robot_tasks/`, document operating constraints in `planner_prompts/`, and assemble the tools at the environment entry point. Check the final device reading against the task criterion.

[Explore the dual Franka implementation](../../environments/real_world/dual_franka/).
