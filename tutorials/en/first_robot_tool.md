# Inspect a tool and capture your first Franka observation

The first two steps run on a computer without a robot or model credentials. Continue with the hardware section if you have a dual Franka setup. For a simulated manipulation task, follow the [LIBERO walkthrough (Chinese)](../run_libero.md) through installation, execution and video playback.

## Install the base package

From the repository root in a Linux shell with uv installed, run:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
hvla --env dual_franka --help
```

Look for the environment-specific options `--robot-config` and `--task-id`. Keep using this shell for the next step.

## Inspect the gripper tool

```bash
tools=environments.real_world.dual_franka.run_robot_tools_manually
python -m "$tools" --list-primitives
python -m "$tools" --schema open_gripper
python -m "$tools" --example open_gripper
```

The commands list tools, describe the required arm selector (left or right), and print a valid request:

```json
{"primitive": "open_gripper", "params": {"arm": "left"}}
```

This completes the offline exercise. Try the last command with `view_env_state` to inspect a request for a state snapshot.

## Connect a dual Franka

**1. Configure the devices.** Start with a dual-node workstation with the vendor drivers, cameras and Ray cluster configured. On the controller node where you will run the manual tool, open the repository root and copy the example:

```bash
mkdir -p local-config
cp -n environments/real_world/dual_franka/robot_connection_and_control/robot_settings.example.yaml local-config/dual-franka.yaml
```

Edit the following sections of `local-config/dual-franka.yaml`:

* Under `robot.arms.left` and `robot.arms.right`, enter the arm IP, gripper type and port as seen from each controller.
* Under `cameras.observation` and `cameras.perception.d455`, match each camera type and serial number to its mounting position.
* Under `workspace`, enter the measured limits and reset poses. For pixel-to-3D projection, set the calibration paths under `perception.calibration`.

**2. Capture one observation.** In the hardware environment on the configured controller node, run:

```bash
python -m environments.real_world.dual_franka.run_robot_tools_manually \
  --robot-config local-config/dual-franka.yaml \
  --primitive view_env_state --params '{"step":-1}' \
  --output-dir logs/first-observation
```

**3. Check the frame.** Inspect the result field in `logs/first-observation/result.json` and open the saved PNGs. Match the views to their mounts. For a missing camera check its serial and controller node. If the environment service fails to start, run `ray status` on the controller and check that both nodes joined.

[Run a simulated task and inspect its tool calls (Chinese)](../run_libero.md).
