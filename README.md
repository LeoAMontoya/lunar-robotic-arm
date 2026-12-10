# Lunar Robotic Arm

This project simulates a Kinova Gen3 arm and a Robotiq 2F-85 gripper in MuJoCo.

## Autonomous rock pickup

Use Ubuntu 24.04 with ROS 2 Jazzy and MoveIt 2. Install the ROS packages and set up a Python environment that can see the ROS Python modules.

```sh
sudo apt install ros-jazzy-ros-base ros-jazzy-moveit python3-venv
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install 'mujoco>=3.3,<4' 'numpy<2' 'scipy>=1.14'
```

Run from the repository root.

```sh
python -c 'from ros2cli.cli import main; raise SystemExit(main())' launch pick_rock.launch.py
```

Add `headless:=true` to run without the MuJoCo viewer. The launch runs one pickup per simulation start. It leaves MuJoCo running so you can inspect the held rock. Press Ctrl+C to stop.

MoveIt 2 plans a collision-checked approach and Cartesian descent using the current rock pose from MuJoCo. The Robotiq actuator closes physically around the rock. The sequence checks for opposing pad contact before lifting, registers the held rock in MoveIt's planning scene, and reports success only if MuJoCo measures at least 8 cm of lift with both pads still in contact. The target is a spherical rock on a sample platform. Rock localization uses simulator ground truth.

Run `python run_kinova_vision.py` for the original standalone simulator.
