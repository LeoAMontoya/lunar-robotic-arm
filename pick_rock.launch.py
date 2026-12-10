"""Launch the MuJoCo simulation, MoveIt 2, and autonomous rock pickup."""

from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from moveit_pick.model import GROUP, planning_description
from run_kinova_vision import JOINT_NAMES


def launch_pick(context):
    headless = LaunchConfiguration("headless").perform(context).lower() == "true"
    simulator = [sys.executable, "-m", "moveit_pick.bridge"]
    if headless:
        simulator.append("--headless")
    config = {
        **planning_description(),
        "robot_description_kinematics": {
            GROUP: {
                "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
                "kinematics_solver_search_resolution": 0.005,
                "kinematics_solver_timeout": 0.10,
            },
        },
        "robot_description_planning": {
            "joint_limits": {
                name: {"has_acceleration_limits": True, "max_acceleration": 1.0}
                for name in JOINT_NAMES
            },
        },
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": {
            "planning_plugins": ["ompl_interface/OMPLPlanner"],
            "request_adapters": [
                "default_planning_request_adapters/ResolveConstraintFrames",
                "default_planning_request_adapters/ValidateWorkspaceBounds",
                "default_planning_request_adapters/CheckStartStateBounds",
                "default_planning_request_adapters/CheckStartStateCollision",
            ],
            "response_adapters": [
                "default_planning_response_adapters/AddTimeOptimalParameterization",
                "default_planning_response_adapters/ValidateSolution",
            ],
            "planner_configs": {"RRTConnect": {"type": "geometric::RRTConnect"}},
            GROUP: {"planner_configs": ["RRTConnect"]},
        },
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_simple_controller_manager": {
            "controller_names": ["arm_controller"],
            "arm_controller": {
                "type": "FollowJointTrajectory",
                "action_ns": "follow_joint_trajectory",
                "default": True,
                "joints": JOINT_NAMES,
            },
        },
        "trajectory_execution": {
            "allowed_start_tolerance": 0.025,
            "allowed_goal_duration_margin": 2.0,
        },
    }
    simulation = ExecuteProcess(cmd=simulator, cwd=str(ROOT), output="screen")
    return [
        RegisterEventHandler(OnProcessExit(
            target_action=simulation,
            on_exit=[EmitEvent(event=Shutdown(reason="MuJoCo exited"))],
        )),
        simulation,
        Node(package="moveit_ros_move_group", executable="move_group", output="screen", parameters=[config]),
        ExecuteProcess(cmd=[sys.executable, "-m", "moveit_pick.pick"], cwd=str(ROOT), output="screen"),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("headless", default_value="false", description="Run MuJoCo without a viewer"),
        OpaqueFunction(function=launch_pick),
    ])
