"""Execute MoveIt joint trajectories on MuJoCo's arm position actuators."""

import argparse
import threading

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
import mujoco
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from run_kinova_vision import GRIPPER_JOINT_NAMES, JOINT_NAMES, initialize_simulation
from .model import BASE, ROCK, load_pick_scene

ARM_ACTION = "/arm_controller/follow_joint_trajectory"


def seconds(duration):
    return duration.sec + duration.nanosec * 1e-9


def opposing_pad_contacts(model, data):
    rock = model.geom(ROCK).id
    partners = {
        contact.geom2 if contact.geom1 == rock else contact.geom1
        for contact in data.contact
        if rock in (contact.geom1, contact.geom2) and contact.dist <= 0
    }
    return all(
        any(model.geom(f"{side}_pad{index}").id in partners for index in (1, 2))
        for side in ("left", "right")
    )


class Simulation(Node):
    def __init__(self, headless):
        super().__init__("kinova_mujoco")
        self.model = load_pick_scene()
        self.data, self.arm_qpos, _ = initialize_simulation(self.model)
        self.names = JOINT_NAMES + GRIPPER_JOINT_NAMES
        self.qpos = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.names])
        self.dofs = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in JOINT_NAMES])
        self.actuators = np.array([self.model.actuator(n).id for n in JOINT_NAMES])
        self.gripper = self.model.actuator("fingers_actuator").id
        self.lock = threading.Lock()
        self.arm_busy = False
        self.motion = None
        self.pad_contact_since = None
        self.joints = self.create_publisher(JointState, "/joint_states", 10)
        self.rock = self.create_publisher(PoseStamped, "/rock/pose", 10)
        self.group = ReentrantCallbackGroup()
        self.server = ActionServer(
            self, FollowJointTrajectory, ARM_ACTION, self.execute,
            goal_callback=self.accept, cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=self.group,
        )
        self.create_service(Trigger, "/rock/close_gripper", self.close)
        self.create_service(Trigger, "/rock/grasped", self.grasped)
        self.viewer = None
        if not headless:
            from mujoco import viewer
            self.viewer = viewer.launch_passive(self.model, self.data)
        self.steps = 5
        self.create_timer(self.steps * self.model.opt.timestep, self.tick)

    def accept(self, goal):
        trajectory = goal.trajectory
        points = trajectory.points
        times = [seconds(point.time_from_start) for point in points]
        if (
            len(trajectory.joint_names) != len(JOINT_NAMES)
            or set(trajectory.joint_names) != set(JOINT_NAMES)
            or not points or times[0] < 0
            or any(a >= b for a, b in zip(times, times[1:]))
            or any(len(p.positions) != len(JOINT_NAMES) or not np.all(np.isfinite(p.positions))
                   for p in points)
        ):
            return GoalResponse.REJECT
        with self.lock:
            if self.arm_busy:
                return GoalResponse.REJECT
            self.arm_busy = True
        return GoalResponse.ACCEPT

    def execute(self, goal):
        trajectory = goal.request.trajectory
        order = [trajectory.joint_names.index(name) for name in JOINT_NAMES]
        times = [seconds(p.time_from_start) for p in trajectory.points]
        positions = np.array([p.positions for p in trajectory.points])[:, order]
        done = threading.Event()
        with self.lock:
            if times[0] > 0:
                times.insert(0, 0.0)
                positions = np.vstack((self.data.qpos[self.arm_qpos], positions))
            self.motion = (goal, self.data.time, times, positions, done)
        result = FollowJointTrajectory.Result()
        while rclpy.ok() and not done.wait(0.1):
            pass
        with self.lock:
            reached = np.all(np.abs(self.data.qpos[self.arm_qpos] - positions[-1]) < 0.012)
            if goal.is_cancel_requested:
                self.data.ctrl[self.actuators] = self.data.qpos[self.arm_qpos]
                goal.canceled()
            elif reached and done.is_set():
                goal.succeed()
            else:
                self.data.ctrl[self.actuators] = self.data.qpos[self.arm_qpos]
                result.error_code = result.GOAL_TOLERANCE_VIOLATED
                result.error_string = "MuJoCo did not reach the final joint target"
                goal.abort()
            self.motion = None
            self.arm_busy = False
        return result

    def close(self, _, response):
        self.data.ctrl[self.gripper] = 255
        response.success = True
        return response

    def grasped(self, _, response):
        response.success = (
            self.pad_contact_since is not None
            and self.data.time - self.pad_contact_since >= 0.1
        )
        response.message = "Both pads must maintain contact with the rock"
        return response

    def tick(self):
        with self.lock:
            for _ in range(self.steps):
                if self.motion:
                    goal, start, times, positions, done = self.motion
                    elapsed = self.data.time - start
                    if goal.is_cancel_requested:
                        self.data.ctrl[self.actuators] = self.data.qpos[self.arm_qpos]
                        done.set()
                    elif not done.is_set():
                        self.data.ctrl[self.actuators] = [
                            np.interp(elapsed, times, column) for column in positions.T
                        ]
                        if elapsed >= times[-1] + 0.15:
                            error = np.abs(self.data.qpos[self.arm_qpos] - positions[-1])
                            if np.all(error < 0.012) or elapsed > times[-1] + 1.5:
                                done.set()
                self.data.qfrc_applied[self.dofs] = self.data.qfrc_bias[self.dofs]
                mujoco.mj_step(self.model, self.data)
            if opposing_pad_contacts(self.model, self.data):
                if self.pad_contact_since is None:
                    self.pad_contact_since = self.data.time
            else:
                self.pad_contact_since = None

            state = JointState()
            state.header.stamp = self.get_clock().now().to_msg()
            state.name = self.names
            state.position = self.data.qpos[self.qpos].tolist()
            self.joints.publish(state)

            pose = PoseStamped()
            pose.header.stamp = state.header.stamp
            pose.header.frame_id = BASE
            rock = self.data.body(ROCK)
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = rock.xpos.tolist()
            (pose.pose.orientation.w, pose.pose.orientation.x,
             pose.pose.orientation.y, pose.pose.orientation.z) = rock.xquat.tolist()
            self.rock.publish(pose)

        if self.viewer:
            if not self.viewer.is_running():
                rclpy.try_shutdown()
                return
            self.viewer.sync()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    rclpy.init()
    node = Simulation(args.headless)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()
        executor.shutdown()
        if node.viewer:
            node.viewer.close()
        node.destroy_node()


if __name__ == "__main__":
    main()
