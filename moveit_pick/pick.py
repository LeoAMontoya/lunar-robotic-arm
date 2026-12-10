"""Run a single autonomous approach, grasp, and lift in MoveIt 2."""

import math
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    AttachedCollisionObject, CollisionObject, Constraints, MoveItErrorCodes,
    OrientationConstraint, PositionConstraint,
)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import Trigger

from .model import BASE, GROUP, PLATFORM_SIZE, RADIUS, ROCK, ROCK_XY, TIP, TOUCH_LINKS

GRASP_OFFSET = 0.017
APPROACH_DISTANCE = 0.10
MINIMUM_LIFT = 0.08


def target_pose(rock, height):
    pose = Pose()
    pose.position.x = rock.position.x
    pose.position.y = rock.position.y
    pose.position.z = height
    # The pinch site's +Z points down, and the pads close along world Y.
    pose.orientation.x = pose.orientation.y = math.sqrt(0.5)
    pose.orientation.w = 0.0  # ROS initializes w to 1.0.
    return pose


def object_at(name, kind, dimensions, pose):
    obj = CollisionObject()
    obj.id = name
    obj.header.frame_id = BASE
    obj.operation = CollisionObject.ADD
    obj.pose.orientation.w = 1.0
    obj.primitives = [SolidPrimitive(type=kind, dimensions=list(dimensions))]
    obj.primitive_poses = [pose]
    return obj


class Pick(Node):
    def __init__(self):
        super().__init__("autonomous_rock_pick")
        self.rock = None
        self.create_subscription(PoseStamped, "/rock/pose", self.update_rock, 10)
        self.move_group = ActionClient(self, MoveGroup, "/move_action")
        self.execute_trajectory = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
        self.scene = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.cartesian_path = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.close_gripper = self.create_client(Trigger, "/rock/close_gripper")
        self.grasped = self.create_client(Trigger, "/rock/grasped")

    def update_rock(self, message):
        if message.header.frame_id == BASE:
            self.rock = message.pose

    def wait(self, future, timeout=45):
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done():
            raise RuntimeError("Timed out waiting for a ROS response")
        return future.result()

    def action(self, client, goal, stage):
        if not client.wait_for_server(timeout_sec=30):
            raise RuntimeError(f"{stage}: action server unavailable")
        handle = self.wait(client.send_goal_async(goal))
        if not handle.accepted:
            raise RuntimeError(f"{stage}: goal rejected")
        try:
            response = self.wait(handle.get_result_async())
        except RuntimeError:
            self.wait(handle.cancel_goal_async(), timeout=5)
            raise
        code = response.result.error_code.val
        if response.status != GoalStatus.STATUS_SUCCEEDED or code != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"{stage}: MoveIt error {code}")

    def service(self, client, request, stage):
        if not client.wait_for_service(timeout_sec=30):
            raise RuntimeError(f"{stage}: service unavailable")
        return self.wait(client.call_async(request))

    def poll(self, check, timeout, failure):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if check():
                return
        raise RuntimeError(failure)

    def update_scene(self, rock, attach=False):
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        request.scene.robot_state.is_diff = True
        target = object_at(ROCK, SolidPrimitive.SPHERE, [RADIUS], rock)
        if attach:
            # MoveIt removes the world object and uses the measured pose for attachment.
            request.scene.robot_state.attached_collision_objects = [
                AttachedCollisionObject(link_name=TIP, object=target, touch_links=TOUCH_LINKS)
            ]
        else:
            x, y = ROCK_XY
            platform = Pose()
            platform.position.x, platform.position.y = x, y
            platform.position.z = PLATFORM_SIZE[2] / 2
            platform.orientation.w = 1.0
            # Keep the floor below the robot base's supporting face.
            floor = Pose()
            floor.position.z = -0.012
            floor.orientation.w = 1.0
            request.scene.world.collision_objects = [
                object_at("floor", SolidPrimitive.BOX, [10.0, 10.0, 0.02], floor),
                object_at("platform", SolidPrimitive.BOX, PLATFORM_SIZE, platform),
                target,
            ]
        if not self.service(self.scene, request, "planning scene").success:
            raise RuntimeError("MoveIt rejected the planning scene update")

    def approach(self, pose):
        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = GROUP
        request.start_state.is_diff = True
        request.num_planning_attempts = 5
        request.allowed_planning_time = 8.0
        request.max_velocity_scaling_factor = 0.35
        request.max_acceleration_scaling_factor = 0.35
        position = PositionConstraint(link_name=TIP, weight=1.0)
        position.header.frame_id = BASE
        position.constraint_region.primitives = [
            SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.003])
        ]
        position.constraint_region.primitive_poses = [pose]
        orientation = OrientationConstraint(link_name=TIP, orientation=pose.orientation, weight=1.0)
        orientation.header.frame_id = BASE
        orientation.absolute_x_axis_tolerance = 0.025
        orientation.absolute_y_axis_tolerance = 0.025
        orientation.absolute_z_axis_tolerance = 0.025
        request.goal_constraints = [
            Constraints(position_constraints=[position], orientation_constraints=[orientation])
        ]
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        self.action(self.move_group, goal, "pre-grasp")

    def straight_move(self, pose, stage):
        request = GetCartesianPath.Request()
        request.header.frame_id = BASE
        request.start_state.is_diff = True
        request.group_name = GROUP
        request.link_name = TIP
        request.waypoints = [pose]
        request.max_step = 0.005
        request.jump_threshold = 4.0
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = 0.25
        request.max_acceleration_scaling_factor = 0.25
        response = self.service(self.cartesian_path, request, stage)
        points = response.solution.joint_trajectory.points
        if response.error_code.val != MoveItErrorCodes.SUCCESS or response.fraction < 0.999 or len(points) < 2:
            raise RuntimeError(f"{stage}: only {response.fraction:.1%} of the Cartesian path was planned")
        if any(max(abs(a - b) for a, b in zip(first.positions, second.positions)) > 0.25
               for first, second in zip(points, points[1:])):
            raise RuntimeError(f"{stage}: Cartesian path contains a joint jump")
        self.action(self.execute_trajectory, ExecuteTrajectory.Goal(trajectory=response.solution), stage)

    def run(self):
        self.poll(lambda: self.rock is not None, 30, "No rock pose received from MuJoCo")
        initial = self.rock
        self.update_scene(initial)
        grasp_height = initial.position.z + GRASP_OFFSET
        pre_grasp = target_pose(initial, grasp_height + APPROACH_DISTANCE)
        self.get_logger().info("Planning pre-grasp")
        self.approach(pre_grasp)
        self.get_logger().info("Descending to the rock")
        self.straight_move(target_pose(initial, grasp_height), "descent")

        self.get_logger().info("Closing the Robotiq gripper")
        if not self.service(self.close_gripper, Trigger.Request(), "close gripper").success:
            raise RuntimeError("The gripper rejected the close command")

        def has_grasp():
            return self.service(self.grasped, Trigger.Request(), "check grasp").success

        self.poll(has_grasp, 3, "The rock never contacted both gripper pads")
        self.update_scene(self.rock, attach=True)
        self.get_logger().info("Lifting the rock")
        self.straight_move(pre_grasp, "lift")

        def lifted():
            return self.rock.position.z >= initial.position.z + MINIMUM_LIFT and has_grasp()

        self.poll(lifted, 3, "Lift failed: MuJoCo did not confirm a raised rock held by both pads")
        self.get_logger().info(f"Rock pickup complete. Lifted {self.rock.position.z - initial.position.z:.3f} m")


def main():
    rclpy.init()
    node = Pick()
    try:
        node.run()
    except RuntimeError as error:
        node.get_logger().error(str(error))
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
