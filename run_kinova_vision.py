import argparse
from pathlib import Path

import mujoco
from mujoco import viewer
import numpy as np


MODEL_PATH = Path(__file__).resolve().parent / "kinova_gen3" / "scene.xml"

JOINT_NAMES = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "joint_7",
]

GRIPPER_JOINT_NAMES = [
    "right_driver_joint",
    "right_coupler_joint",
    "right_spring_link_joint",
    "right_follower_joint",
    "left_driver_joint",
    "left_coupler_joint",
    "left_spring_link_joint",
    "left_follower_joint",
]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Kinova Gen3 model not found: {MODEL_PATH}")
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


# ============================================
# 1. MODEL AND STATE INITIALIZATION
# ============================================

def initialize_simulation(model):
    data = mujoco.MjData(model)

    joint_ids = np.array([model.joint(name).id for name in JOINT_NAMES])
    qpos_ids = model.jnt_qposadr[joint_ids]
    gripper_joint_ids = np.array([model.joint(name).id for name in GRIPPER_JOINT_NAMES])
    gripper_qpos_ids = model.jnt_qposadr[gripper_joint_ids]
    eef_id = model.site("pinch_site").id

    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home_id)
    else:
        mujoco.mj_resetData(model, data)

    mujoco.mj_forward(model, data)

    print("Kinova Gen3 initialized")
    print("Initial joints:", data.qpos[qpos_ids])
    print("Initial gripper joints:", data.qpos[gripper_qpos_ids])
    print("Initial end-effector:", data.site_xpos[eef_id])

    return data, qpos_ids, eef_id


# ============================================
# 2. MUJOCO SIMULATION
# ============================================

def run_simulation(model, data, steps=None):
    joint_1_actuator_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_1"
    )
    joint_1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_1")
    joint_1_qpos = model.jnt_qposadr[joint_1]
    joint_1_dof = model.jnt_dofadr[joint_1]

    def joint_1_control(model, data):
        target = data.ctrl[joint_1_actuator_id]
        position_error = target - data.qpos[joint_1_qpos]
        data.qfrc_applied[joint_1_dof] = (
            500_000.0 * position_error - 1000.0 * data.qvel[joint_1_dof]
        )

    mujoco.set_mjcb_control(joint_1_control)
    mujoco.mj_forward(model, data)

    if steps is not None:
        for _ in range(steps):
            mujoco.mj_step(model, data)
        print(
            f"Simulated {steps} steps: "
            f"{model.njnt} joints, {model.nmesh} meshes, "
            f"{data.time:.3f} s"
        )
        return

    viewer.launch(model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        type=int,
        help="Run this many physics steps without opening a viewer.",
    )
    parser.add_argument(
        "--gripper",
        choices=("open", "close"),
        help="Set the Robotiq 2F-85 gripper command before simulation.",
    )
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be a positive integer")

    model = load_model()
    data, _, _ = initialize_simulation(model)
    if args.gripper is not None:
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "fingers_actuator")
        if actuator_id < 0:
            parser.error("The loaded model does not contain the Robotiq 2F-85 actuator")
        data.ctrl[actuator_id] = 0 if args.gripper == "open" else 255
    run_simulation(model, data, steps=args.steps)


if __name__ == "__main__":
    main()
