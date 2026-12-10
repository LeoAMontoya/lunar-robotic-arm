"""Build the planning description and pickup scene from the existing MJCF."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from run_kinova_vision import MODEL_PATH

BASE = "base_link"
TIP = "pinch_site"
GROUP = "arm"
ROCK = "rock"
RADIUS = 0.025
ROCK_XY = (0.50, 0.0)
PLATFORM_SIZE = (0.20, 0.20, 0.15)
TOUCH_LINKS = [
    "base", "left_pad", "right_pad", "left_follower", "right_follower",
    "left_spring_link", "right_spring_link",
]


def load_pick_scene():
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    x, y = ROCK_XY
    spec.worldbody.add_geom(
        name="platform", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x, y, PLATFORM_SIZE[2] / 2],
        size=np.array(PLATFORM_SIZE) / 2, rgba=[0.31, 0.27, 0.22, 1],
    )
    rock = spec.worldbody.add_body(name=ROCK, pos=[x, y, PLATFORM_SIZE[2] + RADIUS])
    rock.add_freejoint(name="rock_joint")
    rock.add_geom(
        name=ROCK, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[RADIUS, 0, 0],
        mass=0.065, friction=[1.4, 0.005, 0.0001], rgba=[0.47, 0.42, 0.35, 1],
    )
    return spec.compile()


def numbers(values):
    return " ".join(str(value) for value in values)


def origin(parent, source):
    w, x, y, z = map(float, source.get("quat", "1 0 0 0").split())
    rpy = Rotation.from_quat([x, y, z, w]).as_euler("xyz")
    ET.SubElement(parent, "origin", xyz=source.get("pos", "0 0 0"), rpy=numbers(rpy))


def planning_description():
    mjcf = ET.parse(MODEL_PATH.with_name("gen3_robotiq.xml")).getroot()
    meshes = {
        mesh.get("name", Path(mesh.attrib["file"]).stem): mesh
        for mesh in mjcf.findall("asset/mesh")
    }
    urdf = ET.Element("robot", name="gen3_robotiq")
    srdf = ET.Element("robot", name=urdf.attrib["name"])
    group = ET.SubElement(srdf, "group", name=GROUP)
    ET.SubElement(group, "chain", base_link=BASE, tip_link=TIP)
    gripper_links = []

    def disable(first, second):
        ET.SubElement(srdf, "disable_collisions", link1=first, link2=second, reason="Adjacent")

    def add_link(body, parent=None, gripper=False):
        name = body.attrib["name"]
        gripper = gripper or name == "base"
        if gripper:
            gripper_links.append(name)
        link = ET.SubElement(urdf, "link", name=name)
        for geom in body.findall("geom"):
            kind = geom.get("class", "")
            if kind in {"collision", "robotiq_collision"}:
                collision = ET.SubElement(link, "collision")
                mesh = meshes[geom.attrib["mesh"]]
                scale = "0.001 0.001 0.001" if gripper else "1 1 1"
                ET.SubElement(
                    ET.SubElement(collision, "geometry"), "mesh",
                    filename=(MODEL_PATH.parent / mesh.attrib["file"]).as_uri(), scale=scale,
                )
            if kind.startswith("robotiq_pad_box"):
                collision = ET.SubElement(link, "collision")
                z = "0.028125" if kind.endswith("1") else "0.009375"
                ET.SubElement(collision, "origin", xyz=f"0 -0.0026 {z}")
                ET.SubElement(ET.SubElement(collision, "geometry"), "box", size="0.022 0.008 0.01875")

        if parent:
            source = body.find("joint")
            kind = "fixed" if source is None else "revolute"
            joint_name = f"{name}_fixed" if source is None else source.attrib["name"]
            joint = ET.SubElement(urdf, "joint", name=joint_name, type=kind)
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=name)
            origin(joint, body)
            if source is not None:
                ET.SubElement(joint, "axis", xyz="1 0 0" if gripper else "0 0 1")
                bounds = source.get("range", "-6.283185307 6.283185307")
                if gripper:
                    default = mjcf.find(f".//default[@class='{source.attrib['class']}']/joint")
                    bounds = default.attrib["range"]
                lower, upper = bounds.split()
                ET.SubElement(joint, "limit", lower=lower, upper=upper, effort="100", velocity="0.8")
                # The follower hinge has a nonzero pivot in its MJCF body frame.
                if "follower" in joint_name:
                    pivot_link = f"{name}_pivot"
                    ET.SubElement(urdf, "link", name=pivot_link)
                    joint.find("child").set("link", pivot_link)
                    joint.set("name", f"{name}_mount")
                    joint.set("type", "fixed")
                    joint.remove(joint.find("axis"))
                    limit = joint.find("limit")
                    joint.remove(limit)
                    hinge_link = f"{name}_hinge"
                    ET.SubElement(urdf, "link", name=hinge_link)
                    hinge = ET.SubElement(urdf, "joint", name=joint_name, type="revolute")
                    ET.SubElement(hinge, "parent", link=pivot_link)
                    ET.SubElement(hinge, "child", link=hinge_link)
                    ET.SubElement(hinge, "origin", xyz="0 -0.018 0.0065")
                    ET.SubElement(hinge, "axis", xyz="1 0 0")
                    hinge.append(limit)
                    offset = ET.SubElement(urdf, "joint", name=f"{name}_offset", type="fixed")
                    ET.SubElement(offset, "parent", link=hinge_link)
                    ET.SubElement(offset, "child", link=name)
                    ET.SubElement(offset, "origin", xyz="0 0.018 -0.0065")
            if not gripper or name == "base":
                disable(parent, name)

        site = body.find(f"site[@name='{TIP}']")
        if site is not None:
            ET.SubElement(urdf, "link", name=TIP)
            joint = ET.SubElement(urdf, "joint", name="pinch_fixed", type="fixed")
            ET.SubElement(joint, "parent", link=name)
            ET.SubElement(joint, "child", link=TIP)
            origin(joint, site)
        for child in body.findall("body"):
            add_link(child, name, gripper)

    add_link(mjcf.find("worldbody/body"))
    # MuJoCo resolves the closed gripper mechanism and its internal contacts.
    for index, first in enumerate(gripper_links):
        for second in gripper_links[index + 1:]:
            disable(first, second)
    return {
        "robot_description": ET.tostring(urdf, encoding="unicode"),
        "robot_description_semantic": ET.tostring(srdf, encoding="unicode"),
    }
