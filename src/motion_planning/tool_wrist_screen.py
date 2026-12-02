"""Nominal rigid tool/wrist straight-line mesh screening, in millimetres.

This is a geometry screen for candidate sequences, not an IK or cell planner.
URDF frames/scales are respected; the nominal wrist posture is fixed. Contact
between a tool and its own manipulated part is allowed, but wrist contact is not.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import fcl
import numpy as np
import open3d as o3d
from diss_assembly_dataclasses.part import FCLTriMesh
from scipy.spatial.transform import Rotation


class GeometryUnavailable(ValueError):
    """The screen cannot run; do not confuse missing geometry with a collision."""


@dataclass(frozen=True)
class MeshBody:
    name: str
    kind: str
    vertices: np.ndarray
    triangles: np.ndarray


def _origin(node):
    transform = np.eye(4)
    if node is not None:
        transform[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(node.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        transform[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
    return transform


def _urdf(path, positions=None):
    """URDF poses in metres; nominal positions must satisfy joint limits."""
    try:
        tree = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as error:
        raise GeometryUnavailable(
            f"Cannot load hardware URDF {path}: {error}"
        ) from error
    poses = {}
    joints = list(tree.findall("joint"))
    children = {j.find("child").get("link") for j in joints}
    for link in tree.findall("link"):
        if link.get("name") not in children:
            poses[link.get("name")] = np.eye(4)
    while joints:
        pending = []
        for joint in joints:
            parent = joint.find("parent").get("link")
            if parent not in poses:
                pending.append(joint)
                continue
            transform = _origin(joint.find("origin"))
            value = (positions or {}).get(joint.get("name"), 0.0)
            limit = joint.find("limit")
            if limit is not None and not float(
                limit.get("lower", "-inf")
            ) <= value <= float(limit.get("upper", "inf")):
                raise GeometryUnavailable(
                    f"Nominal joint {joint.get('name')} is outside its limits"
                )
            axis_node = joint.find("axis")
            axis = np.fromstring(
                axis_node.get("xyz", "1 0 0") if axis_node is not None else "1 0 0",
                sep=" ",
            )
            motion = np.eye(4)
            if joint.get("type") == "prismatic":
                motion[:3, 3] = axis * value
            elif joint.get("type") in ("revolute", "continuous"):
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            poses[joint.find("child").get("link")] = poses[parent] @ transform @ motion
        if len(pending) == len(joints):
            raise GeometryUnavailable(f"Disconnected URDF: {path}")
        joints = pending
    return tree, poses


def _bodies(path, tree, poses, reference, kind, links=None):
    bodies = []
    for link in tree.findall("link"):
        name = link.get("name")
        if links is not None and name not in links:
            continue
        geometry = link.findall("collision") or link.findall("visual")
        for index, element in enumerate(geometry):
            mesh_node = element.find("geometry/mesh")
            if mesh_node is None:
                continue  # TCP marker spheres are not physical tool geometry.
            filename = path.parent / mesh_node.get("filename")
            if not filename.exists() or filename.open("rb").read(80).startswith(
                b"version https://git-lfs"
            ):
                raise GeometryUnavailable(f"Missing mesh {filename}; run git lfs pull")
            mesh = o3d.io.read_triangle_mesh(str(filename))
            vertices = np.asarray(mesh.vertices, dtype=float)
            triangles = np.asarray(mesh.triangles, dtype=np.int32)
            if (
                len(vertices) < 3
                or len(triangles) == 0
                or not np.isfinite(vertices).all()
            ):
                raise GeometryUnavailable(f"Invalid mesh {filename}")
            scale = np.fromstring(mesh_node.get("scale", "1 1 1"), sep=" ")
            transform = reference @ poses[name] @ _origin(element.find("origin"))
            vertices = (
                (vertices * scale) @ transform[:3, :3].T + transform[:3, 3]
            ) * 1000
            bodies.append(
                MeshBody(f"{kind}:{name}:{index}", kind, vertices, triangles.copy())
            )
    if not bodies:
        raise GeometryUnavailable(f"No {kind} meshes in {path}")
    return bodies


class NominalHardware:
    """Bundled Comau wrist + tool, attached at the URDF coupling with fixed roll.

    TCP-to-tool-root points outwards along the removal axis. Gripper fingers
    use a fixed nominal opening, not a grasp solution. Tool profiles can be
    overridden by supplying another provider to LinearHardwareScreen.
    """

    def __init__(self, directory=None):
        self.directory = (
            Path(directory)
            if directory
            else Path(__file__).resolve().parents[2]
            / "crc_disassembly_sim/robot_descriptions"
        )
        self.cache = {}

    def __call__(self, operation):
        tool = operation.get("tool")
        if tool not in self.cache:
            if tool == "default_gripper":
                filename, positions = (
                    "gripper.urdf",
                    {"finger_joint1": -0.015, "finger_joint2": -0.015},
                )
            elif tool in {"H5", "H4", "H3", "H6", "PZ1", "PZ2", "PH1", "PH2"}:
                filename, positions = "screwDriver.urdf", {}
            else:
                raise GeometryUnavailable(f"No tool mesh profile for {tool!r}")
            path = self.directory / filename
            tree, poses = _urdf(path, positions)
            tcp_inverse = np.linalg.inv(poses["tcp"])
            bodies = _bodies(path, tree, poses, tcp_inverse, "tool")
            robot_path = self.directory / "comau_nj290_robotNC.urdf"
            robot, robot_poses = _urdf(robot_path)
            # Tool baseLink is mounted on the robot's tcp_frame coupling.
            reference = tcp_inverse @ np.linalg.inv(robot_poses["tcp_frame"])
            bodies += _bodies(
                robot_path,
                robot,
                robot_poses,
                reference,
                "wrist",
                {"link4", "link5", "link6", "side_adapter_robot", "sws_robotside"},
            )
            outward = tcp_inverse[:3, 3]
            outward /= np.linalg.norm(outward)
            self.cache[tool] = (bodies, outward)
        return self.cache[tool]


def _intersects(a, b):
    # Boolean screening needs only the first contact, not a penetration report.
    return bool(
        fcl.collide(
            a,
            b,
            fcl.CollisionRequest(num_max_contacts=1, enable_contact=False),
            fcl.CollisionResult(),
        )
    )


def _object(vertices, triangles):
    return FCLTriMesh(
        np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.int32)
    ).make_object()


class LinearHardwareScreen:
    """Sample both insertion and withdrawal; check hardware/product and hardware/hardware.

    Parts move on insertion, then stay seated during tool withdrawal. Every
    simultaneous operation has its own moving hardware. No full robot links,
    fixtures outside the product, IK, or inter-stage transits are checked.
    """

    def __init__(self, assembly, provider=None, step_size=2.0, max_samples=10000):
        if not np.isfinite(step_size) or step_size <= 0 or max_samples < 2:
            raise ValueError("Invalid hardware sampling settings")
        self.provider = provider or NominalHardware()
        self.step_size, self.max_samples = step_size, max_samples
        self.hardware_meshes = {}
        self.parts = {}
        self.vertices = {}
        for name, part in assembly.parts.items():
            v, t = np.asarray(part.mesh.vertices), np.asarray(part.mesh.triangles)
            if len(v) < 3 or len(t) == 0 or not np.isfinite(v).all():
                raise GeometryUnavailable(f"Missing product mesh: {name}")
            self.vertices[name] = v.copy()
            self.parts[name] = _object(v, t)
        all_v = np.concatenate(list(self.vertices.values()))
        self.diagonal = float(np.linalg.norm(np.ptp(all_v, axis=0)))

    def __call__(self, source, target, attrs):
        operations = attrs.get("operations", [attrs])
        if attrs.get("stages") and len(attrs["stages"]) > 1:
            raise GeometryUnavailable("Expand screw stages before hardware screening")
        paths, hardware = {}, []
        for index, operation in enumerate(operations):
            name = operation["target_part"]
            direction = -np.asarray(
                operation.get("direction"), dtype=float
            )  # assembly direction is inward
            duration = float(operation["action_time"])
            if (
                direction.shape != (3,)
                or not np.isfinite(direction).all()
                or np.linalg.norm(direction) < 1e-9
                or duration <= 0
                or not np.isfinite(duration)
            ):
                raise GeometryUnavailable(f"Missing direction/duration for {name}")
            direction /= np.linalg.norm(direction)
            bodies, local_outward = self.provider(operation)
            rotation = Rotation.align_vectors([direction], [local_outward])[
                0
            ].as_matrix()
            tcp = self.vertices[name].mean(axis=0)
            # A caller may provide a measured seated TCP transform in product mm.
            if operation.get("hardware_tcp_pose") is not None:
                pose = np.asarray(operation["hardware_tcp_pose"], dtype=float)
                if (
                    pose.shape != (4, 4)
                    or not np.isfinite(pose).all()
                    or not np.allclose(pose[3], [0, 0, 0, 1])
                    or not np.allclose(
                        pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6
                    )
                    or not np.isclose(np.linalg.det(pose[:3, :3]), 1)
                ):
                    raise GeometryUnavailable("Invalid hardware TCP pose")
                rotation, tcp = pose[:3, :3], pose[:3, 3]
            length = (
                self.diagonal
                + np.linalg.norm(np.ptp(self.vertices[name], axis=0))
                + max(float(np.linalg.norm(b.vertices, axis=1).max()) for b in bodies)
                + self.step_size
            )
            paths[name] = (direction * length, duration)
            for body in bodies:
                cache_key = (operation.get("tool"), body.name, id(body.vertices))
                if cache_key not in self.hardware_meshes:
                    self.hardware_meshes[cache_key] = (
                        body,
                        FCLTriMesh(body.vertices, body.triangles),
                    )
                hardware.append(
                    (
                        index,
                        name,
                        body.name,
                        body.kind,
                        self.hardware_meshes[cache_key][1].make_object(rotation, tcp),
                        rotation,
                        tcp,
                    )
                )
        if (
            len(paths) != len(operations)
            or not set(paths) <= set(target)
            or set(target) - set(source) != set(paths)
        ):
            raise GeometryUnavailable(
                "Hardware screen expects one insertion per newly added part"
            )
        stage_time = max(d for _, d in paths.values())
        speed = max(np.linalg.norm(delta) / d for delta, d in paths.values())
        count = max(1, int(np.ceil(2 * speed * stage_time / self.step_size)))
        if 2 * (count + len(paths) + 1) > self.max_samples:
            raise GeometryUnavailable("Hardware collision sample limit exceeded")
        times = sorted(
            set(np.linspace(0, stage_time, count + 1)) | {d for _, d in paths.values()}
        )
        for phase in ("insertion", "withdrawal"):
            for time in times:
                offsets = {
                    name: delta
                    * (
                        max(0, 1 - time / d)
                        if phase == "insertion"
                        else min(1, time / d)
                    )
                    for name, (delta, d) in paths.items()
                }
                for name in target:
                    offset = (
                        offsets[name]
                        if name in paths and phase == "insertion"
                        else np.zeros(3)
                    )
                    self.parts[name].setTransform(fcl.Transform(np.eye(3), offset))
                for _, owner, _, _, obj, rotation, tcp in hardware:
                    obj.setTransform(fcl.Transform(rotation, tcp + offsets[owner]))
                for index, owner, body_name, kind, obj, _, _ in hardware:
                    for part_name in target:
                        if part_name == owner and kind == "tool":
                            continue  # intentional bit/gripper contact only
                        if _intersects(obj, self.parts[part_name]):
                            return False, {
                                "reason": "tool_wrist_part_collision",
                                "body": body_name,
                                "target_part": owner,
                                "obstacle": part_name,
                                "phase": phase,
                                "time": float(time),
                            }
                    for (
                        other_index,
                        other_owner,
                        other_name,
                        _,
                        other,
                        _,
                        _,
                    ) in hardware:
                        if other_index <= index:
                            continue
                        if _intersects(obj, other):
                            return False, {
                                "reason": "tool_wrist_pair_collision",
                                "body": body_name,
                                "other_body": other_name,
                                "target_parts": [owner, other_owner],
                                "phase": phase,
                                "time": float(time),
                            }
        return True, {
            "reason": None,
            "samples": 2 * len(times),
            "step_size_mm": self.step_size,
            "model": "nominal_fixed_wrist_linear",
            "tcp_model": "part_vertex_mean_unless_explicit",
            "own_tool_contact": "allowed",
        }
