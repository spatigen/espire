"""Robot loading and manipulator helpers."""

from typing import Sequence
import math
import os

import numpy as np
import yaml
import yourdfpy

from espire.simulation.env.core.object import UsdObject
from espire.utils.path import get_data_path, get_robots_path, resolve_config_for_robot

try:
    import omni.kit.commands
    from isaacsim.asset.importer.urdf import _urdf
    from isaacsim.core.api.robots.robot import Robot
    from isaacsim.core.prims import SingleXFormPrim
    from isaacsim.core.utils.prims import (
        get_prim_at_path,
    )
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation as R
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


def _set_prim_transform(
    prim, pose: list[float], scale: list[float] = [1, 1, 1], use_float: bool = False
):
    """Set the transform of a USD primitive.

    Args:
        prim: USD primitive to transform
        pose: list of [x, y, z, qw, qx, qy, qz] position and orientation
        scale: list of [sx, sy, sz] scale factors
        use_float: Whether to use float precision (default: auto-detect)
    """
    if not prim.GetAttribute("xformOp:translate").IsValid():
        UsdGeom.Xformable(prim).AddTranslateOp(UsdGeom.XformOp.PrecisionFloat)

    if prim.GetAttribute("xformOp:orient").IsValid():
        if isinstance(prim.GetAttribute("xformOp:orient").Get(), Gf.Quatf):
            use_float = True
    else:
        UsdGeom.Xformable(prim).AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
        use_float = True

    if not prim.GetAttribute("xformOp:scale").IsValid():
        UsdGeom.Xformable(prim).AddScaleOp(UsdGeom.XformOp.PrecisionFloat)
    quat = pose[3:]

    if use_float:
        position = Gf.Vec3f(pose[:3])
        q = Gf.Quatf(quat[0], quat[1:])
        dims = Gf.Vec3f(scale)

    else:
        position = Gf.Vec3d(pose[:3])
        q = Gf.Quatd(quat[0], quat[1:])
        dims = Gf.Vec3d(scale)

    prim.GetAttribute("xformOp:translate").Set(position)
    prim.GetAttribute("xformOp:orient").Set(q)
    prim.GetAttribute("xformOp:scale").Set(dims)


class Manipulator(Robot):
    """High-level abstraction interface for a single-arm manipulator.

    This class maintains two coordinate systems:
    - Coord-1: World coordinate system via isaac-sim. Aligned with cuRobo representations.
    - Coord-2: Coordinate system defined around the fingertip center (grasp point).
        - The **position** is computed as the world position of the fingertip center.
        - The **orientation** is defined such that when set to (1, 0, 0, 0) (unit forward quaternion),
        the direction pointed by the fingers are aligned with the world coordinate axes.

    This is an abstract base class that defines the interface for robot manipulators.
    Concrete implementations like FrankaFromCuRobo inherit from this class.
    """

    def set_world_pose(
        self,
        position: Sequence[float] | None = None,
        orientation: Sequence[float] | None = None,
        *,
        force: bool = False
    ) -> None:
        """Disallow arbitrary teleporting of manipulators unless forced."""
        if force:
            super().set_world_pose(position, orientation)
            return
        raise RuntimeError("Set world pose is not allowed for manipulators.")

    @property
    def end_effector(self) -> SingleXFormPrim:
        """Get the end effector primitive of the manipulator.

        Returns:
            SingleXFormPrim: End effector primitive object
        """
        raise NotImplementedError

    def estimate_ee_pose(
        self,
        new_base_pos: np.ndarray,  # shape (3,)
        new_base_quat: np.ndarray,  # (w, x, y, z), shape (4,)
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict end effector pose for a new base position.

        Calculates where the end effector would be if the robot base were moved
        to a new position while keeping all current joint values unchanged.

        Args:
            new_base_pos: New base position as [x, y, z] array
            new_base_quat: New base orientation as [w, x, y, z] quaternion

        Returns:
            tuple of (ee_pos_new, ee_quat_new) containing end effector position
            and orientation in world frame (quaternion scalar-first)
        """
        # --- 1) current world poses ---
        # Base pose: use the prim itself or self.get_world_pose() if available
        base_pos_cur, base_quat_cur = self.get_world_pose()
        ee_pos_cur, ee_quat_cur = self.end_effector.get_world_pose()

        # --- 2) EE pose relative to current base ---
        R_b_cur = R.from_quat(base_quat_cur, scalar_first=True)
        R_e_cur = R.from_quat(ee_quat_cur, scalar_first=True)

        rel_pos = R_b_cur.inv().apply(ee_pos_cur - base_pos_cur)  # 3×1
        rel_rot = R_b_cur.inv() * R_e_cur  # Rotation object

        # --- 3) apply the same relative transform to the new base pose ---
        R_b_new = R.from_quat(new_base_quat, scalar_first=True)

        ee_pos_new = new_base_pos + R_b_new.apply(rel_pos)
        ee_quat_new = (R_b_new * rel_rot).as_quat(scalar_first=True)

        return ee_pos_new, ee_quat_new

    def estimate_gp_pose(
        self,
        new_ee_pos: np.ndarray,  # shape (3,)
        new_ee_quat: np.ndarray,  # (w, x, y, z), shape (4,)
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict grasp point pose for a new end effector position.

        Calculates where the grasp point would be if the end effector were moved
        to a new position while keeping all current joint values unchanged.

        Args:
            new_ee_pos: New end effector position as [x, y, z] array
            new_ee_quat: New end effector orientation as [w, x, y, z] quaternion

        Returns:
            tuple of (gp_pos_new, gp_quat_new) containing grasp point position
            and orientation in world frame (quaternion scalar-first)
        """
        # --- 1) current world poses ---
        # end effector pose: use the prim itself or self.get_world_pose() if available
        ee_pos_cur, ee_quat_cur = self.end_effector.get_world_pose()
        gp_pos_cur, gp_quat_cur = self.get_grasp_point_pose()

        # --- 2) EE pose relative to current base ---
        R_e_cur = R.from_quat(ee_quat_cur, scalar_first=True)
        R_gp_cur = R.from_quat(gp_quat_cur, scalar_first=True)

        rel_pos = R_e_cur.inv().apply(gp_pos_cur - ee_pos_cur)  # 3×1
        rel_rot = R_e_cur.inv() * R_gp_cur  # Rotation object

        # --- 3) apply the same relative transform to the new base pose ---
        R_e_new = R.from_quat(new_ee_quat, scalar_first=True)

        gp_pos_new = new_ee_pos + R_e_new.apply(rel_pos)
        gp_quat_new = (R_e_new * rel_rot).as_quat(scalar_first=True)

        return gp_pos_new, gp_quat_new

    def get_active_body_joint_indices(self) -> list[int]:
        """Get indices of active body joints for motion planning.

        Returns:
            list of joint indices that are active for motion planning
        """
        raise NotImplementedError

    def _get_aligned_pose(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        with_obj: UsdObject | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get aligned pose for end effector positioning.

        Args:
            position: Target position
            orientation: Target orientation
            with_obj: Object to align with (UsdObject | None)

        Returns:
            tuple of aligned (position, orientation)
        """
        raise NotImplementedError

    def get_grasp_point_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the current grasp point pose.

        Returns:
            tuple of (position, orientation) of the grasp point
        """
        raise NotImplementedError

    def get_default_joint_positions(self) -> np.ndarray:
        """Get default joint positions for the robot.

        Returns:
            Array of default joint positions
        """
        raise NotImplementedError

    def get_wrist_camera_parameters(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the pose of the wrist camera relative to the robot.

        Returns:
            tuple of (translation, orientation_offset, rf_translation) for wrist camera
        """
        raise NotImplementedError()

    def get_base_camera_parameters(
        self,
        exp_pose: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get the pose of the base camera relative to the robot.

        Args:
            exp_pose: Expected pose to compute camera pose in world frame (tuple[np.ndarray, np.ndarray] | None)

        Returns:
            tuple of (translation, orientation_offset, rf_translation) for base camera
        """
        raise NotImplementedError()

    def get_forward_direction(self):
        """Get the forward direction of the fingers in world coordinates.

        Returns:
            Forward direction vector
        """
        raise NotImplementedError()

    def get_axes(self) -> R:
        """Get the forward, left, up directions of the fingers in world coordinates.

        Returns:
            Rotation object representing finger axes orientation
        """
        raise NotImplementedError()

    def gripper_closed(self):
        """Check if the gripper is closed.

        Returns:
            True if gripper is closed, False otherwise
        """
        raise NotImplementedError()

    def gripper_limits(self) -> tuple[float, float]:
        """Get the physical limits of the gripper.

        Returns:
            tuple of (width_limit, depth_limit) in meters
        """
        raise NotImplementedError()

    def gripper_border_threshold(self):
        """Get the gripper border threshold for collision detection.

        Returns:
            Border threshold value
        """
        raise NotImplementedError()

    def get_config_for_planner(self):
        """Get configuration for motion planner.

        Returns:
            Configuration dictionary for motion planner
        """
        raise NotImplementedError()

    def get_baselink_path(self):
        """Get the USD path to the robot's base link.

        Returns:
            USD path string to base link
        """
        raise NotImplementedError()

    def get_openness(self):
        """Get the current gripper openness.

        Returns:
            float: The current openness of the gripper.
        """


class FrankaFromCuRobo(Manipulator):
    """Franka Emika Panda robot implementation integrated with cuRobo motion planner.

    This class provides a concrete implementation of the Manipulator interface
    for the Franka robot, including integration with cuRobo for motion planning
    and proper coordinate system transformations.
    """

    USD_PATH = str(get_robots_path() / "franka" / "franka.usd")
    BASE_LINK = "base_link"
    EE_LINK = "/panda_link7/panda_link8/panda_hand"
    _GRASP_POINT_TRANSLATION = [0, 0, 0.1]
    _GRASP_POINT_ORIENTATION = [0, math.sqrt(2) / 2, 0, math.sqrt(2) / 2]
    _GRIPER_WIDTH_LIMIT = 0.07  # (0.04 - (threshold=)0.005) * 2
    _GRIPER_DEPTH_LIMIT = 0.025  # manual annotated
    _FINGER_THICKNESS = 0.01  # manual annotated
    _CLOSE_THRESHOLD = 0.007  # manual annotated, not 7mm

    # Robot calculation constants
    GRIPPER_OFFSET_Z = 0.1
    GRIPPER_OPENNESS_DIVISOR = 0.08

    # Base camera offset constants
    BASE_CAMERA_TRANSLATION = np.array([-0.5, 0.0, 1])
    BASE_CAMERA_ROTATION = np.array([0.5, 0.5, -0.5, -0.5])
    BASE_CAMERA_RF_TRANSLATION = np.array([1.0, 0.0, 0.0])
    DEFAULT_JOINT_POSITION = {
        "panda_joint1": 0,
        "panda_joint2": -1.4,
        "panda_joint3": 0,
        "panda_joint4": -2.03,
        "panda_joint5": 0,
        "panda_joint6": 2.20,
        "panda_joint7": math.pi / 4,
        "panda_finger_joint1": 0.04,
        "panda_finger_joint2": 0.04,
    }

    def __init__(self, prim_path, name, curobo_config: dict):
        """Initialize a Franka robot from cuRobo configuration.

        Args:
            prim_path: USD primitive path for the robot
            name: Name identifier for the robot
            curobo_config: cuRobo configuration dictionary
        """
        self._planner_config = curobo_config

        self._import_from_curobo(prim_path)
        add_reference_to_stage(usd_path=self.USD_PATH, prim_path=prim_path)

        # Set the initial pose follow cuRobo, do not pass it to init
        super().__init__(
            prim_path=prim_path,
            name=name,
        )

        self._end_effector_path = prim_path + self.EE_LINK
        self._end_effector = SingleXFormPrim(
            prim_path=self._end_effector_path, name=self.name + "_end_effector"
        )
        self._grasp_point = self._set_grasp_point()
        self._baselink_path = prim_path + self.BASE_LINK

    def _set_grasp_point(self):
        """Create and set up the grasp point primitive.

        Returns:
            SingleXFormPrim representing the grasp point
        """
        prim_path = f"{self._end_effector_path}/grasp_point"
        return SingleXFormPrim(
            prim_path=prim_path,
            name=self.name + "_grasp_point",
            translation=self._GRASP_POINT_TRANSLATION,
            orientation=self._GRASP_POINT_ORIENTATION,
        )

    def initialize(self, physics_sim_view=None) -> None:
        """Initialize the robot with physics simulation view.

        Args:
            physics_sim_view: Physics simulation view (any | None)
        """
        super().initialize(physics_sim_view)

    def get_config_for_planner(self):
        """Get the cuRobo configuration for motion planning.

        Returns:
            cuRobo configuration dictionary
        """
        return self._planner_config

    def get_active_body_joint_indices(self) -> list[int]:
        """Get indices of active body joints for motion planning.

        Returns:
            list of joint indices that are active (not locked) for motion planning
        """
        joint_names = sorted(
            self._planner_config["robot_cfg"]["kinematics"]["cspace"]["joint_names"]
        )
        locked_names = self._planner_config["robot_cfg"]["kinematics"]["lock_joints"]
        result = []
        for idx, name in enumerate(joint_names):
            if name in locked_names:
                continue
            if name.startswith("panda_finger"):
                continue
            result.append(idx)
        return result

    @property
    def end_effector(self) -> SingleXFormPrim:
        """Get the end effector primitive.

        Returns:
            SingleXFormPrim: End effector primitive object
        """
        return self._end_effector

    def gripper_closed(self):
        """Check if the gripper is closed.

        Returns:
            True if gripper is closed, False otherwise
        """
        js = self.get_joint_positions()
        return js[-1] + js[-2] < self._CLOSE_THRESHOLD

    def gripper_limits(self):
        """Get the physical limits of the gripper.

        Returns:
            tuple of (width_limit, depth_limit) in meters
        """
        return self._GRIPER_WIDTH_LIMIT, self._GRIPER_DEPTH_LIMIT

    def gripper_border_threshold(self):
        """Get the gripper border threshold for collision detection.

        Returns:
            Border threshold value in meters
        """
        return self._FINGER_THICKNESS

    def _get_aligned_pose(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        with_obj: UsdObject | None = None,
    ):
        """Get aligned pose for end effector positioning.

        Offsets to align target pose with real end effector pose:
        - with_obj: object pose to ee_pose
        - without_obj: middle point of fingers: [0, 0, 0] [1, 0, 0, 0] -> (Offset=[0, 0, 0], Forward=+X, Up=+Z)

        Args:
            position: Target position
            orientation: Target orientation
            with_obj: Object to align with (UsdObject | None)

        Returns:
            tuple of aligned (position, orientation)
        """
        if with_obj is not None:
            obj_pos, obj_ori = with_obj.prim.get_world_pose()
            ee_pos, ee_ori = self.end_effector.get_world_pose()
            obj_rot = R.from_quat(obj_ori, scalar_first=True)
            ee_rot = R.from_quat(ee_ori, scalar_first=True)
            local_pos_delta = obj_rot.inv().apply(ee_pos - obj_pos)
            target_rot = R.from_quat(orientation, scalar_first=True)
            new_position = position + target_rot.apply(local_pos_delta)
            new_rotation = target_rot * obj_rot.inv() * ee_rot
            new_orentation = new_rotation.as_quat(scalar_first=True)
        else:
            default_rotation = R.from_euler("XYZ", [-180, 90, 0], degrees=True)
            old_rotation = R.from_quat(orientation, scalar_first=True)
            new_rotation = old_rotation * default_rotation
            new_orentation = new_rotation.as_quat(scalar_first=True)

            # distance from the middle point of gripper ends to currrent end effector (panda hand)
            delta_position = new_rotation.apply(
                np.array([0, 0, -self.GRIPPER_OFFSET_Z])
            )
            new_position = position + delta_position

        return new_position, new_orentation

    def get_grasp_point_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the current grasp point pose.

        Returns:
            tuple of (position, orientation) of the grasp point
        """
        return self._grasp_point.get_world_pose()

    def get_forward_direction(self):
        """Get the forward direction of the fingers in world coordinates.

        Returns:
            Forward direction vector
        """
        _, orientation = self.get_grasp_point_pose()
        rot = R.from_quat(orientation, scalar_first=True)
        return rot.apply(np.array([1, 0, 0]))

    def get_axes(self):
        """Get the forward, left, up directions of the fingers in world coordinates.

        Returns:
            Rotation object representing finger axes orientation
        """
        return R.from_quat(self.get_grasp_point_pose()[1], scalar_first=True)

    def get_wrist_camera_parameters(self):
        """Return wrist camera pose offsets relative to the end effector."""
        # -180, 8, -90 degrees
        return np.array([0.05, 0.0, 0.03]), np.array([0.04933, 0.70538, 0.70538, 0.04933])

    def get_baselink_path(self):
        """Get the USD path to the robot's base link.

        Returns:
            USD path string to base link
        """
        return self._baselink_path

    def get_base_camera_parameters(
        self, exp_pose: tuple[np.ndarray, np.ndarray] | None = None
    ):
        """Return base camera pose offsets, optionally transformed to world frame."""
        # 15 degrees down
        T_bc = self.BASE_CAMERA_TRANSLATION
        q_bc = self.BASE_CAMERA_ROTATION

        if exp_pose is None:
            return T_bc, q_bc, self.BASE_CAMERA_RF_TRANSLATION

        R_bc = R.from_quat(q_bc, scalar_first=True)

        exp_pos, exp_ori = exp_pose
        R_b = R.from_quat(exp_ori, scalar_first=True)
        cam_pos = exp_pos + R_b.apply(T_bc)
        cam_quat = (R_b * R_bc).as_quat(scalar_first=True)
        return cam_pos, cam_quat, self.BASE_CAMERA_RF_TRANSLATION

    def get_default_joint_positions(self):
        """Get default joint positions for the Franka robot.

        Returns:
            Array of default joint positions
        """
        res = []
        for i in self.dof_names:
            if i in FrankaFromCuRobo.DEFAULT_JOINT_POSITION:
                res.append(FrankaFromCuRobo.DEFAULT_JOINT_POSITION[i])
            else:
                res.append(0)
        return np.array(res)

    def post_reset(self) -> None:
        """Post-reset initialization for the robot."""
        super().post_reset()

    def _import_from_curobo(self, prim_path):
        """Import robot URDF from cuRobo configuration and convert to USD.

        Args:
            prim_path: Target USD primitive path for the imported robot
        """
        robot_cfg = self._planner_config
        urdf_path = f"{robot_cfg['robot_cfg']['kinematics']['urdf_path']}"
        robot_cfg["robot_cfg"]["kinematics"]["usd_robot_root"] = prim_path

        # Set the settings in the import config
        import_config = _urdf.ImportConfig()
        import_config.convex_decomp = (
            False  # Disable convex decomposition for simplicity
        )
        import_config.fix_base = True  # Fix the base of the robot to the ground
        import_config.make_default_prim = (
            True  # Make the robot the default prim in the scene
        )
        import_config.self_collision = (
            True  # Enable self-collision for realistic behavior
        )
        import_config.distance_scale = 1  # Set distance scale for the robot
        import_config.density = 0.0  # Set density to 0 (use default values)

        parse_success, imported_robot = omni.kit.commands.execute(
            "URDFParseFile", urdf_path=urdf_path, import_config=import_config
        )
        assert parse_success
        import_success, _ = omni.kit.commands.execute(
            "URDFImportRobot",
            urdf_path=urdf_path,
            urdf_robot=imported_robot,
            import_config=import_config,
            dest_path=self.USD_PATH,
        )
        assert import_success

    def get_openness(self):
        """Get the current gripper openness.

        Returns:
            float: The current openness of the gripper.
        """
        js = self.get_joint_positions()
        return (js[-1] + js[-2]) / self.GRIPPER_OPENNESS_DIVISOR


def load_robot(config: dict) -> Manipulator:
    """Load and configure a robot from configuration dictionary.

    Currently supports Franka robot with cuRobo integration. The function loads
    the cuRobo configuration, processes extra links and joints, and creates a
    customized URDF file for the robot.

    Args:
        config: Robot configuration dictionary containing:
            - name: Robot name (currently only "franka" supported)
            - pos: Initial position [x, y, z]
            - ori: Initial orientation [w, x, y, z]
            - curobo_config: Path to cuRobo configuration file
            - extra_links: list of additional link configurations
            - extra_joints: list of additional joint configurations

    Returns:
        Manipulator: Configured robot instance

    Raises:
        AssertionError: If robot name is not "franka" or configuration is invalid
    """
    robot_name = config["name"]
    # TODO: support more robot
    assert robot_name == "franka"

    curobo_config_path = resolve_config_for_robot(
        f"{get_data_path().as_posix()}/{config['curobo_config']}"
    )

    curobo_config = None
    with open(curobo_config_path, "r", encoding="utf-8") as f:
        curobo_config = yaml.safe_load(f)
    assert curobo_config is not None

    # deal with extra links and joints
    links: list[yourdfpy.Link] = []
    joints: list[yourdfpy.Joint] = []
    for extra_link, extra_joint in zip(config["extra_links"], config["extra_joints"]):
        if not extra_link["active"]:
            continue
        links.append(yourdfpy.Link(name=extra_link["name"]))
        origin = np.eye(4)
        origin[:3, :3] = R.from_quat(
            extra_joint["origin"][3:], scalar_first=True
        ).as_matrix()
        origin[:3, 3] = extra_joint["origin"][:3]
        joints.append(
            yourdfpy.Joint(
                name=extra_joint["name"],
                type=extra_joint["type"],
                origin=origin,
                axis=np.array(extra_joint["axis"]),
                dynamics=yourdfpy.Dynamics(damping=extra_joint["damping"]),
                limit=yourdfpy.Limit(
                    effort=extra_joint["limits"]["effort"],
                    velocity=extra_joint["limits"]["vel"],
                    lower=extra_joint["limits"]["pos"][0],
                    upper=extra_joint["limits"]["pos"][1],
                ),
            )
        )
        curobo_config["robot_cfg"]["kinematics"]["cspace"]["joint_names"].append(
            extra_joint["name"]
        )
        curobo_config["robot_cfg"]["kinematics"]["cspace"]["retract_config"].append(0)

        # XXX: different weight?
        curobo_config["robot_cfg"]["kinematics"]["cspace"]["null_space_weight"].append(
            1
        )
        curobo_config["robot_cfg"]["kinematics"]["cspace"][
            "cspace_distance_weight"
        ].append(1)

    parent_link = "base_link"
    for link, joint in zip(links, joints):
        joint.parent = parent_link
        joint.child = link.name
        parent_link = link.name

    robot_urdf: yourdfpy.URDF = yourdfpy.URDF.load(
        curobo_config["robot_cfg"]["kinematics"]["urdf_path"], load_meshes=False
    )
    assert robot_urdf.validate()

    trans_mat = np.eye(4)
    trans_mat[:3, :3] = R.from_quat(config["ori"], scalar_first=True).as_matrix()
    trans_mat[:3, 3] = config["pos"]

    base_joint = robot_urdf.joint_map["base_fixed"]
    base_joint.origin = trans_mat
    base_joint.parent = parent_link

    for link in links:
        robot_urdf.link_map[link.name] = link
        robot_urdf.robot.links.append(link)
    for joint in joints:
        robot_urdf.joint_map[joint.name] = joint
        robot_urdf.robot.joints.append(joint)

    assert robot_urdf.validate()

    # write back
    robot_urdf.write_xml_file("/tmp/my_franka.urdf")
    curobo_config["robot_cfg"]["kinematics"]["urdf_path"] = "/tmp/my_franka.urdf"

    with open(curobo_config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(curobo_config, f, allow_unicode=True, sort_keys=False)

    robot = FrankaFromCuRobo(
        prim_path="/World/robot",
        name=robot_name,
        curobo_config=curobo_config,
    )

    # We don't evaluate control for now
    robot.disable_gravity()

    try:
        from isaacsim.core.utils.semantics import add_update_semantics

        prim = get_prim_at_path("/World/robot")
        if prim is not None and hasattr(prim, "IsValid") and prim.IsValid():
            add_update_semantics(prim, "robot")
    except Exception:
        pass

    return robot
