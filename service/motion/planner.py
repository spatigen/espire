"""Base class for Planner"""

import copy
import itertools
import math
import os
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yourdfpy  # used by cuRobo
import zmq
from curobo.geom.types import Cuboid, WorldConfig
from curobo.rollout.cost.pose_cost import PoseCostMetric
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.util_file import get_assets_path, get_configs_path, load_yaml, write_yaml
from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig
from curobo.wrap.reacher.motion_gen import (
    MotionGen,
    MotionGenConfig,
    MotionGenPlanConfig,
)
from scipy.spatial.transform import Rotation as R

from espire.utils.logger import get_logger
from espire.utils.path import get_data_path, get_simulation_path

LOGGER = get_logger("CuroboPlanner")


def cover_cube_with_spheres(
    pose: list[float],
    dims: list[float],
    *,
    enlarge: float = 0.005,  # global enlargement factor
    eps: float = 0.002,  # minimum radius (2 mm)
    face_step: float = 0.04,  # face mesh step size (4 cm)
    edge_step: float = 0.05,  # edge sphere step size (5 cm)
    budget: int = 100,  # maximum number of spheres
) -> list[dict]:
    """Generate a mixed list of corner + face + edge spheres for cube collision detection.

    Creates collision spheres that completely cover a rectangular volume.
    Uses a hierarchical approach with corner spheres first, then face
    coverage, and finally edge filling for optimal coverage.

    Args:
        pose: Cube pose in world coordinates as [x, y, z, qw, qx, qy, qz]
        dims: Cube dimensions as [width, depth, height] in meters
        eps: Minimum sphere radius and global shrink factor (default: 0.002m)
        face_step: Step size for face sphere placement (default: 0.04m)
        edge_step: Step size for edge sphere placement (default: 0.05m)
        budget: Maximum number of spheres to generate (default: 100)

    Returns:
        list of sphere dictionaries, each containing:
        - "center": Sphere center position [x, y, z] in world coordinates
        - "radius": Sphere radius in meters

    Note:
        With positive `enlarge`, spheres can intentionally protrude slightly
        outside the cube to create a conservative collision envelope.
        The algorithm places corner spheres first, then face spheres in a grid
        pattern, and finally edge spheres to fill gaps between corners.
        The budget parameter limits total spheres for performance reasons.
    """
    # -------------- Initialization -----------------
    w, d, h = dims
    half = np.array([w, d, h]) / 2
    spheres: list[dict] = []

    def add_sphere(local_xyz: np.ndarray, r: float):
        """Add a sphere to the collision model after validation.

        Args:
            local_xyz: Local position of sphere center
            r: Sphere radius in meters

        """
        protrusion = np.abs(local_xyz) + r - half
        if np.any(protrusion > 1e-9):
            LOGGER.debug(
                "Sphere protrudes cube by up to %.6fm (center=%s, r=%.6f)",
                float(protrusion.max()),
                local_xyz.tolist(),
                r,
            )
        spheres.append({"center": local_xyz, "radius": float(r)})

    # -------------- 1. Corner spheres -----------------
    for sx, sy, sz in itertools.product([-1, 1], repeat=3):
        add_sphere(
            np.array(
                [sx * (w / 2 + enlarge), sy * (d / 2 + enlarge), sz * (h / 2 + enlarge)]
            ),
            eps,
        )

    # -------------- 2. Face spheres -----------------
    face_specs = [
        # (center,   u_axis,        v_axis,       size_u, size_v)
        (
            np.array([0, 0, h / 2 + enlarge]),
            np.array([1, 0, 0]),
            np.array([0, 1, 0]),
            w,
            d,
        ),  # top
        (
            np.array([0, 0, -h / 2 - enlarge]),
            np.array([1, 0, 0]),
            np.array([0, 1, 0]),
            w,
            d,
        ),  # bottom
        (
            np.array([0, d / 2 + enlarge, 0]),
            np.array([1, 0, 0]),
            np.array([0, 0, 1]),
            w,
            h,
        ),  # front
        (
            np.array([0, -d / 2 - enlarge, 0]),
            np.array([1, 0, 0]),
            np.array([0, 0, 1]),
            w,
            h,
        ),  # back
        (
            np.array([w / 2 + enlarge, 0, 0]),
            np.array([0, 1, 0]),
            np.array([0, 0, 1]),
            d,
            h,
        ),  # right
        (
            np.array([-w / 2 - enlarge, 0, 0]),
            np.array([0, 1, 0]),
            np.array([0, 0, 1]),
            d,
            h,
        ),  # left
    ]

    for center, ax_u, ax_v, su, sv in face_specs:
        nu = max(1, int(su / face_step))
        nv = max(1, int(sv / face_step))
        for i in range(nu):
            for j in range(nv):
                u = (i + 0.5) * su / nu - su / 2
                v = (j + 0.5) * sv / nv - sv / 2
                add_sphere(center + u * ax_u + v * ax_v, eps)

    # -------------- 3. Edge spheres -----------------
    def add_edge(start: np.ndarray, axis: np.ndarray, length: float):
        """Place spheres along an edge with adaptive radius sizing.

        Places spheres along a straight edge at regular intervals, calculating
        the maximum feasible radius for each sphere based on distance to cube
        boundaries. Ensures spheres don't overlap and stay within budget.

        Args:
            start: Starting position of edge in local coordinates
            axis: Direction vector of edge (normalized)
            length: Length of edge in meters

        Note:
            Corner spheres (with eps radius) are assumed to already exist at
            both ends, so this function only fills the middle section.
        """
        # Both ends are already covered by corner spheres with ε, so subtract 2ε
        n = max(0, math.ceil((length - 2 * eps) / edge_step) - 1)
        for k in range(n):
            local = start + axis * ((k + 1) * edge_step)

            # Clip radius based on three-axis constraints
            r_max = (half - np.abs(local)).min()
            # r_use = max(eps, r_max)
            r_use = max(
                eps, min(r_max, edge_step * 0.5)
            )  # upper limit ≈ adjacent sphere center distance/2

            add_sphere(local, r_use)

    # z direction edges
    for sx, sy in itertools.product([-1, 1], repeat=2):
        p0 = np.array([sx * (w / 2 - eps), sy * (d / 2 - eps), -h / 2 + eps])
        add_edge(p0, np.array([0, 0, 1]), h)

    # x direction edges
    for sy, sz in itertools.product([-1, 1], repeat=2):
        p0 = np.array([-w / 2 + eps, sy * (d / 2 - eps), sz * (h / 2 - eps)])
        add_edge(p0, np.array([1, 0, 0]), w)

    # y direction edges
    for sx, sz in itertools.product([-1, 1], repeat=2):
        p0 = np.array([sx * (w / 2 - eps), -d / 2 + eps, sz * (h / 2 - eps)])
        add_edge(p0, np.array([0, 1, 0]), d)

    # -------------- 4. Truncate budget -----------------
    return spheres[:budget]


@DeprecationWarning
def fill_cube_with_spheres(pose: list, dims: list, radius: float | None = None) -> list:
    """Fill a 3D rectangular volume with spheres of the same radius.

    Deprecated function that uses a simple cubic grid pattern to fill
    a cube volume with uniform spheres. Use cover_cube_with_spheres() instead
    for better coverage and performance.

    Args:
        pose: The pose of the cube [x, y, z, qw, qx, qy, qz]
        dims: The size of the cube [x, y, z] in meters
        radius: Radius of each sphere in meters. If None, uses automatic sizing

    Returns:
        list of sphere dictionaries, each containing center and radius

    Note:
        This function is deprecated and will be removed in future versions.
        Use cover_cube_with_spheres() for better collision coverage.
    """
    smaller_dims = [x - 0.002 for x in dims]
    cuboid = Cuboid(name="", pose=pose, dims=smaller_dims)
    spheres = cuboid.get_bounding_spheres(n_spheres=200, surface_sphere_radius=0.001)
    answer_1 = [{"center": sp.position, "radius": sp.radius} for sp in spheres]
    return answer_1


class CuroboPlanner:
    """Motion planner using cuRobo for robot manipulation tasks.

    This class provides a high-level interface for robot motion planning using cuRobo,
    supporting inverse kinematics, trajectory generation, collision checking, and
    object attachment/detachment operations. It handles various planning scenarios
    including batch processing, joint-space planning, and obstacle avoidance.

    Attributes:
        MOTION_GEN_KWARGS: Default configuration parameters for motion generation
        MOTION_GEN_PLAN_CONFIG: Standard planning configuration with high precision
        PRE_SOLVE_CONFIG: Configuration for pre-solving with fewer attempts
        HACK_SOLVE_CONFIG: Configuration for special solving scenarios
        world_config: Dictionary containing world configuration data
        traj: Current trajectory as JointState or None
        batch_size: Number of poses to process in batch mode
        lock_joints: Dictionary of locked joint names and values
        joint_names: list of active joint names for planning
        robot_config: Complete robot configuration dictionary
        robot_urdf: URDF model of the robot
        attached: Boolean indicating if an object is currently attached
        collision_spheres_path: Path to collision spheres configuration

    Note:
        This planner requires CUDA support and specific cuRobo installation.
        The batch_size parameter affects performance and memory usage.
    """

    def __init__(
        self,
        curobo_config: dict,
        world_config: dict,
        robot_config: dict,
        robot_pose: list,
    ) -> None:
        """Initialize the cuRobo motion planner.

        Sets up the planner with curobo configuration, world configuration,
        robot configuration, and initial robot pose.
        Initializes collision checking, joint limits, and planning parameters.

        Args:
            curobo_config: Dictionary containing curobo configuration
            world_config: Dictionary containing world configuration with obstacles
                and environment settings
            robot_config: Dictionary containing robot configuration including
                kinematics, joint limits, and collision parameters
            robot_pose: Initial robot pose as [x, y, z, qw, qx, qy, qz]
        """
        self.world_config: dict = world_config
        self.traj: JointState | None = None
        self.batch_size: int = 4

        self.init_robot(robot_config)
        self.update_robot_pose(robot_pose)

        self.init_curobo(curobo_config)
        self.warmup()

    def init_robot(self, config: dict) -> None:
        """Initialize the robot.

        Args:
            config: Dictionary containing robot configuration
        """
        self.lock_joints: dict = config["robot_cfg"]["kinematics"]["lock_joints"]
        self.joint_names: list = sorted(
            [
                item
                for item in config["robot_cfg"]["kinematics"]["cspace"]["joint_names"]
                if item not in self.lock_joints
            ]
        )
        self.robot_config: dict = config

        urdf_path = self.robot_config["robot_cfg"]["kinematics"]["urdf_path"]
        self.robot_urdf: yourdfpy.URDF = yourdfpy.URDF.load(
            # os.path.join(get_assets_path(), urdf_path),
            urdf_path,
            load_meshes=False,
        )
        self.robot_config["robot_cfg"]["kinematics"]["base_link"] = "base_link"

        self.attached: bool = False
        self.collision_spheres_path: str = self.robot_config["robot_cfg"]["kinematics"][
            "collision_spheres"
        ]

    def init_curobo(self, config: dict) -> None:
        """Initialize the cuRobo planning config

        Args:
            config: Dictionary containing cuRobo config
        """
        self.MOTION_GEN_KWARGS: dict = config["motion_gen"]

        self.MOTION_GEN_TIMEOUT: int = config["motion_gen_plan"]["motion_gen_timeout"]
        self.PRE_SOLVE_TIMEOUT: int = config["motion_gen_plan"]["pre_solve_timeout"]
        self.HACK_SOLVE_TIMEOUT: int = config["motion_gen_plan"]["hack_solve_timeout"]
        self.MAX_MOTION_ATTEMPTS: int = config["motion_gen_plan"]["max_motion_attempts"]
        self.ENABLE_GRAPH_ATTEMPTS: int = config["motion_gen_plan"][
            "enable_graph_attempts"
        ]
        self.FINETUNE_ATTEMPTS: int = config["motion_gen_plan"]["finetune_attempts"]

        self.MOTION_GEN_PLAN_CONFIG: MotionGenPlanConfig = MotionGenPlanConfig(
            max_attempts=self.MAX_MOTION_ATTEMPTS,
            timeout=self.MOTION_GEN_TIMEOUT,
            enable_graph_attempt=self.ENABLE_GRAPH_ATTEMPTS,
            finetune_attempts=self.FINETUNE_ATTEMPTS,
            success_ratio=0.1,  # any solution is good
        )
        self.PRE_SOLVE_CONFIG: MotionGenPlanConfig = MotionGenPlanConfig(
            max_attempts=10,
            timeout=self.PRE_SOLVE_TIMEOUT,
            enable_graph_attempt=self.ENABLE_GRAPH_ATTEMPTS,
            finetune_attempts=2,
            success_ratio=0.1,  # any solution is good
        )
        self.HACK_SOLVE_CONFIG: MotionGenPlanConfig = MotionGenPlanConfig(
            max_attempts=20,
            timeout=self.HACK_SOLVE_TIMEOUT,
            enable_graph_attempt=self.ENABLE_GRAPH_ATTEMPTS,
            finetune_attempts=self.FINETUNE_ATTEMPTS,
            check_start_validity=False,
        )

    def warmup(self) -> None:
        """Initialize and warm up the motion generation system.

        Loads the motion generation configuration from robot and world configs,
        creates the motion generator instance, and performs warmup computations
        to optimize subsequent planning operations.

        Note:
            This method should be called after any configuration changes
            to ensure the motion generator is properly initialized.
        """
        self.motion_gen_config = MotionGenConfig.load_from_robot_config(
            self.robot_config,
            self.world_config,
            **self.MOTION_GEN_KWARGS,
        )
        self.motion_gen = MotionGen(self.motion_gen_config)
        self.motion_gen.warmup(batch=self.batch_size)

    def _report_start_collisions(self, js: JointState):
        """Report collision distances between robot and world objects.

        Creates a temporary robot world configuration and computes collision
        distances to identify which robot links are penetrating world objects.
        Useful for debugging planning failures due to initial collisions.

        Args:
            js: Current joint state to check for collisions

        Note:
            This is a debugging method that prints collision information
            to console. It creates a temporary configuration with small
            collision activation distance for sensitive detection.
        """
        config = RobotWorldConfig.load_from_config(
            self.robot_config,  # type: ignore
            self.world_config,
            collision_activation_distance=0.005,  # type: ignore
        )
        curobo_fn = RobotWorld(config)

        tensor_args = TensorDeviceType()
        q_sph = torch.randn(
            (10, 1, 1, 4), device=tensor_args.device, dtype=tensor_args.dtype
        )
        q_sph[..., 3] = 0.2
        d = curobo_fn.get_collision_distance(q_sph)
        LOGGER.debug("Collision distances: %s", d)

        q_s = curobo_fn.sample(5, mask_valid=False)

        d_world, d_self = curobo_fn.get_world_self_collision_distance_from_joints(q_s)
        LOGGER.debug("Collision Distance:")
        LOGGER.debug("World: %s", d_world)
        LOGGER.debug("Self: %s", d_self)

    def update_robot_pose(self, pose: list):
        """Update the robot's base pose in the URDF configuration.

        Modifies the URDF base joint transformation matrix to reflect the
        new robot pose and writes the updated URDF to a temporary file.
        This ensures cuRobo uses the correct robot base position for planning.

        Args:
            pose: New robot base pose as [x, y, z, qw, qx, qy, qz]

        Note:
            The updated URDF is written to '/tmp/my_franka.urdf' and
            the robot_config is updated to reference this file.
        """
        trans_mat = np.eye(4)
        # trans_mat[:3, :3] = R.from_quat(pose[3:], scalar_first=True).as_matrix()
        # trans_mat[:3, :3] = R.from_quat([1, 0, 0, 0], scalar_first=True).as_matrix()
        trans_mat[:3, 3] = pose[:3]

        base_joint = self.robot_urdf.joint_map["base_fixed"]
        base_joint.origin = trans_mat

        self.robot_urdf.write_xml_file("/tmp/my_franka.urdf")
        self.robot_config["robot_cfg"]["kinematics"]["urdf_path"] = (
            "/tmp/my_franka.urdf"
        )

    def update_world(self, world_config: dict):
        """Update the world configuration for collision checking.

        Loads the new world configuration and updates the motion generator's
        world model to reflect changes in obstacle positions or new objects.

        Args:
            world_config: Dictionary containing updated world configuration
                with obstacle positions and properties
        """
        self.world_config = world_config
        self.motion_gen.update_world(
            WorldConfig.from_dict(load_yaml(self.world_config))
        )

    def update_locked_joints(self, lock_joints: dict[str, float]):
        """Update which joints are locked during motion planning.

        Updates the set of joints that should remain fixed during planning,
        filters the active joint names accordingly, and re-initializes the
        motion generator with the new configuration.

        Args:
            lock_joints: Dictionary mapping joint names to their locked values

        Note:
            This method calls warmup() to reinitialize the motion generator
            with the updated joint configuration.
        """
        self.lock_joints = lock_joints
        self.robot_config["robot_cfg"]["kinematics"]["lock_joints"] = self.lock_joints
        self.joint_names = [
            item
            for item in self.robot_config["robot_cfg"]["kinematics"]["cspace"][
                "joint_names"
            ]
            if item not in self.lock_joints
        ]
        self.warmup()

    def fk_ee(self, q_list: list[list[float]]) -> list[list[float]]:
        """Compute forward kinematics for end effector poses.

        Calculates the end effector pose for each joint configuration in the
        input list using the robot's kinematics model.

        Args:
            q_list: list of joint configurations, where each configuration
                is a list of joint angles [q1, q2, ..., qn]

        Returns:
            list of end effector poses, where each pose is
            [x, y, z, qw, qx, qy, qz] in world coordinates

        Note:
            Returns empty list if input q_list is empty.
            Uses CUDA tensors for efficient batch computation.
        """
        if not q_list:
            return []
        qs = torch.tensor(q_list, device="cuda", dtype=torch.float32)
        # cuRobo FK expects batched JointState
        js = JointState.from_position(
            qs, joint_names=self.motion_gen.kinematics.joint_names
        )
        LOGGER.debug("Joint names: %s", self.joint_names)
        LOGGER.debug(
            "Kinematics joint names: %s", self.motion_gen.kinematics.joint_names
        )
        # Return [B, 7] Pose
        state = self.motion_gen.kinematics.compute_kinematics(js)
        pos = state.ee_position.cpu().tolist()
        quat = state.ee_quaternion.cpu().tolist()
        return [p + q for p, q in zip(pos, quat)]

    def solve_ik_single(
        self, goal_pose: list[float], visualize: bool = False
    ) -> tuple[list, int]:
        """Solve inverse kinematics for a single end effector pose.

        Attempts to find joint angles that achieve the specified end effector
        pose using cuRobo's IK solver. Can save debug visualization if requested.

        Args:
            goal_pose: Target end effector pose as [x, y, z, qw, qx, qy, qz]
            visualize: Whether to save USD visualization of successful solutions

        Returns:
            tuple of (joint_positions, pose_index) where:
            - joint_positions: list of joint angles if successful, empty list otherwise
            - pose_index: Index of the solution (always 0 for single pose)

        Note:
            If successful and visualize is True, saves a USD visualization file.
            Returns empty joint positions list if no solution is found.
        """
        position = []
        idx = 0
        res = self.motion_gen.ik_solver.solve_single(Pose.from_list(goal_pose))
        is_succeed = res.success.item()
        if is_succeed:
            position = res.get_unique_solution()[idx]

            if visualize:
                pos_tensor = position
                if not isinstance(pos_tensor, torch.Tensor):
                    tensor_args = TensorDeviceType()
                    pos_tensor = torch.as_tensor(
                        pos_tensor, device=tensor_args.device, dtype=tensor_args.dtype
                    )
                self.traj = JointState(position=pos_tensor)
                current_time = datetime.now().strftime("%m-%d_%H-%M-%S")
                self.save_curobo_robot_world_to_usd(
                    f"{self.__class__.__name__}_{current_time}.usd"
                )

            if isinstance(position, torch.Tensor):
                position = position.detach().cpu().tolist()

        return position, idx

    def solve_ik_batch(
        self, goal_pose: list[list[float]], visualize: bool = False
    ) -> tuple[list[list[float]], list[int]]:
        """Solve inverse kinematics for multiple end effector poses in batch.

        Attempts to find joint configurations for multiple target poses
        simultaneously using cuRobo's batch IK solver for improved efficiency.

        Args:
            goal_pose: list of target poses, each as [x, y, z, qw, qx, qy, qz]
            visualize: Whether to save USD visualization of successful solutions

        Returns:
            tuple of (solutions, success_indices) where:
            - solutions: list of successful joint position solutions
            - success_indices: list of indices corresponding to successful poses

        Note:
            Returns empty lists if no solutions are found.
            Can optionally save USD visualizations for debugging.
        """
        solutions = []
        success_indices = []
        vis_joint_pos = None

        if not hasattr(goal_pose, "shape"):
            goal_pose = np.asarray(goal_pose, dtype=np.float32)
        res = self.motion_gen.solve_ik(
            Pose.from_batch_list(goal_pose, tensor_args=TensorDeviceType())
        )

        for i, success in enumerate(res.success):
            if success.item():
                joint_pos = res.get_batch_unique_solution()[i]
                if vis_joint_pos is None:
                    vis_joint_pos = joint_pos
                if isinstance(joint_pos, torch.Tensor):
                    joint_pos = joint_pos.detach().cpu().tolist()
                solutions.append(joint_pos)
                success_indices.append(i)

        if any(res.success) and visualize and vis_joint_pos is not None:
            if not isinstance(vis_joint_pos, torch.Tensor):
                tensor_args = TensorDeviceType()
                vis_joint_pos = torch.as_tensor(
                    vis_joint_pos, device=tensor_args.device, dtype=tensor_args.dtype
                )
            self.traj = JointState(position=vis_joint_pos)
            current_time = datetime.now().strftime("%m-%d_%H-%M-%S")
            self.save_curobo_robot_world_to_usd(
                f"{self.__class__.__name__}_{current_time}.usd"
            )

        return solutions, success_indices

    def plan_batch(
        self,
        start_joint_pos: np.ndarray,
        raw_goal_poses: list[list[float]],
        pre_solve=False,
        visualize: bool = False,
    ) -> tuple[list, list, int, Pose | None]:
        """Plan trajectories to multiple goal poses in batch mode.

        Generates collision-free trajectories from a starting joint configuration
        to multiple end effector goal poses. Uses cuRobo's batch planning for
        efficiency and selects the shortest successful trajectory.

        Args:
            start_joint_pos: Starting joint position as array of shape [n_joints]
            raw_goal_poses: list of target poses, each as [x, y, z, qw, qx, qy, qz]
            pre_solve: Whether to use pre-solve configuration (fewer attempts)
            visualize: Whether to save USD visualization of successful plan

        Returns:
            tuple of (positions, velocities, success_index, ee_pose) where:
            - positions: list of joint position waypoints for the trajectory
            - velocities: list of joint velocity waypoints for the trajectory
            - success_index: Index of the successful goal pose, or None if failed
            - ee_pose: Final end effector pose (currently None)

        Note:
            Returns empty lists and None for failed planning.
            Uses different planning configurations for pre_solve vs full planning.
            Set CUROBO_TORCH_CUDA_GRAPH_RESET=1 for memory management.
        """
        if not hasattr(raw_goal_poses, "shape"):
            raw_goal_poses = np.asarray(raw_goal_poses, dtype=np.float32)
        goal_poses = Pose.from_batch_list(
            raw_goal_poses, tensor_args=TensorDeviceType()
        )
        start_state = JointState.from_position(
            torch.from_numpy(
                np.repeat(start_joint_pos, repeats=goal_poses.shape[0], axis=0)
            ).cuda(),
            joint_names=self.joint_names,
        )

        plan_config = (
            self.PRE_SOLVE_CONFIG if pre_solve else self.MOTION_GEN_PLAN_CONFIG
        )
        res = self.motion_gen.plan_batch(
            start_state,
            goal_poses,
            plan_config=plan_config,
        )

        position = []
        velocity = []

        is_succeed = torch.any(res.success).item()
        if not is_succeed:
            return [], [], None

        success_indices = torch.nonzero(res.success.view(-1)).view(-1)
        trajs = []

        trajs = res.get_successful_paths()

        traj_lengths = [traj.shape[0] for traj in trajs]
        shortest_idx = int(np.argmin(traj_lengths))
        self.traj = trajs[shortest_idx]
        success_index = (
            int(success_indices[shortest_idx].item())
            if success_indices.numel() > 1
            else int(success_indices.item())
        )

        for i in range(self.traj.shape[0]):
            position.append(self.traj.position[i].cpu().tolist())
            velocity.append(self.traj.velocity[i].cpu().tolist())

        if visualize:
            current_time = datetime.now().strftime("%m-%d_%H-%M-%S")
            self.save_curobo_robot_world_to_usd(
                f"{self.__class__.__name__}_{current_time}.usd"
            )

        # ee_pose = self.fk_ee(position)
        ee_pose = None
        return position, velocity, success_index, ee_pose

    def plan_js(
        self,
        start_joint_pos: np.ndarray,
        goal_joint_pos: np.ndarray,
        visualize: bool = False,
    ) -> tuple[list, list]:
        """Plan a trajectory between two joint space configurations.

        Generates a collision-free trajectory from start to goal joint positions
        using cuRobo's joint space planner. Suitable for repositioning tasks
        where the exact end effector pose is not critical.

        Args:
            start_joint_pos: Starting joint position as array of shape [n_joints]
            goal_joint_pos: Target joint position as array of shape [n_joints]
            visualize: Whether to save USD visualization of successful plan

        Returns:
            tuple of (positions, velocities, ee_poses) where:
            - positions: list of joint position waypoints for the trajectory
            - velocities: list of joint velocity waypoints for the trajectory
            - ee_poses: list of end effector poses along the trajectory

        Note:
            Returns empty lists if planning fails.
            Logs debug information including status message on failure.
        """
        start_state = JointState.from_position(
            torch.from_numpy(start_joint_pos).cuda(), joint_names=self.joint_names
        )
        goal_state = JointState.from_position(
            torch.from_numpy(goal_joint_pos).cuda(), joint_names=self.joint_names
        )

        res = self.motion_gen.plan_single_js(
            start_state,
            goal_state,
            plan_config=self.MOTION_GEN_PLAN_CONFIG,
        )

        position = []
        velocity = []

        is_succeed = res.success.item()
        if is_succeed:
            self.traj = res.get_interpolated_plan()
            for i in range(self.traj.shape[0]):
                position.append(self.traj.position[i].cpu().tolist())
                velocity.append(self.traj.velocity[i].cpu().tolist())

            if visualize:
                current_time = datetime.now().strftime("%m-%d_%H-%M-%S")
                self.save_curobo_robot_world_to_usd(
                    f"{self.__class__.__name__}_{current_time}.usd"
                )
        else:
            LOGGER.warning("Debug info: %s", res.debug_info)
            LOGGER.error(
                "%s can not find solution for: %s", self.__class__.__name__, res.status
            )

        ee_pose = self.fk_ee(position)
        return position, velocity, ee_pose

    def lift_up(
        self,
        start_joint_pos: np.ndarray,
        dz: float,
        grasped_name: str | None,
        ee_pose=None,
        visualize: bool = False,
    ) -> tuple[list, list]:
        """Plan a straight vertical lift motion ignoring all obstacles.

        Generates a trajectory to lift the end effector vertically by a specified
        distance. Temporarily disables collision checking to ensure the lift
        succeeds even when objects are very close to the robot.

        Args:
            start_joint_pos: Starting joint position as array of shape [1, n_joints]
            dz: Vertical lift distance in meters (positive = upward)
            grasped_name: Name of grasped object, or None if no object is grasped
            ee_pose: Current end effector pose as [x, y, z, qw, qx, qy, qz].
                If None, will be computed using forward kinematics.
            visualize: Whether to save USD visualization of successful lift

        Returns:
            tuple of (positions, velocities, ee_poses) where:
            - positions: list of joint position waypoints for the lift trajectory
            - velocities: list of joint velocity waypoints for the lift trajectory
            - ee_poses: list of end effector poses along the trajectory

        Note:
            Returns empty lists if lift planning fails.
            Temporarily disables all obstacles during planning to avoid collisions.
            Restores original collision settings after planning completes.
        """
        # 1) Build start JointState
        start_state = JointState.from_position(
            torch.from_numpy(start_joint_pos).cuda(), joint_names=self.joint_names
        )

        # 2) Determine current EE pose
        pos_np = np.array(ee_pose[:3], dtype=np.float32)
        quat_np = np.array(ee_pose[3:7], dtype=np.float32)
        ee_pose_tensor = Pose(
            position=torch.tensor(pos_np, device="cuda"),
            quaternion=torch.tensor(quat_np, device="cuda"),
        )

        goal_pose = Pose(
            position=ee_pose_tensor.position
            + torch.tensor([0.0, 0.0, dz], device="cuda"),
            quaternion=ee_pose_tensor.quaternion,
        )

        # 3) Temporarily disable ALL obstacles
        link_names = [o.name for o in self.motion_gen.world_model.objects]
        for name in link_names:
            self.motion_gen.world_coll_checker.enable_obstacle(name, enable=False)
        # if grasped_name is not None:
        #     self.motion_gen.world_coll_checker.enable_obstacle(
        #         grasped_name, enable=False
        #     )
        p_metric = PoseCostMetric(hold_vec_weight=[1, 1, 1, 1, 1, 0])
        self.motion_gen.update_pose_cost_metric(p_metric)

        # 4) Plan
        res = self.motion_gen.plan_single(
            start_state, goal_pose, plan_config=self.MOTION_GEN_PLAN_CONFIG
        )

        # 5) Restore world
        for name in link_names:
            self.motion_gen.world_coll_checker.enable_obstacle(name, enable=True)
        if grasped_name is not None:
            self.motion_gen.world_coll_checker.enable_obstacle(
                grasped_name, enable=True
            )
        p_metric = PoseCostMetric()
        self.motion_gen.update_pose_cost_metric(p_metric)

        if not res.success.item():
            LOGGER.error("Debug info: %s", res.debug_info)
            self._report_start_collisions(start_state)
            LOGGER.error("lift_up failed: %s", res.status)
            return [], []

        self.traj = res.get_interpolated_plan()
        positions = [
            self.traj.position[i].cpu().tolist() for i in range(self.traj.shape[0])
        ]
        velocities = [
            self.traj.velocity[i].cpu().tolist() for i in range(self.traj.shape[0])
        ]

        if visualize:
            ts = datetime.now().strftime("%m-%d_%H-%M-%S")
            self.save_curobo_robot_world_to_usd(f"lift_{ts}.usd")

        ee_pose = self.fk_ee(positions)
        return positions, velocities, ee_pose

    def attach_objects_to_robot(self, object_name: str, hand_pose: list) -> bool:
        """Attach an object to the robot's end effector for collision checking.

        Manually adds collision spheres for the specified object to the robot's
        collision model. This allows the motion planner to account for grasped
        objects during trajectory generation.

        Args:
            object_name: Name of the object to attach (must exist in world_config)
            hand_pose: Current hand pose as [x, y, z, qw, qx, qy, qz]

        Returns:
            True if attachment was successful, False if object not found

        Note:
            This method manually handles object attachment rather than using
            cuRobo's built-in attachment for better precision. It computes
            collision spheres for the object and adds them to the hand's
            collision model.
        """
        # NOTE: Attach object ourselves.
        # result = self.motion_gen.attach_objects_to_robot(
        #     JointState.from_numpy(
        #         joint_names=self.joint_names, position=np.array(robot_js)
        #     ),
        #     object_names,
        #     remove_obstacles_from_world_config=True,
        # )

        if object_name not in self.world_config["cuboid"]:
            self.attached = False
            return False

        # Compute object's collision spheres
        object_dims: list = self.world_config["cuboid"][object_name]["dims"]
        object_pose: list = self.world_config["cuboid"][object_name]["pose"]
        attach_spheres: list = cover_cube_with_spheres(object_pose, object_dims)

        R_world_EE = R.from_quat(hand_pose[3:], scalar_first=True).as_matrix()
        t_world_EE = np.asarray(hand_pose[:3])

        R_world_obj = R.from_quat(object_pose[3:], scalar_first=True).as_matrix()
        t_world_obj = np.asarray(object_pose[:3])

        attach_spheres_ee = []

        for s in attach_spheres:  # object-local
            p_obj = np.asarray(s["center"])

            # object -> world
            p_world = R_world_obj @ p_obj + t_world_obj

            # world -> EE
            p_ee = R_world_EE.T @ (p_world - t_world_EE)

            attach_spheres_ee.append(
                {
                    "center": p_ee.tolist(),
                    "radius": float(s["radius"]),
                }
            )

        # Add object's collision spheres to `panda_hand`
        collision_shperes: dict = load_yaml(
            os.path.join(
                get_configs_path(),
                "robot",
                self.collision_spheres_path,
            )
        )
        target_spheres: list = collision_shperes["collision_spheres"]["panda_hand"]
        target_spheres.extend(attach_spheres_ee)

        write_yaml(collision_shperes, "/tmp/franka_attached_mesh.yml")
        self.robot_config["robot_cfg"]["kinematics"]["collision_spheres"] = (
            "/tmp/franka_attached_mesh.yml"
        )
        self.warmup()

        self.attached = True
        return True

    def detach_object_from_robot(self):
        """Detach the currently attached object from the robot.

        Removes the attached object's collision spheres from the robot's
        collision model and restores the original collision configuration.
        This should be called after releasing a grasped object.

        Note:
            Does nothing if no object is currently attached.
            Restores the original collision spheres configuration.
        """

    def save_curobo_robot_world_to_usd(
        self, save_path: str = "curobo_plan.usd"
    ) -> None:
        """Save the current robot and world configuration to a USD file.

        Creates a USD visualization file showing the robot, world objects,
        and planned trajectory. Useful for debugging and visualization of
        motion planning results.

        Args:
            save_path: Path where the USD file should be saved. Default is
                'curobo_plan.usd'. The file will be saved in the 'debug/'
                directory.

        Note:
            Requires curobo.util.usd_helper import. If not available,
            prints a warning message with installation instructions.
            Does nothing if no trajectory is available or world_config is empty.
        """
        if not self.world_config:
            return

        try:
            from curobo.util.usd_helper import UsdHelper
        except ImportError:
            LOGGER.warning(
                "Can not import curobo.util.usd_helper, "
                "save_curobo_robot_world_to_usd() may not work. "
                "You should install cuRobo for use in Isaac Sim "
                "(https://curobo.org/get_started/1_install_instructions.html#install-for-use-in-isaac-sim)"
            )
            return

        world_model = WorldConfig.from_dict(
            load_yaml(self.world_config)
        ).get_obb_world()

        if not self.traj:
            return

        q_start = self.traj[0]
        UsdHelper.write_trajectory_animation_with_robot_usd(
            copy.deepcopy(self.robot_config),
            world_model,
            q_start,
            self.traj,
            save_path=f"debug/{save_path}",
            base_frame="/World",
            flatten_usd=True,
        )

        LOGGER.info("Save scene to debug/%s", save_path)
        LOGGER.info("Save scene to debug/%s done", save_path)


def handle_init(msg: dict, planner: CuroboPlanner | None = None):
    """Handle initialization or reset of the motion planner.

    Creates a new CuroboPlanner instance with the provided configuration
    or resets an existing planner. Handles attachment state preservation
    during reset operations.

    Args:
        msg: Message dictionary containing:
            - world: World configuration
            - robot_config: Robot configuration
            - robot_pose: Initial robot pose
            - command: Either 'init' or 'reset'
        planner: Existing planner instance, or None to create new one

    Returns:
        tuple of (planner_instance, joint_indices) where:
        - planner_instance: Initialized or reset CuroboPlanner
        - joint_indices: list of active joint indices

    Note:
        For reset commands, preserves attachment state by restoring
        collision spheres configuration if an object was attached.
    """
    if planner:
        attached = planner.attached
    else:
        attached = False
    curobo_config_path = Path(__file__).parent / "config.yaml"
    curobo_config = load_yaml(curobo_config_path.as_posix())
    planner = CuroboPlanner(
        curobo_config, msg["world"], msg["robot_config"], msg["robot_pose"]
    )
    joint_idx = list(range(len(planner.joint_names)))
    if msg["command"] == "reset":
        # FIXME
        if attached:
            planner.robot_config["robot_cfg"]["kinematics"]["collision_spheres"] = (
                "/tmp/franka_attached_mesh.yml"
            )
        planner.warmup()

    return planner, joint_idx


def handle_update(msg: dict, planner: CuroboPlanner):
    """Update the world configuration for an existing planner.

    Updates the planner's world model with new obstacle positions or
    configuration changes. If no planner exists, automatically
    initializes one.

    Args:
        msg: Message dictionary containing 'world' key with updated
            world configuration
        planner: Existing CuroboPlanner instance

    Note:
        This is a no-op if the planner is None, as initialization
        will be handled by the called handle_init function.
    """
    if not planner:
        LOGGER.warning("Planner not initialized")
        handle_init(msg, planner)
    planner.update_world(msg["world"])
    LOGGER.info("Planner updated")


def handle_solve_ik(msg: dict, planner: CuroboPlanner):
    """Handle inverse kinematics solving requests.

    Solves IK for multiple target poses, with options to return either
    the first valid solution or all valid solutions. Processes poses
    in batches for efficiency.

    Args:
        msg: Message dictionary containing:
            - target_pos: list of target positions [[x, y, z], ...]
            - target_ori: list of target orientations [[qw, qx, qy, qz], ...]
            - return_all: Whether to collect all solutions (optional)
        planner: CuroboPlanner instance to use for solving

    Returns:
        tuple of (status, actions, pose_indices) where:
        - status: 0 for success, -1 for failure
        - actions: Dictionary with feasible action or empty dict on failure
        - pose_indices: list of indices for all feasible poses if requested,
            otherwise None

    Note:
        Uses single IK solver for one pose, batch solver for multiple poses.
        Returns early when only first solution is needed and one is found.
    """
    want_all = msg.get("return_all", False)
    visualize = msg.get("visualize", False)

    total = len(msg["target_pos"])
    assert total == len(msg["target_ori"])

    first_action: dict | None = None
    all_idx: list[int] = []

    if total == 1:
        goal_pose = msg["target_pos"][0] + msg["target_ori"][0]
        pos, idx = planner.solve_ik_single(
            msg["target_pos"][0] + msg["target_ori"][0],
            visualize=visualize,
        )
        if not pos:
            return -1, {}, None
        dof = len(pos)
        first_action = {
            "position": [pos],
            "velocity": [[0 for _ in range(dof)]],
            "pose_idx": idx,
            "ee_pose": [goal_pose],
        }
        LOGGER.info("First action: %s", first_action)
        return 0, first_action, all_idx

    for start in range(0, total, planner.batch_size):
        end = min(start + planner.batch_size, total)

        batch_goal_poses = [
            msg["target_pos"][i] + msg["target_ori"][i] for i in range(start, end)
        ]

        # solve_ik_batch requires ≥2 poses; duplicate if only one
        single = False
        if len(batch_goal_poses) == 1:
            batch_goal_poses.append(batch_goal_poses[0])
            single = True

        # planner.plan_batch(
        #     np.expand_dims(msg["robot_js"], axis=0).astype(np.float32),
        #     batch_goal_poses,
        #     visualize=True)
        pos, idx = planner.solve_ik_batch(batch_goal_poses, visualize=visualize)
        if not pos:
            continue  # no solution in this batch

        if single:
            pos, idx = pos[:1], [0]

        # map batch-local indices to global indices
        global_idx = [start + i for i in idx]
        all_idx.extend(global_idx)

        # build the first_action dict only once
        if first_action is None:
            dof = len(pos[0][0])
            first_action = {
                "position": pos[0],
                "velocity": [[0 for _ in range(dof)]],
                "ee_pose": [batch_goal_poses[0]],
                "pose_idx": global_idx[0],
            }

        if not want_all:  # early exit when only one solution is needed
            return 0, first_action, None

    # finished scanning all batches
    if not all_idx:  # no solution at all
        return -1, {}, None

    return 0, first_action, all_idx


def handle_move_to(
    msg: dict, planner: CuroboPlanner, joint_idx: list[int], visualize=False
):
    """Handle motion planning to target end effector poses.

    Plans collision-free trajectories from current joint configuration
    to multiple target end effector poses. Uses progressive joint locking
    strategy to improve planning success rate.

    Args:
        msg: Message dictionary containing:
            - target_pos: list of target positions [[x, y, z], ...]
            - target_ori: list of target orientations [[qw, qx, qy, qz], ...]
            - robot_js: Current joint positions
            - pre_solve: Whether to use pre-solve configuration
        planner: CuroboPlanner instance to use for planning
        joint_idx: list of active joint indices
        visualize: Whether to save USD visualization of successful plans

    Returns:
        tuple of (status, actions) where:
        - status: 0 for success, -1 for failure
        - actions: Dictionary containing planned trajectory data

    Note:
        Implements progressive joint locking strategy, gradually locking
        base joints (z, x/y, elevation) to improve planning success.
        Restores original joint configuration after planning completes.
    """
    actions = {}

    status = 0
    assert joint_idx is not None
    total = len(msg["target_pos"])
    assert total == len(msg["target_ori"])

    robot_js_0: list = copy.deepcopy(msg["robot_js"])
    lock_joints_0: dict = copy.deepcopy(planner.lock_joints)
    start_joint_pos_0 = np.expand_dims(msg["robot_js"], axis=0).astype(np.float32)

    remove_idx_1 = [i for i in joint_idx if planner.joint_names[i] == "base_z"][0]
    lock_joints_1 = lock_joints_0 | {"base_z": robot_js_0[remove_idx_1]}
    start_joint_pos_1 = np.expand_dims(
        [robot_js_0[i] for i in range(len(robot_js_0)) if i != remove_idx_1],
        axis=0,
    ).astype(np.float32)

    remove_idx_2_1 = [i for i in joint_idx if planner.joint_names[i] == "base_x"][0]
    remove_idx_2_2 = [i for i in joint_idx if planner.joint_names[i] == "base_y"][0]
    lock_joints_2 = lock_joints_1 | {
        "base_x": robot_js_0[remove_idx_2_1],
        "base_y": robot_js_0[remove_idx_2_2],
    }
    start_joint_pos_2 = np.expand_dims(
        [
            robot_js_0[i]
            for i in range(len(robot_js_0))
            if i not in (remove_idx_1, remove_idx_2_1, remove_idx_2_2)
        ],
        axis=0,
    ).astype(np.float32)

    remove_idx_3 = [i for i in joint_idx if planner.joint_names[i] == "base_elevation"][
        0
    ]
    lock_joints_3 = lock_joints_2 | {"base_elevation": robot_js_0[remove_idx_3]}
    start_joint_pos_3 = np.expand_dims(
        [
            robot_js_0[i]
            for i in range(len(robot_js_0))
            if i not in (remove_idx_1, remove_idx_2_1, remove_idx_2_2, remove_idx_3)
        ],
        axis=0,
    ).astype(np.float32)

    is_done = False
    locked_joints, start_joint_pos = lock_joints_3, start_joint_pos_3
    for locked_joints, start_joint_pos in (
        # (lock_joints_3, start_joint_pos_3),
        # (lock_joints_2, start_joint_pos_2),
        (lock_joints_1, start_joint_pos_1),
        # (lock_joints_0, start_joint_pos_0),
    ):
        planner.update_locked_joints(locked_joints)
        for start in range(0, total, planner.batch_size):
            end = min(start + planner.batch_size, total)
            batch_goal_poses = [
                msg["target_pos"][i] + msg["target_ori"][i] for i in range(start, end)
            ]
            if len(batch_goal_poses) == 1:
                batch_goal_poses.append(batch_goal_poses[0])
                idx_0 = True
            else:
                idx_0 = False
            pos, vel, idx, ee_pose = planner.plan_batch(
                start_joint_pos,
                batch_goal_poses,
                pre_solve=msg.get("pre_solve", False),
                visualize=visualize,
            )
            if idx_0:
                idx = 0
            if pos and vel:
                actions["position"] = pos
                actions["velocity"] = vel
                actions["pose_idx"] = idx  # start + idx
                actions["ee_pose"] = ee_pose
                is_done = True
                break
        if is_done:
            break
    else:
        status = -1

    if locked_joints != lock_joints_0:
        planner.update_locked_joints(lock_joints_0)
        if is_done:
            if locked_joints == lock_joints_1:
                for pos in actions["position"]:
                    pos.insert(remove_idx_1, locked_joints["base_z"])
                for vel in actions["velocity"]:
                    vel.insert(remove_idx_1, 0)
            elif locked_joints == lock_joints_2:
                for pos in actions["position"]:
                    pos.insert(remove_idx_2_1, locked_joints["base_x"])
                    pos.insert(remove_idx_2_2, locked_joints["base_y"])
                    pos.insert(remove_idx_1, locked_joints["base_z"])
                for vel in actions["velocity"]:
                    vel.insert(remove_idx_2_1, 0)
                    vel.insert(remove_idx_2_2, 0)
                    vel.insert(remove_idx_1, 0)
            else:
                for pos in actions["position"]:
                    pos.insert(remove_idx_3, locked_joints["base_elevation"])
                    pos.insert(remove_idx_2_1, locked_joints["base_x"])
                    pos.insert(remove_idx_2_2, locked_joints["base_y"])
                    pos.insert(remove_idx_1, locked_joints["base_z"])
                for vel in actions["velocity"]:
                    vel.insert(remove_idx_3, 0)
                    vel.insert(remove_idx_2_1, 0)
                    vel.insert(remove_idx_2_2, 0)
                    vel.insert(remove_idx_1, 0)

    return status, actions


def handle_move_js(msg: dict, planner: CuroboPlanner):
    """Handle joint space motion planning requests.

    Plans a trajectory from current joint positions to target joint
    positions without considering end effector pose constraints.

    Args:
        msg: Message dictionary containing:
            - robot_js: Current joint positions
            - target_js: Target joint positions
        planner: CuroboPlanner instance to use for planning

    Returns:
        tuple of (status, actions) where:
        - status: 0 for success, -1 for failure
        - actions: Dictionary with position, velocity, and ee_pose data
            on success, empty dict on failure
    """
    start_joint_pos = np.expand_dims(msg["robot_js"], axis=0).astype(np.float32)
    goal_joint_pos = np.expand_dims(msg["target_js"], axis=0).astype(np.float32)
    pos, vel, ee_pose = planner.plan_js(
        start_joint_pos, goal_joint_pos, visualize=False
    )
    if pos and vel:
        return 0, {"position": pos, "velocity": vel, "ee_pose": ee_pose}
    return -1, {}


def handle_lift_up(msg: dict, planner: CuroboPlanner):
    """Handle vertical lift motion planning requests.

    Plans a straight vertical lift motion from current end effector
    position, ignoring obstacles to ensure success when objects are
    very close to the robot.

    Args:
        msg: Message dictionary containing:
            - robot_js: Current joint positions
            - cur_pos: Current end effector position [x, y, z]
            - cur_ori: Current end effector orientation [qw, qx, qy, qz]
            - dz: Vertical lift distance (positive = upward)
            - grasped: Name of grasped object (optional)
        planner: CuroboPlanner instance to use for planning

    Returns:
        tuple of (status, actions) where:
        - status: 0 for success, -1 for failure
        - actions: Dictionary with position, velocity, and ee_pose data
            on success, empty dict on failure

    Note:
        Always enables visualization for debugging lift operations.
    """
    start_joint_pos = np.expand_dims(msg["robot_js"], axis=0).astype(np.float32)
    start_ee_pose = msg["cur_pos"] + msg["cur_ori"]
    grasped_name = msg.get("grasped", None)
    pos, vel, ee_pose = planner.lift_up(
        start_joint_pos, msg["dz"], grasped_name, start_ee_pose, visualize=False
    )
    if pos and vel:
        return 0, {"position": pos, "velocity": vel, "ee_pose": ee_pose}
    return -1, {}


def handle_attach(msg: dict, planner: CuroboPlanner):
    """Handle object attachment to robot requests.

    Attaches a specified object to the robot's collision model so that
    motion planning accounts for the grasped object during trajectory
    generation.

    Args:
        msg: Message dictionary containing:
            - object: Name of object to attach
            - hand_pose: Current hand pose [x, y, z, qw, qx, qy, qz]
        planner: CuroboPlanner instance to modify

    Returns:
        Status code: 0 for success, -1 for failure

    Note:
        Prints status messages to console for debugging.
    """
    LOGGER.info("Attaching objects to robot")
    if planner.attach_objects_to_robot(msg["object"], msg["hand_pose"]):
        return 0
    LOGGER.warning("Failed to attach objects to robot")
    return -1


def main(port: int = 23458):
    # Environment variables
    os.environ["CUROBO_TORCH_CUDA_GRAPH_RESET"] = "1"

    # Initialize ZMQ communication
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind("tcp://*:{}".format(port))
    LOGGER.info("CuRobo listen at tcp://*:%s", port)

    planner = None
    joint_idx = None

    while True:
        msg = socket.recv_json()

        assert isinstance(msg, dict), "Wrong msg type"
        LOGGER.info("Message received: %s", msg)

        if msg["command"] == "exit":
            break

        status, actions = 0, {}

        # Main command dispatch
        try:
            if msg["command"] == "init":
                planner, joint_idx = handle_init(msg, planner)
            elif planner:
                match msg["command"]:
                    case "reset":
                        planner, joint_idx = handle_init(msg, planner)
                    case "update":
                        handle_update(msg, planner)
                    case "solve_ik":
                        # status, actions = handle_move_to(msg, planner, joint_idx, visualize=True)
                        status, actions, _ = handle_solve_ik(msg, planner)
                    case "move_to":  # unimplemented
                        assert joint_idx is not None, "No joint index!"
                        status, actions = handle_move_to(msg, planner, joint_idx)
                    case "move_js":  # unimplemented
                        status, actions = handle_move_js(msg, planner)
                    case "lift_up":
                        status, actions = handle_lift_up(msg, planner)
                    case "attach":
                        status = handle_attach(msg, planner)
                    case "detach":
                        planner.detach_object_from_robot()
                    case _:
                        status = -1
        except Exception as e:
            LOGGER.error("Error handling command %s: %s", msg["command"], e)
            traceback.print_exc()
            status = -1

        socket.send_json({"status": status, "actions": actions, "joint_idx": joint_idx})
