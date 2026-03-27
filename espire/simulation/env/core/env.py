"""Core simulation environment and planning integration utilities."""

from __future__ import annotations

import copy
import gc
import os
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.simulation import LOGGER, set_carb
from espire.simulation.env.core.camera import CameraManager
from espire.simulation.env.core.motion import AtomicAction, PlannerInterface
from espire.simulation.env.core.object import SingleRigidObject, UsdObject
from espire.simulation.env.core.robot import Manipulator, load_robot
from espire.simulation.utils.geometry.spatial_transform import point_to_obb
from espire.simulation.utils.visualization.save import save_obs_raw
from espire.utils.logger import get_logger

try:
    import carb
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.api.objects.ground_plane import GroundPlane
    from isaacsim.core.utils.prims import delete_prim
    from isaacsim.core.utils.types import ArticulationAction
    from omni.physx import get_physx_scene_query_interface
    from omni.physx.scripts import utils as physx_utils
    from pxr import PhysxSchema, UsdPhysics
    from pxr.UsdLux import DomeLight
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


_env_instance: BaseEnv | None = None


def get_current_env() -> BaseEnv | None:
    """Get the current global environment instance.

    Returns:
        The current environment instance, or None when no environment is active.
    """
    return _env_instance


def _register_env(env: BaseEnv) -> None:
    global _env_instance  # pylint: disable=global-statement
    if _env_instance is not None and _env_instance is not env:
        name = type(_env_instance).__name__
        LOGGER.warning("Overriding existing environment %s.", name)
        _env_instance.clear()
    _env_instance = env


GraspState = NamedTuple(
    "GraspState",
    [
        ("object", SingleRigidObject),
        ("density", float),
        ("joint_path", str),
        ("rel_pos", np.ndarray),
        ("rel_rot", R),
    ],
)


class BaseEnv:
    """Base environment class for robot simulation with Isaac Sim.

    This class provides the foundation for robot simulation environments,
    managing robots, objects, cameras, physics simulation, and motion planning.
    It supports trajectory logging, object grasping/detaching, and various
    planning methods for robot manipulation tasks.

    Attributes:
        LOGGER: Logger instance for this class
        _ATTACH_JOINT: USD path for robot-object attachment joint
        _RENDERING_DT: Rendering time step (1/30 second)
        _PHYSICS_DT: Physics simulation time step (1/30 second)
        _objects: Dictionary of objects in the environment
        _obstacles: list of objects considered as obstacles
        _grasped: Currently grasped object tuple (object, density, joint_path, rel_pos, rel_rot)
        _grasp_joint_path: USD path of the grasp joint
        world: Isaac Sim World instance
        robot: Robot manipulator instance
        camera_manager: Camera management system
        planner: Motion planning interface
        _trajectory: Logged trajectory data
        _export_path: Path for trajectory export
        _log_traj: Whether trajectory logging is enabled
        with_traj: Whether to generate full motion trajectories
    """

    LOGGER = get_logger("BaseEnv")
    _ATTACH_JOINT = "/World/tmp/robot_attach_joint"
    _RENDERING_DT = 1 / 30
    _PHYSICS_DT = 1 / 30

    # Robot initialization constants
    ROBOT_INIT_STEPS = 20
    OVERLAP_SPHERE_RADIUS = 0.001

    # Default port for motion planner
    DEFAULT_PLANNER_PORT = 23456

    def destroy(self):
        """Completely destroy the environment and all its resources.

        This method performs a thorough cleanup of all environment resources:
        1. Destroys all cameras and their render products
        2. Destroys scene managers and other resources
        3. Closes and resets the USD stage
        4. Clears all attributes to break references
        5. Unregisters from global environment instance
        6. Forces garbage collection

        This should be called when the environment is no longer needed to
        prevent memory leaks and resource conflicts.
        """
        # 1. Destroy camera and other resources (destroy as many managers as you have)
        if self.camera_manager is not None:
            for cam in self.camera_manager.cameras:
                try:
                    # Remove camera prim
                    if hasattr(cam, "destroy"):
                        cam.destroy()
                    else:
                        prim_path = getattr(cam, "prim_path", None)
                        if prim_path:
                            stage = omni.usd.get_context().get_stage()
                            if stage.GetPrimAtPath(prim_path).IsValid():
                                stage.RemovePrim(prim_path)
                    # Remove render_product
                    cam._render_product.destroy()
                except Exception as e:
                    self.LOGGER.error("Error cleaning camera: %s", e)
            self.camera_manager.cameras.clear()
            self.camera_manager = None

        # 2. Destroy other resources (such as physics manager, custom prims, etc.)
        if self.scene_manager is not None:
            # Assume destroy or close methods exist
            if hasattr(self.scene_manager, "destroy"):
                self.scene_manager.destroy()
            self.scene_manager = None

        # 3. Close & reset USD stage
        self.world.stop()  # Stop the world simulation
        delete_prim("/World")
        self.world.play()
        omni.usd.get_context().close_stage()
        omni.usd.get_context().new_stage()
        set_carb()

        # 4. Delete all own attributes, completely break references
        for k in list(self.__dict__.keys()):
            self.__dict__[k] = None

        global _env_instance
        if _env_instance is self:
            _env_instance = None

        # 5. Force garbage collection to prevent dangling objects
        gc.collect()

    def clear(self):
        """Clear the environment by resetting the USD stage.

        This method clears the current USD stage by deleting the /World prim
        and creating a new empty stage. It's less thorough than destroy()
        but useful for resetting the environment while keeping the instance.

        Note:
            This is a lightweight reset compared to destroy(). It doesn't clean
            up all resources but just resets the USD stage.
        """
        global _env_instance  # pylint: disable=global-statement

        if self.camera_manager is not None:
            for cam in self.camera_manager.cameras:
                try:
                    if cam._render_product is not None:
                        cam._render_product.destroy()
                except Exception as e:
                    self.LOGGER.error("Error cleaning camera: %s", e)
            self.camera_manager.cameras.clear()
            self.camera_manager = None

        omni.usd.get_context().close_stage()
        omni.usd.get_context().new_stage()
        set_carb()
        if _env_instance is self:
            _env_instance = None

    def stop_with_cacheing(self):
        """Cache current rigid object poses and pause simulation stepping."""
        self._cached_poses = {}
        for name, obj in self._objects.items():
            if isinstance(obj, SingleRigidObject):
                pose = obj.get_world_pose()
                self._cached_poses[name] = pose
        self.world.stop()

    def play_and_recover(self):
        """Resume simulation and restore cached rigid object poses."""
        self.world.play()
        for name, pose in self._cached_poses.items():
            obj = self._objects[name]
            obj.prim.set_world_pose(pose[0], pose[1])
        self.step()

    def __init__(
        self,
        config: dict,
        with_planner: bool = True,
        planner_port: str = str(DEFAULT_PLANNER_PORT),
        with_traj: bool = False,
    ):
        """Initialize the base environment.

        Sets up the simulation world, robot, cameras, and motion planner.
        The environment is registered as the global instance.

        Args:
            config: Configuration dictionary containing:
            with_planner: Whether to initialize motion planning interface
            planner_port: Port number for motion planner communication
            with_traj: Whether to generate full motion trajectories
        """
        # Avoid overwriting config
        config = copy.deepcopy(config)
        scene_config = config["scene"]

        _register_env(self)

        self.robot: Manipulator | None = None
        self.planner: PlannerInterface | None = None
        self.scene_manager: Any | None = None
        self.camera_manager: CameraManager | None = None

        # create world
        self._objects: dict[str, UsdObject] = {}
        self._obstacles: list[UsdObject] = []
        self._grasped: GraspState | None = None
        self._grasp_joint_path: str | None = None
        self.world: World = self._build_world(scene_config)
        self.light: DomeLight = self._build_light()
        self._cached_poses = {}

        # always set fixed cameras (robot or not)
        self.camera_manager = CameraManager()

        # load robot, have to initialize it after loaded
        if "robot" in scene_config:
            self.robot: Manipulator = load_robot(scene_config["robot"])
            for _ in range(self.ROBOT_INIT_STEPS):  # HACK waiting for initialization
                self.world.step(render=False)
            self._robot_config = scene_config["robot"]
            self.robot.initialize()
            self.robot.set_joint_positions(
                positions=self.robot.get_default_joint_positions()
            )

            self.world.step()

            if "wrist_camera" in scene_config["robot"]:
                self._set_wrist_camera(scene_config["robot"]["wrist_camera"])
            if "base_camera" in scene_config["robot"]:
                self._set_base_camera(scene_config["robot"]["base_camera"])

            # set planner
            if with_planner:
                self.planner: PlannerInterface | None = PlannerInterface(
                    planner_port, self.robot.get_active_body_joint_indices()
                )
                self.planner.initialize(
                    self.export_world_state_dict, scene_config["robot"]
                )

        self._set_fixed_cameras(scene_config["camera"])

        self._trajectory: list[dict[str, Any]] = []
        self._export_path: Path | None = None
        self._log_traj: bool = False

        self.with_traj: bool = with_traj

    def set_traj_logger(self, path: str):
        """
        Enable trajectory logging to RAM and image export under the given path.

        Args:
            path (str): The file path of the trajectory log file.
        """
        self._export_path = path
        Path(path).mkdir(parents=True, exist_ok=True)
        self._log_traj = True

    def unset_traj_logger(self):
        """Clear the trajectory log and disable logging."""
        self._trajectory.clear()
        self._log_traj = False
        self._export_path = None

    def get_logged_trajectory(self) -> list[dict[str, Any]]:
        """
        Return the logged trajectory and mark the last step when logging is on.

        Returns:
            list[dict]: The logged trajectory.
        """
        if self._log_traj and len(self._trajectory) > 0:
            self._trajectory[-1]["is_last"] = True
            return self._trajectory
        else:
            return []

    def get_grasped_object(self) -> UsdObject | None:
        """Return the currently grasped object, if any."""
        if self._grasped is None:
            return None
        return self._grasped[0]

    def _update_grasped(self, new_ee_pose: np.ndarray):
        if self._grasped is not None:
            R_we = R.from_quat(new_ee_pose[3:], scalar_first=True)

            new_pos = new_ee_pose[:3] + R_we.apply(self._grasped[3])  # W←O position
            new_ori = (R_we * self._grasped[4]).as_quat(
                scalar_first=True
            )  # W←O rotation

            self._grasped[0].prim.set_world_pose(new_pos, new_ori)
            self._grasped[0].get_rigid_prim().set_linear_velocity(np.zeros(3))
            self._grasped[0].get_rigid_prim().set_angular_velocity(np.zeros(3))
            js = self.robot.get_joint_positions()
            self.robot.set_joint_positions(js)

    def _get_robot_states(self):
        pos, ori = self.robot.end_effector.get_world_pose()
        rot = R.from_quat(ori, scalar_first=True).as_euler("XYZ", degrees=False)
        js = self.robot.get_joint_positions()
        jsv = self.robot.get_joint_velocities()
        gp = self.robot.get_openness()
        return pos, rot, js, jsv, gp

    def _execute_atomic_action(self, action: AtomicAction):
        """Execute an atomic action in the environment.

        Handles both string commands ("attach"/"detach") and articulation actions.
        For articulation actions, performs joint control with optional trajectory logging.

        Args:
            action: AtomicAction to execute, either a string command or joint motion

        Note:
            - String commands trigger attach/detach operations
            - Articulation actions control robot joints with configurable precision
            - Trajectory logging captures camera observations and robot states
        """
        if isinstance(action.value, str):
            self.world.step()
            match action.value:
                case "attach":
                    self.attach()
                case "detach":
                    self.detach()
                case _:
                    raise ValueError()
            return

        if self._log_traj:
            obs = {}
            camera_obs = self.camera_manager.get_observations()
            for camera_name, obs_data in camera_obs.items():
                img_dir = f"{self._export_path}/camera/{camera_name}/"
                save_obs_raw(img_dir, obs_data, prefix=str(len(self._trajectory)))
                obs[camera_name] = f"img_dir/{str(len(self._trajectory))}"

            old_pos, old_rot, old_js, old_jsv, old_gp = self._get_robot_states()

        articulated: ArticulationAction = action.value
        js = articulated.joint_positions
        jd = articulated.joint_indices
        for i in range(action.max_adjust):
            # HACK: control is not our focus
            if action.exact_execution or action.direct_set:
                self.robot.set_joint_positions(js, jd)
                self.robot.set_joint_velocities(np.zeros(len(js)), jd)
                self._update_grasped(new_ee_pose=action.ee_pose)
            else:
                self.robot.apply_action(articulated)
            self.world.step(render=(i == 0))
            new_js = self.robot.get_joint_positions(jd)
            if np.allclose(new_js, js, atol=1e-3):
                break

        self._update_grasped(new_ee_pose=action.ee_pose)
        # Wait for isaac sim to catch up
        self.world.step(render=True)
        self.world.step(render=True)

        if self._log_traj:
            new_pos, new_rot, new_js, new_jsv, new_gp = self._get_robot_states()
            self._trajectory.append(
                {
                    "action": new_pos.tolist() + new_rot.tolist() + [new_gp],
                    "action_dict": {
                        "catesian_position": new_pos.tolist() + new_rot.tolist(),
                        "gripper_position": new_gp,
                        "joint_position": new_js.tolist(),
                        "joint_velocity": new_jsv.tolist(),
                    },
                    "is_first": len(self._trajectory) == 0,
                    "is_last": False,
                    "is_terminal": False,
                    "observation": {
                        "catesian_position": old_pos.tolist() + old_rot.tolist(),
                        "gripper_position": old_gp,
                        "joint_position": old_js.tolist(),
                        "joint_velocity": old_jsv.tolist(),
                        **obs,
                    },
                }
            )

    def step(
        self,
        action: AtomicAction | None = None,
        with_obs=False,
    ):
        """Perform an atomic step in the environment and optionally apply an action.

        Args:
            action (AtomicAction | None): The action to be performed.
                It's value can either be an ArticulationAction object or a string command
                "attach" or "detach".
            with_obs (bool): If True, return the camera observations after performing
                the step.

        Returns:
            dict | None: The camera observation if with_obs is True, otherwise
            None.
        """
        if action is not None:
            self._execute_atomic_action(action)
        else:
            self.world.step()
        if with_obs:
            return self.camera_manager.get_observations()

    def add_or_set_object(
        self,
        obj: UsdObject,
        position: np.ndarray | None = None,
        orientation: np.ndarray | None = None,
        obstacle: bool = True,
    ) -> None:
        """
        Add or update an object in the environment.

        If the object is not already present, it is initialized and added to the environment's
        object list. Optionally, it can be added to the obstacles list. The object's world
        pose is set with the given position and orientation.

        Args:
            obj (UsdObject): The object to be added or updated.
            position (optional): The position to set the object to.
            orientation (optional): The orientation to set the object to.
            obstacle (bool): If True, add the object to the obstacles list.

        """
        if obj.name not in self._objects:
            self.LOGGER.debug("Adding object %s ...", obj.name)
            self.world.step(render=False)  # ensure physics is ready
            if obstacle:
                self._obstacles.append(obj)
            self._objects[obj.name] = obj

        obj.initialize()

        if (position is not None) or (orientation is not None):
            obj.prim.set_world_pose(position, orientation)

        for _ in range(2):  # HACK waiting for physics
            self.world.step(render=False)

    def get_object(self, name: str):
        """
        Retrieve an object from the environment by its name.

        Args:
            name (str): The name of the object to retrieve.

        Returns:
            UsdObject or None: The object if found, otherwise None.
        """
        if name == "robot":
            return self.robot

        return None if name not in self._objects else self._objects[name]

    def _get_obstacle_dict(self):
        world_model = {}
        for obj in self._obstacles:
            obs_type, obs_data = obj.as_obstacle()
            world_model.setdefault(obs_type, {})[f"obstacle_{obj.name}"] = obs_data
        return world_model

    def check_collision_with_objects(self, position: list[float]) -> tuple[bool, str]:
        """
        Check for collision with objects in the environment at a given position.

        Args:
            position (list[float]): The 3D position to check for collisions.

        Returns:
            tuple[bool, str]: A tuple containing a boolean indicating if a collision
            was detected and the name of the object involved in the collision, if any.

        Note:
            Only objects registered as obstacles will be reported, but all prims will be checked.
            Therefore, it is possible to report a collision without any detected objects.
        """
        origin = carb.Float3(position[0], position[1], position[2])
        # physX query to detect number of hits for a cubic region
        interface = get_physx_scene_query_interface()
        hit_paths: list[str] = []

        def report_hit(hit):
            """Collect hit rigid bodies reported by PhysX queries."""
            hit_paths.append(hit.rigid_body)

        interface.overlap_sphere(self.OVERLAP_SPHERE_RADIUS, origin, report_hit, False)

        hit_objs = []
        if len(hit_paths) > 0:
            for name, obj in self._objects.items():
                if any(hp.startswith(obj.prim_path) for hp in hit_paths):
                    hit_objs.append(name)
        return len(hit_paths) > 0, hit_objs[0] if hit_objs else None

    def export_world_state_dict(self, ignore_grasped=True):
        """Serialize world state for the planner, optionally skipping grasped objects."""
        world_config = self._get_obstacle_dict()
        if ignore_grasped and self._grasped is not None:
            key = f"obstacle_{self._grasped[0].name}"
            if key in world_config["cuboid"]:
                world_config["cuboid"].pop(key)
        else:
            key = None
        robot_config = self.robot.get_config_for_planner()
        pos, ori = self.robot.get_world_pose()
        robot_pose = pos.tolist() + ori.tolist()
        result = {
            "world": world_config,
            "robot_config": robot_config,
            "robot_pose": robot_pose,
        }
        if key is not None:
            result["grasped"] = key
        return result

    def _build_world(self, config):
        # TODO: support config for different physics and rendering dt
        world: World = World(stage_units_in_meters=1.0)
        world.set_simulation_dt(
            physics_dt=self._PHYSICS_DT, rendering_dt=self._RENDERING_DT
        )
        self.ground_plane: GroundPlane = world.scene.add_ground_plane()
        world.reset()

        return world

    def _build_light(self):
        stage = self.world.stage
        light: DomeLight = DomeLight.Define(stage, "/World/base_light")
        light.CreateIntensityAttr(defaultValue=500)
        return light

    def _get_holding(self) -> UsdObject | None:
        opening = not self.robot.gripper_closed()
        if opening:
            min_distance = 0.005
            holded = None
            gp_pos = self.robot.get_grasp_point_pose()[0]
            for obj in self._objects.values():
                obj_box = obj.get_obb()
                inside, dist = point_to_obb(obj_box, gp_pos)
                if inside:
                    return obj
                if dist < min_distance:
                    min_distance = dist
                    holded = obj
            return holded

    def attach(self, align_fn: Callable | None = None) -> bool:
        """
        Attach the object in the end effector to the robot.

        This will first perform a step to make sure the objects are updated,
        then attach the object to the robot by creating a fixed joint between
        the end effector and the object. The joint is created with the end
        effector as the first body and the object as the second body. The
        joint is created at the end effector's local position and rotation.

        The planner will also be updated to reflect the attachment.
        """
        holding = self._get_holding()
        if holding is None:
            self.LOGGER.warning("Nothing to attach")
            return False
        mass_api = UsdPhysics.MassAPI.Apply(holding.prim.prim)
        density = mass_api.GetDensityAttr().Get()
        rb_api = PhysxSchema.PhysxRigidBodyAPI(holding.prim.prim)
        rb_api.CreateDisableGravityAttr(True)

        if align_fn is not None:
            try:
                align_fn(holding)
                self.LOGGER.debug(
                    "Applied custom align function %s", align_fn.__name__
                )
            except Exception:
                self.LOGGER.exception(
                    "Align function failed, continuing without alignment"
                )

        self._grasp_joint_path = (
            physx_utils.createJoint(
                self.world.stage,
                "Fixed",
                self.robot.end_effector.prim,
                holding.prim.prim,
            )
            .GetPath()
            .pathString
        )
        # HACK: why isaacsim do not provide a mixed articulation apply api?
        mass_api.GetDensityAttr().Set(density / 100)

        ee_pos, ee_ori = self.robot.end_effector.get_world_pose()
        obj_pos, obj_ori = holding.get_world_pose()
        R_we = R.from_quat(ee_ori, scalar_first=True)  # W←E
        R_wo = R.from_quat(obj_ori, scalar_first=True)  # W←O
        _rel_rot = R_we.inv() * R_wo  # Rotation object
        _rel_pos = R_we.inv().apply(obj_pos - ee_pos)

        self._grasped = (holding, density, self._grasp_joint_path, _rel_pos, _rel_rot)

        self.planner.do_attach(ee_pos, ee_ori, f"obstacle_{holding.name}")
        return True

    def detach(self) -> None:
        """
        Detach the currently grasped object from the robot.

        This method deletes the fixed joint between the robot's end effector
        and the grasped object, effectively detaching the object. It also
        updates the planner to reflect the detachment.

        If no object is currently grasped, a warning is printed and the method
        exits early.
        """
        if self._grasped is None:
            self.LOGGER.warning("Nothing to detach")
            return

        delete_prim(self._grasped[2])
        mass_api = UsdPhysics.MassAPI.Apply(self._grasped[0].prim.prim)
        mass_api.GetDensityAttr().Set(self._grasped[1])
        rb_api = PhysxSchema.PhysxRigidBodyAPI(self._grasped[0].prim.prim)
        rb_api.CreateDisableGravityAttr(False)

        self._grasped = None

        # planner
        self.planner.do_detach()

        self.step()

    def plan_with_grasp_point(
        self,
        pos: list[np.ndarray],
        ori: list[np.ndarray],
        pre_solve=False,
    ):
        """
        Plan motions to reach a target pose relative to the 6D grasp point.

        grasp point:
            position: the middle of finger ends.
            orientation: same as the base link, i.e, x - forward, y - left, z - up

        Args:
            pos (list[np.ndarray]): list of target positions relative to the grasp point
            ori (list[np.ndarray]): list of target orientations relative to the grasp point
            pre_solve (bool): just pre-solve rather than finer plan. Defaults to False

        Returns:
            tuple:
                - success (bool)
                - target joint state (np.ndarray)
                - target ee position (np.ndarray)
                - target ee orientation (np.ndarray)
                - motion plan (list[ArticulationAction])
        """
        assert isinstance(pos, list)
        assert isinstance(pos[0], np.ndarray)
        assert isinstance(ori, list)
        assert isinstance(ori[0], np.ndarray)

        ee_pos_list = []
        ee_ori_list = []

        for p, o in zip(pos, ori):
            ee_pos, ee_ori = self.robot._get_aligned_pose(p, o)
            ee_pos_list.append(ee_pos)
            ee_ori_list.append(ee_ori)

        return self.plan_with_end_effector(ee_pos_list, ee_ori_list, pre_solve)

    def plan_with_grasped_object(
        self,
        pos: list[np.ndarray],
        ori: list[np.ndarray],
        pre_solve=False,
    ):
        """
        Plan a motion to reach a target pose with a grasped object.

        This function calculates the end-effector positions and orientations
        needed to move a grasped object to a target pose. It uses the current
        grasped object's alignment to determine the correct transformations.

        Args:
            pos (list[np.ndarray]): list of target positions for the grasped object.
            ori (list[np.ndarray]): list of target orientations for the grasped object.
            pre_solve (bool): Just pre-solve rather than finer plan. Defaults to False.

        Returns:
            tuple:
                - success (bool): Whether the planning was successful.
                - target joint state (np.ndarray): The joint state required to achieve the target pose.
                - target ee position (np.ndarray): The target end-effector position.
                - target ee orientation (np.ndarray): The target end-effector orientation.
                - motion plan (list[ArticulationAction]): The list of actions to execute the motion.
        """
        assert self._grasped is not None
        ee_pos_list = []
        ee_ori_list = []

        for p, o in zip(pos, ori):
            ee_pos, ee_ori = self.robot._get_aligned_pose(
                p, o, with_obj=self._grasped[0]
            )
            ee_pos_list.append(ee_pos)
            ee_ori_list.append(ee_ori)
        return self.plan_with_end_effector(ee_pos_list, ee_ori_list, pre_solve)

    def plan_with_end_effector(
        self,
        pos: list[np.ndarray],
        ori: list[np.ndarray],
        pre_solve=False,
    ):
        """
        Plan a motion to reach a target pose with the end-effector.

        This function plans a motion for the robot to reach a target pose with the end-effector.
        It takes a list of positions and orientations as input and returns a tuple containing a boolean
        indicating whether the planning was successful, the target joint state, the target end-effector
        position, the target end-effector orientation, and a list of actions to execute the motion.

        Args:
            pos (list[np.ndarray]): list of target positions for the end-effector.
            ori (list[np.ndarray]): list of target orientations for the end-effector.
            pre_solve (bool): Just pre-solve rather than finer plan. Defaults to False.

        Returns:
            tuple:
                - success (bool): Whether the planning was successful.
                - target joint state (np.ndarray): The joint state required to achieve the target pose.
                - target ee position (np.ndarray): The target end-effector position.
                - target ee orientation (np.ndarray): The target end-effector orientation.
                - motion plan (list[ArticulationAction]): The list of actions to execute the motion.
        """
        assert isinstance(pos, list)
        assert isinstance(pos[0], np.ndarray)
        assert isinstance(ori, list)
        assert isinstance(ori[0], np.ndarray)

        js = self.robot.get_joint_positions()
        return self.planner.plan_to_pose(js, pos, ori, self.with_traj, pre_solve)

    def plan_to_start_point(self, with_finger=False):
        """
        Plan a motion to move the robot to its default state.

        This function plans a motion for the robot to move to its default state.
        It takes no arguments and returns a tuple containing a boolean indicating
        whether the planning was successful, the target joint state, and a list of
        actions to execute the motion.

        Returns:
            tuple:
                - success (bool): Whether the planning was successful.
                - target joint state (np.ndarray): The joint state required to achieve the target pose.
                - motion plan (list[ArticulationAction]): The list of actions to execute.
        """
        robot_js = self.robot.get_joint_positions()
        target_js = self.robot.get_default_joint_positions()
        if not with_finger:
            target_js[:-2] = robot_js[:-2]
        self.robot.set_joint_positions(target_js)
        self
    def plan_to_body_state(self, target_js):
        """
        Plan a motion to move the robot to a specified joint state.

        This function generates a motion plan to transition the robot from its
        current joint state to the target joint state provided.

        Args:
            target_js (np.ndarray): The target joint state for the robot.

        Returns:
            tuple:
                - success (bool): Whether the motion planning was successful.
                - motion plan (list[ArticulationAction]): The list of actions to execute.
        """
        robot_js = self.robot.get_joint_positions()[:-2]
        if len(target_js) - len(robot_js) == 2:
            target_js = target_js[:-2]
        assert len(target_js) == len(robot_js)
        return self.planner.generate_motion_with_joint_state(
            robot_js, target_js, self.with_traj
        )

    def plan_gripper(self, do_close=True) -> tuple[bool, list[AtomicAction]]:
        """
        Plan a motion to open or close the gripper.

        This function plans a motion to move the gripper to either an open or
        closed state. It takes an argument `do_close` indicating to close or open the gripper.

        Args:
            do_close (bool): Whether to close the gripper.
                        Defaults to True.

        Returns:
            tuple:
                - success (bool): Whether the planning was successful.
                - motion plan (list[AtomicAction]): The list of actions to execute.
        """
        robot_js = self.robot.get_joint_positions()
        ee_pos, ee_ori = self.robot.end_effector.get_world_pose()
        if do_close:
            basic_actions = self.planner.close_gripper(
                robot_js, ee_pos, ee_ori, dt=self._PHYSICS_DT
            )
            actions = [*basic_actions, AtomicAction("attach")]
        else:
            actions = self.planner.open_gripper(
                robot_js, ee_pos, ee_ori, dt=self._PHYSICS_DT
            )
            actions.insert(0, AtomicAction("detach"))
        return True, actions

    def _set_fixed_cameras(self, config):
        for idx, camera_cfg in enumerate(config):
            name = camera_cfg.get("name", f"camera_{idx}")
            self.camera_manager.set_camera(
                name=name,
                prim_path=f"/World/FixedCameras/{name}",
                resolution=(camera_cfg["width"], camera_cfg["height"]),
                reference_focus_translation=camera_cfg["focus_translation"],
                position=camera_cfg["position"],
                orientation=camera_cfg["orientation"],
                camera_cfg=camera_cfg,
            )

    def _set_wrist_camera(self, camera_cfg):
        position, orientation = self.robot.get_wrist_camera_parameters()
        name = "robot_wrist_camera"
        self.camera_manager.set_camera(
            name=name,
            prim_path=f"{self.robot.end_effector.prim_path}/{name}",
            resolution=(camera_cfg["width"], camera_cfg["height"]),
            # Wrist camera is always fixed, so just pass in (0, 0, 0)
            reference_focus_translation=np.array([0.0, 0.0, 0.0]),
            position=position,
            orientation=orientation,
            camera_cfg=camera_cfg,
            world_pose=False,
            allow_world_axes=False,
        )

    def _set_base_camera(self, camera_cfg):
        position, orientation, rf_translation = self.robot.get_base_camera_parameters()
        name = "robot_base_camera"
        self.camera_manager.set_camera(
            name=name,
            prim_path=f"{self.robot.prim_path}/{name}",
            resolution=(camera_cfg["width"], camera_cfg["height"]),
            reference_focus_translation=rf_translation,
            position=position,
            orientation=orientation,
            camera_cfg=camera_cfg,
            world_pose=False,
        )
