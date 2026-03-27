"""Remote planner interface and atomic motion action helpers."""

import json
import os
from dataclasses import dataclass

import numpy as np
import zmq

try:
    from isaacsim.core.utils.types import ArticulationAction
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


@dataclass
class AtomicAction:
    """An atomic action for robot motion planning.

    Represents either an articulation action (joint movements) or a special
    string command for attaching/detaching objects.

    Attributes:
        value: Either an ArticulationAction for joint movements or a string command
        ee_pose: End effector pose associated with this action
        exact_execution: Whether to execute exactly or allow adjustments
        max_adjust: Maximum number of adjustments allowed for inexact execution
        direct_set: Whether to directly set joint positions or use interpolation
    """

    value: ArticulationAction | str
    ee_pose: np.ndarray = None
    exact_execution: bool = True
    max_adjust: int = 10
    direct_set: bool = False

    def __post_init__(self):
        """Validate string action values."""
        if isinstance(self.value, str):
            assert self.value in ["attach", "detach"]


class PlannerInterface:
    """Interface for communicating with a remote motion planner via ZMQ.

    This class provides a high-level interface for robot motion planning,
    including inverse kinematics, trajectory generation, and gripper control.
    It communicates with an external motion planning service via ZMQ sockets.

    Attributes:
        _STABLE_FINAL_STEPS: Number of duplicate actions for robot stabilization
        planner_socket: ZMQ socket for communication with motion planner
        _active_body_joints: Indices of active body joints for motion planning
        _last_update_payload: Cached payload to avoid duplicate state updates
        update_function: Callback function for updating robot/environment state
    """

    # HACK: duplicate the last action to stabilize the robot
    _STABLE_FINAL_STEPS = 10

    def __init__(self, planner_port, active_body_joints=None):
        """Initialize the PlannerInterface with a specified planner port.

        Args:
            planner_port: Port number to connect the planner socket
            active_body_joints: list of active joint indices for planning (list[int] | None)
        """
        context = zmq.Context()
        self.planner_socket = context.socket(zmq.REQ)
        self.planner_socket.connect(f"tcp://127.0.0.1:{planner_port}")
        self._active_body_joints = active_body_joints
        self._last_update_payload = None

    @staticmethod
    def _truncate_to_4(x):
        """Truncate numerical values to 4 decimal places.

        Args:
            x: Numerical value or array to truncate

        Returns:
            Truncated value or array with 4 decimal precision
        """
        return np.trunc(np.array(x) * 1e4) / 1e4

    def _get_active_body_joints(self, cur_js):
        """Extract active body joint values from current joint states.

        Filters joint states to include only active joints for motion planning.
        If no active joints are specified, returns all joint values.

        Args:
            cur_js: Current joint state array or list

        Returns:
            list of active joint values truncated to 4 decimal places
        """
        if self._active_body_joints is None:
            return self._truncate_to_4(cur_js)
        elif isinstance(cur_js, list):
            return [self._truncate_to_4(cur_js[i]) for i in self._active_body_joints]
        else:  # numpy array
            return self._truncate_to_4(cur_js[self._active_body_joints]).tolist()

    def initialize(self, state_update: callable, robo_config: dict):
        """Initialize the planner with state update callback.

        Sets up the callback function for updating robot/environment state
        and sends initial state to the motion planner.

        Args:
            state_update: Callback function for updating the state
        """
        self.update_function = state_update
        self.update_state("init", robo_config)

    def reset_robot(self):
        """Reset the robot to its initial configuration.

        Sends a reset command to the motion planner to return the robot
        to its default/home configuration.
        """
        self.update_state("reset")

    def do_attach(self, pos, ori, obj_id):
        """Attach an object to the robot's gripper.

        Sends an attach command to the motion planner with the specified
        hand pose and object identifier.

        Args:
            pos: Hand position as [x, y, z] array
            ori: Hand orientation as [w, x, y, z] quaternion
            obj_id: Identifier of the object to attach
        """
        self.update_state("update", ignore_grasped=False)

        self.planner_socket.send_json(
            {
                "command": "attach",
                "hand_pose": pos.tolist() + ori.tolist(),
                "object": obj_id,
            }
        )
        self.planner_socket.recv_json()

    def do_detach(self):
        """Detach the currently attached object from the robot's gripper.

        Sends a detach command to the motion planner to release any
        currently grasped object.
        """
        self.planner_socket.send_json(
            {
                "command": "detach",
            }
        )
        self.planner_socket.recv_json()

    def lift_up(
        self,
        cur_js: np.ndarray,
        cur_pos: np.ndarray,
        cur_ori: np.ndarray,
        dz: float,
    ) -> tuple[bool, list[ArticulationAction]]:
        """Lift the robot's end effector vertically by a specified distance.

        Plans and executes a vertical lifting motion from the current position.

        Args:
            cur_js: Current joint state array
            cur_pos: Current end effector position [x, y, z]
            cur_ori: Current end effector orientation [w, x, y, z]
            dz: Vertical distance to lift (positive = up, negative = down)

        Returns:
            tuple of (success, actions) where success indicates if planning
            succeeded and actions contains the planned motion sequence
        """
        self.update_state("update")

        robot_js = self._get_active_body_joints(cur_js)
        self.planner_socket.send_json(
            {
                "command": "lift_up",
                "robot_js": robot_js,
                "cur_pos": cur_pos.tolist(),
                "cur_ori": cur_ori.tolist(),
                "dz": dz,
            }
        )
        reply = self.planner_socket.recv_json()
        if reply["status"] == 0:
            return True, self.as_atomic_actions(
                reply["actions"], reply["joint_idx"], cur_js
            )
        else:
            return False, None

    def update_state(
        self,
        command: str = "update",
        robo_init_config: dict | None = None,
        ignore_grasped: bool = True,
        ignore_list: list[str] = None,
    ):
        """
        Push the latest world/robot state to the remote planner if payload changes.

        Args:
            command (str): Planner command, default "update".
            ignore_grasped (bool): Whether to exclude the grasped object from the
                                   state dict (passed through to `update_function`).
            ignore_list (list[str]): A list of object names to ignore in the state update.
        """
        state_dict = self.update_function(ignore_grasped)
        if robo_init_config is not None:
            robot_pose = robo_init_config["pos"] + robo_init_config["ori"]
            state_dict["robot_pose"] = robot_pose

        if ignore_list is not None:
            state_dict["ignore_list"] = ignore_list
        else:
            state_dict["ignore_list"] = []
        data = {"command": command, **state_dict}

        # ---- Cache check ----------------------------------------------------
        if command == "update":
            payload_str = json.dumps(data, sort_keys=True)
            if payload_str == self._last_update_payload:
                return
            self._last_update_payload = payload_str
        # ---------------------------------------------------------------------

        self.planner_socket.send_json(data)
        reply = self.planner_socket.recv_json()
        assert reply["status"] == 0, "Update failed."

    def plan_to_pose(
        self,
        cur_js: np.ndarray,
        tar_pos: list[np.ndarray],
        tar_ori: list[np.ndarray],
        with_motion: bool = False,
        pre_solve: bool = False,
        ignore_list: list[str] = None,
    ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, list[AtomicAction]]:
        """
        Plan motions or solve inverse kinematics to reach a target pose.

        Args:
            cur_js (ndarray): Current joint states.
            tar_pos (list[np.ndarray]): Target position candidates.
            tar_ori (list[np.ndarray]): Target orientation candidates.
            with_motion (bool): Whether to return a full motion plan.

        Returns:
            tuple:
                - success (bool)
                - target joint state (np.ndarray)
                - target position (np.ndarray)
                - target orientation (np.ndarray)
                - motion plan (list[ArticulationAction])
        """
        assert isinstance(tar_pos, list)
        assert isinstance(tar_pos[0], np.ndarray)
        assert isinstance(tar_ori, list)
        assert isinstance(tar_ori[0], np.ndarray)

        self.update_state("update", ignore_list=ignore_list)

        robot_js = self._get_active_body_joints(cur_js)

        if with_motion:
            command = "move_to"
        else:
            command = "solve_ik"
        data = {
            "command": command,
            "target_pos": [ee_pos.tolist() for ee_pos in tar_pos],
            "target_ori": [ee_ori.tolist() for ee_ori in tar_ori],
            "robot_js": robot_js,
            "pre_solve": pre_solve,
        }

        self.planner_socket.send_json(data)
        reply = self.planner_socket.recv_json()

        if reply["status"] == 0:
            pose_idx = reply["actions"]["pose_idx"]
            if with_motion:
                actions = self.as_atomic_actions(
                    reply["actions"], reply["joint_idx"], cur_js
                )
            else:
                actions = self.as_atomic_actions(
                    reply["actions"], reply["joint_idx"], cur_js, direct_set=True
                )
                if len(actions) > 1:
                    actions = [actions[-1]]
            new_js = cur_js.copy()
            for i, x in enumerate(reply["joint_idx"]):
                new_js[x] = reply["actions"]["position"][-1][i]
            return True, new_js, tar_pos[pose_idx], tar_ori[pose_idx], actions
        else:
            return False, None, None, None, None

    def generate_motion_with_joint_state(
        self, cur_js: np.ndarray, tar_js: np.ndarray, with_trajectory: bool = True
    ) -> tuple[bool, list[ArticulationAction]]:
        """Generate motion plan between joint states.

        Plans a trajectory from current joint state to target joint state.
        Can return either full trajectory or just the final configuration.

        Args:
            cur_js: Current joint state array
            tar_js: Target joint state array
            with_trajectory: Whether to return full trajectory or just final state

        Returns:
            tuple of (success, actions) where success indicates planning success
            and actions contains the motion sequence
        """
        self.update_state("update")

        command = {
            "command": "move_js",
            "robot_js": self._get_active_body_joints(cur_js),
            "target_js": self._get_active_body_joints(tar_js),
        }
        self.planner_socket.send_json(command)
        reply = self.planner_socket.recv_json()
        if reply["status"] == 0:
            # Ignore the middle of the trajectory
            if not with_trajectory:
                reply["actions"] = [reply["actions"][-1]]
            return True, self.as_atomic_actions(
                reply["actions"], reply["joint_idx"], cur_js
            )
        else:
            return False, None

    @staticmethod
    def as_atomic_actions(
        actions,
        joint_idx,
        cur_js=None,
        exact_execution=True,
        max_adjust=10,
        direct_set=False,
    ) -> list[AtomicAction]:
        """
        Convert action data into AtomicAction objects.

        The returned sequence duplicates the last action once.

        Args:
            actions (dict): A dictionary containing the keys "position" and "velocity",
                which map to lists of joint positions and velocities, respectively.
            joint_idx (list): A list of joint indices corresponding to the actions.
            cur_js: (np.ndarray | None): The current joint positions of the robot.
                Used for locking non-provided joints.
                Defaults to None.
        Returns:
            list[ArticulationAction]: A list of ArticulationAction objects, each containing
                                    joint positions, velocities, and indices.
        """
        articulated = []
        body_pos = np.array(actions["position"])
        velocity = np.array(actions["velocity"])

        ee_pose = np.array(actions["ee_pose"])
        for pos, vel, ee in zip(body_pos, velocity, ee_pose):
            if cur_js is not None:
                full_pos = cur_js.copy()
                full_vel = np.zeros_like(cur_js)
                for i, idx in enumerate(joint_idx):
                    full_pos[idx] = pos[i]
                    full_vel[idx] = vel[i]
                action_value = ArticulationAction(
                    joint_positions=full_pos,
                    joint_velocities=full_vel,
                    joint_indices=list(range(len(cur_js))),
                )
            else:
                action_value = ArticulationAction(
                    joint_positions=pos,
                    joint_velocities=vel,
                    joint_indices=joint_idx,
                )
            articulated.append(
                AtomicAction(
                    action_value,
                    exact_execution=exact_execution,
                    max_adjust=max_adjust,
                    direct_set=direct_set,
                    ee_pose=ee,
                )
            )

        return articulated

    @staticmethod
    def _get_linear_traj_simple(positions, dt=0.01, duration=0.2):
        """Generate a simple linear trajectory between waypoints.

        Creates a linear interpolation trajectory between position waypoints
        with constant time steps.

        Args:
            positions: Array of waypoint positions
            dt: Time step between trajectory points
            duration: Total duration for each segment

        Returns:
            Dictionary containing position, velocity, and acceleration arrays
        """
        positions = np.array(positions)
        max_pts = int(np.ceil(duration / dt))

        n_pts = max_pts // (positions.shape[0] - 1)
        trajectory = np.zeros((max_pts, positions.shape[-1]))

        for i in range(1, positions.shape[0]):
            weight = np.linspace(0, 1, n_pts, endpoint=False)[:, None]
            trajectory[(i - 1) * n_pts : i * n_pts] = positions[i - 1] + weight * (
                positions[i] - positions[i - 1]
            )

        return {
            "position": trajectory,
            "velocity": np.zeros_like(trajectory),
            "acceleration": np.zeros_like(trajectory),
        }

    def open_gripper(
        self, cur_js: np.ndarray, ee_pos: np.ndarray, ee_ori: np.ndarray, dt=0.01, *args
    ) -> list[AtomicAction]:
        """Generate gripper opening trajectory.

        Creates a trajectory to open the gripper fingers from current position
        to fully open position (0.04m).

        Args:
            cur_js: Current joint state array
            ee_pos: End effector position [x, y, z]
            ee_ori: End effector orientation [w, x, y, z]
            dt: Time step for trajectory generation
            *args: Additional arguments (unused)

        Returns:
            list of AtomicAction objects for gripper opening
        """
        old_state = cur_js[-2:]
        goal_state = [0.04, 0.04]
        traj = self._get_linear_traj_simple([old_state, goal_state], dt)
        ee_pose = np.concatenate([ee_pos, ee_ori])
        traj["ee_pose"] = np.tile(ee_pose, (traj["position"].shape[0], 1))
        num_j = len(cur_js)
        return self.as_atomic_actions(
            traj, [num_j - 2, num_j - 1], cur_js, exact_execution=False
        )

    def close_gripper(
        self, cur_js: np.ndarray, ee_pos: np.ndarray, ee_ori: np.ndarray, dt=0.01, *args
    ) -> list[AtomicAction]:
        """Generate gripper closing trajectory.

        Creates a trajectory to close the gripper fingers from current position
        to fully closed position (0.0m).

        Args:
            cur_js: Current joint state array
            ee_pos: End effector position [x, y, z]
            ee_ori: End effector orientation [w, x, y, z]
            dt: Time step for trajectory generation
            *args: Additional arguments (unused)

        Returns:
            list of AtomicAction objects for gripper closing
        """
        old_state = cur_js[-2:]
        goal_state = [0.0, 0.0]
        traj = self._get_linear_traj_simple([old_state, goal_state], dt)
        ee_pose = np.concatenate([ee_pos, ee_ori])
        traj["ee_pose"] = np.tile(ee_pose, (traj["position"].shape[0], 1))
        num_j = len(cur_js)
        return self.as_atomic_actions(
            traj, [num_j - 2, num_j - 1], cur_js, exact_execution=False
        )
