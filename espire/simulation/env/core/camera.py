"""Camera management helpers for simulation observations."""

import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from espire.simulation.utils.geometry.spatial_transform import axes_to_rotation

try:
    from isaacsim.sensors.camera import Camera
except ImportError as e:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise e


class CameraManager:
    """Manager for multiple cameras in the simulation environment.

    This class provides a centralized interface for creating, configuring,
    and managing multiple cameras. It supports different camera types,
    configurations, and observation gathering.

    Attributes:
        cameras: list of all managed Camera objects
        name_mapping: Dictionary mapping camera names to Camera objects
    """

    def __init__(self):
        """Initialize the camera manager.

        Creates empty lists for camera storage and name mapping.
        """
        self.cameras: list[Camera] = []
        self.name_mapping: dict[str, Camera] = {}

        self._reference_focus_position: dict[str, np.ndarray] = {}

        self._resolution: dict[str, tuple[int, int]] = {}
        self._camera_cfg: dict[str, dict] = {}
        self._has_axes: dict[str, bool] = {}

    _MIN_RESOLUTION = 600

    def set_camera(
        self,
        name,
        prim_path,
        resolution,
        position,
        orientation,
        reference_focus_translation,
        camera_cfg,
        world_pose=True,
        allow_world_axes=True,
    ):
        """Create and configure a new camera.

        Sets up a camera with the specified parameters and configuration.
        Supports both world and local coordinate systems for positioning.

        Args:
            name: Unique name identifier for the camera
            prim_path: USD primitive path for the camera
            axes: Axes defined by this camera
            resolution: Camera resolution as [width, height]
            position: Camera position as [x, y, z]
            orientation: Camera orientation as [w, x, y, z] quaternion
            camera_cfg: Dictionary of camera configuration options including:
                - focal_length: Camera focal length
                - focus_distance: Focus distance
                - clipping_range: Near/far clipping distances
                - f_stop: Lens aperture (f-stop value)
            world_pose: Whether position/orientation are in world coordinates
            allow_world_axes: Whether to allow the camera to provide a world axes

        Note:
            Automatically adds depth and semantic segmentation to camera output.
        """
        camera_args = {
            "prim_path": prim_path,
            "name": name,
            "resolution": resolution,
        }
        if world_pose:
            camera_args["position"] = position
        else:
            camera_args["translation"] = position

        camera = Camera(**camera_args)
        # set orientation separately for camera axes
        if world_pose:
            camera.set_world_pose(orientation=orientation, camera_axes="usd")
        else:
            camera.set_local_pose(orientation=orientation, camera_axes="usd")
        if "focal_length" in camera_cfg:
            camera.set_focal_length(camera_cfg["focal_length"])
        if "focus_distance" in camera_cfg:
            camera.set_focus_distance(camera_cfg["focus_distance"])
        if "clipping_range" in camera_cfg:
            camera.set_clipping_range(*camera_cfg["clipping_range"])
        if "f_stop" in camera_cfg:
            camera.set_lens_aperture(camera_cfg["f_stop"] * 100)
        camera.initialize()

        camera.add_distance_to_image_plane_to_frame()
        camera.add_semantic_segmentation_to_frame()
        self.cameras.append(camera)
        self.name_mapping[name] = camera
        focus_position = np.array(position) + np.array(reference_focus_translation)
        self._reference_focus_position[name] = focus_position

        self._resolution[name] = (int(resolution[0]), int(resolution[1]))
        self._camera_cfg[name] = (
            dict(camera_cfg) if isinstance(camera_cfg, dict) else {}
        )
        self._has_axes[name] = allow_world_axes

    def update_camera_pose(
        self,
        camera_name: str,
        delta_cam: np.ndarray,  # (3,) world translation
        delta_focus: np.ndarray,  # (3,) world translation
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute a new pose by translating camera and focus separately.

        The camera is then oriented to look at the updated focus point.
        Returns (pc_w, q_new_wxyz) with quaternion order (w, x, y, z).
        """
        cam = self.get_camera(camera_name)

        # current camera pos and stored reference focus
        p0_w = cam.get_world_pose()[0]
        t0_w = self._reference_focus_position[camera_name]

        # apply translations
        pc_w = p0_w + delta_cam
        pt_w = t0_w + delta_focus

        # compute forward (f), side (s), and up (u)
        v = pt_w - pc_w
        v_norm = np.linalg.norm(v)
        if v_norm < 1e-8:
            f = np.array([1.0, 0.0, 0.0])  # fallback forward
        else:
            f = v / v_norm

        u_nom = np.array([0.0, 0.0, 1.0])
        s = np.cross(u_nom, f)
        s_norm = np.linalg.norm(s)
        if s_norm < 1e-8:
            s = np.array([1.0, 0.0, 0.0])  # fallback side
        else:
            s /= s_norm
        u = np.cross(f, s)

        # camera basis: local x=forward, y=left, z=up
        R_wc = np.column_stack((f, s, u))
        q_new_wxyz = R.from_matrix(R_wc).as_quat(scalar_first=True)

        # set pose
        cam.set_world_pose(position=pc_w, orientation=q_new_wxyz, camera_axes="world")

        # persist updated focus
        self._reference_focus_position[camera_name] = pt_w

        return pc_w, q_new_wxyz

    def get_camera(self, name) -> Camera:
        """Get a camera by its name.

        Args:
            name: Name of the camera to retrieve

        Returns:
            Camera object with the specified name

        Raises:
            KeyError: If no camera with the given name exists
        """
        return self.name_mapping[name]

    def get_camera_by_idx(self, idx) -> Camera:
        """Get a camera by its index in the cameras list.

        Args:
            idx: Index of the camera to retrieve

        Returns:
            Camera object at the specified index

        Raises:
            IndexError: If index is out of range
        """
        return self.cameras[idx]

    @staticmethod
    def _downsample(img: np.ndarray) -> np.ndarray:
        """Downsample an RGBA image by 2x using OpenCV.

        Isaac Sim may provide RGBA float32 in [0,1] or uint8.
        """
        if img.ndim != 3:
            raise ValueError(f"Expected image with shape (H, W, C), got {img.shape}")

        h, w = img.shape[:2]
        new_size = (int(w * 0.5), int(h * 0.5))

        # Isaac Sim gives float32 [0,1] → convert to uint8 for OpenCV
        is_float = img.dtype == np.float32 and img.max() <= 1.0
        if is_float:
            img_proc = (img * 255).astype(np.uint8)
        else:
            img_proc = img

        # Resize with Lanczos
        img_down = cv2.resize(img_proc, new_size, interpolation=cv2.INTER_LANCZOS4)

        # Restore float if needed
        if is_float:
            img_down = img_down.astype(np.float32) / 255.0

        return img_down

    def get_observations(
        self,
        name: str | list[str] | None = None,
        depth: bool = True,
        seg: bool = False,
        parameter: bool = True,
    ):
        """Get observations from one or more cameras.

                Collects current frame data from specified cameras or all cameras.
                Supports RGB, depth, and semantic segmentation data.
        _backend_utils
                Args:
                    name: Camera name(s) to get observations from. Can be:
                        - None: Get observations from all cameras
                        - str: Get observations from single camera
                        - list[str]: Get observations from multiple cameras
                    depth: Whether to include depth data in observations
                    seg: Whether to include semantic segmentation in observations

                Returns:
                    Dictionary mapping camera names to their observation data.
                    Each camera's data includes at least "rgba", optionally "depth"
                    and "segmentation" based on parameters.
        """
        obs = {}
        if name is not None and isinstance(name, list):
            candidates = name
        else:
            candidates = self.cameras
        for cam_name in candidates:
            camera = self.name_mapping[cam_name]
            camera.get_current_frame()  # HACK: drop one frame
            raw_obs = camera.get_current_frame()
            obs[cam_name] = {"rgba": raw_obs["rgba"]}
            w, h = self._resolution[cam_name]
            obs[cam_name]["shape"] = {"row": h, "col": w}
            if depth:
                depth_img = raw_obs["distance_to_image_plane"]
                if depth_img.shape[:2] != (h, w):
                    if depth_img.shape[:2] == (w, h):
                        depth_img = depth_img.T
                    else:
                        raise RuntimeError("unexpected depth shape")
                obs[cam_name]["depth"] = depth_img
            if seg:
                obs[cam_name]["segmentation"] = raw_obs["semantic_segmentation"]
            if parameter:
                obs[cam_name]["intrinsic"] = self.get_intrinsics_matrix(cam_name)
                obs[cam_name]["extrinsic"] = self.get_extrinsics_matrix(cam_name)
        return obs

    def get_camera_axes(self, camera_name) -> tuple[np.ndarray, R] | None:
        """Return camera origin and orientation axes aligned to world up."""
        if not self._has_axes[camera_name]:
            return None

        camera_pos = self.get_camera(camera_name).get_world_pose()[0]
        focus_pos = self._reference_focus_position[camera_name]

        forward = focus_pos - camera_pos
        forward[2] = 0
        forward = forward / np.linalg.norm(forward)
        up = np.array([0, 0, 1])

        return camera_pos, axes_to_rotation(forward, up)

    def get_intrinsics_matrix(self, camera_name: str):
        """Get the intrinsic matrix K of a camera.

        Returns:
            K (3,3 float32): pixel intrinsics matrix
        """
        camera = self.get_camera(camera_name)
        K = camera.get_intrinsics_matrix()
        return K

    def get_extrinsics_matrix(self, camera_name: str):
        """Get the extrinsic transform matrix (world -> camera).

        Returns:
            T_wc (4,4 float32): homogeneous transform from world to camera
        """
        camera = self.get_camera(camera_name)
        position_world, quaternion_wxyz = camera.get_world_pose()  # (w,x,y,z)
        position_world = np.asarray(position_world, dtype=np.float32)

        rotation_world_to_camera = (
            R.from_quat(quaternion_wxyz, scalar_first=True)
            .as_matrix()
            .astype(np.float32)
        )

        # world->camera
        T_wc = np.eye(4, dtype=np.float32)
        T_wc[:3, :3] = rotation_world_to_camera.T
        T_wc[:3, 3] = -rotation_world_to_camera.T @ position_world
        return T_wc
