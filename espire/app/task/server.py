"""Serve task loading, observation publishing, and action execution over ZMQ."""

import json
import os
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np
import msgpack
from omegaconf import OmegaConf
import yaml
import zmq

from espire.app.task.env import InteractEnv
from espire.app.task.constraints import (
    normalize_place_constraints,
    normalize_place_pose_token,
)
from espire.app.task.semantic.parsing import TaskInstance
from espire.app.task.utils import (
    path_to_uid,
)
from espire.simulation.env.core.env import get_current_env
from espire.simulation.env.core.object import GroundableBox
from espire.utils.logger import get_logger
from espire.utils.path import (
    get_generated_config_path,
    get_project_data_path,
    prepare_scene_tmp,
)
from hydra import compose, initialize

try:
    import omni.kit.viewport.utility as vp
except ImportError:
    if "IGNORE_SIM_ERROR" not in os.environ:
        raise


class EnvServer:
    """ZMQ-based server that manages newtemplate tasks and robot interaction."""

    DEFAULT_PULL = "tcp://127.0.0.1:6001"
    DEFAULT_PUB = "tcp://127.0.0.1:6000"
    TASK_ROOT = os.getenv("ESPIRE_TASK_ROOT", "tasks")
    SCENE_ROOT = os.getenv("ESPIRE_SCENE_ROOT", "scenes")
    LOGGER = get_logger(__qualname__)

    _TMP_SCENE_PATH = "tmp_task_scene.yaml"
    _PLANNER_PORT = 23458

    _white_list_path = "white_list.json"

    env: InteractEnv | None

    MAX_LOG_VALUE_LEN = 30
    _DEFAULT_ROTATION_REQUIRE = "none"

    @staticmethod
    def _normalize_place_task_data(task_data: dict) -> bool:
        """Normalize place constraints in loaded task data; return True if changed."""
        if task_data.get("action_key") != "place":
            return False
        modified = False

        manip_info = task_data.get("manipulation_info") or {}
        constraints = manip_info.get("action_constraints")
        angle = None
        if isinstance(constraints, str):
            constraints = [constraints]
            modified = True
        if isinstance(constraints, list):
            new_constraints, angle = normalize_place_constraints(constraints)
            if new_constraints != constraints:
                constraints = new_constraints
                modified = True
            manip_info["action_constraints"] = constraints
            task_data["manipulation_info"] = manip_info

        goal_exprs = task_data.get("goal_exprs") or []
        if isinstance(goal_exprs, list) and goal_exprs:
            new_goal_exprs = []
            for expr in goal_exprs:
                if not isinstance(expr, (list, tuple)) or len(expr) != 2:
                    new_goal_exprs.append(expr)
                    continue
                pred, args = expr
                if isinstance(args, list):
                    new_args = []
                    for a in args:
                        if isinstance(a, str):
                            a, angle = normalize_place_pose_token(a, angle=angle)
                        new_args.append(a)
                    if new_args != args:
                        modified = True
                    new_goal_exprs.append([pred, new_args])
                else:
                    new_goal_exprs.append(expr)
            if new_goal_exprs != goal_exprs:
                task_data["goal_exprs"] = new_goal_exprs
                modified = True

        sentence = task_data.get("sentence")
        if angle is not None and isinstance(sentence, str) and "<1>" in sentence:
            task_data["sentence"] = sentence.replace("<1>", f"{angle:.1f}")
            modified = True

        return modified

    @staticmethod
    def _safe_preview(obj, depth=0, max_depth=2, max_items=5):
        """Return a compact log-safe preview of a nested object."""
        try:
            if depth > max_depth:
                return "<...>"

            if isinstance(obj, (np.ndarray, bytes)):
                shape = getattr(obj, "shape", None)
                length = len(obj) if hasattr(obj, "__len__") else "?"
                return f"<{type(obj).__name__} shape={shape} len={length}>"

            if isinstance(obj, dict):
                preview = {}
                for i, (k, v) in enumerate(obj.items()):
                    if i >= max_items:
                        preview["..."] = f"<{len(obj) - max_items} more>"
                        break
                    preview[k] = EnvServer._safe_preview(
                        v, depth + 1, max_depth, max_items
                    )
                return preview

            if isinstance(obj, (list, tuple, set)):
                items = list(obj)
                preview = [
                    EnvServer._safe_preview(v, depth + 1, max_depth, max_items)
                    for v in items[:max_items]
                ]
                if len(items) > max_items:
                    preview.append(f"<{len(items) - max_items} more>")
                return preview

            s = str(obj)
            if len(s) > EnvServer.MAX_LOG_VALUE_LEN:
                s = s[: EnvServer.MAX_LOG_VALUE_LEN] + "..."
            return s

        except Exception as e:
            return f"<unprintable: {e}>"

    def __init__(
        self,
        pull_addr: str = DEFAULT_PULL,
        pub_addr: str = DEFAULT_PUB,
        poll_ms: int = 50,
    ):
        """Bind PUB/PULL sockets and initialize session/task bookkeeping."""
        self.ctx = zmq.Context.instance()
        self.pull = self.ctx.socket(zmq.PULL)
        self.pull.bind(pull_addr)
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.bind(pub_addr)
        self.poller = zmq.Poller()
        self.poller.register(self.pull, zmq.POLLIN)
        self.poll_ms = poll_ms

        self._current_session: str | None = None
        self._current_task_conf: dict | None = None
        self.env = None
        self._last_obs: dict[str, Any] = {"world": None, "ego": None}

        self.LOGGER.info(
            "EnvServer listening PULL %s PUB %s", pull_addr, pub_addr
        )

        self.task_list, self.task_map = self._set_task_list()

        viewport = vp.get_active_viewport_window()
        viewport.camera_path = "/World/FixedCameras/world_view"


    def _load_white_list(self):
        """Load a whitelist of task uids if configured; otherwise return empty list."""
        root = self._data_subpath(self.TASK_ROOT)
        white_list_path = root / self._white_list_path
        if not white_list_path.exists():
            return []
        with open(white_list_path, "r") as f:
            data = json.load(f)

        uid_list = []
        for key, uid_group in data.items():
            uid_list.extend(uid_group)

        return uid_list

    def _set_task_list(self):
        """Load tasks as a flat list and build uid->task_data map."""
        root = self._data_subpath(self.TASK_ROOT)
        task_map: dict[str, dict] = {}
        tasks: list[dict] = []

        white_list = self._load_white_list()

        # --------------------------------------------------------------
        # 1. Traverse all yaml files under the configured task root.
        # --------------------------------------------------------------
        for task_file in root.rglob("*.yaml"):
            with open(task_file, "r") as f:
                task_data = yaml.safe_load(f)

            # --- ensure uid exists ---
            if "uid" not in task_data or not task_data["uid"]:
                uid = path_to_uid(task_file)
                task_data["uid"] = uid

                # write back immediately
                with open(task_file, "w") as f:
                    yaml.safe_dump(task_data, f, sort_keys=False, allow_unicode=True)

                self.LOGGER.info("Updated UID: %s -> %s", task_file.name, uid)
            else:
                uid = task_data["uid"]

            # --- normalize place constraints if needed ---
            normalized = self._normalize_place_task_data(task_data)
            if normalized:
                with open(task_file, "w") as f:
                    yaml.safe_dump(task_data, f, sort_keys=False, allow_unicode=True)

            if len(white_list) > 0 and uid not in white_list:
                self.LOGGER.debug(
                    "Skipping task %s not in while list", uid
                )
                continue

            template_id = str(task_data.get("template_id", "unknown"))
            rel_dir = str(
                task_file.parent.relative_to(root)
            )  # e.g. pick/atomic/attribute-orientation-book
            action = task_data.get("action_key")
            if action == "pick":
                meta_condition = "candidate_pick_conditions"
            elif action == "place":
                meta_condition = "candidate_place_conditions"
            else:
                self.LOGGER.error(
                    "Unsupported action type: %s, skipping task %s", action, uid
                )
                continue

            constraints = task_data["manipulation_info"]["action_constraints"]
            if isinstance(constraints, str):
                constraints = [constraints]

            info = {
                "id": uid,
                "action": task_data.get("action_key"),
                "instruction": task_data.get("sentence"),
                "scene": task_data.get("scene"),
                "category": rel_dir,
                "template_key": template_id,
                "meta": {meta_condition: constraints},
            }

            task_map[uid] = task_data
            tasks.append(info)

        tasks.sort(
            key=lambda t: (
                str(t.get("category", "")),
                str(t.get("template_key", "")),
                str(t.get("id", "")),
            )
        )

        return {"tasks": tasks}, task_map

    def _get_task_list(self):
        """Refresh the in-memory task catalog and return it."""
        # Always refershing now.
        self.task_list, self.task_map = self._set_task_list()
        return self.task_list

    @staticmethod
    def _data_subpath(path: str | Path) -> Path:
        path = Path(path)
        if path.is_absolute():
            return path
        return get_project_data_path() / path

    def _resolve_scene_yaml_path(self, scene_ref: str) -> Path:
        """Resolve scene yaml path with fallback roots for compatibility."""
        candidates: list[Path] = []
        seen_roots: set[str] = set()

        for root_name in (self.SCENE_ROOT, "scenes", "passed_scenes"):
            root_name = str(root_name).strip()
            if not root_name or root_name in seen_roots:
                continue
            seen_roots.add(root_name)
            candidate = self._data_subpath(root_name) / scene_ref
            candidates.append(candidate)
            if candidate.exists():
                return candidate

        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"scene not found: {scene_ref}; searched: {searched}")

    def load_scene(self, scene_ref: str) -> tuple[InteractEnv, str]:
        """Load a scene YAML by reference and return (env, config_name)."""
        config_path = get_generated_config_path().as_posix()
        tmp_path = self._TMP_SCENE_PATH
        scene_yaml_path = self._resolve_scene_yaml_path(scene_ref)
        config_name = prepare_scene_tmp(scene_yaml_path.as_posix(), tmp_path)
        tmp_name = os.path.splitext(config_name)[0]

        config_rel_path = os.path.relpath(config_path, start=Path(__file__).parent)
        with initialize(config_path=config_rel_path, version_base=None):
            cfg = compose(config_name=tmp_name)
        cfg = OmegaConf.to_container(cfg)
        assert isinstance(cfg, dict)

        full_cfg = cfg | self.task.scene_init_info
        self.LOGGER.debug(
            "Loaded scene config for %s with keys=%s",
            scene_ref,
            sorted(full_cfg.keys()),
        )

        env = InteractEnv(full_cfg, planner_port=self._PLANNER_PORT)
        return env, config_name

    def _create_session(self, sid: str, task_id: str, parameters: dict):
        """
        Create a new session with the given task.

        Args:
            sid: unique identifier for the session
            task_id: unique identifier for the task

        Sets the current session and task, loads the scene, and pre-setup the environment.
        """
        self._current_session = sid
        self._current_task_conf = self.task_map[task_id]
        task_data = self._current_task_conf.copy()
        self.task = TaskInstance.from_dict(task_data)
        scene_path = self._current_task_conf["scene"]
        self.env, _ = self.load_scene(scene_path)
        meta = self.env.setup(self._current_task_conf, self.task, parameters)

        return meta

    @staticmethod
    def _extract_request_uid(req: dict | None) -> Any:
        if not isinstance(req, dict):
            return "-1"
        return req.get("uid", "-1")

    @staticmethod
    def _extract_request_type(req: dict | None) -> Any:
        if not isinstance(req, dict):
            return None
        return req.get("type")

    @staticmethod
    def _extract_request_content(req: dict | None) -> dict:
        if not isinstance(req, dict):
            return {}
        content = req.get("content")
        if isinstance(content, dict):
            return content
        return {}

    def _get_req_value(self, req: dict | None, key: str, default: Any = None) -> Any:
        content = self._extract_request_content(req)
        return content.get(key, default)

    def _get_session_id(self, req: dict | None) -> Any:
        return self._get_req_value(req, "sid")

    def _get_task_id(self, req: dict | None) -> Any:
        return self._get_req_value(req, "task_id")

    def _normalize_rotation_setting(
        self, rotation: Any
    ) -> tuple[list[str], str | list[str]]:
        """Validate rotation list in request and convert to env rotation_require."""
        if rotation is None:
            return [], self._DEFAULT_ROTATION_REQUIRE
        if not isinstance(rotation, list):
            raise ValueError("rotation must be a list")
        if len(rotation) == 0:
            # Empty list means no manual rotation requirement.
            return [], self._DEFAULT_ROTATION_REQUIRE
        normalized: list[str] = []
        valid_axes = ("pitch", "yaw", "roll")

        # 3-slot format: strict [pitch, yaw, roll] order, each slot can be axis or null.
        if len(rotation) == 3:
            for idx, item in enumerate(rotation):
                expected_axis = valid_axes[idx]
                if item is None:
                    continue
                if not isinstance(item, str):
                    raise ValueError("rotation entries must be strings or null")
                if item != expected_axis:
                    raise ValueError(
                        "rotation 3-slot format must strictly match "
                        "[pitch, yaw, roll] with optional null entries"
                    )
                normalized.append(item)
            if len(normalized) == 0:
                return [], self._DEFAULT_ROTATION_REQUIRE
            return normalized, normalized

        for item in rotation:
            if not isinstance(item, str):
                raise ValueError("rotation entries must be strings")
            if item not in valid_axes:
                raise ValueError(f"Unsupported rotation type in list: {item}")
            normalized.append(item)
        return normalized, normalized

    def _build_move_post_state(self) -> dict:
        return {
            "env_state": self._build_env_state(),
            "execution": self._build_execution_state(),
        }

    def _build_start_state(self) -> dict:
        return {"env_state": self._build_env_state()}

    def _build_localization_state(self) -> dict:
        goal = None
        if self.env is not None:
            target = self.env._goal_target
            if target is not None:
                goal = target.get_name()
        if isinstance(self._grounding_result, dict) and "goal" in self._grounding_result:
            goal = self._grounding_result.get("goal")
        state = {
            "goal": goal,
            "ever_succeeded": bool(self._localization_succeeded_once),
        }

        details = {}
        if isinstance(self._grounding_result, dict):
            if "distance_pixel" in self._grounding_result:
                details["click_distance_px"] = self._grounding_result.get("distance_pixel")
            if "actual_label" in self._grounding_result:
                details["clicked_label"] = self._grounding_result.get("actual_label")
            if "filtered_hit" in self._grounding_result:
                details["hit_filtered_target"] = self._grounding_result.get("filtered_hit")
            if "nearest_target" in self._grounding_result:
                details["nearest_candidate_id"] = self._grounding_result.get(
                    "nearest_target"
                )
        if details:
            state["details"] = details
        return state

    def _build_execution_state(self) -> dict:
        state: dict[str, Any] = {}
        if isinstance(self._execution_result, dict) and self._execution_result:
            state.update(self._execution_result)
        if "details" not in state:
            state["details"] = self._build_execution_details()
        return state

    def _build_execution_details(self) -> dict:
        if self.env is None:
            return {"info": "No active task"}
        try:
            details = self.env.estimate()
            if isinstance(details, dict):
                return details
            return {"info": "Invalid estimate payload type"}
        except Exception as e:
            self.LOGGER.error("Failed to build execution details: %s", e)
            return {"info": str(e)}

    def _build_env_state(self) -> dict:
        if self.env is None:
            return {}
        return self.env.get_world_info()

    def _response(
        self,
        req: dict | None,
        code: int,
        info: str,
        content: dict | None = None,
    ) -> dict:
        payload = content if isinstance(content, dict) else {}
        return {
            "uid": str(self._extract_request_uid(req)),
            "response": {
                "code": int(code),
                "info": info,
                "content": payload,
            },
        }

    def _ok(self, req: dict | None, content: dict | None = None) -> dict:
        return self._response(req=req, code=200, info="OK", content=content)

    def _error(
        self, req: dict | None, code: int, info: str, content: dict | None = None
    ) -> dict:
        return self._response(req=req, code=code, info=info, content=content)

    def _validate_session(self, req: dict) -> tuple[bool, int, str]:
        """Enforce sid and command ordering rules."""
        req_type = self._extract_request_type(req)
        if req_type == "GET_TASK_LIST":
            return True, 200, ""
        session_id = self._get_session_id(req)
        if not session_id:
            return False, 400, "sid is required"
        if req_type == "SET_TASK":
            return True, 200, ""
        if session_id != self._current_session:
            return False, 409, "sid does not match active session"
        return True, 200, ""

    def handle_debug(self, req: dict) -> dict:
        """Loop stepping the world; used only for debugging."""
        while True:
            self.env.world.step()

    def serve(self):
        """Run the main ZMQ serving loop."""
        self.LOGGER.info("[EnvServer] Started serving loop")
        try:
            while True:
                socks = dict(self.poller.poll(self.poll_ms))
                if self.pull in socks and socks[self.pull] == zmq.POLLIN:
                    raw = self.pull.recv()
                    t0 = time.time()
                    try:
                        req = self._unpack_msg(raw)
                        prefix = f"[REQ {self._extract_request_uid(req)}]"
                        self.LOGGER.info(
                            "%s Received type=%s, session=%s",
                            prefix,
                            self._extract_request_type(req),
                            self._get_session_id(req),
                        )
                        self.LOGGER.info(
                            "%s Full request preview: %s",
                            prefix,
                            self._safe_preview(req),
                        )
                    except Exception:
                        self.LOGGER.exception("[EnvServer] Cannot unpack incoming msg")
                        self._publish(self._error(None, 400, "invalid msgpack"))
                        continue

                    if not isinstance(req, dict):
                        self._publish(self._error(None, 400, "request must be an object"))
                        continue
                    if "content" in req and not isinstance(req.get("content"), dict):
                        self._publish(self._error(req, 400, "content must be an object"))
                        continue

                    cmd = self._extract_request_type(req)
                    if not cmd:
                        self._publish(self._error(req, 400, "missing type"))
                        continue

                    valid, err_code, err_info = self._validate_session(req)
                    if not valid:
                        self.LOGGER.warning("[INVALID] session mismatch %s", err_info)
                        self._publish(self._error(req, err_code, err_info))
                        continue

                    try:
                        handler = {
                            "GET_TASK_LIST": self.handle_get_task_list,
                            "SET_TASK": self.handle_set_task,
                            "GET_OBSERVATION": self.handle_get_observation,
                            "LOCALIZE": self.handle_localize,
                            "SKIP_LOCALIZATION": self.handle_skip_localization,
                            "MOVE": self.handle_move,
                            "END_TASK": self.handle_end_task,
                            "DEBUG": self.handle_debug,
                        }.get(cmd, None)

                        if handler is None:
                            out = self._error(req, 404, f"unknown type {cmd}")
                            self.LOGGER.warning(
                                "%s Unknown type: %s", prefix, cmd
                            )
                        else:
                            self.LOGGER.info(
                                "%s Executing handler %s",
                                prefix,
                                handler.__name__,
                            )
                            out = handler(req)

                    except Exception as e:
                        tb = traceback.format_exc()
                        self.LOGGER.error(
                            "%s Handler error: %s", prefix, e
                        )
                        self.LOGGER.error(tb)
                        info = str(e).strip()
                        if info:
                            info = f"{type(e).__name__}: {info}"
                        else:
                            info = type(e).__name__
                        out = self._error(req, 500, info, {"traceback": tb})

                    # --- publish response ---
                    elapsed = time.time() - t0
                    self.LOGGER.info(
                        "%s Done cmd=%s success=%s elapsed=%.3fs",
                        prefix,
                        cmd,
                        out.get("response", {}).get("code") == 200,
                        elapsed,
                    )
                    self.LOGGER.info(
                        "%s Response preview: %s",
                        prefix,
                        self._safe_preview(out),
                    )
                    self._publish(out)
                else:
                    env = get_current_env()
                    if env is not None:
                        env.world.step()
        except KeyboardInterrupt:
            self.LOGGER.info("EnvServer interrupted, shutting down")
        finally:
            try:
                self.pull.close()
                self.pub.close()
                self.ctx.term()
            except Exception:
                pass

    @staticmethod
    def find_unserializable(obj, path="root"):
        """Recursively find which key/value cannot be serialized by msgpack."""
        # --- case 1: simple type, safe ---
        if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
            return None

        # --- case 2: numpy type ---
        if isinstance(obj, np.ndarray):
            return path + f" -> numpy.ndarray shape={obj.shape} dtype={obj.dtype}"

        # --- case 3: dict ---
        if isinstance(obj, dict):
            for k, v in obj.items():
                bad = EnvServer.find_unserializable(v, f"{path}.{k}")
                if bad:
                    return bad
            return None

        # --- case 4: list/tuple ---
        if isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                bad = EnvServer.find_unserializable(v, f"{path}[{i}]")
                if bad:
                    return bad
            return None

        # --- fallback: unknown type ---
        return path + f" -> unsupported type {type(obj)}"

    @staticmethod
    def _pack_msg(msg: dict[str, Any]):
        """Pack a response dict into msgpack bytes."""
        return msgpack.packb(msg, use_bin_type=True)

    @staticmethod
    def _unpack_msg(msg: bytes) -> dict[str, Any]:
        """Unpack a msgpack payload while warning on extra trailing objects."""
        unpacker = msgpack.Unpacker(raw=False)
        unpacker.feed(msg)
        first = next(unpacker)
        rest = list(unpacker)
        if rest:
            EnvServer.LOGGER.warning(
                "[ZMQ] Extra %d msgpack objects detected; ignoring", len(rest)
            )
        return first

    def _publish(self, d: dict):
        """Publish safely with preview log."""
        try:
            packed = self._pack_msg(d)
            self.LOGGER.info("[PUBLISH] %s", self._safe_preview(d))
            self.pub.send(packed)
        except Exception:
            self.LOGGER.exception("Failed to publish message")

    # Placeholder handlers below
    def handle_get_task_list(self, req: dict) -> dict:
        """Return grouped task metadata for UI selection."""
        return self._ok(req, self._get_task_list())

    def handle_set_task(self, req: dict) -> dict:
        """Create a new session for the chosen task."""
        self._task_ended = False
        self._grounding_result = {}
        self._localization_succeeded_once = False
        self._execution_result = {}
        sid = self._get_session_id(req)
        task_id = self._get_task_id(req)
        if not sid:
            return self._error(req, 400, "sid is required")
        if not task_id:
            return self._error(req, 400, "task_id is required")

        try:
            _, rotation_require = self._normalize_rotation_setting(
                self._get_req_value(req, "rotation", [])
            )
        except ValueError as e:
            return self._error(req, 400, str(e))

        params = {"rotation_require": rotation_require}
        try:
            self._create_session(sid, task_id, params)
            resp = self._ok(req, {"start_state": self._build_start_state()})
        except KeyError:
            resp = self._error(req, 404, f"task_id not found: {task_id}")
        except Exception as e:
            tb = traceback.format_exc()
            self.LOGGER.error(tb)
            info = str(e).strip()
            if info:
                info = f"{type(e).__name__}: {info}"
            else:
                info = type(e).__name__
            resp = self._error(req, 500, info, {"traceback": tb})
        return resp

    def handle_get_observation(self, req: dict) -> dict:
        """Fetch a rendered observation for grounding or execution."""
        view = self._get_req_value(req, "view")
        if view not in ("world", "ego"):
            return self._error(req, 400, f"Unknown view {view}")
        highlight_goal = self._get_req_value(req, "highlight_goal", False)
        if not isinstance(highlight_goal, bool):
            return self._error(req, 400, "highlight_goal must be bool")
        if highlight_goal:
            if not self.env.is_grounded():
                return self._error(req, 409, "Task is not grounded yet")
            obs = self.env.get_execution_obs(cam_name=view)
            # HACK
            obs.pop("segmentation", None)
        else:
            obs = self.env.get_grounding_obs(cam_name=view)
            # HACK
            obs.pop("segmentation", None)
        if "mask_color" in obs:
            obs["bbox_color"] = obs.pop("mask_color")

        self._last_obs[view] = self._extract_request_uid(req)
        self.LOGGER.info(
            "[observation] view=%s request_uid=%s highlight_goal=%s",
            view,
            self._extract_request_uid(req),
            highlight_goal,
        )

        return self._ok(req, obs)

    _task_ended = False
    _grounding_result = {}
    _localization_succeeded_once = False
    _execution_result = {}
    _execution_failed_times = 0
    _execution_stop_times = 0

    def handle_localize(self, req: dict) -> dict:
        """Handle localization by clicking a point in the world observation."""
        point = self._get_req_value(req, "point")
        if not isinstance(point, dict):
            return self._error(req, 400, "point is required")
        row = point.get("row")
        if not isinstance(row, int):
            return self._error(req, 400, "point.row must be int")
        col = point.get("col")
        if not isinstance(col, int):
            return self._error(req, 400, "point.col must be int")

        reference_uid = self._get_req_value(req, "reference_uid")
        if reference_uid is None:
            return self._error(req, 400, "reference_uid is required")
        if reference_uid != self._last_obs["world"]:
            return self._error(
                req, 409, f"Not the latest world observation uid: {reference_uid}"
            )

        is_inside, target, distance_pixel, _, actual_label = self.env.check_grounding(
            row, col
        )
        filtered_out = self.env.get_filtered_out_candidates()
        filtered_hit = actual_label in filtered_out if actual_label else False
        if filtered_hit:
            is_inside = False

        nearest_target = target.get_name() if isinstance(target, GroundableBox) else None
        goal = None
        if is_inside and isinstance(target, GroundableBox):
            self.env.build_target(target)
            goal = target.get_name()
        goal_met = goal is not None
        if goal_met:
            self._localization_succeeded_once = True

        self._grounding_result = {
            "goal": goal,
            "goal_met": goal_met,
            "distance_pixel": distance_pixel,
            "actual_label": actual_label,
            "filtered_hit": filtered_hit,
            "nearest_target": nearest_target,
        }
        info = "OK" if goal is not None else "Localization failed"
        return self._response(
            req,
            200,
            info,
            {
                "goal_met": goal_met,
                "post_state": {"localization": self._build_localization_state()},
            },
        )

    def handle_skip_localization(self, req: dict) -> dict:
        """Skip manual localization and select a goal automatically or by preferred id."""
        goal = self._get_req_value(req, "goal")
        if goal is not None and not isinstance(goal, str):
            return self._error(req, 400, "goal must be a string or null")

        selected_goal = self.env.skip_grounding(preferred_label=goal)
        self._grounding_result = {"goal": selected_goal}
        return self._response(
            req,
            200,
            "OK",
            {"post_state": {"localization": self._build_localization_state()}},
        )

    def handle_move(self, req: dict) -> dict:
        """Plan and execute a move toward a 2D point from a referenced observation."""
        if self._task_ended:
            goal_met = bool(
                self._execution_result.get("reach_goal_area")
                if isinstance(self._execution_result, dict)
                and "reach_goal_area" in self._execution_result
                else self.env.check_pose()
            )
            return self._ok(
                req,
                {
                    "status": "success" if goal_met else "refocus",
                    "goal_met": goal_met,
                    "post_state": self._build_move_post_state(),
                },
            )

        reference_uid = self._get_req_value(req, "reference_uid")
        if reference_uid is None:
            return self._error(req, 400, "reference_uid is required")
        if reference_uid == self._last_obs["world"]:
            camera_name = self.env.get_world_view_name()
            view_name = "world"
        elif reference_uid == self._last_obs["ego"]:
            camera_name = self.env.get_ego_view_name()
            view_name = "ego"
        else:
            goal_met = bool(self.env.check_pose())
            return self._response(
                req,
                200,
                f"Not the latest observation uid: {reference_uid}",
                {
                    "status": "refocus",
                    "goal_met": goal_met,
                    "post_state": self._build_move_post_state(),
                },
            )
        self.LOGGER.info(
            "[move] view=%s reference_uid=%s",
            view_name,
            reference_uid,
        )

        point = self._get_req_value(req, "point")
        if not isinstance(point, dict):
            return self._error(req, 400, "point is required")
        row = point.get("row")
        if not isinstance(row, int):
            return self._error(req, 400, "point.row must be int")
        col = point.get("col")
        if not isinstance(col, int):
            return self._error(req, 400, "point.col must be int")

        raw_rotation_delta = self._get_req_value(req, "rotation_delta")
        try:
            moved, retreated, fail_info = self.env.to_next_pose_pixel(
                camera_name=camera_name,
                pixel_r=row,
                pixel_c=col,
                rot_delta=raw_rotation_delta,
                auto_target=False,
            )
        except ValueError as e:
            return self._error(req, 400, str(e))

        goal_met = bool(self.env.check_pose())
        if goal_met and not self._task_ended:
            self._end_task()

        if retreated:
            move_status = "retreat"
        elif moved:
            move_status = "success"
        else:
            move_status = "refocus"

        info = fail_info if fail_info is not None else "OK"
        return self._response(
            req,
            200,
            info,
            {
                "status": move_status,
                "goal_met": goal_met,
                "post_state": self._build_move_post_state(),
            },
        )

    def _end_task(self):
        """Finalize execution evaluation and cache the outcome."""
        if self._task_ended and isinstance(self._execution_result, dict) and self._execution_result:
            return

        is_place_pose_task = bool(
            self.env is not None
            and hasattr(self.env, "is_place_pose_task")
            and self.env.is_place_pose_task()
        )
        try:
            reach_goal_area = bool(self.env.check_pose())
        except Exception as e:
            self.LOGGER.warning("check_pose failed during end_task: %s", e)
            reach_goal_area = False
        reach_goal_area_without_pose = reach_goal_area
        if is_place_pose_task and (not reach_goal_area):
            try:
                reach_goal_area_without_pose = bool(self.env.check_pose(require_pose=False))
            except Exception as e:
                self.LOGGER.warning(
                    "check_pose(require_pose=False) failed during end_task: %s", e
                )
                reach_goal_area_without_pose = False
        try:
            if reach_goal_area:
                if is_place_pose_task:
                    executed = self.env.try_to_finish_task(require_pose=True)
                else:
                    executed = self.env.try_to_finish_task()
            elif is_place_pose_task and reach_goal_area_without_pose:
                executed = self.env.try_to_finish_task(require_pose=False)
            else:
                executed = False
        except Exception as e:
            self.LOGGER.error("Excute task failed: %s", e)
            executed = False

        try:
            finish_goal = all(p() for p in self.task.goal_preds)
        except Exception as e:
            self.LOGGER.error("Check goal failed: %s", e)
            finish_goal = False

        self._execution_result = {
            "reach_goal_area": reach_goal_area,
            "reach_goal_area_without_pose": reach_goal_area_without_pose,
            "finish_action_executed": executed,
            "finish_goal": finish_goal,
            "details": self._build_execution_details(),
        }
        self._task_ended = True

    def handle_end_task(self, req: dict) -> dict:
        """Return final evaluation summary once execution is done."""
        if self.env is None:
            return self._error(req, 409, "No active task")
        self._end_task()
        localization_state = self._build_localization_state()
        result = self._ok(
            req,
            {
                "post_state": {
                    "localization": localization_state,
                    "env_state": self._build_env_state(),
                    "execution": self._build_execution_state(),
                }
            },
        )
        return result


if __name__ == "__main__":
    server = EnvServer()
    server.serve()
