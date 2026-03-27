"""Task template parsing, symbol registration, and graph instantiation."""

from __future__ import annotations

import ast
import copy
import importlib
import inspect
import itertools
import os
import pkgutil
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TypeVar

import yaml

from espire.app.task.constraints import (
    normalize_place_constraints,
    normalize_place_pose_token,
)
from espire.app.task.utils import apply_split_state
from espire.app.task.utils import build_task_uid, path_to_uid
from espire.simulation.env.study_room import StudyRoomEnv
from espire.utils.logger import get_logger

LOGGER = get_logger(__name__)


def sym_filter(name: str | None = None) -> Callable[[Callable], Callable]:
    """Create a decorator that registers a symbolic filter.

    Args:
        name: Optional registry name override.

    Returns:
        Decorator that registers the wrapped filter callable.
    """
    def _wrap(fn: Callable) -> Callable:
        """Register filter under explicit or function name."""
        reg_name = name or fn.__name__
        return SymbolTable.register_filter(reg_name, fn)

    return _wrap


T = TypeVar("T", bound=type)


def sym_predicate(name: str | None = None) -> Callable[[T], T]:
    """Create a decorator that registers a predicate class.

    Args:
        name: Optional registry name override.

    Returns:
        Decorator that registers the wrapped predicate class.
    """
    def _wrap(cls: T) -> T:
        """Register predicate under explicit or class name."""
        reg_name = name or cls.__name__
        SymbolTable.register_predicate(reg_name, cls)
        return cls

    return _wrap


def sym_param(key: str | None = None) -> Callable[[Callable], Callable]:
    """Create a decorator that registers a parameter resolver.

    Args:
        key: Optional resolver key override.

    Returns:
        Decorator that registers the wrapped resolver callable.
    """
    def _wrap(fn: Callable) -> Callable:
        """Register resolver under explicit or function name."""
        reg_key = key or fn.__name__
        return SymbolTable.register_param(reg_key, fn)

    return _wrap


def sym_fallback(fn: Callable) -> Callable:
    """Register the default parameter resolver fallback.

    Args:
        fn: Fallback resolver callable.

    Returns:
        Registered fallback resolver callable.
    """
    return SymbolTable.register_fallback(fn)


class SymbolTable:
    """Lightweight per-task symbol context."""

    FILTERS: dict[str, Callable] = {}
    PREDICATES: dict[str, Callable] = {}
    PARAM_RESOLVERS: dict[str, Callable] = {}
    FALLBACK: Callable | None = None

    VAR_PATTERN = re.compile(r"var_(\d+)")
    # Allow tokens like <rank_most_y+> / <rank_shelf_z-> in addition to alphanumerics.
    DYN_KEY_PATTERN = re.compile(r"^\s*<\s*([A-Za-z_][A-Za-z0-9_+\-]*)\s*>\s*$")
    PLACEHOLDER_PATTERN = re.compile(r"<(\d+)>")
    _initialized = False

    def __init__(
        self,
        const_map: dict[str, list[str]] | None = None,
        *,
        is_generation: bool = False,
    ) -> None:
        """Initialize registry and storage for variables/params/constants."""
        if not SymbolTable._initialized:
            SymbolTable._init_symbol_registry()
            SymbolTable._initialized = True

        self.variables: list[Any] = []
        self.param_keys: dict[str, str] = {}
        self._env_cache: dict[str, Any] = {}
        self.constant_map: dict[str, list[str]] = const_map or {}
        self.is_generation: bool = is_generation

    @classmethod
    def register_filter(cls, name: str, fn: Callable) -> Callable:
        """Register a callable as filter under name and camel-case alias."""
        cls.FILTERS[name] = fn
        alt_name = cls._auto_name(fn)
        if alt_name != name:
            cls.FILTERS[alt_name] = fn
        return fn

    @classmethod
    def register_predicate(cls, name: str, fn: Callable) -> Callable:
        """Register a predicate class under name and camel-case alias."""
        cls.PREDICATES[name] = fn
        alt_name = cls._auto_name(fn)
        if alt_name != name:
            cls.PREDICATES[alt_name] = fn
        return fn

    @classmethod
    def register_param(cls, key: str, fn: Callable) -> Callable:
        """Register a parameter resolver under key and camel-case alias."""
        cls.PARAM_RESOLVERS[key] = fn
        alt_key = cls._auto_name(fn)
        if alt_key != key:
            cls.PARAM_RESOLVERS[alt_key] = fn
        return fn

    @classmethod
    def register_fallback(cls, fn: Callable) -> Callable:
        """Set the fallback resolver used when no token-specific resolver exists."""
        cls.FALLBACK = fn
        return fn

    @staticmethod
    def _auto_name(func: Callable) -> str:
        """Generate CamelCase alias from snake_case function name."""
        parts = func.__name__.split("_")
        return "".join(p.capitalize() for p in parts)

    @staticmethod
    def _init_symbol_registry() -> None:
        """Eagerly import sibling modules to populate registry once."""
        pkg = __package__
        pkg_path = os.path.dirname(__file__)
        for _, modname, _ in pkgutil.iter_modules([pkg_path]):
            if modname == os.path.splitext(os.path.basename(__file__))[0]:
                continue
            importlib.import_module(f"{pkg}.{modname}")
        LOGGER.info(
            "Symbol registry initialized with %d filters, %d predicates, %d resolvers.",
            len(SymbolTable.FILTERS),
            len(SymbolTable.PREDICATES),
            len(SymbolTable.PARAM_RESOLVERS),
        )

    def clone(self) -> SymbolTable:
        """Shallow-clone symbol table state for branching."""
        st = SymbolTable(const_map=self.constant_map, is_generation=self.is_generation)
        st.variables = list(self.variables)
        st.param_keys = copy.deepcopy(self.param_keys)
        return st

    def clear(self) -> None:
        """Reset variables, bound params, and cached env state."""
        self.variables.clear()
        self.param_keys.clear()
        self._env_cache.clear()

    def bind_param(self, pid: str, key: str) -> None:
        """Bind a param placeholder id to a resolved key string."""
        self.param_keys[pid] = key

    def get_symbol(self, name: str) -> Any:
        """Resolve variable names (var_i) and bound params to concrete values."""
        if name in self.param_keys:
            return self.param_keys[name]
        match = self.VAR_PATTERN.fullmatch(name)
        if match:
            idx = int(match.group(1))
            return self.variables[idx] if 0 <= idx < len(self.variables) else name
        return name

    def resolve_args(self, args: list[str]) -> list[Any]:
        """Resolve a list of token strings using current symbol bindings."""
        return [self.get_symbol(a) for a in args]

    def resolve_param(
        self,
        node: ParamNode,
        layer: GraphLayer,
        hypo: Hypo,
        env: StudyRoomEnv,
    ) -> ParamNode | None:
        """Resolve dynamic param; resolver must return ParamNode or None.

        Flow:
          1) Match <token> in node.key.
          2) Look up resolver/fallback/constant map.
          3) Execute resolver with full context (node, layer, hypo, env).
          4) On None, log and abort this branch; otherwise return new ParamNode.
        """
        match = self.DYN_KEY_PATTERN.match(node.key)
        if not match:
            return node  # static param

        token = match.group(1)

        fn = self.PARAM_RESOLVERS.get(token) or self.FALLBACK
        if fn is None and token in self.constant_map:
            values = self.constant_map.get(token, [])
            if not values:
                LOGGER.warning("Empty constant map entry for <%s>", token)
                return None
            return ParamNode(token, list(values))
        if fn is None:
            raise RuntimeError(f"No resolver registered for '<{token}>'")

        result = fn(node, layer, hypo, env)
        if result is None:
            LOGGER.info(
                "Resolver '<%s>' returned None at layer %s (%s); node_key=%s, args=%s, chosen_keys=%s, trace=%s",
                token,
                getattr(layer, "index", "?"),
                getattr(layer, "func_name", "?"),
                getattr(node, "key", None),
                getattr(layer, "arg_tokens", []),
                getattr(hypo, "chosen_keys", {}),
                getattr(hypo, "trace", []),
            )
            return None

        if not isinstance(result, ParamNode):
            raise TypeError(
                f"Resolver '<{token}>' must return ParamNode or None, got {type(result)}"
            )

        return result

    def execute_filter(
        self, func_name: str, args: list[str], env: StudyRoomEnv, record: bool = True
    ) -> list[Any] | None:
        """Apply a registered filter and optionally record the result as a variable."""
        fn = self.FILTERS.get(func_name)
        if not fn:
            raise RuntimeError(f"No filter registered for '{func_name}'")
        resolved_args = self.resolve_args(args)
        kwargs = {"env": env}
        params = inspect.signature(fn).parameters
        if "is_generation" in params:
            kwargs["is_generation"] = self.is_generation
        result = fn(*resolved_args, **kwargs)
        if result is None:
            return None
        if not isinstance(result, list):
            result = [result]
        if record:
            self.variables.append(result)
        return result

    def get_predicate(self, func_name: str, args: list[str], env: StudyRoomEnv) -> Any:
        """Instantiate a predicate using resolved arguments."""
        pred = self.PREDICATES.get(func_name)
        if not pred:
            raise RuntimeError(f"No predicate registered for '{func_name}'")
        resolved_args = self.resolve_args(args)
        return pred(*resolved_args, env=env)


@dataclass
class ParamNode:
    """Parameter node that tracks key and surface text."""

    key: str
    surface_value: list[str]

    def clone(self) -> ParamNode:
        """Deep-copy the node and its surface values."""
        return ParamNode(
            key=self.key,
            surface_value=list(self.surface_value) if self.surface_value else [],
        )


@dataclass
class Hypo:
    """Beam search hypothesis carrying symbols, params, and trace."""

    entry_idx: int
    layer_idx: int
    symtable: SymbolTable
    chosen_keys: dict[str, str] = field(default_factory=dict)
    param_states: dict[str, ParamNode] = field(default_factory=dict)
    trace: list[tuple[str, list[str]]] = field(default_factory=list)
    action_key: str | None = None

    def advance(self, next_var: list[Any] | None = None) -> Hypo:
        """Create next-layer hypothesis with appended variable."""
        next_sym = self.symtable.clone()
        next_sym.variables.append(next_var)
        return Hypo(
            entry_idx=self.entry_idx,
            layer_idx=self.layer_idx + 1,
            symtable=next_sym,
            chosen_keys=dict(self.chosen_keys),
            param_states={k: v.clone() for k, v in self.param_states.items()},
            action_key=self.action_key,
            trace=list(self.trace),
        )

    def clone(self) -> Hypo:
        """Duplicate hypothesis without advancing the layer index."""
        return Hypo(
            entry_idx=self.entry_idx,
            layer_idx=self.layer_idx,
            symtable=self.symtable.clone(),
            chosen_keys=dict(self.chosen_keys),
            param_states={k: v.clone() for k, v in self.param_states.items()},
            trace=list(self.trace),
            action_key=self.action_key,
        )


@dataclass
class GraphLayer:
    """Parsed expression layer with function tokenization."""

    index: int
    expr: str
    func_name: str
    arg_tokens: list[str]
    params_in_args: list[str]
    vars_in_args: list[str]

    # exact-match patterns for classification
    PARAM_ID_RE = re.compile(r"^[A-Z]\d+$")
    VAR_TOKEN_RE = re.compile(r"^var_\d+$")

    @staticmethod
    def from_expr(expr: str, index: int) -> "GraphLayer":
        """Parse a simple call expression into a GraphLayer."""
        tree = ast.parse(expr, mode="eval")
        node = tree.body
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise ValueError(f"Expression must be a simple call form: {expr}")

        func_name = node.func.id
        arg_tokens = [ast.unparse(a).strip() for a in node.args]

        params_in_args: list[str] = []
        vars_in_args: list[str] = []
        for tok in arg_tokens:
            if GraphLayer.PARAM_ID_RE.match(tok):
                if tok not in params_in_args:
                    params_in_args.append(tok)
            elif GraphLayer.VAR_TOKEN_RE.match(tok):
                if tok not in vars_in_args:
                    vars_in_args.append(tok)

        return GraphLayer(
            index=index,
            expr=expr,
            func_name=func_name,
            arg_tokens=arg_tokens,
            params_in_args=params_in_args,
            vars_in_args=vars_in_args,
        )


@dataclass
class TemplateEntry:
    """Single template sentence with parameter placeholders and alternatives."""

    template: str
    param_ids: set[str]
    param_alternatives: dict[str, dict[str, ParamNode]]

    def instantiate(self, surfaces: dict[str, str]) -> str:
        """Replace param placeholders like [P1] with chosen surface text."""
        s = self.template
        for pid, text in surfaces.items():
            s = s.replace(f"[{pid}]", text)
        return s


@dataclass
class TaskInstance:
    """Concrete instantiated task with resolved template text and symbolic graph."""

    sentence: str
    var_exprs: list[tuple[str, list[str]]]  # [{func_name, args_resolved}, ...]
    grounding_var: str
    goal_exprs: list[tuple[str, list[str]]]  # e.g. ["Grasped(var_0)"]
    action_key: str
    manipulation_info: dict[str, Any]
    template_id: str
    split_info: str | None = None
    split_state: dict[str, Any] | None = None
    task_key: str | None = None
    uid: str | None = None

    scene_init_info: dict[str, Any] = field(default_factory=dict)
    grounding_values: list[Any] = field(default_factory=list)
    goal_preds: list[Callable] = field(default_factory=list)

    def to_yaml(self, path: Path, scene_rel_path: str) -> None:
        """Persist task instance structure (scene path kept relative)."""
        if self.uid is None:
            self.uid = (
                build_task_uid(self.task_key)
                if self.task_key
                else path_to_uid(path)
            )
        data = {
            "sentence": self.sentence,
            "var_exprs": self.var_exprs,
            "grounding_var": self.grounding_var,
            "goal_exprs": self.goal_exprs,
            "action_key": self.action_key,
            "manipulation_info": self.manipulation_info,
            "scene": scene_rel_path,
            "template_id": self.template_id,
            "scene_init_info": self.scene_init_info,
            "uid": self.uid,
        }
        if self.split_info is not None:
            data["split_info"] = self.split_info
        if self.split_state is not None:
            data["split_state"] = self.split_state
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    @classmethod
    def from_yaml(cls, path: Path) -> tuple[TaskInstance, str]:
        """Load task structure (without executing initialize)."""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        scene_rel_path = data.pop("scene", "")
        return cls(**data), scene_rel_path

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "TaskInstance":
        """Construct TaskInstance from a dict, ignoring scene key if present."""
        cfg.pop("scene", "")
        return cls(**cfg)

    def initialize(
        self,
        env: StudyRoomEnv,
        symbol_table: SymbolTable | None = None,
    ) -> None:
        """Populate runtime fields by replaying symbolic filters and predicates."""
        apply_split_state(env, self.split_state)

        if not self.scene_init_info:
            self.scene_init_info = env.get_init_info()
        if symbol_table is None:
            st = SymbolTable()  # fresh → replay trace
            for fun_name, args in self.var_exprs:
                st.execute_filter(fun_name, args, env)
        else:
            st = symbol_table  # trust caller; do not rebuild vars

        # Evaluate symbolic grounding/goals using current vars
        self.grounding_values = st.get_symbol(self.grounding_var)

        self.goal_preds = []
        for pred_name, args in self.goal_exprs:
            self.goal_preds.append(st.get_predicate(pred_name, args, env))


@dataclass
class TaskGraph:
    """Parsed task template graph with variants, grounding, and goal specs."""

    id: str
    entries: list[TemplateEntry]
    layers: list[GraphLayer]
    grounding_raw: str
    goal_raw: list[str]
    manipulation_info: dict[str, Any]
    action_param_id: str | None = None

    # YAML keys
    KEY_GROUPS = "groups"
    KEY_PARAMS = "params"
    KEY_TEMPLATE = "template"
    KEY_INIT = "init"
    KEY_VAR = "var"
    KEY_DEF = "def"
    KEY_MANIP = "manipulation_info"
    KEY_ACTION = "action_type"
    KEY_GROUND = "grounding"
    KEY_GOAL = "goal"

    @staticmethod
    def from_yaml(
        template_root: Path,
        template_rel_path: str,
        constant_map: dict[str, list[str]] | None = None,
    ) -> TaskGraph:
        """Load a task YAML and parse into a TaskGraph."""
        template_path = template_root / template_rel_path
        with open(template_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return TaskGraph.from_dict(cfg, template_rel_path, constant_map=constant_map)

    @staticmethod
    def from_dict(
        cfg: dict[str, Any],
        template_id: str,
        constant_map: dict[str, list[str]] | None = None,
    ) -> TaskGraph:
        """Construct TaskGraph from a dict loaded via the template loader."""
        entries: list[TemplateEntry] = []

        groups_cfg = cfg.get(TaskGraph.KEY_GROUPS, None)
        if groups_cfg is None:
            # fallback: treat top-level as single group
            if TaskGraph.KEY_TEMPLATE in cfg:
                groups_cfg = [cfg]
            else:
                groups_cfg = []

        for group in groups_cfg:
            params_cfg = group[TaskGraph.KEY_PARAMS]
            for t in group[TaskGraph.KEY_TEMPLATE]:
                pid_set = {m[1:-1] for m in re.findall(r"\[[A-Z0-9]+\]", t)}
                # Include params even if they are only referenced in init/goal (not in template text).
                param_alts: dict[str, dict[str, ParamNode]] = {
                    pid: {} for pid in set(params_cfg.keys()) | pid_set
                }

                for pid, spec in params_cfg.items():
                    k = spec["key"]
                    v = spec["value"]

                    # --- Case 1: key list ↔ value list (must match length) ---
                    if isinstance(k, list):
                        if len(k) != len(v):
                            raise ValueError(
                                f"[{pid}] key/value length mismatch: {len(k)} vs {len(v)}"
                            )
                        for kk, vv in zip(k, v):
                            values = vv if isinstance(vv, list) else [vv]
                            param_alts[pid][str(kk)] = ParamNode(str(kk), list(values))

                    # --- Case 2: single key ↔ any-length value list ---
                    else:
                        # flatten any nested structure into a single flat list of values
                        flat_values: list[str] = []
                        for item in v:
                            if isinstance(item, list):
                                flat_values.extend(item)
                            else:
                                flat_values.append(item)
                        param_alts[pid][str(k)] = ParamNode(str(k), flat_values)

                entries.append(TemplateEntry(t, pid_set, param_alts))

        layers: list[GraphLayer] = []
        for i, expr_cfg in enumerate(cfg[TaskGraph.KEY_INIT][TaskGraph.KEY_VAR]):
            expr = expr_cfg[TaskGraph.KEY_DEF]
            layers.append(GraphLayer.from_expr(expr, i))

        manip_info = cfg[TaskGraph.KEY_MANIP]
        action_pid = manip_info.pop(TaskGraph.KEY_ACTION)

        return TaskGraph(
            id=template_id,
            entries=entries,
            layers=layers,
            grounding_raw=cfg[TaskGraph.KEY_GROUND],
            goal_raw=cfg[TaskGraph.KEY_GOAL],
            manipulation_info=manip_info,
            action_param_id=action_pid,
        )

    def run(
        self,
        env: StudyRoomEnv,
        symbol_table: SymbolTable,
        beam_size: int = 1,
        seed: int | None = None,
    ) -> list[TaskInstance]:
        """Generate deterministic symbolic TaskInstances."""
        if seed is not None:
            random.seed(seed)

        const_map = symbol_table.constant_map if symbol_table else {}

        def _expand_constants(text: str) -> str:
            """Replace constant tokens like <C_approx> with random values."""
            def repl(match: re.Match[str]) -> str:
                token = match.group(1)
                vals = const_map.get(token)
                if vals:
                    return str(random.choice(vals))
                return match.group(0)

            return re.sub(r"<([^>]+)>", repl, text)

        def _choose_surface(values: list[Any]) -> Any:
            """Pick a surface value after expanding inline constants."""
            expanded: list[Any] = []
            for v in values:
                if isinstance(v, str):
                    expanded.append(_expand_constants(v))
                else:
                    expanded.append(v)
            if not expanded:
                return ""
            return random.choice(expanded)

        # ------------------------------------------------------------
        # 1. Template initialization
        # ------------------------------------------------------------
        entry_indices = (
            random.sample(range(len(self.entries)), beam_size)
            if len(self.entries) > beam_size
            else list(range(len(self.entries)))
        )
        beam = [
            Hypo(entry_idx=i, layer_idx=-1, symtable=copy.deepcopy(symbol_table))
            for i in entry_indices
        ]

        # ------------------------------------------------------------
        # 2. Layer propagation
        # ------------------------------------------------------------
        for layer in self.layers:
            next_beam: list[Hypo] = []

            for hypo in beam:
                entry = self.entries[hypo.entry_idx]
                pid_list = list(layer.params_in_args)
                key_spaces: list[list[tuple[str, ParamNode]]] = []

                for pid in pid_list:
                    alt = entry.param_alternatives.get(pid, {})
                    if not alt:
                        raise ValueError(
                            f"[TaskGraph:{self.id}] Missing param '{pid}' in {layer.expr}"
                        )
                    items = [(pid, node) for _, node in alt.items()]
                    random.shuffle(items)
                    key_spaces.append(items)

                # --- exhaustive traversal ---
                # Cartesian product over param choices; each combo branches the beam.
                for combo in itertools.product(*key_spaces):
                    local = hypo.clone()
                    chosen_keys = dict(local.chosen_keys)

                    for pid, base_node in combo:
                        node_copy = (local.param_states.get(pid, base_node)).clone()
                        resolved = local.symtable.resolve_param(
                            node_copy, layer, local, env
                        )
                        if resolved is None:
                            break
                        local.param_states[pid] = resolved
                        chosen_keys[pid] = resolved.key
                        local.symtable.bind_param(pid, resolved.key)
                    else:
                        var_value = local.symtable.execute_filter(
                            layer.func_name, layer.arg_tokens, env, record=False
                        )
                        resolved_args = [
                            local.symtable.get_symbol(a) for a in layer.arg_tokens
                        ]
                        LOGGER.debug(
                            "layer %s: %s(%s) => %s",
                            layer.index,
                            layer.func_name,
                            layer.arg_tokens,
                            var_value,
                        )
                        for tk in layer.arg_tokens:
                            LOGGER.debug(
                                "  %s: %s", tk, local.symtable.get_symbol(tk)
                            )
                        if var_value is None or len(var_value) == 0:
                            LOGGER.info(
                                "[TaskGraph:%s] Filter '%s' returned %s at layer %s; arg_tokens=%s, resolved_args=%s, chosen_keys=%s, trace=%s",
                                self.id,
                                layer.func_name,
                                "None" if var_value is None else "empty list",
                                layer.index,
                                layer.arg_tokens,
                                resolved_args,
                                chosen_keys,
                                local.trace,
                            )
                            continue

                        child = local.advance(var_value)
                        child.chosen_keys = chosen_keys
                        if self.action_param_id and self.action_param_id in chosen_keys:
                            child.action_key = chosen_keys[self.action_param_id]

                        # record resolved symbolic expression
                        args_resolved = []
                        for arg in layer.arg_tokens:
                            if arg in layer.params_in_args:
                                resolved = local.symtable.param_keys.get(arg, arg)
                            else:
                                resolved = arg
                            args_resolved.append(resolved)
                        trace_entry = (layer.func_name, args_resolved)
                        child.trace.append(trace_entry)

                        next_beam.append(child)

                    if len(next_beam) >= beam_size:
                        break
                if len(next_beam) >= beam_size:
                    break

            if not next_beam:
                beam_state = [
                    {
                        "entry": h.entry_idx,
                        "layer": h.layer_idx,
                        "chosen_keys": h.chosen_keys,
                        "trace": h.trace,
                    }
                    for h in beam
                ]
                LOGGER.info(
                    "[TaskGraph:%s] Beam collapsed at layer %s (%s); params=%s, arg_tokens=%s, beam_state=%s",
                    self.id,
                    layer.index,
                    layer.func_name,
                    pid_list,
                    layer.arg_tokens,
                    beam_state,
                )
                return []
            beam = next_beam

        # ------------------------------------------------------------
        # 3. Build TaskInstances
        # ------------------------------------------------------------
        goal_param_ids: set[str] = set()
        for expr in self.goal_raw:
            tree = ast.parse(expr, mode="eval")
            node = tree.body
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                raise ValueError(f"Invalid goal expression: {expr}")
            for arg in node.args:
                tok = ast.unparse(arg).strip()
                if GraphLayer.PARAM_ID_RE.match(tok):
                    goal_param_ids.add(tok)
        action_constraints = self.manipulation_info.get("action_constraints")
        if isinstance(action_constraints, str) and GraphLayer.PARAM_ID_RE.match(
            action_constraints
        ):
            goal_param_ids.add(action_constraints)

        default_layer = GraphLayer(
            index=-1,
            expr="__template__",
            func_name="__template__",
            arg_tokens=[],
            params_in_args=[],
            vars_in_args=[],
        )

        def _resolve_missing_params(hypo: Hypo, entry: TemplateEntry) -> bool:
            needed_pids = entry.param_ids | goal_param_ids
            for pid in needed_pids:
                if pid in hypo.param_states:
                    continue
                alt_map = entry.param_alternatives.get(pid)
                if not alt_map:
                    raise ValueError(
                        f"[TaskGraph:{self.id}] Undefined param '{pid}' in template:\n{entry.template}"
                    )
                preferred_key = hypo.chosen_keys.get(pid)
                if preferred_key and preferred_key in alt_map:
                    items = [alt_map[preferred_key]]
                    items.extend(
                        [v for k, v in alt_map.items() if k != preferred_key]
                    )
                else:
                    items = list(alt_map.values())
                    random.shuffle(items)

                resolved_node = None
                for base_node in items:
                    node_copy = base_node.clone()
                    resolved = hypo.symtable.resolve_param(
                        node_copy, default_layer, hypo, env
                    )
                    if resolved is None:
                        continue
                    resolved_node = resolved
                    break

                if resolved_node is None:
                    LOGGER.info(
                        "[TaskGraph:%s] Param '%s' unresolved before instantiation; entry=%s, chosen_keys=%s",
                        self.id,
                        pid,
                        entry.template,
                        hypo.chosen_keys,
                    )
                    return False

                hypo.param_states[pid] = resolved_node
                hypo.chosen_keys[pid] = resolved_node.key
                hypo.symtable.bind_param(pid, resolved_node.key)

            return True

        tasks: list[TaskInstance] = []
        for hypo in beam:
            entry = self.entries[hypo.entry_idx]
            if not _resolve_missing_params(hypo, entry):
                continue
            surfaces: dict[str, str] = {}

            for pid in entry.param_ids:
                node = hypo.param_states.get(pid)
                if node and node.surface_value:
                    surfaces[pid] = _choose_surface(node.surface_value)
                    continue
                alt_map = entry.param_alternatives.get(pid)
                if not alt_map:
                    raise ValueError(
                        f"[TaskGraph:{self.id}] Undefined param '{pid}' in template:\n{entry.template}"
                    )
                chosen_key = hypo.chosen_keys.get(pid) or random.choice(list(alt_map))
                if pid == self.action_param_id:
                    action_key = chosen_key
                node = alt_map[chosen_key]
                surfaces[pid] = _choose_surface(node.surface_value)
                hypo.chosen_keys[pid] = chosen_key

            if self.action_param_id:
                if self.action_param_id not in hypo.chosen_keys:
                    raise ValueError(
                        f"[TaskGraph:{self.id}] Missing action param '{self.action_param_id}'"
                    )
                action_key = hypo.chosen_keys[self.action_param_id]
            else:
                action_key = ""

            sentence = entry.instantiate(surfaces)

            manip_info = copy.deepcopy(self.manipulation_info)
            if isinstance(manip_info['action_constraints'], str):
                pid = manip_info['action_constraints']
                manip_info['action_constraints'] = [hypo.chosen_keys[pid]]

            task = TaskInstance(
                sentence=sentence,
                var_exprs=hypo.trace,
                goal_exprs=self._parse_goals(self.goal_raw, hypo.chosen_keys),
                grounding_var=self.grounding_raw,
                action_key=action_key,
                manipulation_info=manip_info,
                template_id=self.id,
            )
            if task.action_key == "place":
                constraints = task.manipulation_info.get("action_constraints")
                angle = None
                if isinstance(constraints, str):
                    constraints = [constraints]
                if isinstance(constraints, list):
                    constraints, angle = normalize_place_constraints(constraints)
                    task.manipulation_info["action_constraints"] = constraints
                if task.goal_exprs:
                    updated_goals: list[tuple[str, list[str]]] = []
                    for pred, args in task.goal_exprs:
                        new_args: list[str] = []
                        for a in args:
                            if isinstance(a, str):
                                a, angle = normalize_place_pose_token(a, angle=angle)
                            new_args.append(a)
                        updated_goals.append((pred, new_args))
                    task.goal_exprs = updated_goals
                if angle is not None and task.sentence and "<1>" in task.sentence:
                    task.sentence = task.sentence.replace("<1>", f"{angle:.1f}")
            task.initialize(env, hypo.symtable)
            tasks.append(task)

        LOGGER.info(
            "[TaskGraph:%s] Finished run with %d tasks.", self.id, len(tasks)
        )
        return tasks

    @staticmethod
    def _parse_goals(
        goal_exprs: list[str],
        chosen_keys: dict[str, str],
    ) -> list[tuple[str, list[str]]]:
        """Resolve goal expressions into predicate names and concrete args."""
        resolved_goals: list[tuple[str, list[str]]] = []

        for expr in goal_exprs:
            # Parse expression safely
            tree = ast.parse(expr, mode="eval")
            node = tree.body
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                raise ValueError(f"Invalid goal expression: {expr}")

            func_name = node.func.id
            args = [ast.unparse(a).strip() for a in node.args]

            # Resolve O1/O2 → actual keys, leave var_0 unchanged
            args_resolved = [chosen_keys.get(a, a) for a in args]
            resolved_goals.append((func_name, args_resolved))

        return resolved_goals
