"""Strict, validated, layered configuration system.

Configuration is assembled from YAML layers (base < env < algo < env.per_algo < spec overrides <
CLI ``--set``), converted into typed dataclasses (unknown keys are rejected so no setting is ever
silently ignored), then resolved and validated. The resolved configuration is what every component
(agent, model, trainer, evaluator) consumes and what is stored with each run.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .variants import ACTIVE_ALGOS, ALL_ALGOS, NETWORKS, NSTEP_DEFAULT, VARIANTS, available_algos, planned_error  # noqa: E402

ALGOS = ("dqn", "double_dqn", "hqdqn", "rainbow")  # the original 4-way benchmark; ALL_ALGOS adds the ablation variants
ENV_SLUGS = {
    "cartpole": "CartPole-v1",
    "lunarlander": "LunarLander-v3",
    "maze_v2": "Maze V2",
    "mountaincar": "MountainCar-v0",
}
ENV_NAMES = tuple(ENV_SLUGS.values())  # the four FORMAL benchmark environments (pinned by a test)
EXTRA_ENVS: Dict[str, str] = {}  # slug -> name of additionally registered (non-formal) environments, see envs.registry


def all_env_slugs() -> Dict[str, str]:
    return {**ENV_SLUGS, **EXTRA_ENVS}
KINDS = ("dev", "pilot", "formal")
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


class ConfigError(ValueError):
    """Raised for any invalid or inconsistent configuration."""


# ----------------------------------------------------------------------------- dataclasses
@dataclass
class ExperimentCfg:
    name: str = "dev"
    kind: str = "dev"  # dev | pilot | formal
    seed: int = 1000
    output_root: str = "outputs"
    device: str = "cpu"  # cpu | cuda | auto
    arm: Optional[str] = None  # ablation arm name: separates runs of the same algo with different settings (run-dir component)


@dataclass
class MazeCfg:
    step_penalty: float = -0.01
    bump_penalty: float = -0.02
    goal_reward: float = 1.0
    layout_file: Optional[str] = None  # text file with '#', '.', 'S', 'G' (lets an external Maze spec be plugged in)


@dataclass
class SuccessCfg:
    criterion: str = "terminated"  # terminated | return_threshold
    return_threshold: Optional[float] = None


@dataclass
class EnvCfg:
    name: str = "CartPole-v1"
    max_episode_steps: Optional[int] = None  # None -> environment default
    obs_scaling: str = "none"  # none | bounds
    success: SuccessCfg = field(default_factory=SuccessCfg)
    maze: MazeCfg = field(default_factory=MazeCfg)


@dataclass
class TargetUpdateCfg:
    mode: str = "hard"  # hard | soft
    interval: int = 500  # in gradient updates
    tau: float = 0.005  # soft mode only


@dataclass
class PERCfg:
    alpha: float = 0.6
    beta_start: float = 0.4
    beta_steps: Optional[int] = None  # None -> train.total_steps (in gradient updates)
    eps: float = 1e-6


@dataclass
class RainbowCfg:
    num_atoms: int = 51
    v_min: float = -10.0
    v_max: float = 10.0
    noisy_std: float = 0.5


@dataclass
class AgentCfg:
    algo: str = "dqn"
    network: Optional[str] = None  # None -> the variant's network; classical | quantum | classical_bottleneck | rainbow
    hidden_sizes: List[int] = field(default_factory=lambda: [128, 128])
    dueling: bool = False
    double: Optional[bool] = None  # None -> algorithm default
    prioritized: bool = False
    n_step: int = 1
    noisy: bool = False
    distributional: bool = False
    gamma: float = 0.99
    lr: float = 1e-3
    optimizer: str = "adam"  # adam | adamw | rmsprop
    optimizer_eps: float = 1e-8
    weight_decay: float = 0.0
    loss: Optional[str] = None  # None -> huber (scalar Q) / cross_entropy (rainbow)
    grad_clip_norm: Optional[float] = 10.0
    batch_size: int = 64
    buffer_capacity: int = 50000
    learning_starts: int = 1000
    train_freq: int = 1
    gradient_steps: int = 1
    target_update: TargetUpdateCfg = field(default_factory=TargetUpdateCfg)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10000
    per: PERCfg = field(default_factory=PERCfg)
    rainbow: RainbowCfg = field(default_factory=RainbowCfg)


@dataclass
class QuantumCfg:
    n_qubits: int = 4
    n_layers: int = 2
    ansatz: str = "strongly_entangling"  # strongly_entangling | basic_entangler
    diff_method: str = "backprop"  # backprop | parameter-shift | adjoint
    post_hidden: List[int] = field(default_factory=list)
    embedding_rotation: str = "Y"  # X | Y | Z  (angle embedding axis)
    reupload: bool = False  # data re-uploading: re-encode the input before every variational layer
    entangler_pattern: str = "ring"  # linear | ring (hardware_efficient ansatz only)
    measurement: str = "z"  # z -> n features, xyz -> 3n features
    train_circuit: bool = True  # False -> frozen random circuit (control)
    dueling_placement: str = "post_quantum"  # post_quantum | separate_circuits (only with dueling)


@dataclass
class TrainCfg:
    total_steps: int = 50000
    eval_interval: int = 5000
    checkpoint_interval: int = 10000
    log_interval: int = 1000
    save_replay_in_checkpoint: bool = True


@dataclass
class EvalCfg:
    episodes: int = 10  # periodic evaluation during training
    final_episodes: int = 30  # final evaluation of last/best checkpoints
    epsilon: float = 0.0  # evaluation epsilon (scalar-Q algorithms only)


@dataclass
class Config:
    experiment: ExperimentCfg = field(default_factory=ExperimentCfg)
    env: EnvCfg = field(default_factory=EnvCfg)
    agent: AgentCfg = field(default_factory=AgentCfg)
    quantum: QuantumCfg = field(default_factory=QuantumCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    evaluation: EvalCfg = field(default_factory=EvalCfg)


# ----------------------------------------------------------------------------- dict -> dataclass
def _convert(tp: Any, value: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, value, path)
    if origin is typing.Union:
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        return _convert(non_none[0], value, path)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"'{path}' must be a list, got {type(value).__name__}")
        return [_convert(args[0], v, path) for v in value]
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"'{path}' must be a boolean, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool):
            raise ConfigError(f"'{path}' must be an integer, got {value!r}")
        try:
            f = float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"'{path}' must be an integer, got {value!r}") from None
        if f != int(f):
            raise ConfigError(f"'{path}' must be an integer, got {value!r}")
        return int(f)
    if tp is float:
        if isinstance(value, bool):
            raise ConfigError(f"'{path}' must be a number, got {value!r}")
        try:
            return float(value)  # accepts YAML quirks such as the string "1e-3"
        except (TypeError, ValueError):
            raise ConfigError(f"'{path}' must be a number, got {value!r}") from None
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"'{path}' must be a string, got {value!r}")
        return value
    raise ConfigError(f"Unsupported type {tp} at '{path}'")  # pragma: no cover


def _from_dict(cls: Any, data: Any, path: str = "") -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"Section '{path or 'root'}' must be a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(
            f"Unknown config key(s) {unknown} in section '{path or 'root'}'. Valid keys: {sorted(known)}"
        )
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            sub = f"{path}.{f.name}" if path else f.name
            kwargs[f.name] = _convert(hints[f.name], data[f.name], sub)
    return cls(**kwargs)


_ALIASES = {"use_double": "double", "use_dueling": "dueling", "use_per": "prioritized"}


def _normalize_agent_aliases(agent: Dict[str, Any]) -> Dict[str, Any]:
    """Accept the original flag names use_double / use_dueling / use_per / use_nstep (+ nstep_n)."""
    agent = dict(agent)
    for alias, canon in _ALIASES.items():
        if alias in agent:
            val = agent.pop(alias)
            if canon in agent and agent[canon] != val:
                raise ConfigError(f"agent.{alias} and agent.{canon} are both set with different values")
            agent[canon] = val
    nstep_n = agent.pop("nstep_n", None)
    if nstep_n is not None and "use_nstep" not in agent:  # window size given on its own: it is the n-step window
        if "n_step" in agent and agent["n_step"] != nstep_n:
            raise ConfigError("agent.nstep_n conflicts with agent.n_step")
        agent["n_step"] = nstep_n
        nstep_n = None
    if "use_nstep" in agent:
        use = agent.pop("use_nstep")
        if not isinstance(use, bool):
            raise ConfigError("agent.use_nstep must be a boolean")
        n = nstep_n if nstep_n is not None else NSTEP_DEFAULT
        val = n if use else 1
        if "n_step" in agent and agent["n_step"] != val:
            raise ConfigError("agent.use_nstep/nstep_n conflicts with agent.n_step")
        agent["n_step"] = val
    return agent


def _normalize_layer(layer: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve flag aliases inside ONE config layer, so later layers (CLI, specs) override earlier ones correctly."""
    if isinstance(layer.get("agent"), dict):
        layer = {**layer, "agent": _normalize_agent_aliases(layer["agent"])}
    return layer


def config_from_dict(data: Dict[str, Any]) -> Config:
    return _from_dict(Config, _normalize_layer(data))


def config_to_dict(cfg: Config) -> Dict[str, Any]:
    return dataclasses.asdict(cfg)


_NEW_QUANTUM_FIELDS = ("embedding_rotation", "reupload", "entangler_pattern", "measurement", "train_circuit", "dueling_placement")


def config_hash(cfg: Config) -> str:
    """SHA-256 of the resolved config. Fields introduced after the first release are omitted while they hold their
    default value, so runs created by the first release keep the same hash (and stay resumable / verifiable)."""
    d = config_to_dict(cfg)
    defaults = config_to_dict(Config())
    for k in _NEW_QUANTUM_FIELDS:
        if d["quantum"][k] == defaults["quantum"][k]:
            del d["quantum"][k]
    if d["env"]["maze"]["layout_file"] is None:
        del d["env"]["maze"]["layout_file"]
    if d["experiment"]["arm"] is None:
        del d["experiment"]["arm"]
    if d["agent"]["network"] == VARIANTS[cfg.agent.algo].network:
        del d["agent"]["network"]
    blob = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- validation
def is_canonical(cfg: Config) -> bool:
    """True when network, shared-feature flags (and circuit-training flag) equal the variant's canonical definition."""
    a, spec = cfg.agent, VARIANTS[cfg.agent.algo]
    if (a.double, a.dueling, a.prioritized, a.n_step) != (spec.double, spec.dueling, spec.prioritized, spec.n_step):
        return False
    if a.noisy or a.distributional != (spec.family == "rainbow"):
        return False
    if a.network != spec.network:
        return False
    if spec.network == "quantum":
        q, dq = cfg.quantum, QuantumCfg()
        if q.train_circuit != spec.train_circuit or q.dueling_placement != dq.dueling_placement:
            return False
    return True


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def validate(cfg: Config) -> Config:
    """Validate and *resolve* (fill algorithm-dependent defaults). Returns a new Config."""
    cfg = copy.deepcopy(cfg)
    e, a, q, t, ev, x = cfg.env, cfg.agent, cfg.quantum, cfg.train, cfg.evaluation, cfg.experiment

    _require(a.algo in ALL_ALGOS, f"agent.algo must be one of {ACTIVE_ALGOS}, got '{a.algo}'")
    _require(a.algo in available_algos(), planned_error(a.algo))
    valid_envs = tuple(ENV_NAMES) + tuple(EXTRA_ENVS.values())
    _require(e.name in valid_envs, f"env.name must be one of {valid_envs}, got '{e.name}'")
    spec = VARIANTS[a.algo]
    if a.network is None:
        a.network = spec.network
    _require(a.network in NETWORKS, f"agent.network must be one of {NETWORKS}")
    if spec.family == "rainbow":
        _require(a.network == "rainbow", "Rainbow always uses the Rainbow network")
    else:
        _require(a.network != "rainbow", "network 'rainbow' is only available for algo 'rainbow'")
    hybrid = a.network in ("quantum", "classical_bottleneck")
    _require(x.kind in KINDS, f"experiment.kind must be one of {KINDS}, got '{x.kind}'")
    _require(x.device in ("cpu", "cuda", "auto"), "experiment.device must be cpu|cuda|auto")
    import re as _re
    _require(x.arm is None or _re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", x.arm) is not None, "experiment.arm may contain only letters, digits, '_' and '-'")
    _require(isinstance(x.seed, int) and x.seed >= 0, "experiment.seed must be a non-negative integer")

    # --- generic numeric ranges
    _require(0.0 < a.gamma <= 1.0, "agent.gamma must be in (0, 1]")
    _require(a.lr > 0, "agent.lr must be > 0")
    _require(a.optimizer in ("adam", "adamw", "rmsprop"), "agent.optimizer must be adam|adamw|rmsprop")
    _require(a.batch_size >= 1, "agent.batch_size must be >= 1")
    _require(a.buffer_capacity >= a.batch_size, "agent.buffer_capacity must be >= agent.batch_size")
    _require(a.learning_starts >= a.batch_size, "agent.learning_starts must be >= agent.batch_size")
    _require(a.learning_starts <= a.buffer_capacity, "agent.learning_starts must be <= agent.buffer_capacity")
    _require(a.train_freq >= 1 and a.gradient_steps >= 1, "train_freq and gradient_steps must be >= 1")
    _require(a.n_step >= 1, "agent.n_step must be >= 1")
    _require(len(a.hidden_sizes) >= 1 and all(h >= 1 for h in a.hidden_sizes), "agent.hidden_sizes invalid")
    _require(a.grad_clip_norm is None or a.grad_clip_norm > 0, "agent.grad_clip_norm must be > 0 or null")
    _require(a.target_update.mode in ("hard", "soft"), "agent.target_update.mode must be hard|soft")
    _require(a.target_update.interval >= 1, "agent.target_update.interval must be >= 1")
    _require(0.0 < a.target_update.tau <= 1.0, "agent.target_update.tau must be in (0, 1]")
    _require(0.0 <= a.epsilon_end <= a.epsilon_start <= 1.0, "need 0 <= epsilon_end <= epsilon_start <= 1")
    _require(a.epsilon_decay_steps >= 1, "agent.epsilon_decay_steps must be >= 1")
    for name in ("total_steps", "eval_interval", "checkpoint_interval", "log_interval"):
        _require(getattr(t, name) >= 1, f"train.{name} must be >= 1")
    _require(ev.episodes >= 1 and ev.final_episodes >= 1, "evaluation episode counts must be >= 1")
    _require(0.0 <= ev.epsilon <= 1.0, "evaluation.epsilon must be in [0, 1]")
    _require(e.obs_scaling in ("none", "bounds"), "env.obs_scaling must be none|bounds")
    _require(e.max_episode_steps is None or e.max_episode_steps >= 1, "env.max_episode_steps must be >= 1")

    # --- success criterion
    _require(e.success.criterion in ("terminated", "return_threshold"), "env.success.criterion invalid")
    if e.success.criterion == "return_threshold":
        _require(e.success.return_threshold is not None, "env.success.return_threshold required for criterion=return_threshold")
    else:
        _require(e.success.return_threshold is None, "env.success.return_threshold only valid with criterion=return_threshold")

    # --- sections that must stay at defaults when their feature is unused (no silently ignored settings)
    if e.name != "Maze V2":
        _require(e.maze == MazeCfg(), "env.maze settings are only valid for env 'Maze V2'")
    if not hybrid:
        _require(q == QuantumCfg(), "quantum.* settings are only valid for hybrid networks (agent.network quantum/classical_bottleneck)")
    if a.algo != "rainbow":
        _require(a.rainbow == RainbowCfg(), "agent.rainbow.* settings are only valid for algo 'rainbow'")
    if not a.prioritized:
        _require(a.per == PERCfg(), "agent.per.* settings are only valid when agent.prioritized is true")
    if a.target_update.mode == "hard":
        _require(a.target_update.tau == TargetUpdateCfg().tau, "agent.target_update.tau is only valid with mode=soft")

    # --- algorithm-specific rules and defaults
    # --- double: a variant whose name encodes it locks the value; otherwise None resolves to the canonical value
    if a.double is None:
        a.double = spec.double
    elif spec.double_locked and a.double != spec.double:
        hint = {"dqn": "use algo 'double_dqn' for Double DQN", "double_dqn": "'double_dqn' always uses the Double DQN target"}.get(
            a.algo, f"'{a.algo}' fixes agent.double={spec.double}")
        raise ConfigError(f"agent.double={a.double} contradicts algo '{a.algo}': {hint}")
    if spec.family != "rainbow":
        _require(not a.noisy, f"agent.noisy requires algo 'rainbow' (got '{a.algo}')")
        _require(not a.distributional, f"agent.distributional requires algo 'rainbow' (got '{a.algo}')")
    if hybrid:
        _require(4 <= q.n_qubits <= 8, "quantum.n_qubits must be in [4, 8]")
        _require(q.n_layers >= 1, "quantum.n_layers must be >= 1")
        _require(q.ansatz in ("strongly_entangling", "basic_entangler", "hardware_efficient"), "quantum.ansatz invalid")
        _require(q.diff_method in ("backprop", "parameter-shift", "adjoint"), "quantum.diff_method invalid")
        _require(q.embedding_rotation in ("X", "Y", "Z"), "quantum.embedding_rotation must be X|Y|Z")
        _require(q.entangler_pattern in ("linear", "ring"), "quantum.entangler_pattern must be linear|ring")
        _require(q.measurement in ("z", "xyz"), "quantum.measurement must be z|xyz")
        _require(q.dueling_placement in ("post_quantum", "separate_circuits"), "quantum.dueling_placement invalid")
        _require(all(h >= 1 for h in q.post_hidden), "quantum.post_hidden invalid")
        _require(x.device == "cpu", "hybrid networks (PennyLane simulator) require experiment.device=cpu")
        if q.ansatz != "hardware_efficient":
            _require(q.entangler_pattern == QuantumCfg().entangler_pattern, "quantum.entangler_pattern only applies to ansatz 'hardware_efficient'")
        if not a.dueling:
            _require(q.dueling_placement == "post_quantum", "quantum.dueling_placement only applies when agent.dueling is true")
        if a.network == "classical_bottleneck":
            dq = QuantumCfg()
            for k in ("n_layers", "ansatz", "diff_method", "embedding_rotation", "reupload", "entangler_pattern", "train_circuit", "dueling_placement"):
                _require(getattr(q, k) == getattr(dq, k), f"quantum.{k} describes a circuit; it is not applicable to the classical_bottleneck network")
    if spec.family == "rainbow":
        _require(a.double in (None, True), "Rainbow requires the Double DQN target")
        a.double = True
        _require(a.dueling, "Rainbow requires agent.dueling=true")
        _require(a.prioritized, "Rainbow requires agent.prioritized=true")
        _require(a.distributional, "Rainbow requires agent.distributional=true")
        _require(a.n_step >= 2, "Rainbow requires agent.n_step >= 2 (multi-step learning)")
        if a.noisy:  # NoisyNet-only Rainbow (the ORIGINAL configuration; ablation only, never a formal run)
            _require(a.epsilon_start == 0.0 and a.epsilon_end == 0.0, "NoisyNet Rainbow uses noisy nets: set epsilon_start=epsilon_end=0.0")
        else:  # canonical Rainbow: epsilon-greedy exploration, every other component unchanged
            _require(a.epsilon_start > 0.0 and 0.0 <= a.epsilon_end <= a.epsilon_start, "epsilon-greedy Rainbow needs epsilon_start > 0 and 0 <= epsilon_end <= epsilon_start")
        _require(a.rainbow.num_atoms >= 2, "agent.rainbow.num_atoms must be >= 2")
        _require(a.rainbow.v_min < a.rainbow.v_max, "agent.rainbow.v_min must be < v_max")
        _require(a.rainbow.noisy_std > 0, "agent.rainbow.noisy_std must be > 0")

    expected_loss = "cross_entropy" if a.algo == "rainbow" else "huber"
    if a.loss is None:
        a.loss = expected_loss
    if a.algo == "rainbow":
        _require(a.loss == "cross_entropy", "Rainbow uses the cross-entropy (KL) loss")
    else:
        _require(a.loss in ("huber", "mse"), "agent.loss must be huber|mse for scalar-Q algorithms")

    if a.prioritized:
        _require(0.0 <= a.per.alpha <= 1.0 and 0.0 <= a.per.beta_start <= 1.0 and a.per.eps > 0, "agent.per.* invalid")
        if a.per.beta_steps is None:
            a.per.beta_steps = t.total_steps
        _require(a.per.beta_steps >= 1, "agent.per.beta_steps must be >= 1")

    if x.kind == "formal":
        _require(is_canonical(cfg), "formal runs must use the canonical feature flags of the chosen algorithm")
    return cfg


# ----------------------------------------------------------------------------- layered loading
def deep_merge(base: Dict[str, Any], other: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (other or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def parse_override(text: str) -> Dict[str, Any]:
    """Parse ``a.b.c=value`` (value parsed as YAML) into a nested dict."""
    if "=" not in text:
        raise ConfigError(f"Override must look like key.path=value, got '{text}'")
    key, raw = text.split("=", 1)
    value = yaml.safe_load(raw)
    nested: Any = value
    for part in reversed(key.strip().split(".")):
        nested = {part: nested}
    return nested


def build_config(
    algo: str,
    env_slug: str,
    seed: Optional[int] = None,
    kind: Optional[str] = None,
    name: Optional[str] = None,
    spec_overrides: Optional[Dict[str, Any]] = None,
    set_overrides: Optional[List[str]] = None,
    config_dir: Optional[Path] = None,
) -> Config:
    """Assemble the layered configuration for one (algo, env, seed) run."""
    if algo not in ALL_ALGOS:
        raise ConfigError(f"Unknown algo '{algo}'. Choose from {ACTIVE_ALGOS}")
    if algo not in available_algos():
        raise ConfigError(planned_error(algo))
    if env_slug == "beacon_reach":
        raise ConfigError("Environment 'Beacon Reach' is NOT implemented: its specification is missing (see docs/EXTENDING_ENVIRONMENTS.md).")
    if env_slug not in all_env_slugs():
        raise ConfigError(f"Unknown env '{env_slug}'. Choose from {tuple(all_env_slugs())}")
    cdir = Path(config_dir) if config_dir else CONFIG_DIR
    base = load_yaml(cdir / "base.yaml")
    env_layer = load_yaml(cdir / "envs" / f"{env_slug}.yaml")
    per_algo = env_layer.pop("per_algo", {}) or {}
    unknown_algos = set(per_algo) - set(ALL_ALGOS)
    if unknown_algos:
        raise ConfigError(f"env.per_algo has unknown algorithms {sorted(unknown_algos)}")
    algo_yaml = cdir / "algos" / f"{algo}.yaml"
    if not algo_yaml.exists():
        algo_yaml = cdir / "planned" / "algos" / f"{algo}.yaml"  # planned entries keep their configuration here
    algo_layer = load_yaml(algo_yaml)
    merged = _normalize_layer(base)
    for layer in (env_layer, algo_layer, per_algo.get(algo, {}), spec_overrides or {}):
        merged = deep_merge(merged, _normalize_layer(layer))
    for item in set_overrides or []:
        merged = deep_merge(merged, _normalize_layer(parse_override(item)))
    exp = merged.setdefault("experiment", {})
    if seed is not None:
        exp["seed"] = seed
    if kind is not None:
        exp["kind"] = kind
    if name is not None:
        exp["name"] = name
    elif kind is not None and "name" not in exp:
        exp["name"] = kind
    cfg = config_from_dict(merged)
    if cfg.agent.algo != algo:
        raise ConfigError(f"Config layers produced agent.algo='{cfg.agent.algo}' but '{algo}' was requested")
    if cfg.env.name != all_env_slugs()[env_slug]:
        raise ConfigError(f"Config layers produced env.name='{cfg.env.name}' but '{env_slug}' was requested")
    return validate(cfg)


def env_slug_of(env_name: str) -> str:
    for slug, name in all_env_slugs().items():
        if name == env_name:
            return slug
    raise ConfigError(f"Unknown environment name '{env_name}'")


def run_dir_for(cfg: Config) -> Path:
    x = cfg.experiment
    return Path(x.output_root) / x.kind / x.name / env_slug_of(cfg.env.name) / (x.arm or cfg.agent.algo) / f"seed_{x.seed}"


def save_config(cfg: Config, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)


def seed_is_reserved_for(kind: str, name: str, seed: int, config_dir: Optional[Path] = None) -> bool:
    """True if a NON-formal run may not use this seed. Only experiments named 'ablation_*' (kind pilot, own output tree
    outputs/pilot/ablation_*) may reuse the formal seeds, so an ablation can be paired seed-for-seed with the formal benchmark."""
    if kind == "formal" or (kind == "pilot" and str(name).startswith("ablation_")):
        return False
    return seed in reserved_formal_seeds(config_dir)


def reserved_formal_seeds(config_dir: Optional[Path] = None) -> List[int]:
    """Seeds reserved for FORMAL runs: the union over every configs/experiments/formal*.yaml spec."""
    seeds: set = set()
    for spec_path in sorted((Path(config_dir) if config_dir else CONFIG_DIR).joinpath("experiments").glob("formal*.yaml")):
        seeds |= {int(x) for x in load_yaml(spec_path).get("experiment", {}).get("seeds", [])}
    return sorted(seeds)
