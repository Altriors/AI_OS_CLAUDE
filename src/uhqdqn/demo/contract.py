"""Implements the dashboard's API contract (dashboard/docs/API_CONTRACT.md, camelCase JSON, ``source`` provenance on every
response) on top of the REAL project objects: registry checkpoints, real environments, real agents, the real training pipeline.

No response here is synthesised: model outputs come from forward passes, curves from eval.csv files, results from verified manifests.
Provenance badges: PRETRAINED / SAVED EXPERIMENT / LIVE TRAINING / UNTRAINED (models) and ``source`` live|recorded (data).
"""
from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

from .. import __version__
from ..analysis.aggregate import collect_runs, summarize
from ..config import ENV_SLUGS, build_config
from ..io_utils import MANIFEST_NAME, read_manifest, read_text_shared
from ..metrics import read_csv_rows
from ..models.quantum import HybridQuantumQNetwork, QuantumLayer
from ..variants import ACTIVE_ALGOS, CORE_ALGOS, VARIANTS
from . import inspector, paths
from .registry import DemoError, LoadedModel, list_models, load_model, make_untrained
from .session import PlaySession, q_values_of
from .training_manager import TrainingManager, config_fields

UI_ENV = {"cartpole": "CartPole-v1", "lunarlander": "LunarLander-v3", "maze_v2": "maze_v2", "mountaincar": "MountainCar-v0"}
SLUG_OF = {v: k for k, v in UI_ENV.items()}
OBS_LABELS = {slug: inspector.obs_labels(slug) for slug in inspector.ENV_FEATURES}  # one table (inspector.ENV_FEATURES) feeds every label in the API
ALGO_NAMES = {"dqn": "DQN", "double_dqn": "Double DQN", "hqdqn": "HQDQN", "rainbow": "Rainbow DQN"}
PROV_STATUS = {"ok": "available", "completed": "available", "running": "available", "interrupted": "available", "missing_file": "missing",
               "checksum_mismatch": "incompatible", "unverified": "incompatible", "failed": "incompatible"}
WATCH_MAX_SESSIONS = 3


def ui_env(slug: str) -> str:
    return UI_ENV.get(slug, slug)


def slug_of(env_id: str) -> str:
    if env_id in SLUG_OF:
        return SLUG_OF[env_id]
    if env_id in UI_ENV:
        return env_id
    raise DemoError(f"Unknown environment '{env_id}'")


def category_of(kind: Optional[str], name: Optional[str]) -> str:
    if name and "ablation" in name:
        return "ablation"
    return "benchmark" if kind == "formal" else "pilot"


class ContractApi:
    def __init__(self, root: Path = paths.PROJECT_ROOT):
        self.root = Path(root)
        self.videos_dir = self.root / "demo_videos"
        self.trainer = TrainingManager(self.root)
        self.watch: Dict[str, PlaySession] = {}
        self.active_model_id: Optional[str] = None
        self._cache: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self._rendering: Optional[bool] = None

    # ================================================================== health / catalog
    def health(self) -> Dict[str, Any]:
        if self._rendering is None:
            try:
                from ..envs import make_env, render_frame
                e = make_env(build_config("dqn", "cartpole").env, render_mode="rgb_array")
                e.reset(seed=0)
                render_frame(e)
                e.close()
                self._rendering = True
            except Exception:
                self._rendering = False
        try:
            import pennylane  # noqa: F401
            quantum = True
        except Exception:
            quantum = False
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU execution)"
        return {"source": "live", "status": "ok", "version": __version__, "cpu": f"{platform.processor() or platform.machine()} ({os.cpu_count()} threads)",
                "gpu": gpu, "renderingAvailable": bool(self._rendering), "quantumAvailable": quantum,
                "activeTrainingRunId": self.trainer.active_id(), "python": sys.version.split()[0], "torch": torch.__version__,
                "execution": "CPU; quantum circuits are classically simulated (PennyLane default.qubit); no quantum hardware"}

    def algorithms(self) -> List[Dict[str, Any]]:
        out = []
        for v in (VARIANTS[a] for a in ACTIVE_ALGOS):  # planned variants are never exposed by the API
            out.append({"id": v.name, "name": ALGO_NAMES.get(v.name, v.name), "description": v.description, "family": v.family, "core": v.name in CORE_ALGOS,
                        "double": v.double, "dueling": v.dueling or v.family == "rainbow", "prioritized": v.prioritized, "nStep": v.n_step,
                        "hybrid": v.family == "hybrid", "source": "live"})
        return out

    def environments(self) -> List[Dict[str, Any]]:
        frames = bool(self.health()["renderingAvailable"])
        return [{"id": ui_env(slug), "name": name, "actions": inspector.ACTION_NAMES[slug], "observationLabels": OBS_LABELS[slug],
                 "framesAvailable": frames, "source": "live"} for slug, name in ENV_SLUGS.items()]

    # ================================================================== models
    def _entries(self) -> List[Dict[str, Any]]:
        return list_models(self.root)

    def _entry(self, model_id: str) -> Dict[str, Any]:
        for e in self._entries():
            if e["id"] == model_id:
                return e
        raise DemoError(f"Model '{model_id}' is not in the registry")

    def _run_info(self, e: Dict[str, Any]) -> Tuple[Optional[Path], Dict[str, Any], Dict[str, Any]]:
        d = e.get("_run_dir") or e.get("_prov")
        d = Path(d) if d else None
        cfg: Dict[str, Any] = {}
        if d and (d / "config.yaml").exists():
            try:
                cfg = yaml.safe_load(read_text_shared(d / "config.yaml")) or {}
            except (yaml.YAMLError, OSError):
                cfg = {}
        return d, (e.get("_manifest") or {}), cfg

    def model_record(self, e: Dict[str, Any]) -> Dict[str, Any]:
        d, manifest, cfg = self._run_info(e)
        ev = e.get("eval") or {}
        full = e.get("_eval_full") or {}
        returns = full.get("returns") or ((e.get("_final") or {}).get("returns")) or []
        size = e["_path"].stat().st_size if Path(e["_path"]).exists() else None
        infer = full.get("infer_ms_mean") or (((e.get("_final") or {}).get("inference")) or {}).get("per_action_ms_mean")
        steps = e.get("steps") or 0
        tsec = e.get("train_seconds")
        nq = e.get("n_quantum_parameters") or 0
        npar = e.get("n_parameters") or 0
        rec: Dict[str, Any] = {
            "source": "recorded", "id": e["id"], "name": f"{e['label']} · seed {e['seed']} · {steps} steps", "algorithm": e["algo"], "environment": ui_env(e["env"]),
            "steps": steps, "episodes": manifest.get("episodes"), "seed": e["seed"], "createdAt": e.get("trained_at"), "evalMean": ev.get("mean_return"),
            "evalStd": ev.get("std_return"), "evalEpisodes": ev.get("episodes") or len(returns) or None, "sizeBytes": size,
            "path": os.path.relpath(e["_path"], self.root).replace("\\", "/"), "status": PROV_STATUS.get(e["status"], "incompatible"),
            "provenance": e["badge"], "label": e["label"], "config": cfg or None,
            "stats": {"classicalParams": max(0, npar - nq), "quantumParams": nq, "sizeBytes": size, "inferenceMs": infer,
                      "trainMsPerStep": (tsec / steps * 1000) if tsec and steps else None},
        }
        if e["badge"] == "SAVED EXPERIMENT" and manifest:
            rec["experimentId"] = f"{manifest.get('kind')}:{manifest.get('experiment_name')}"
            rec["experimentCategory"] = category_of(manifest.get("kind"), manifest.get("experiment_name"))
        if e.get("note") and e["status"] not in ("ok", "completed"):
            rec["statusNote"] = e["note"]
        # What can be DONE with this entry (UI guidance only; the backend still enforces the same rules when a request arrives).
        rec["runStatus"] = e.get("status") if e["badge"] == "LIVE TRAINING" else None
        rec["resumable"], rec["resumeNote"] = self._resume_eligibility(e)
        if e["badge"] == "PRETRAINED":
            rec["attempt"] = e.get("attempts", 1)
            rec["selection"] = (e.get("_registered") or {}).get("selection")
        return {k: v for k, v in rec.items() if v is not None}

    def models(self, environment: Optional[str] = None, algorithm: Optional[str] = None) -> List[Dict[str, Any]]:
        slug = slug_of(environment) if environment else None
        return [self.model_record(e) for e in self._entries() if (not slug or e["env"] == slug) and (not algorithm or e["algo"] == algorithm)]

    def active_model(self) -> Dict[str, Any]:
        return {"source": "live", "modelId": self.active_model_id}

    def load_model_api(self, model_id: str) -> Dict[str, Any]:
        load_model(model_id, self.root)  # really loads the weights; raises DemoError on corrupt/mismatched checkpoints
        self.active_model_id = model_id
        return {"source": "live", "modelId": model_id}

    def checkpoints(self, model_id: str) -> List[Dict[str, Any]]:
        e = self._entry(model_id)
        if e["_kind"] == "pretrained":
            return [{"id": f"{model_id}:final", "modelId": model_id, "name": "final (exported demo checkpoint)", "step": e["steps"], "kind": "model-only",
                     "path": os.path.relpath(e["_path"], self.root).replace("\\", "/"), "sizeBytes": e["_path"].stat().st_size, "status": "available", "source": "recorded"}]
        rd = Path(e["_run_dir"])
        man, final = e.get("_manifest") or {}, e.get("_final") or {}
        prog = {}
        try:
            prog = json.loads(read_text_shared(rd / "progress.json"))
        except (OSError, json.JSONDecodeError):
            pass
        out = []
        for fname, name, step, kind in (("last.pt", "last (resumable: weights, optimizer, replay, RNG)", man.get("env_steps"), "full"),
                                        ("best.pt", "best periodic evaluation (model-only; optimistically biased)", None, "model-only"),
                                        ("latest_model.pt", "latest policy snapshot", prog.get("global_step"), "model-only")):
            p = rd / "checkpoints" / fname
            if p.exists():
                out.append({"id": f"{model_id}:{fname[:-3]}", "modelId": model_id, "name": name, "step": step, "kind": kind,
                            "path": os.path.relpath(p, self.root).replace("\\", "/"), "sizeBytes": p.stat().st_size, "status": "available", "source": "recorded"})
        return out

    # ================================================================== experiments / compare
    def _recorded_runs(self) -> List[Dict[str, Any]]:
        """Verified completed runs under outputs/, pretrained provenance, and finished live runs."""
        return [e for e in self._entries() if (e["badge"] in ("SAVED EXPERIMENT", "PRETRAINED") and e["status"] in ("ok", "completed"))
                or (e["badge"] == "LIVE TRAINING" and e["status"] == "completed")]

    def compare_run(self, e: Dict[str, Any]) -> Dict[str, Any]:
        d, manifest, _ = self._run_info(e)
        rows = read_csv_rows(d / "eval.csv") if d else []
        curve = [{"step": int(float(r["global_step"])), "reward": float(r["mean_return"])} for r in rows] or \
                [{"step": c["step"], "reward": c["mean_return"]} for c in (e.get("curve") or [])]
        full = e.get("_eval_full") or {}
        last = full if full.get("returns") else (e.get("_final") or {})
        returns = last.get("returns") or []
        rec = self.model_record(e)
        out = {"source": "recorded", "runId": e["id"], "algorithm": e["algo"], "label": e["label"], "environment": ui_env(e["env"]), "seed": e["seed"],
               "provenance": e["badge"], "curve": curve, "evalRewards": returns, "evalEpisodes": len(returns), "finalEval": last.get("mean_return"),
               "best": max((c["reward"] for c in curve), default=None), "trainTimeSec": e.get("train_seconds"), "stats": rec["stats"]}
        if "experimentId" in rec:
            out["experimentId"] = rec["experimentId"]
        return out

    def compare(self, environment: str, run_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        slug = slug_of(environment)
        return [self.compare_run(e) for e in self._recorded_runs() if e["env"] == slug and (not run_ids or e["id"] in run_ids)]

    def _experiment_groups(self) -> Dict[Tuple[str, str], List[Path]]:
        groups: Dict[Tuple[str, str], List[Path]] = {}
        out_root = self.root / "outputs"
        if out_root.exists():
            for mp in sorted(out_root.rglob(MANIFEST_NAME)):
                m = read_manifest(mp.parent) or {}
                groups.setdefault((m.get("kind", "?"), m.get("experiment_name", "?")), []).append(mp.parent)
        return groups

    def experiments(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        out = []
        for (kind, name), dirs in sorted(self._experiment_groups().items()):
            cat = category_of(kind, name)
            if category and cat != category:
                continue
            mans = [read_manifest(d) or {} for d in dirs]
            done = [m for m in mans if m.get("status") == "completed"]
            recs, excluded = collect_runs(self.root / "outputs" / kind / name, include_noncanonical=True)
            cfgs = []
            for d in dirs:
                try:
                    cfgs.append(yaml.safe_load(read_text_shared(d / "config.yaml")))
                except (OSError, yaml.YAMLError):
                    pass
            varying = []
            probes = (("algorithm", lambda c: c["agent"]["algo"]),
                      ("qubits", lambda c: c["quantum"]["n_qubits"] if c["agent"].get("network") in ("quantum", "classical_bottleneck") else None),
                      ("circuit layers", lambda c: c["quantum"]["n_layers"] if c["agent"].get("network") == "quantum" else None),
                      ("double", lambda c: c["agent"]["double"]), ("dueling", lambda c: c["agent"]["dueling"]),
                      ("prioritized replay", lambda c: c["agent"]["prioritized"]), ("n-step", lambda c: c["agent"]["n_step"]), ("seed", lambda c: c["experiment"]["seed"]))
            for label, getter in probes:
                try:
                    vals = sorted({str(getter(c)) for c in cfgs if getter(c) is not None})
                except (KeyError, TypeError):
                    vals = []
                if len(vals) > 1:
                    varying.append(f"{label} ({', '.join(vals)})")
            sw = (mans[0].get("software") or {}) if mans else {}
            dates = [m.get("finished_at") or m.get("updated_at") for m in mans if m.get("finished_at") or m.get("updated_at")]
            arts = []
            rep = self.root / "analysis" / name / "report.md"
            if rep.exists():
                arts.append({"name": "report.md", "path": os.path.relpath(rep, self.root).replace("\\", "/")})
            fr = []
            for row in summarize(recs):
                base = next((r["algo_base"] for r in recs if r["algo"] == row["algo"]), row["algo"])
                fr.append({"algorithm": base, "factorValue": row["algo"], "environment": ui_env(row["env"]), "mean": row["return_mean"],
                           "std": None if row["return_std"] != row["return_std"] else row["return_std"], "seeds": row["n_seeds"],
                           "successRate": row["success_mean"], "lowSeedCount": bool(row["low_n_warning"]),
                           "evalEpisodes": next((len(r["last"].get("returns", [])) for r in recs if r["algo"] == row["algo"] and r["env"] == row["env"]), 0)})
            out.append({
                "source": "recorded", "id": f"{kind}:{name}", "name": name, "category": cat, "date": max(dates) if dates else None,
                "status": f"{len(done)}/{len(mans)} runs completed" + (" (all)" if len(done) == len(mans) else " (partial)"),
                "algorithms": sorted({m.get("algo") for m in mans if m.get("algo")}), "environments": sorted({ui_env(m["env_slug"]) for m in mans if m.get("env_slug")}),
                "seeds": sorted({m["seed"] for m in mans if "seed" in m}), "changedFactor": "; ".join(varying) or "none (single configuration)",
                "hardware": {k: str(v) for k, v in (("python", sw.get("python")), ("platform", sw.get("platform")), ("torch", sw.get("torch")), ("pennylane", sw.get("pennylane"))) if v},
                "config": {"kind": kind, "trainingSteps": mans[0].get("total_steps_budget") if mans else None, "arms": sorted({m.get("arm") or m.get("algo") for m in mans})},
                "runIds": [f"exp:{os.path.relpath(d, self.root).replace(os.sep, '/')}" for d in dirs], "checkpoints": [], "artifacts": arts, "finalResults": fr,
                "notes": f"Results use verified completed runs only ({len(recs)} verified, {len(excluded)} excluded). "
                         + ("Fewer than 5 seeds on some rows: no ranking should be inferred." if any(r["lowSeedCount"] for r in fr) else ""),
            })
        return out

    def experiment(self, exp_id: str) -> Dict[str, Any]:
        for e in self.experiments():
            if e["id"] == exp_id:
                return e
        raise DemoError(f"Unknown experiment '{exp_id}'")

    def experiment_metrics(self, exp_id: str) -> List[Dict[str, Any]]:
        ids = set(self.experiment(exp_id)["runIds"])
        return [self.compare_run(x) for x in self._recorded_runs() if x["id"] in ids]

    # ================================================================== quantum inspection
    def _loaded(self, model_id: str) -> LoadedModel:
        key = "inspect:" + model_id
        with self._lock:
            if key not in self._cache:
                if len(self._cache) > 10:
                    self._cache.clear()
                self._cache[key] = load_model(model_id, self.root)
            return self._cache[key]

    def _hybrid(self, lm: LoadedModel) -> HybridQuantumQNetwork:
        net = lm.agent.online
        if not isinstance(net, HybridQuantumQNetwork) or not isinstance(net.feature_module, QuantumLayer):
            raise DemoError(f"Model '{lm.id}' ({lm.cfg.agent.algo}) has no quantum circuit to inspect.")
        return net

    def circuit(self, model_id: str) -> Dict[str, Any]:
        lm = self._loaded(model_id)
        net = self._hybrid(lm)
        fm: QuantumLayer = net.feature_module
        circuit = {
            "source": "recorded" if lm.badge != "UNTRAINED" else "live", "modelId": model_id, "provenance": lm.badge, "nQubits": fm.n_qubits, "qubits": fm.n_qubits, "layers": fm.describe(),
            "parameters": fm.parameter_table(), "ansatz": fm.ansatz, "embedding": f"angle embedding, R{fm.embedding_rotation}" + (" with data re-uploading" if fm.reupload else ""),
            "measurement": ("Pauli-Z expectation on every qubit" if fm.measurement == "z" else "Pauli Z, X and Y expectations on every qubit") + f" ({fm.n_features} features)",
            "measuredQubits": list(range(fm.n_qubits)), "differentiation": fm.diff_method, "trainableWeights": bool(fm.q_weights.requires_grad),
            "execution": "classical state-vector simulation (PennyLane default.qubit); no quantum hardware",
            "dueling": lm.cfg.agent.dueling, "nParameters": int(fm.q_weights.numel()),
        }
        if net.separate:
            circuit["note"] = "Dueling with separate circuits: this describes the VALUE-stream circuit; the advantage stream uses a second circuit of identical structure with its own parameters."
        return circuit

    def _obs_info(self, lm: LoadedModel) -> Dict[str, Any]:
        cache = self.__dict__.setdefault("_obs_info_cache", {})
        key = (lm.env_slug, lm.cfg.env.obs_scaling)
        if key not in cache:
            cache[key] = inspector.observation_info(lm.cfg, lm.env_slug)
        return cache[key]

    def _resume_eligibility(self, e: Dict[str, Any]) -> tuple:
        """Mirror of the start-request rule: only an INTERRUPTED live-training run the manager knows, with a full checkpoint, can be resumed."""
        if e["badge"] != "LIVE TRAINING":
            kind = {"PRETRAINED": "a pretrained model", "SAVED EXPERIMENT": "a saved experiment checkpoint"}.get(e["badge"], "a model-only checkpoint")
            return False, f"{kind}: can be watched or evaluated, not resumed"
        rd = e.get("_run_dir")
        run = self.trainer.run_for_dir(Path(rd)) if rd else None
        if run is None:
            return False, "this live run is not known to the training manager"
        st = e.get("status")
        if st != "interrupted":
            return False, f"run status is '{st}': only interrupted runs can be resumed"
        if not (Path(rd) / "checkpoints" / "last.pt").exists():
            return False, "no full resume checkpoint (last.pt) was saved yet"
        return True, "interrupted live run with a resume checkpoint"

    def observation(self, model_id: str, seed: int = 0) -> Dict[str, Any]:
        """Observation description for the model's environment (dimension, labelled features, scaling, maze layout) plus a REAL sample from that environment."""
        lm = self._loaded(model_id)
        info = self._obs_info(lm)
        sample = inspector.sample_real_observation(lm.cfg, int(seed), 0)
        out = {"source": "recorded" if lm.badge != "UNTRAINED" else "live", "modelId": model_id, "provenance": lm.badge, **info,
               "modelInputDim": int(lm.agent.obs_dim), "matchesModel": info["dimension"] == int(lm.agent.obs_dim),
               "sample": {"seed": int(seed), "networkInput": sample, "raw": inspector.network_to_raw(info, sample), "derived": inspector.maze_state(info, sample),
                          "note": "Produced by resetting the real environment; the first observation of an episode."}}
        return out

    def forward(self, body: Dict[str, Any]) -> Dict[str, Any]:
        model_id = body.get("modelId")
        if not model_id:
            raise DemoError("modelId is required")
        lm = self._loaded(model_id)
        net = self._hybrid(lm)
        fm: QuantumLayer = net.feature_module
        slug = lm.env_slug
        info = self._obs_info(lm)
        names = [f["name"] for f in info["features"]]
        want = f"{info['dimension']} finite numbers for {info['envName']} ({', '.join(names)})"
        obs, raw_in = body.get("observation"), body.get("rawObservation")
        if obs is not None and raw_in is not None:
            raise DemoError("Send either 'observation' (the vector the network receives) or 'rawObservation' (the environment's own values), not both.")
        if raw_in is not None:
            if not isinstance(raw_in, list) or len(raw_in) != info["dimension"] or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in raw_in):
                raise DemoError(f"rawObservation must be {want}; received {len(raw_in) if isinstance(raw_in, list) else type(raw_in).__name__}.")
            obs = inspector.raw_to_network(info, [float(v) for v in raw_in])
        if obs is None:
            obs = inspector.sample_real_observation(lm.cfg, int(body.get("seed", 0)), int(body.get("steps", 0)))
        if not isinstance(obs, list) or len(obs) != lm.agent.obs_dim or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in obs):
            raise DemoError(f"Observation must be {want}; received {len(obs) if isinstance(obs, list) else type(obs).__name__}.")
        shots = body.get("shots")
        if shots is not None:
            shots = int(shots)
            if not 1 <= shots <= 1_000_000:
                raise DemoError("shots must be between 1 and 1,000,000")
        x = torch.tensor([obs], dtype=torch.float32)
        was = net.training
        net.eval()
        try:
            with torch.no_grad():
                tr = net.forward_trace(x)
                angles = tr["angles"]
                feats, adv_feats = tr["features"], tr.get("features_advantage")
                if shots:
                    feats = fm.sample_features(angles[0], shots).unsqueeze(0)
                    adv_mod = net.advantage_feature_module
                    adv_feats = adv_mod.sample_features(angles[0], shots).unsqueeze(0) if adv_mod is not None else None
                    dec = net.decode(feats, adv_feats)
                else:
                    dec = {k: tr[k] for k in ("value", "advantage", "q_values") if k in tr}
                probs = fm.probabilities(angles[0], shots) if fm.n_qubits <= 6 else None
        finally:
            net.train(was)
        L = lambda t: [float(v) for v in t.detach().reshape(-1)]  # noqa: E731
        qlist = L(dec["q_values"])
        acts = inspector.ACTION_NAMES.get(slug, [])
        meas: Dict[str, Any] = {"expectations": L(feats), "shots": shots, "exact": not shots,
                                "note": ("Exact expectation values from the simulator's state vector." if not shots else
                                         f"Estimated from {shots} simulated measurement shots; Q-values below are recomputed from these sampled features by the real decoder.")}
        if fm.measurement == "xyz":
            meas["note"] += f" Order: <Z> x{fm.n_qubits}, then <X> x{fm.n_qubits}, then <Y> x{fm.n_qubits}."
        if probs is not None:
            meas["probabilities"] = L(probs)
            meas["basisLabels"] = [format(i, f"0{fm.n_qubits}b") for i in range(2 ** fm.n_qubits)]
        if net.dueling:
            adv = L(dec["advantage"])
            decoded = {"values": L(dec["value"]) + adv, "labels": ["V"] + [f"A({a})" for a in (acts or range(len(adv)))],
                       "note": "Value stream V(f) and advantage stream A(f); Q(s,a) = V + A(a) - mean(A)."}
        else:
            decoded = {"values": qlist, "labels": list(acts), "note": "Classical decoder output (MLP over the measured features): these are the Q-values."}
        out = {
            "source": "recorded" if lm.badge != "UNTRAINED" else "live", "modelId": model_id, "provenance": lm.badge,
            "execution": "classical simulation (PennyLane default.qubit)" + ("; finite-shot sampling" if shots else "; analytic expectation values") + "; no quantum hardware",
            "architecture": {"rawDim": info["dimension"], "networkInputDim": int(lm.agent.obs_dim), "scaling": info["scaling"]["kind"],
                             "encoderHidden": list(lm.cfg.agent.hidden_sizes), "encoderOutDim": int(tr["encoder_out"].shape[-1]), "nQubits": int(fm.n_qubits),
                             "nMeasurements": int(feats.shape[-1]), "decoderHidden": list(getattr(lm.cfg.quantum, "post_hidden", []) or []),
                             "nActions": len(qlist), "actionLabels": list(acts)},
            "stages": {
                "raw": {"values": inspector.network_to_raw(info, [float(v) for v in obs]), "labels": names, "dimension": info["dimension"],
                        "units": [f["unit"] for f in info["features"]], "kinds": [f["kind"] for f in info["features"]],
                        "networkInput": [float(v) for v in obs], "scaling": info["scaling"], "representation": info["representation"],
                        "labelsVerified": info["labelsVerified"], "envName": info["envName"], "envSlug": slug,
                        "derived": inspector.maze_state(info, [float(v) for v in obs]),
                        "note": "The environment's own observation (physical values where the environment scales them for the network)."},
                "preprocessed": {"values": L(tr["encoder_out"]), "note": f"Classical encoder MLP {lm.cfg.agent.hidden_sizes} -> {fm.n_qubits} features"},
                "encoded": {"values": L(angles), "note": f"Rotation angles theta = pi*tanh(z) in (-pi, pi), applied as R{fm.embedding_rotation} on each qubit"},
                "measurement": meas, "decoded": decoded,
                "qValues": {"values": qlist, "selectedAction": int(np.argmax(qlist)), "labels": list(acts)},
            },
        }
        base = self._baseline(slug, obs, lm)
        if base:
            out["baselineQValues"] = base
        return out

    def _baseline(self, slug: str, obs: List[float], lm: LoadedModel) -> Optional[Dict[str, Any]]:
        """Q-values of a separately trained classical DQN for the same environment on the same observation (clearly labelled)."""
        cands = sorted([e for e in self._entries() if e["algo"] == "dqn" and e["env"] == slug and e["badge"] == "PRETRAINED" and e["status"] == "ok"],
                       key=lambda e: str(e.get("trained_at")))
        if not cands or lm.badge == "UNTRAINED":
            return None
        try:
            base = self._loaded(cands[0]["id"])
            q = q_values_of(base.agent, np.asarray(obs, dtype=np.float32))
        except Exception:
            return None
        return {"values": q, "labels": list(inspector.ACTION_NAMES.get(slug, [])),
                "note": f"Q-values of the separately trained classical DQN '{cands[0]['id']}' on the same observation (a different network, not the same weights)."}

    # ================================================================== training
    def config_schema(self, algorithm: str, environment: Optional[str] = None) -> Dict[str, Any]:
        slug = slug_of(environment) if environment else "cartpole"
        return {"source": "live", "algorithm": algorithm, "environment": ui_env(slug), "fields": config_fields(algorithm, slug)}

    def training_start(self, body: Dict[str, Any]) -> Dict[str, Any]:
        rf = body.get("resumeFromModelId")
        if rf:
            e = self._entry(rf)
            run = self.trainer.run_for_dir(Path(e["_run_dir"])) if e.get("_run_dir") and e["badge"] == "LIVE TRAINING" else None
            if run is None:
                raise DemoError("Only interrupted LIVE TRAINING runs can be resumed. Warm-starting a new run from a model-only or saved-experiment checkpoint "
                                "is not supported (resuming and evaluating are deliberately separate operations in this project).")
            self.trainer.start(run.meta["algo"], run.meta["env"], None, resume_run_id=run.id)
            return {"source": "live", "runId": run.id}
        algo, env = body.get("algorithm"), body.get("environment")
        if not algo or not env:
            raise DemoError("algorithm and environment are required")
        run = self.trainer.start(algo, slug_of(env), body.get("config") or {})
        return {"source": "live", "runId": run.id}

    def training_control(self, run_id: str, action: str) -> Dict[str, Any]:
        self.trainer.control(run_id, action)
        return {"source": "live", "runId": run_id, "action": action}

    def training_status(self, run_id: str) -> Dict[str, Any]:
        return self.trainer.event(run_id)

    # ================================================================== watch
    def watch_create(self, body: Dict[str, Any]) -> Dict[str, Any]:
        algo, env = body.get("algorithm"), body.get("environment")
        slug = slug_of(env) if env else None
        model_id = body.get("modelId")
        if model_id:
            lm = load_model(model_id, self.root, expect_env=slug)
            if algo and lm.cfg.agent.algo != algo and lm.meta.get("label") != algo:
                raise DemoError(f"Model '{model_id}' is a '{lm.cfg.agent.algo}' model, not '{algo}'.")
        else:
            if not algo or not slug:
                raise DemoError("algorithm and environment are required when no model is given")
            cfg, agent = make_untrained(algo, slug)
            lm = LoadedModel(f"untrained:{algo}:{slug}", "UNTRAINED", cfg, agent, slug, {"label": algo, "note": "random initial weights (never trained)"})
        with self._lock:
            while len(self.watch) >= WATCH_MAX_SESSIONS:
                self.watch.pop(next(iter(self.watch))).stop()
            sid = "watch-" + uuid.uuid4().hex[:8]
            self.watch[sid] = PlaySession(sid, [lm], lm.env_slug, int(body.get("seed", 0)), 10 ** 9, PlaySession.BASE_FPS, greedy=bool(body.get("greedy", True)), paused=True)
        return {"source": "live", "sessionId": sid, "modelBadge": lm.badge, "modelLabel": lm.label, "modelId": lm.id}

    def _session(self, sid: str) -> PlaySession:
        if sid not in self.watch:
            raise DemoError("Unknown or closed watch session.")
        return self.watch[sid]

    def watch_step(self, sid: str, ev: Dict[str, Any]) -> Dict[str, Any]:
        d = {k: v for k, v in ev.items() if k != "slot"}
        d.update(source="live", sessionId=sid)
        return {k: v for k, v in d.items() if v is not None}

    def watch_state(self, sid: str) -> Dict[str, Any]:
        ev = self._session(sid).latest_event()
        if ev is None:
            raise DemoError("No frame yet; the session is still starting.")
        return self.watch_step(sid, ev)

    def watch_control(self, sid: str, action: str, body: Dict[str, Any]) -> Dict[str, Any]:
        s = self._session(sid)
        if action == "play":
            s.set_fps(PlaySession.BASE_FPS * float(body.get("speed", 1)))
            s.resume()
        elif action == "pause":
            s.pause()
        elif action == "step":
            s.pause()
            s.step_once()
        elif action == "reset":
            s.reset(full=True)
        elif action == "stop":
            s.stop()
            self.watch.pop(sid, None)
        elif action == "record/start":
            slot = s.slots[0]
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{slot.loaded.label}_{s.env_slug}_seed{s.seed}")
            s.start_recording(self.videos_dir / f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}", "mp4", 30)
        elif action == "record/stop":
            return self._finish_recording(sid, s)
        else:
            raise DemoError(f"unknown control '{action}'")
        return {"source": "live"}

    def _finish_recording(self, sid: str, s: PlaySession) -> Dict[str, Any]:
        if not s.recording:
            raise DemoError("This session is not recording.")
        res = s.stop_recording()
        if res.get("frames", 0) < 2:
            Path(res["path"]).unlink(missing_ok=True)
            raise DemoError("Nothing was recorded: run the session while recording is on.")
        slot = s.slots[0]
        name = Path(res["path"]).name
        meta = {"id": name, "sessionId": sid, "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"), "path": f"demo_videos/{name}", "environment": ui_env(s.env_slug),
                "algorithm": slot.loaded.cfg.agent.algo, "modelBadge": slot.loaded.badge, "frames": res["frames"], "format": res["format"],
                "truncated": s.rec_truncated, "fallbackReason": res["fallback_reason"]}
        (self.videos_dir / f"{name}.json").write_text(json.dumps(meta))
        return {"source": "recorded", "recording": {"source": "recorded", **meta, "url": f"/videos/{name}"}}

    def recordings(self) -> List[Dict[str, Any]]:
        if not self.videos_dir.exists():
            return []
        out = []
        for p in sorted(self.videos_dir.glob("*"), key=lambda p: -p.stat().st_mtime):
            if p.suffix not in (".mp4", ".gif"):
                continue
            side = p.with_name(p.name + ".json")
            meta = json.loads(side.read_text()) if side.exists() else {"id": p.name, "path": f"demo_videos/{p.name}",
                                                                        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))}
            out.append({"source": "recorded", **meta, "url": f"/videos/{p.name}", "sizeBytes": p.stat().st_size})
        return out

    def shutdown(self) -> None:
        for s in list(self.watch.values()):
            s.stop()
        self.trainer.shutdown()
