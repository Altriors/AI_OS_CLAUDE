"""Matplotlib plots (Agg backend) generated strictly from aggregated real results."""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..config import all_env_slugs  # noqa: E402
from .aggregate import label_sort_key  # noqa: E402

COLORS = {"dqn": "#1f77b4", "double_dqn": "#2ca02c", "hqdqn": "#d62728", "rainbow": "#9467bd"}
LABELS = {"dqn": "DQN", "double_dqn": "Double DQN", "hqdqn": "HQDQN", "rainbow": "Rainbow"}


def color_for(label: str):
    return COLORS.get(label) or plt.cm.tab20(zlib.crc32(label.encode()) % 20)


def name_for(label: str) -> str:
    return LABELS.get(label, label)


def _labels(keys, env) -> List[str]:
    return sorted({k[1] for k in keys if k[0] == env}, key=label_sort_key)


def plot_learning_curves(curves: Dict[Tuple[str, str], Dict[str, np.ndarray]], out_dir: Path) -> List[Path]:
    paths = []
    for env in all_env_slugs():
        have = _labels(curves, env)
        if not have:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for a in have:
            c = curves[(env, a)]
            n = int(c["n"][0])
            for ax, m, s in ((axes[0], "return_mean", "return_std"), (axes[1], "success_mean", "success_std")):
                ax.plot(c["steps"], c[m], color=color_for(a), label=f"{name_for(a)} (n={n})")
                ax.fill_between(c["steps"], c[m] - c[s], c[m] + c[s], color=color_for(a), alpha=0.12)
        axes[0].set_ylabel("evaluation return (mean ± std over seeds)")
        axes[1].set_ylabel("evaluation success rate (mean ± std over seeds)")
        for ax in axes:
            ax.set_xlabel("training environment steps")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.suptitle(all_env_slugs()[env])
        fig.tight_layout()
        p = Path(out_dir) / f"learning_curves_{env}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)
    return paths


def plot_final_performance(records: List[Dict[str, Any]], summary: List[Dict[str, Any]], out_dir: Path) -> List[Path]:
    envs = [e for e in all_env_slugs() if any(r["env"] == e for r in summary)]
    if not envs:
        return []
    fig, axes = plt.subplots(len(envs), 1, figsize=(max(7, 0.7 * len({r["algo"] for r in summary}) + 3), 3.4 * len(envs)), squeeze=False)
    for ax, env in zip(axes.ravel(), envs):
        rows = sorted([r for r in summary if r["env"] == env], key=lambda r: label_sort_key(r["algo"]))
        ax.set_title(all_env_slugs()[env])
        for i, r in enumerate(rows):
            err = None
            if r["n_seeds"] >= 2:
                err = [[r["return_mean"] - r["return_ci_low"]], [r["return_ci_high"] - r["return_mean"]]]
            ax.bar(i, r["return_mean"], color=color_for(r["algo"]), alpha=0.75, yerr=err, capsize=3)
            pts = [x["last"]["mean_return"] for x in records if x["env"] == env and x["algo"] == r["algo"]]
            ax.scatter([i] * len(pts), pts, color="k", s=10, zorder=3)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([name_for(r["algo"]) for r in rows], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("final return (last ckpt)")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Final evaluation return: mean, 95% bootstrap CI over seeds, individual seeds (dots)")
    fig.tight_layout()
    p = Path(out_dir) / "final_performance.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return [p]


def plot_runtime(summary: List[Dict[str, Any]], out_dir: Path) -> List[Path]:
    if not summary:
        return []
    envs = [e for e in all_env_slugs() if any(r["env"] == e for r in summary)]
    labels = sorted({r["algo"] for r in summary}, key=label_sort_key)
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(labels) * len(envs) + 3), 4))
    w = 0.8 / max(len(labels), 1)
    for j, a in enumerate(labels):
        vals = [next((r["runtime_train_s_mean"] for r in summary if r["env"] == e and r["algo"] == a), np.nan) for e in envs]
        ax.bar(np.arange(len(envs)) + j * w, vals, w, color=color_for(a), label=name_for(a))
    ax.set_xticks(np.arange(len(envs)) + 0.4 - w / 2)
    ax.set_xticklabels([all_env_slugs()[e] for e in envs], fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("mean training wall-clock (s), log scale")
    ax.set_title("Compute cost (hybrid models = classical simulation of the circuit)")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = Path(out_dir) / "runtime.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return [p]


def plot_effects(rows: List[Dict[str, Any]], out_dir: Path) -> List[Path]:
    """Effect of each improvement on final return: classical family vs hybrid family (bars with paired-bootstrap CIs)."""
    if not rows:
        return []
    envs = sorted({r["env"] for r in rows}, key=list(all_env_slugs()).index)
    fig, axes = plt.subplots(1, len(envs), figsize=(6 * len(envs), 4), squeeze=False)
    for ax, env in zip(axes.ravel(), envs):
        rs = [r for r in rows if r["env"] == env]
        x = np.arange(len(rs))
        for off, key, col, lab in ((-0.2, "effect_classical", "#1f77b4", "classical (X - DQN)"), (0.2, "effect_hybrid", "#d62728", "hybrid (X-HQDQN - HQDQN)")):
            err = [[max(r[key] - r[key + "_ci_low"], 0) if r[key + "_ci_low"] == r[key + "_ci_low"] else 0 for r in rs],
                   [max(r[key + "_ci_high"] - r[key], 0) if r[key + "_ci_high"] == r[key + "_ci_high"] else 0 for r in rs]]
            ax.bar(x + off, [r[key] for r in rs], 0.4, color=col, label=lab, yerr=err, capsize=3, alpha=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['improvement']}\n(n={r['n_seeds']})" for r in rs])
        ax.set_title(all_env_slugs()[env])
        ax.set_ylabel(f"change in final {rs[0]['metric']} (paired over seeds)")
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Do classical DQN improvements transfer to the hybrid model? (95% bootstrap CI)")
    fig.tight_layout()
    p = Path(out_dir) / "improvement_effects.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return [p]


def plot_scaling(rows: List[Dict[str, Any]], vary: str, out_dir: Path) -> List[Path]:
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(6, 4))
    for env in sorted({r["env"] for r in rows}, key=list(all_env_slugs()).index):
        rs = [r for r in rows if r["env"] == env]
        yerr = None
        if all(r["n_seeds"] >= 2 for r in rs):
            yerr = [[r["return_mean"] - r["return_ci_low"] for r in rs], [r["return_ci_high"] - r["return_mean"] for r in rs]]
        ax.errorbar([r[vary] for r in rs], [r["return_mean"] for r in rs], yerr=yerr, marker="o", capsize=3, label=all_env_slugs()[env])
    ax.set_xlabel(vary)
    ax.set_ylabel("final return (mean, 95% CI over seeds)")
    ax.set_xticks(sorted({r[vary] for r in rows}))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = Path(out_dir) / f"scaling_{vary}.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return [p]
