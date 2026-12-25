"""Record REAL agent behaviour (real environment steps, real model actions) to MP4 (imageio-ffmpeg) with GIF fallback."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from ..envs import make_env, render_frame
from ..seeding import derive_seed, preserve_rng_state
from .inspector import ACTION_NAMES
from .registry import DemoError, LoadedModel
from .render import overlay_text
from .session import q_values_of


def caption_frame(frame, label, badge, env_name, ep, episodes, step, ret, action, q):
    """Burn real run information (model, provenance badge, step, return, action, Q-values) into a frame."""
    lines = [f"{label} [{badge}] | {env_name}", f"episode {ep}/{episodes}  step {step}  return {ret:.2f}"]
    if action is not None:
        lines.append(f"action: {action}   Q = [" + ", ".join(f"{v:.2f}" for v in q) + "]")
    return overlay_text(frame, lines)


def _even(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return frame[: h - h % 2, : w - w % 2]


class StreamingRecorder:
    """Writes frames to disk AS THEY ARRIVE (constant memory). MP4 via imageio-ffmpeg; if that is unavailable, falls back to a GIF built
    from a bounded, down-scaled, thinned frame buffer (at most ``MAX_GIF_FRAMES`` frames of <= 360 px width)."""

    MAX_GIF_FRAMES = 300

    def __init__(self, out_base: Path, fmt: str = "mp4", fps: int = 30):
        if fmt not in ("mp4", "gif"):
            raise DemoError("format must be mp4 or gif")
        self.out_base, self.fps, self.fmt, self.n = Path(out_base), fps, fmt, 0
        self.out_base.parent.mkdir(parents=True, exist_ok=True)
        self.reason: Optional[str] = None
        self._writer = None
        self._gif: List[Image.Image] = []
        self._every = 1
        if fmt == "mp4":
            try:
                import imageio.v2 as imageio
                self._writer = imageio.get_writer(str(self.out_base.with_suffix(".mp4")), fps=fps, codec="libx264", quality=7, macro_block_size=1, pixelformat="yuv420p")
            except Exception as e:  # imageio / ffmpeg missing or failing -> GIF fallback
                self._fallback(e)

    def _fallback(self, e: Exception) -> None:
        self.reason = f"MP4 unavailable ({type(e).__name__}: {str(e)[:120]}); saved a GIF instead"
        self._writer = None
        self.fmt = "gif"
        self.out_base.with_suffix(".mp4").unlink(missing_ok=True)

    def append(self, frame: np.ndarray) -> None:
        self.n += 1
        if self._writer is not None:
            try:
                self._writer.append_data(_even(frame))
                return
            except Exception as e:
                self._fallback(e)
        if (self.n - 1) % self._every == 0:
            img = Image.fromarray(frame).convert("RGB")
            if img.width > 360:
                img = img.resize((360, max(1, int(img.height * 360 / img.width))), Image.BILINEAR)
            self._gif.append(img)
            if len(self._gif) > self.MAX_GIF_FRAMES:  # thin: keep every 2nd stored frame, double the sampling stride
                self._gif, self._every = self._gif[::2], self._every * 2

    def close(self) -> Dict[str, Any]:
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception as e:
                self._fallback(e)
        if self.fmt == "mp4":
            path = self.out_base.with_suffix(".mp4")
            return {"path": path, "format": "mp4", "fallback_reason": self.reason, "frames": self.n}
        path = self.out_base.with_suffix(".gif")
        imgs = [im.convert("P", palette=Image.ADAPTIVE) for im in self._gif] or [Image.new("P", (16, 16))]
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 * self._every / self.fps), loop=0)
        self._gif = []
        return {"path": path, "format": "gif", "fallback_reason": self.reason, "frames": len(imgs)}


def record_video(loaded: LoadedModel, env_slug: str, out_dir: Path, seed: int = 0, episodes: int = 1, fmt: str = "mp4", fps: int = 30,
                 max_frames: int = 6000) -> Dict[str, Any]:
    """Run the REAL agent in the REAL environment and stream captioned frames to a video file (constant memory)."""
    if not 1 <= episodes <= 20:
        raise DemoError("episodes must be between 1 and 20")
    t0 = time.time()
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{loaded.label}_{env_slug}_seed{seed}")
    rec = StreamingRecorder(Path(out_dir) / f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}", fmt, fps)
    env = make_env(loaded.cfg.env, render_mode="rgb_array")
    names = ACTION_NAMES.get(env_slug, [])
    returns, lengths, success = [], [], []
    try:
        with preserve_rng_state(), loaded.agent.eval_mode():
            for ep in range(episodes):
                obs, _ = env.reset(seed=derive_seed(seed, "demo_record", ep))
                ret, step, done, last = 0.0, 0, False, None
                rec.append(caption_frame(render_frame(env), loaded.label, loaded.badge, loaded.cfg.env.name, ep + 1, episodes, 0, 0.0, None, None))
                frame = None
                while not done and rec.n < max_frames:
                    a = loaded.agent.greedy_action(obs)
                    q = q_values_of(loaded.agent, obs)
                    obs, r, term, trunc, info = env.step(a)
                    ret += float(r); step += 1
                    done, last = bool(term or trunc), info
                    frame = caption_frame(render_frame(env), loaded.label, loaded.badge, loaded.cfg.env.name, ep + 1, episodes, step, ret, names[a] if names else a, q)
                    rec.append(frame)
                if last and done:
                    returns.append(float(last["episode_return"])); lengths.append(int(last["episode_length"])); success.append(bool(last["is_success"]))
                    for _ in range(8):  # linger on the final frame
                        rec.append(frame)
                if rec.n >= max_frames:
                    break
    finally:
        env.close()
        res = rec.close()
    return {**res, "path": str(res["path"]), "name": Path(res["path"]).name, "episodes": episodes, "seed": seed, "model_id": loaded.id, "badge": loaded.badge,
            "bytes": Path(res["path"]).stat().st_size, "seconds": time.time() - t0, "returns": returns, "lengths": lengths, "success": success}
