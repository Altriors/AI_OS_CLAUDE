"""Record real agent behaviour to MP4 (GIF fallback) without the dashboard.

  python scripts/record_video.py --model pre:cartpole_hqdqn_s2000 --episodes 2
  python scripts/record_video.py --checkpoint demo_models/cartpole_dqn_s2000.pt --episodes 1 --format gif
Videos are written to demo_videos/. Every frame comes from a real environment step driven by the model's real action.
"""
import _bootstrap  # noqa: F401
import argparse
import sys

from uhqdqn.demo import paths
from uhqdqn.demo.record import record_video
from uhqdqn.demo.registry import DemoError, LoadedModel, list_models, load_checkpoint_agent, load_model


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--model", help="registry id, e.g. pre:cartpole_hqdqn_s2000 (see --list)")
    g.add_argument("--checkpoint", help="path to a checkpoint file")
    p.add_argument("--list", action="store_true", help="list registered models and exit")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--format", default="mp4", choices=["mp4", "gif"])
    p.add_argument("--out", default=str(paths.DEMO_VIDEOS_DIR))
    a = p.parse_args()
    if a.list:
        for m in list_models():
            print(f"{m['id']:60s} {m['badge']:17s} {m['status']}")
        return 0
    try:
        if a.model:
            lm = load_model(a.model)
        elif a.checkpoint:
            cfg, agent, slug, _ = load_checkpoint_agent(a.checkpoint)
            lm = LoadedModel(f"file:{a.checkpoint}", "UNTRAINED" if False else "SAVED EXPERIMENT", cfg, agent, slug, {"label": cfg.agent.algo})
        else:
            p.error("give --model or --checkpoint (or --list)")
        res = record_video(lm, lm.env_slug, a.out, a.seed, a.episodes, a.format)
    except DemoError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"Saved {res['path']} ({res['format']}, {res['frames']} frames, returns {['%.1f' % r for r in res['returns']]})")
    if res.get("fallback_reason"):
        print("NOTE:", res["fallback_reason"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
