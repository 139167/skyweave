"""Command-line entry points for the first Skyweave vertical slice."""

from __future__ import annotations

import argparse
import json

from .core.simulation import SCENARIOS, run_episode
from .core.skills import SkillLibrary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skyweave")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Run an interpretable 1v1 scenario.")
    demo.add_argument(
        "--scenario",
        choices=sorted(SCENARIOS),
        default="wvr",
        help="Scenario name.",
    )
    demo.add_argument(
        "--backend",
        choices=("kinematic", "jsbsim"),
        default="kinematic",
        help="Flight-dynamics backend.",
    )
    demo.add_argument("--steps", type=int, default=8, help="Maximum decision steps.")
    demo.add_argument("--trace", type=str, default=None, help="Optional JSONL trace path.")

    pilot = subparsers.add_parser("pilot", help="Fly a continuous simulated 1v1 sortie.")
    pilot.add_argument("--seed", type=int, default=42)
    pilot.add_argument("--start", default="standard", help="BVR start kind or visual for WVR.")
    pilot.add_argument("--policy", choices=("auto", "ppo", "bfm", "bfm_v3", "wvr", "rules"), default="auto")
    pilot.add_argument("--opponent", choices=("auto", "ppo", "bfm", "bfm_v3", "wvr", "rules"), default="auto")
    pilot.add_argument("--weights", default="artifacts")
    pilot.add_argument("--orders", help="JSON array of timed blue commands")
    pilot.add_argument("--output", default="runs/pilot", help="Folder for flight.json and replay.html")
    pilot.add_argument("--live", action="store_true", help="Open a loopback-only command console")
    pilot.add_argument("--port", type=int, default=8765)

    lessons = subparsers.add_parser(
        "pilot-lessons", help="Run flight-control lessons and recorded WVR/BVR combat checks."
    )
    lessons.add_argument("--policy", choices=("auto", "ppo", "bfm", "bfm_v3", "wvr", "rules"), default="rules")
    lessons.add_argument("--opponent", choices=("auto", "ppo", "bfm", "bfm_v3", "wvr", "rules"), default="rules")
    lessons.add_argument("--weights", default="artifacts")
    lessons.add_argument("--seed", type=int, default=42)
    lessons.add_argument("--output", default="runs/pilot/lessons")

    pilot_video = subparsers.add_parser(
        "pilot-video", help="Render a continuous BVR/WVR Sortie directly to MP4."
    )
    pilot_video.add_argument("--policy", choices=("auto", "ppo", "bfm", "bfm_v3", "wvr", "rules"), default="rules")
    pilot_video.add_argument("--opponent", choices=("auto", "ppo", "bfm", "bfm_v3", "wvr", "rules"), default="rules")
    pilot_video.add_argument("--weights", default="artifacts")
    pilot_video.add_argument("--seed", type=int, default=42)
    pilot_video.add_argument("--start", default="standard")
    pilot_video.add_argument("--width", type=int, default=1280)
    pilot_video.add_argument("--height", type=int, default=720)
    pilot_video.add_argument("--fps", type=int, default=6)
    pilot_video.add_argument("--output", default="runs/pilot/sortie.mp4")

    pilot_bridge = subparsers.add_parser(
        "pilot-bridge",
        help="Serve an authorized telemetry source over loopback Pilot Bridge HTTP.",
    )
    pilot_bridge.add_argument(
        "--policy", choices=("auto", "ppo", "bfm", "bfm_v3", "wvr", "rules"), default="bfm"
    )
    pilot_bridge.add_argument("--weights", default="artifacts")
    pilot_bridge.add_argument("--port", type=int, default=8766)
    pilot_bridge.add_argument("--token-env", default="SKYWEAVE_BRIDGE_TOKEN")
    pilot_bridge.add_argument("--max-packet-age", type=float, default=0.5)
    pilot_bridge.add_argument("--ttl", type=float, default=0.5)

    subparsers.add_parser("list-skills", help="Print registered skill specifications.")

    rotation = subparsers.add_parser(
        "audit-wvr-rotation", help="Compare WVR pilot requests at fixed controls (0027)."
    )
    rotation.add_argument("--checkpoint", required=True)
    rotation.add_argument("--episodes", type=int, default=32)
    rotation.add_argument("--seed", type=int, default=972700)
    rotation.add_argument("--max-time", type=float, default=90.0)
    rotation.add_argument("--output", default="runs/validation/0027/rotation.json")

    for name, number, seed, description in (
        ("observations", "0028", 982800, "Compare WVR v2/v3 observations without a model."),
        ("visual", "0029", 992900, "Audit v4 visual history and filtered measurement errors."),
    ):
        audit = subparsers.add_parser(f"audit-wvr-{name}", help=f"{description} ({number})")
        audit.add_argument("--episodes", type=int, default=32)
        audit.add_argument("--seed", type=int, default=seed)
        audit.add_argument("--max-time", type=float, default=30.0)
        audit.add_argument("--output", default=f"runs/validation/{number}/{name}.json")

    validate = subparsers.add_parser(
        "validate-heading", help="Run the paired heading revisions benchmark (0026)."
    )
    validate.add_argument("--backend", choices=("kinematic", "jsbsim", "both"), default="both")
    validate.add_argument("--output", default="runs/validation/0026/heading")

    for name, number, description in (
        ("orders", "0030", "Replay delayed, replaced and cancelled flight orders."),
        ("recall", "0031", "Compare visual recall across flight order changes."),
    ):
        validation = subparsers.add_parser(f"validate-{name}", help=f"{description} ({number})")
        validation.add_argument("--backend", choices=("kinematic", "jsbsim", "both"), default="kinematic")
        validation.add_argument("--output", default=f"runs/validation/{number}/{name}.json")
        if name == "recall":
            validation.add_argument("--seed", type=int, default=103100)

    tracking = subparsers.add_parser(
        "validate-order-tracking",
        help="Measure closed-loop settling after single and continuous order changes (0039).",
    )
    tracking.add_argument("--backend", choices=("kinematic", "jsbsim", "both"), default="both")
    tracking.add_argument(
        "--jsbsim-controller", choices=("legacy", "v2", "v3"), default="legacy"
    )
    tracking.add_argument("--output", default="runs/validation/0039/tracking.json")

    generalization = subparsers.add_parser(
        "validate-order-generalization",
        help="Test sustained tracking on the held-out 0041 order schedule.",
    )
    generalization.add_argument("--backend", choices=("kinematic", "jsbsim", "both"), default="both")
    generalization.add_argument(
        "--jsbsim-controller", choices=("legacy", "v2", "v3"), default="v2"
    )
    generalization.add_argument(
        "--output", default="runs/validation/0041/generalization.json"
    )

    probe = subparsers.add_parser(
        "probe-orders", help="Train and compare order-state memory classifiers (0032)."
    )
    probe.add_argument("--seed", type=int, default=103200)
    probe.add_argument("--runs", type=int, default=3)
    probe.add_argument("--output", default="runs/validation/0032/probe.json")

    retention = subparsers.add_parser(
        "probe-retention", help="Measure forgetting and archive both order exams (0033)."
    )
    retention.add_argument("--seed", type=int, default=103300)
    retention.add_argument("--runs", type=int, default=3)
    retention.add_argument("--output", default="runs/validation/0033/retention.json")
    verify = subparsers.add_parser(
        "verify-retention", help="Regrade archived order classifiers without training (0033)."
    )
    verify.add_argument("report", nargs="?", default="runs/validation/0033/retention.json")
    audit = subparsers.add_parser(
        "audit-retention", help="Check unused order histories for receipt-time errors (0033)."
    )
    audit.add_argument("report", nargs="?", default="runs/validation/0033/retention.json")
    audit.add_argument("--output", help="Defaults to receipts.json next to the archive.")
    recovery = subparsers.add_parser(
        "audit-recovery", help="Measure immediate and delayed errors in frozen probes (0034)."
    )
    recovery.add_argument("report", nargs="?", default="runs/validation/0033/retention.json")
    recovery.add_argument("--output", help="Defaults to recovery.json next to the archive.")
    recovery.add_argument("--check", action="store_true", help="Regrade and compare without writing.")
    timing = subparsers.add_parser(
        "audit-timing", help="Compare paired silent intervals in frozen probes (0035)."
    )
    timing.add_argument("report", nargs="?", default="runs/validation/0033/retention.json")
    timing.add_argument("--output", help="Defaults to timing.json next to the archive.")
    timing.add_argument("--check", action="store_true", help="Regrade and compare without writing.")
    windows = subparsers.add_parser(
        "audit-windows", help="Track paired classifier errors and recoveries to tick 512 (0036)."
    )
    windows.add_argument("report", nargs="?", default="runs/validation/0036/new/retention.json")
    windows.add_argument("--output", help="Defaults to windows.json next to the archive.")
    windows.add_argument("--check", action="store_true", help="Regrade and compare without writing.")
    readout = subparsers.add_parser(
        "audit-readout", help="Diagnose frozen GRU states with grouped readouts (0037)."
    )
    readout.add_argument("report", nargs="?", default="runs/validation/0036/new/retention.json")
    readout.add_argument("--output", help="Defaults to readout.json next to the archive.")
    readout.add_argument("--check", action="store_true", help="Regrade and compare without writing.")
    transfer = subparsers.add_parser(
        "audit-transfer", help="Test a frozen assignment threshold across silent intervals (0038)."
    )
    transfer.add_argument("report", nargs="?", default="runs/validation/0038/retention.json")
    transfer.add_argument("--output", help="Defaults to transfer.json next to the archive.")
    transfer.add_argument("--check", action="store_true", help="Regrade and compare without writing.")

    train = subparsers.add_parser("train", help="Train the WVR guns PPO baseline.")
    train.add_argument(
        "--config",
        type=str,
        default=None,
        help="Load PPOConfig from a JSON file; other training options are ignored.",
    )
    train.add_argument("--backend", choices=("kinematic", "jsbsim"), default="kinematic")
    train.add_argument(
        "--observation-mode",
        choices=("privileged", "sensor"),
        default="privileged",
        help="Use noisy visual-track estimates instead of target ground truth.",
    )
    train.add_argument("--steps", type=int, default=20_000)
    train.add_argument("--num-envs", type=int, default=8)
    train.add_argument("--rollout-steps", type=int, default=64)
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--output", type=str, default="runs/ppo_wvr")
    train.add_argument("--eval-episodes", type=int, default=10)
    train.add_argument("--bc-steps", type=int, default=16384)
    train.add_argument("--bc-epochs", type=int, default=120)
    train.add_argument("--dagger-rounds", type=int, default=2)
    train.add_argument("--dagger-steps", type=int, default=8192)
    train.add_argument("--dagger-epochs", type=int, default=40)
    train.add_argument(
        "--no-bc",
        action="store_true",
        help="Disable behavior-cloning warm start from the rule expert.",
    )
    train.add_argument(
        "--no-randomize",
        action="store_true",
        help="Disable randomized initial WVR scenarios.",
    )

    evaluate = subparsers.add_parser("eval", help="Evaluate a PPO checkpoint.")
    evaluate.add_argument("--checkpoint", type=str, required=True)
    evaluate.add_argument("--episodes", type=int, default=20)
    evaluate.add_argument("--seed", type=int, default=10_000)
    evaluate.add_argument("--backend", choices=("kinematic", "jsbsim"), default="kinematic")
    evaluate.add_argument(
        "--no-randomize",
        action="store_true",
        help="Evaluate on the fixed WVR scenario.",
    )

    replay = subparsers.add_parser(
        "replay",
        help="Render a real simulation episode to an MP4 replay video.",
    )
    replay.add_argument("--policy", choices=("ppo", "rule", "random"), default="ppo")
    replay.add_argument("--checkpoint", type=str, default=None)
    replay.add_argument("--scenario", choices=sorted(SCENARIOS), default="wvr")
    replay.add_argument("--backend", choices=("kinematic", "jsbsim"), default="kinematic")
    replay.add_argument("--seed", type=int, default=10_000)
    replay.add_argument(
        "--randomize",
        action="store_true",
        help="Use a randomized initial WVR scenario.",
    )
    replay.add_argument("--max-steps", type=int, default=160)
    replay.add_argument("--fps", type=int, default=20)
    replay.add_argument("--width", type=int, default=1280)
    replay.add_argument("--height", type=int, default=720)
    replay.add_argument("--output", type=str, default="runs/replays/replay.mp4")
    replay.add_argument("--poster", type=str, default=None)
    replay.add_argument("--title", type=str, default="Skyweave Simulation Replay")

    ffa_train = subparsers.add_parser(
        "ffa-train",
        help="Fine-tune a WVR policy in 4-way free-for-all combat.",
    )
    ffa_train.add_argument(
        "--config",
        type=str,
        default=None,
        help="Load PPOConfig from JSON; PPO training flags are then ignored.",
    )
    ffa_train.add_argument("--steps", type=int, default=100_000)
    ffa_train.add_argument("--num-envs", type=int, default=8)
    ffa_train.add_argument("--rollout-steps", type=int, default=64)
    ffa_train.add_argument("--n-agents", type=int, default=4)
    ffa_train.add_argument("--seed", type=int, default=0)
    ffa_train.add_argument(
        "--init-checkpoint",
        type=str,
        default="artifacts/ppo_wvr_smooth_best.pt",
    )
    ffa_train.add_argument(
        "--from-scratch",
        action="store_true",
        help="Ignore the pretrained WVR prior and train a standard actor from random weights.",
    )
    ffa_train.add_argument("--output", type=str, default="runs/ffa_ppo")
    ffa_train.add_argument("--eval-episodes", type=int, default=20)
    ffa_train.add_argument("--eval-interval", type=int, default=20_000)
    ffa_train.add_argument("--save-interval", type=int, default=20_000)
    ffa_train.add_argument("--behavior-coef", type=float, default=0.01)
    ffa_train.add_argument("--learning-rate", type=float, default=None)
    ffa_train.add_argument("--gamma", type=float, default=0.998)
    ffa_train.add_argument("--ent-coef", type=float, default=0.0)
    ffa_train.add_argument("--epochs", type=int, default=4)
    ffa_train.add_argument("--init-std", type=float, default=0.08)
    ffa_train.add_argument("--target-kl", type=float, default=0.02)
    ffa_train.add_argument(
        "--selfplay-fraction",
        type=float,
        default=0.0,
        help="Fraction of opponents sampled from the frozen policy league.",
    )
    ffa_train.add_argument(
        "--league-checkpoints",
        action="append",
        default=None,
        help="Extra frozen policy checkpoint added to the opponent league; repeatable.",
    )
    ffa_train.add_argument("--league-size", type=int, default=8)
    ffa_train.add_argument("--snapshot-interval", type=int, default=30)
    ffa_train.add_argument(
        "--duel-fraction",
        type=float,
        default=0.0,
        help="Fraction of training environments that start as close turning duels.",
    )
    ffa_train.add_argument(
        "--residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze the 1v1 actor and train only an FFA-context residual head.",
    )
    ffa_train.add_argument("--opponent-min-g", type=float, default=7.0)
    ffa_train.add_argument("--opponent-max-g", type=float, default=7.0)
    ffa_train.add_argument(
        "--control-mode",
        choices=("heading", "rate"),
        default="heading",
        help="Interpret heading action as target offset or normalized turn rate.",
    )
    ffa_train.add_argument("--turn-rate-gain", type=float, default=1.0)
    ffa_train.add_argument(
        "--target-selection-mode",
        choices=("nearest", "vulnerable", "third_party", "energy"),
        default="nearest",
    )
    ffa_train.add_argument(
        "--reward-mode",
        choices=("combat", "win"),
        default="combat",
    )
    ffa_train.add_argument(
        "--fleet-selfplay",
        action="store_true",
        help="Control every aircraft with the shared learner policy simultaneously.",
    )

    ffa_eval = subparsers.add_parser(
        "ffa-eval",
        help="Evaluate a policy against independent rule opponents in FFA.",
    )
    ffa_eval.add_argument("--checkpoint", type=str, required=True)
    ffa_eval.add_argument("--episodes", type=int, default=100)
    ffa_eval.add_argument("--seed", type=int, default=10_000)
    ffa_eval.add_argument("--n-agents", type=int, default=4)
    ffa_eval.add_argument(
        "--control-mode",
        choices=("heading", "rate"),
        default=None,
    )
    ffa_eval.add_argument("--turn-rate-gain", type=float, default=None)
    ffa_eval.add_argument(
        "--target-selection-mode",
        choices=("nearest", "vulnerable", "third_party", "energy"),
        default=None,
    )
    ffa_eval.add_argument("--reward-mode", choices=("combat", "win"), default=None)

    ffa_replay = subparsers.add_parser(
        "ffa-replay",
        help="Render a real 4-way FFA episode to a 3D MP4 replay.",
    )
    ffa_replay.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/ppo_ffa_residual.pt",
    )
    ffa_replay.add_argument("--seed", type=int, default=10_000)
    ffa_replay.add_argument("--n-agents", type=int, default=4)
    ffa_replay.add_argument("--fps", type=int, default=10)
    ffa_replay.add_argument(
        "--control-mode",
        choices=("heading", "rate"),
        default=None,
    )
    ffa_replay.add_argument("--turn-rate-gain", type=float, default=None)
    ffa_replay.add_argument(
        "--target-selection-mode",
        choices=("nearest", "vulnerable", "third_party", "energy"),
        default=None,
    )
    ffa_replay.add_argument("--reward-mode", choices=("combat", "win"), default=None)
    ffa_replay.add_argument("--width", type=int, default=1280)
    ffa_replay.add_argument("--height", type=int, default=720)
    ffa_replay.add_argument(
        "--output",
        type=str,
        default="artifacts/videos/ffa_residual_3d.mp4",
    )
    ffa_replay.add_argument(
        "--poster",
        type=str,
        default="artifacts/videos/ffa_residual_3d.png",
    )
    ffa_replay.add_argument(
        "--title",
        type=str,
        default="Skyweave | 4-Way FFA | Residual BFM Policy",
    )

    bvr_train = subparsers.add_parser(
        "bvr-train",
        help="Behavior-clone the interpretable BVR rule pilot, then fine-tune with PPO.",
    )
    bvr_train.add_argument(
        "--config",
        type=str,
        default=None,
        help="Load PPOConfig from JSON; PPO flags are then ignored.",
    )
    bvr_train.add_argument("--steps", type=int, default=40_000)
    bvr_train.add_argument("--num-envs", type=int, default=8)
    bvr_train.add_argument("--rollout-steps", type=int, default=64)
    bvr_train.add_argument("--epochs", type=int, default=2)
    bvr_train.add_argument("--seed", type=int, default=0)
    bvr_train.add_argument("--gamma", type=float, default=0.995)
    bvr_train.add_argument("--learning-rate", type=float, default=1e-4)
    bvr_train.add_argument("--behavior-coef", type=float, default=0.20)
    bvr_train.add_argument("--init-std", type=float, default=0.12)
    bvr_train.add_argument(
        "--wvr-transition-bonus",
        type=float,
        default=0.25,
        help=(
            "Terminal value assigned to a clean WVR hand-off during BVR "
            "training. Raise it when a reliable WVR continuation expert exists."
        ),
    )
    bvr_train.add_argument("--bc-steps", type=int, default=8_192)
    bvr_train.add_argument("--bc-epochs", type=int, default=60)
    bvr_train.add_argument("--dagger-rounds", type=int, default=1)
    bvr_train.add_argument("--dagger-steps", type=int, default=4_096)
    bvr_train.add_argument("--dagger-epochs", type=int, default=20)
    bvr_train.add_argument("--eval-episodes", type=int, default=10)
    bvr_train.add_argument("--eval-interval", type=int, default=5_000)
    bvr_train.add_argument("--save-interval", type=int, default=5_000)
    bvr_train.add_argument("--init-checkpoint", type=str, default=None)
    bvr_train.add_argument(
        "--observation-mode",
        choices=("privileged", "sensor"),
        default="privileged",
        help=(
            "Policy input mode. 'sensor' exposes only noisy/delayed radar "
            "tracks and RWR estimates, never target ground truth."
        ),
    )
    bvr_train.add_argument("--output", type=str, default="runs/bvr_ppo")
    bvr_train.add_argument(
        "--no-randomize",
        action="store_true",
        help="Disable randomized initial BVR geometry.",
    )

    bvr_eval = subparsers.add_parser(
        "bvr-eval",
        help="Evaluate a BVR checkpoint against rule and random baselines.",
    )
    bvr_eval.add_argument("--checkpoint", type=str, required=True)
    bvr_eval.add_argument("--episodes", type=int, default=100)
    bvr_eval.add_argument("--seed", type=int, default=10_000)
    bvr_eval.add_argument("--output", type=str, default=None)
    bvr_eval.add_argument(
        "--no-randomize",
        action="store_true",
        help="Evaluate only the fixed 80 km head-on geometry.",
    )

    bvr_replay = subparsers.add_parser(
        "bvr-replay",
        help="Render a real 1v1 BVR missile episode to a 3D MP4 replay.",
    )
    bvr_replay.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/ppo_bvr_missile.pt",
    )
    bvr_replay.add_argument("--seed", type=int, default=20_028)
    bvr_replay.add_argument("--fps", type=int, default=10)
    bvr_replay.add_argument("--width", type=int, default=1280)
    bvr_replay.add_argument("--height", type=int, default=720)
    bvr_replay.add_argument(
        "--view-aircraft",
        choices=("none", "blue", "red"),
        default="none",
        help=(
            "Select an aircraft and render its onboard sensor station only. "
            "'none' keeps the omniscient 3D replay."
        ),
    )
    bvr_replay.add_argument(
        "--output",
        type=str,
        default="artifacts/videos/bvr_missile_3d.mp4",
    )
    bvr_replay.add_argument(
        "--poster",
        type=str,
        default="artifacts/videos/bvr_missile_3d.png",
    )
    bvr_replay.add_argument(
        "--title",
        type=str,
        default="Skyweave | 1v1 BVR | Active-Radar Missile Slice",
    )

    bvr_viewer = subparsers.add_parser(
        "bvr-viewer",
        help=(
            "Export an offline interactive replay with global, attached-aircraft "
            "and onboard-sensor views plus blue/red selection."
        ),
    )
    bvr_viewer.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/ppo_bvr_sensor.pt",
    )
    bvr_viewer.add_argument("--seed", type=int, default=20_006)
    bvr_viewer.add_argument(
        "--initial-view",
        choices=("global", "chase", "sensor"),
        default="global",
    )
    bvr_viewer.add_argument(
        "--initial-aircraft",
        choices=("blue", "red"),
        default="blue",
    )
    bvr_viewer.add_argument(
        "--title",
        type=str,
        default="Skyweave | Interactive BVR Replay",
    )
    bvr_viewer.add_argument(
        "--output",
        type=str,
        default="artifacts/viewer/bvr_interactive.html",
    )

    duel_train = subparsers.add_parser(
        "bvr-duel-train",
        help=(
            "Train the sensor-only discrete tactical-option BVR duel policy "
            "(BC warm start plus PPO)."
        ),
    )
    duel_train.add_argument("--steps", type=int, default=40_000)
    duel_train.add_argument("--num-envs", type=int, default=8)
    duel_train.add_argument("--rollout-steps", type=int, default=128)
    duel_train.add_argument("--bc-steps", type=int, default=24_000)
    duel_train.add_argument("--bc-epochs", type=int, default=60)
    duel_train.add_argument("--bc-launch-weight", type=float, default=1.0)
    duel_train.add_argument("--dagger-rounds", type=int, default=0)
    duel_train.add_argument("--dagger-steps", type=int, default=16_384)
    duel_train.add_argument("--dagger-epochs", type=int, default=12)
    duel_train.add_argument("--init-checkpoint")
    duel_train.add_argument("--learning-rate", type=float, default=1.2e-4)
    duel_train.add_argument("--behavior-coef", type=float, default=0.25)
    duel_train.add_argument("--entropy-coef", type=float, default=0.001)
    duel_train.add_argument("--eval-interval", type=int, default=4_096)
    duel_train.add_argument("--eval-episodes", type=int, default=8)
    duel_train.add_argument("--seed", type=int, default=41)
    duel_train.add_argument("--max-time", type=float, default=210.0)
    duel_train.add_argument(
        "--observation-schema",
        choices=("bvr_world_v2", "bvr_local_v1"),
        default="bvr_local_v1",
    )
    duel_train.add_argument("--output", type=str, default="runs/bvr_duel")

    selfplay_train = subparsers.add_parser(
        "bvr-duel-selfplay-train",
        help=(
            "Train both aircraft with symmetric sensor-only self-play and "
            "frozen-snapshot league opponents."
        ),
    )
    selfplay_train.add_argument("--steps", type=int, default=40_000)
    selfplay_train.add_argument("--num-envs", type=int, default=8)
    selfplay_train.add_argument("--rollout-steps", type=int, default=128)
    selfplay_train.add_argument("--bc-steps", type=int, default=24_000)
    selfplay_train.add_argument("--bc-epochs", type=int, default=60)
    selfplay_train.add_argument("--learning-rate", type=float, default=1.2e-4)
    selfplay_train.add_argument("--behavior-coef", type=float, default=0.25)
    selfplay_train.add_argument("--entropy-coef", type=float, default=0.001)
    selfplay_train.add_argument("--eval-interval", type=int, default=4_096)
    selfplay_train.add_argument("--eval-episodes", type=int, default=12)
    selfplay_train.add_argument("--seed", type=int, default=73)
    selfplay_train.add_argument("--max-time", type=float, default=210.0)
    selfplay_train.add_argument(
        "--observation-schema",
        choices=("bvr_world_v2", "bvr_local_v1"),
        default="bvr_local_v1",
    )
    selfplay_train.add_argument(
        "--frozen-opponent-fraction",
        type=float,
        default=0.25,
    )
    selfplay_train.add_argument(
        "--output",
        type=str,
        default="runs/bvr_duel_selfplay",
    )

    league_train = subparsers.add_parser(
        "bvr-duel-league-train",
        help=(
            "Run iterated two-candidate self-play duels: every generation "
            "selects the match winner as king, then fine-tunes new challengers."
        ),
    )
    league_train.add_argument("--generations", type=int, default=2)
    league_train.add_argument("--candidates", type=int, default=2)
    league_train.add_argument(
        "--initial-king-checkpoint",
        type=str,
        default=None,
        help="Existing model king; challengers learn by fighting it.",
    )
    league_train.add_argument("--generation1-steps", type=int, default=24_576)
    league_train.add_argument("--iteration-steps", type=int, default=10_240)
    league_train.add_argument("--bc-steps", type=int, default=16_000)
    league_train.add_argument("--bc-epochs", type=int, default=50)
    league_train.add_argument("--tournament-episodes", type=int, default=32)
    league_train.add_argument("--final-eval-episodes", type=int, default=96)
    league_train.add_argument("--seed", type=int, default=101)
    league_train.add_argument("--max-time", type=float, default=210.0)
    league_train.add_argument(
        "--observation-schema",
        choices=("bvr_world_v2", "bvr_local_v1"),
        default="bvr_local_v1",
    )
    league_train.add_argument(
        "--output",
        type=str,
        default="runs/bvr_duel_league",
    )

    duel_eval = subparsers.add_parser(
        "bvr-duel-eval",
        help=(
            "Strict pure-BVR evaluation over ace_crank, aggressive, "
            "defensive and drag opponents."
        ),
    )
    duel_eval.add_argument("--checkpoint", type=str, required=True)
    duel_eval.add_argument("--episodes-per-profile", type=int, default=24)
    duel_eval.add_argument("--seed", type=int, default=77_000)
    duel_eval.add_argument("--max-time", type=float, default=210.0)
    duel_eval.add_argument("--output", type=str, default=None)
    duel_eval.add_argument(
        "--self-play",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Evaluate the same policy on both sides instead of scripted red.",
    )

    duel_match = subparsers.add_parser(
        "bvr-duel-match",
        help="Head-to-head model-vs-model BVR duel between two checkpoints.",
    )
    duel_match.add_argument("--checkpoint-a", type=str, required=True)
    duel_match.add_argument("--checkpoint-b", type=str, required=True)
    duel_match.add_argument("--episodes", type=int, default=64)
    duel_match.add_argument("--seed", type=int, default=120_000)
    duel_match.add_argument("--max-time", type=float, default=210.0)
    duel_match.add_argument("--output", type=str, default=None)

    duel_replay = subparsers.add_parser(
        "bvr-duel-replay",
        help="Render a sensor-only option-policy BVR duel to an MP4.",
    )
    duel_replay.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/ppo_bvr_duel_selfplay.pt",
    )
    duel_replay.add_argument("--seed", type=int, default=30_008)
    duel_replay.add_argument("--opponent-checkpoint", type=str, default=None)
    duel_replay.add_argument(
        "--opponent-profile",
        choices=("ace_crank", "aggressive", "defensive", "drag"),
        default="ace_crank",
    )
    duel_replay.add_argument("--fps", type=int, default=10)
    duel_replay.add_argument("--width", type=int, default=1280)
    duel_replay.add_argument("--height", type=int, default=720)
    duel_replay.add_argument(
        "--self-play",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Let the checkpoint control both aircraft; --no-self-play uses scripted red.",
    )
    duel_replay.add_argument(
        "--output",
        type=str,
        default="artifacts/videos/bvr_duel_selfplay.mp4",
    )
    duel_replay.add_argument(
        "--poster",
        type=str,
        default="artifacts/videos/bvr_duel_selfplay.png",
    )
    duel_replay.add_argument(
        "--title",
        type=str,
        default="Skyweave | Sensor-Only BVR Option Duel",
    )

    duel_viewer = subparsers.add_parser(
        "bvr-duel-viewer",
        help=(
            "Export the offline interactive duel replay with global, "
            "attached-aircraft and onboard-sensor views."
        ),
    )
    duel_viewer.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/ppo_bvr_duel_selfplay.pt",
    )
    duel_viewer.add_argument("--seed", type=int, default=30_008)
    duel_viewer.add_argument(
        "--opponent-profile",
        choices=("ace_crank", "aggressive", "defensive", "drag"),
        default="ace_crank",
    )
    duel_viewer.add_argument(
        "--self-play",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    duel_viewer.add_argument(
        "--initial-view",
        choices=("global", "chase", "sensor"),
        default="global",
    )
    duel_viewer.add_argument(
        "--initial-aircraft",
        choices=("blue", "red"),
        default="blue",
    )
    duel_viewer.add_argument(
        "--title",
        type=str,
        default="Skyweave | Sensor-Only BVR Option Duel",
    )
    duel_viewer.add_argument(
        "--output",
        type=str,
        default="artifacts/viewer/bvr_duel_selfplay.html",
    )

    team_train = subparsers.add_parser(
        "bvr-team-train",
        help="Fine-tune a shared sensor-only option policy in a real 4v4 world.",
    )
    team_train.add_argument(
        "--init-checkpoint",
        type=str,
        default="artifacts/ppo_bvr_duel_league_rwr_king.pt",
    )
    team_train.add_argument("--steps", type=int, default=24_576)
    team_train.add_argument("--n-per-side", type=int, default=4)
    team_train.add_argument("--num-envs", type=int, default=4)
    team_train.add_argument("--seed", type=int, default=221)
    team_train.add_argument("--output", type=str, default="runs/bvr_team4v4")

    team_eval = subparsers.add_parser(
        "bvr-team-eval",
        help="Evaluate a 4v4 team checkpoint on the shared BVR battlefield.",
    )
    team_eval.add_argument("--checkpoint", type=str, required=True)
    team_eval.add_argument("--episodes", type=int, default=48)
    team_eval.add_argument("--n-per-side", type=int, default=4)
    team_eval.add_argument("--seed", type=int, default=520_000)
    team_eval.add_argument(
        "--safety-supervisor",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    team_eval.add_argument("--output", type=str, default=None)

    team_viewer = subparsers.add_parser(
        "bvr-team-viewer",
        help="Export an interactive shared-world 4v4 BVR replay.",
    )
    team_viewer.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/ppo_bvr_team4v4.pt",
    )
    team_viewer.add_argument("--seed", type=int, default=60_511)
    team_viewer.add_argument("--max-time", type=float, default=210.0)
    team_viewer.add_argument(
        "--output",
        type=str,
        default="artifacts/viewer/bvr_team4v4.html",
    )

    wvr_train = subparsers.add_parser(
        "wvr-tactics-train",
        help="Train the sensor-only discrete BFM option policy (BC + PPO).",
    )
    wvr_train.add_argument("--steps", type=int, default=12_288)
    wvr_train.add_argument("--bc-steps", type=int, default=12_000)
    wvr_train.add_argument("--bc-epochs", type=int, default=45)
    wvr_train.add_argument("--seed", type=int, default=501)
    wvr_train.add_argument("--observation-schema", choices=("v2", "v3", "v4"), default="v2")
    wvr_train.add_argument("--output", type=str, default="runs/wvr_tactics")

    wvr_bfm_train = subparsers.add_parser(
        "wvr-bfm-train",
        help="Train continuous sensor-only WVR BFM against the scripted ACE teacher.",
    )
    wvr_bfm_train.add_argument("--steps", type=int, default=8192)
    wvr_bfm_train.add_argument("--num-envs", type=int, default=4)
    wvr_bfm_train.add_argument("--rollout-steps", type=int, default=64)
    wvr_bfm_train.add_argument("--epochs", type=int, default=3)
    wvr_bfm_train.add_argument("--learning-rate", type=float, default=1.5e-4)
    wvr_bfm_train.add_argument("--entropy-coef", type=float, default=0.01)
    wvr_bfm_train.add_argument("--gamma", type=float, default=0.997)
    wvr_bfm_train.add_argument("--init-log-std", type=float, default=-0.8)
    wvr_bfm_train.add_argument("--widen-exploration-on-resume", action="store_true")
    wvr_bfm_train.add_argument("--seed", type=int, default=2501)
    wvr_bfm_train.add_argument("--max-time", type=float, default=300.0)
    wvr_bfm_train.add_argument("--soft-timeout", type=float, default=90.0)
    wvr_bfm_train.add_argument("--soft-timeout-penalty", type=float, default=5.0)
    wvr_bfm_train.add_argument("--eval-interval", type=int, default=2048)
    wvr_bfm_train.add_argument("--eval-episodes", type=int, default=8)
    wvr_bfm_train.add_argument("--bc-steps", type=int, default=2048)
    wvr_bfm_train.add_argument("--bc-epochs", type=int, default=8)
    wvr_bfm_train.add_argument("--bc-action-clip", type=float, default=0.95)
    wvr_bfm_train.add_argument("--bc-teacher", choices=("ace", "lead_offset"), default="lead_offset")
    wvr_bfm_train.add_argument("--expert-lead-offset-deg", type=float, default=15.0)
    wvr_bfm_train.add_argument("--expert-speed", type=float, default=120.0)
    wvr_bfm_train.add_argument("--expert-fpa-gain", type=float, default=1.0)
    wvr_bfm_train.add_argument("--potential-coef", type=float, default=1.2)
    wvr_bfm_train.add_argument("--win-bonus", type=float, default=250.0)
    wvr_bfm_train.add_argument("--death-penalty", type=float, default=-250.0)
    wvr_bfm_train.add_argument("--mutual-penalty", type=float, default=-30.0)
    wvr_bfm_train.add_argument("--timeout-penalty", type=float, default=-20.0)
    wvr_bfm_train.add_argument("--gun-solution-bonus", type=float, default=0.25)
    wvr_bfm_train.add_argument("--reward-scale", type=float, default=0.02)
    wvr_bfm_train.add_argument(
        "--training-energy-guard",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    wvr_bfm_train.add_argument("--stall-guard-speed", type=float, default=185.0)
    wvr_bfm_train.add_argument("--stall-heading-scale", type=float, default=0.4)
    wvr_bfm_train.add_argument("--altitude-guard", type=float, default=2600.0)
    wvr_bfm_train.add_argument(
        "--observation-schema",
        choices=("continuous_local_v1", "continuous_local_v2"),
        default="continuous_local_v1",
    )
    wvr_bfm_train.add_argument(
        "--opponent-style", choices=("ace", "pure", "lead", "yoyo", "mixed"), default="mixed"
    )
    wvr_bfm_train.add_argument("--init-checkpoint")
    wvr_bfm_train.add_argument("--output", default="runs/pilot/wvr_bfm")

    wvr_bfm_eval = subparsers.add_parser(
        "wvr-bfm-eval",
        help="Evaluate a continuous WVR BFM checkpoint against the ACE teacher.",
    )
    wvr_bfm_eval.add_argument("--checkpoint", required=True)
    wvr_bfm_eval.add_argument("--episodes", type=int, default=32)
    wvr_bfm_eval.add_argument("--seed", type=int, default=1_000_000)
    wvr_bfm_eval.add_argument("--max-time", type=float, default=300.0)
    wvr_bfm_eval.add_argument("--soft-timeout", type=float, default=90.0)
    wvr_bfm_eval.add_argument("--soft-timeout-penalty", type=float, default=5.0)
    wvr_bfm_eval.add_argument(
        "--opponent-style", choices=("ace", "pure", "lead", "yoyo", "mixed"), default="mixed"
    )
    wvr_bfm_eval.add_argument(
        "--energy-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply the deployable induced-drag stall and low-altitude guard.",
    )
    wvr_bfm_eval.add_argument("--stall-guard-speed", type=float, default=185.0)
    wvr_bfm_eval.add_argument("--stall-heading-scale", type=float, default=0.4)
    wvr_bfm_eval.add_argument("--altitude-guard", type=float, default=2600.0)
    wvr_bfm_eval.add_argument("--output")

    wvr_eval = subparsers.add_parser(
        "wvr-tactics-eval",
        help="Audit a WVR tactical or MoE checkpoint on sensor-only BFM.",
    )
    wvr_eval.add_argument("--checkpoint", type=str, required=True)
    wvr_eval.add_argument("--episodes", type=int, default=100)
    wvr_eval.add_argument("--seed", type=int, default=730_000)
    wvr_eval.add_argument("--observation-schema", choices=("v2", "v3", "v4"), default="v2")
    wvr_eval.add_argument(
        "--start-kind",
        choices=("standard", "defensive", "offensive", "merge", "low_energy"),
        default="standard",
    )
    wvr_eval.add_argument("--output", type=str, default=None)

    wvr_replay = subparsers.add_parser(
        "wvr-tactics-replay",
        help=(
            "Render a sensor-only WVR tactical-option or MoE episode to an "
            "MP4 replay."
        ),
    )
    wvr_replay.add_argument("--checkpoint", type=str, required=True)
    wvr_replay.add_argument("--seed", type=int, default=730_000)
    wvr_replay.add_argument(
        "--opponent-checkpoint",
        type=str,
        default=None,
        help="Model opponent for blueprint replay; defaults to self-play.",
    )
    wvr_replay.add_argument(
        "--self-play",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Fight the checkpoint against itself or --opponent-checkpoint; "
            "--no-self-play keeps the legacy scripted-target replay."
        ),
    )
    wvr_replay.add_argument(
        "--start-kind",
        choices=(
            "standard",
            "defensive",
            "offensive",
            "merge",
            "low_energy",
            "cross_angle",
            "high_low",
        ),
        default="standard",
    )
    wvr_replay.add_argument("--max-time", type=float, default=90.0)
    wvr_replay.add_argument("--fps", type=int, default=10)
    wvr_replay.add_argument("--width", type=int, default=1280)
    wvr_replay.add_argument("--height", type=int, default=720)
    wvr_replay.add_argument(
        "--output",
        type=str,
        default="artifacts/videos/wvr_tactics.mp4",
    )
    wvr_replay.add_argument(
        "--poster",
        type=str,
        default="artifacts/videos/wvr_tactics.png",
    )
    wvr_replay.add_argument(
        "--title",
        type=str,
        default="Skyweave | Sensor-Only WVR Tactics",
    )

    wvr_match = subparsers.add_parser(
        "wvr-tactics-match",
        help="Head-to-head model-vs-model WVR duel between two checkpoints.",
    )
    wvr_match.add_argument("--checkpoint-a", type=str, required=True)
    wvr_match.add_argument("--checkpoint-b", type=str, required=True)
    wvr_match.add_argument("--episodes", type=int, default=64)
    wvr_match.add_argument("--seed", type=int, default=950_000)
    wvr_match.add_argument("--observation-schema", choices=("v2", "v3", "v4"), default="v2")
    wvr_match.add_argument("--max-time", type=float, default=90.0)
    wvr_match.add_argument(
        "--start-kind",
        choices=(
            "standard",
            "defensive",
            "offensive",
            "merge",
            "low_energy",
            "cross_angle",
            "high_low",
        ),
        default="standard",
    )
    wvr_match.add_argument("--curriculum-mix", action="store_true")
    wvr_match.add_argument(
        "--rotate-180", action="store_true",
        help="Rotate the standard WVR start by 180 degrees without swapping aircraft.",
    )
    wvr_match.add_argument("--output", type=str, default=None)
    for match in (duel_match, wvr_match):
        match.add_argument(
            "--paired", action="store_true",
            help="Repeat each seed with sides swapped. --episodes counts both games per pair.",
        )

    wvr_league = subparsers.add_parser(
        "wvr-league-train",
        help=(
            "Iterated WVR king-of-the-hill: challengers fight the frozen king, "
            "the match winner becomes king and keeps learning."
        ),
    )
    wvr_league.add_argument("--initial-king-checkpoint", type=str, default=None)
    wvr_league.add_argument("--generations", type=int, default=2)
    wvr_league.add_argument("--candidates", type=int, default=2)
    wvr_league.add_argument("--steps", type=int, default=16_384)
    wvr_league.add_argument("--num-envs", type=int, default=8)
    wvr_league.add_argument("--rollout-steps", type=int, default=64)
    wvr_league.add_argument("--learning-rate", type=float, default=6e-5)
    wvr_league.add_argument("--entropy-coef", type=float, default=0.003)
    wvr_league.add_argument("--tournament-episodes", type=int, default=24)
    wvr_league.add_argument("--final-eval-episodes", type=int, default=48)
    wvr_league.add_argument("--eval-interval", type=int, default=8_192)
    wvr_league.add_argument("--eval-episodes", type=int, default=8)
    wvr_league.add_argument("--max-time", type=float, default=90.0)
    wvr_league.add_argument("--seed", type=int, default=1201)
    wvr_league.add_argument("--observation-schema", choices=("v2", "v3", "v4"), default="v2")
    wvr_league.add_argument(
        "--teacher-opponent-probability",
        type=float,
        default=0.0,
        help="Mix fraction of scripted ACE opponent decisions into self-play.",
    )
    wvr_league.add_argument("--potential-coef", type=float, default=0.75)
    wvr_league.add_argument("--win-bonus", type=float, default=160.0)
    wvr_league.add_argument("--death-penalty", type=float, default=-160.0)
    wvr_league.add_argument("--timeout-penalty", type=float, default=-20.0)
    wvr_league.add_argument("--gun-solution-bonus", type=float, default=0.05)
    wvr_league.add_argument(
        "--randomize-rotation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Randomly rotate training starts by 180 degrees to reduce seat bias.",
    )
    wvr_league.add_argument(
        "--output",
        type=str,
        default="runs/wvr_selfplay_league",
    )

    a2a_eval = subparsers.add_parser(
        "a2a-eval",
        help="Evaluate the frozen BVR→WVR hierarchical policies and rule BVR baseline.",
    )
    a2a_eval.add_argument(
        "--bvr-checkpoint",
        type=str,
        default="artifacts/ppo_bvr_continuation.pt",
    )
    a2a_eval.add_argument(
        "--wvr-checkpoint",
        type=str,
        default="artifacts/ppo_wvr_smooth_best.pt",
    )
    a2a_eval.add_argument("--episodes", type=int, default=100)
    a2a_eval.add_argument("--seed", type=int, default=20_000)
    a2a_eval.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of evaluation seeds; overrides --seed.",
    )
    a2a_eval.add_argument("--max-bvr-time", type=float, default=360.0)
    a2a_eval.add_argument("--max-wvr-time", type=float, default=150.0)
    a2a_eval.add_argument(
        "--bvr-observation-mode",
        choices=("privileged", "sensor"),
        default=None,
        help="Defaults to the BVR checkpoint's training observation_mode.",
    )
    a2a_eval.add_argument(
        "--wvr-observation-mode",
        choices=("privileged", "sensor"),
        default=None,
        help="Defaults to the WVR checkpoint's training observation_mode.",
    )
    a2a_eval.add_argument("--output", type=str, default=None)
    a2a_eval.add_argument(
        "--no-randomize",
        action="store_true",
        help="Evaluate only the fixed initial geometry.",
    )
    return parser


def _write_validation_report(report: dict, path: str) -> None:
    from pathlib import Path

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "pilot-lessons":
        from pathlib import Path

        from .evaluation.lessons import run_pilot_lessons

        try:
            report = run_pilot_lessons(
                Path(args.output),
                policy=args.policy,
                opponent=args.opponent,
                weights=Path(args.weights),
                seed=args.seed,
            )
            print(json.dumps(report, indent=2))
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            parser.error(str(error))
        return 0

    if args.command == "pilot":
        from pathlib import Path

        from .core.airman import Command, make_airman
        from .core.sortie import Sortie
        from .replay.sortie import Console, export, serve

        try:
            data = json.loads(Path(args.orders).read_text()) if args.orders else []
            if not isinstance(data, list):
                parser.error("Expected a JSON array of orders")
            orders = [Command(**row) for row in data]
            pilots = [make_airman(kind, Path(args.weights)) for kind in (args.policy, args.opponent)]
            flight = Sortie(*pilots, seed=args.seed, start=args.start)
            output = Path(args.output)
            console = Console(flight, orders, output)
            if args.live:
                serve(console, args.port)
            else:
                flight.run()
                export(flight, output)
                print(json.dumps({**flight.summary(), "replay": str(output / "replay.html")}, indent=2))
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            parser.error(str(error))
        return 0

    if args.command == "pilot-video":
        from pathlib import Path

        from .core.airman import make_airman
        from .core.sortie import Sortie
        from .replay.sortie import render_video

        try:
            pilots = [
                make_airman(kind, Path(args.weights))
                for kind in (args.policy, args.opponent)
            ]
            flight = Sortie(*pilots, seed=args.seed, start=args.start)
            flight.run()
            report = render_video(
                flight,
                Path(args.output),
                width=args.width,
                height=args.height,
                fps=args.fps,
            )
            print(json.dumps(report, indent=2))
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, OverflowError) as error:
            parser.error(str(error))
        return 0

    if args.command in {"audit-wvr-rotation", "audit-wvr-observations", "audit-wvr-visual"}:
        from .evaluation.rotation import audit_observations, audit_rotation

        settings = dict(seed=args.seed, episodes=args.episodes, max_time_s=args.max_time)
        try:
            if args.command == "audit-wvr-visual":
                from .evaluation.visual import audit_visual

                report = audit_visual(**settings)
            elif args.command == "audit-wvr-observations":
                report = audit_observations(**settings)
            else:
                from .training.wvr_tactics import load_wvr_tactics_checkpoint

                policy, _ = load_wvr_tactics_checkpoint(args.checkpoint)
                report = audit_rotation(policy, **settings)
                report["checkpoint"] = args.checkpoint
        except ValueError as error:
            parser.error(str(error))
        _write_validation_report(report, args.output)
        return 0

    if args.command in {
        "validate-orders",
        "validate-order-tracking",
        "validate-order-generalization",
        "validate-recall",
    }:
        try:
            if args.command == "validate-recall":
                from .evaluation.recall import validate_recall

                report = validate_recall(args.backend, args.seed)
            elif args.command == "validate-order-tracking":
                from .evaluation.tracking import validate_tracking

                report = validate_tracking(
                    args.backend, jsbsim_controller=args.jsbsim_controller
                )
            elif args.command == "validate-order-generalization":
                from .evaluation.generalization import validate_generalization

                report = validate_generalization(
                    args.backend, jsbsim_controller=args.jsbsim_controller
                )
            else:
                from .evaluation.orders import validate_orders

                report = validate_orders(args.backend)
        except (ImportError, ValueError) as error:
            parser.error(str(error))
        _write_validation_report(report, args.output)
        return 0

    if args.command == "probe-orders":
        from .training.order_recall import probe_orders

        try:
            report = probe_orders(args.seed, args.runs)
        except ValueError as error:
            parser.error(str(error))
        _write_validation_report(report, args.output)
        return 0

    if args.command in {"audit-recovery", "audit-timing", "audit-windows", "audit-readout",
                        "audit-transfer"}:
        from pathlib import Path

        if args.command == "audit-transfer":
            from .evaluation.transfer import evaluate_transfer as evaluate
        elif args.command == "audit-readout":
            from .evaluation.readout import evaluate_readout as evaluate
        elif args.command == "audit-windows":
            from .evaluation.windows import evaluate_windows as evaluate
        elif args.command == "audit-timing":
            from .evaluation.timing import evaluate_timing as evaluate
        else:
            from .evaluation.recovery import evaluate_recovery as evaluate

        path = Path(args.report)
        name = args.command.removeprefix("audit-")
        output = Path(args.output) if args.output else path.with_name(f"{name}.json")
        try:
            if output.resolve() == path.resolve() or output.suffix != ".json":
                parser.error(f"Choose a separate .json file for the {name} report")
            if output.exists() and not args.check:
                parser.error(f"{name.title()} output exists. Use --check or choose another --output")
            report = evaluate(path)
            if args.check:
                if report != json.loads(output.read_text(encoding="utf-8")):
                    parser.error(f"{name.title()} report mismatch")
                print(json.dumps({"scores_verified": True, "runs": report["runs"]}))
            else:
                _write_validation_report(report, str(output))
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
        return 0

    if args.command in {"probe-retention", "verify-retention", "audit-retention"}:
        from pathlib import Path
        from .evaluation.retention import train_archive, verify_archive

        try:
            if args.command == "audit-retention":
                from .evaluation.retention_audit import audit_receipts

                path = Path(args.report)
                output = Path(args.output) if args.output else path.with_name("receipts.json")
                if output.resolve() == path.resolve():
                    parser.error("Audit output must differ from the input archive")
                _write_validation_report(audit_receipts(path), str(output))
            elif args.command == "verify-retention":
                print(json.dumps(verify_archive(Path(args.report)), indent=2))
            else:
                report = train_archive(Path(args.output).parent, args.seed, args.runs)
                _write_validation_report(report, args.output)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
        return 0

    if args.command == "validate-heading":
        from .evaluation.heading import run_benchmark

        try:
            summary = run_benchmark(args.backend, args.output)
        except ImportError as error:
            parser.error(str(error))
        print(json.dumps(summary, indent=2))
        return 0

    if args.command in {"bvr-duel-match", "wvr-tactics-match"} and args.paired:
        if args.episodes <= 0 or args.episodes % 2:
            parser.error("--paired requires a positive even --episodes count")
    if args.command == "wvr-tactics-match" and args.rotate_180:
        if args.curriculum_mix or args.start_kind != "standard":
            parser.error("--rotate-180 requires the standard WVR start without --curriculum-mix")

    if args.command == "list-skills":
        for name, spec in SkillLibrary().specs().items():
            print(f"{name}: {spec.description}")
            print(f"  preconditions: {', '.join(spec.preconditions)}")
            print(f"  objectives: {', '.join(spec.objectives)}")
        return 0

    if args.command == "train":
        from .training.ppo import PPOConfig, train_ppo

        if args.config:
            config = PPOConfig.from_json(args.config)
        else:
            config = PPOConfig(
                total_steps=args.steps,
                num_envs=args.num_envs,
                rollout_steps=args.rollout_steps,
                epochs=args.epochs,
                seed=args.seed,
                backend=args.backend,
                randomize=not args.no_randomize,
                eval_episodes=args.eval_episodes,
                bc_steps=0 if args.no_bc else args.bc_steps,
                bc_epochs=args.bc_epochs,
                dagger_rounds=args.dagger_rounds,
                dagger_steps=args.dagger_steps,
                dagger_epochs=args.dagger_epochs,
            )

        def report(row: dict) -> None:
            eval_text = ""
            if "eval" in row:
                evaluation = row["eval"]
                eval_text = (
                    f" eval_return={evaluation['mean_return']:.2f}"
                    f" eval_success={evaluation['success_rate']:.2f}"
                )
            print(
                f"iter={row['iteration']:03d} steps={row['env_steps']:06d} "
                f"return={row['mean_episode_return']:.2f} "
                f"success={row['success_rate']:.2f} "
                f"kl={row['approx_kl']:.4f}{eval_text}"
            )

        result = train_ppo(
            config,
            args.output,
            observation_mode=args.observation_mode,
            progress_callback=report,
        )
        print(f"checkpoint={result.checkpoint_path} env_steps={result.env_steps}")
        if result.pre_train_eval is not None:
            print(json.dumps({"pre_train_eval": result.pre_train_eval}, indent=2))
        if result.final_eval is not None:
            print(json.dumps({"final_eval": result.final_eval}, indent=2))
        return 0

    if args.command == "eval":
        from .core.sensors import SensorConfig
        from .training.policy import load_policy_checkpoint
        from .training.ppo import (
            evaluate_policy,
            evaluate_random_baseline,
            evaluate_rule_baseline,
        )

        policy, metadata = load_policy_checkpoint(args.checkpoint)
        randomize = not args.no_randomize
        observation_mode = metadata.get("observation_mode", "privileged")
        sensor_config = SensorConfig(
            **dict(metadata.get("sensor_config", {}))
        )
        common = {
            "episodes": args.episodes,
            "backend": args.backend,
            "randomize": randomize,
            "seed": args.seed,
            "observation_mode": observation_mode,
            "sensor_config": sensor_config,
        }
        report_data = {
            "ppo": evaluate_policy(policy, **common),
            "rule": evaluate_rule_baseline(**common),
            "random": evaluate_random_baseline(**common),
        }
        print(json.dumps(report_data, indent=2))
        return 0

    if args.command == "replay":
        import torch

        from .replay import record_episode, render_replay, rule_decision
        from .training.policy import load_policy_checkpoint
        from .training.ppo import rule_action

        if args.policy == "ppo":
            if not args.checkpoint:
                parser.error("--checkpoint is required when --policy ppo")
            policy, _ = load_policy_checkpoint(args.checkpoint)

            def action_fn(env, observation):
                del env
                with torch.no_grad():
                    action, _, _, _, _ = policy.act(
                        torch.as_tensor(observation, dtype=torch.float32),
                        deterministic=True,
                    )
                return action.cpu().numpy()

            decision_fn = None
        elif args.policy == "rule":
            action_fn = rule_action
            decision_fn = rule_decision
        else:

            def action_fn(env, observation):
                del observation
                return env.action_space.sample()

            decision_fn = None

        episode = record_episode(
            scenario=SCENARIOS[args.scenario],
            policy_name=args.policy,
            action_fn=action_fn,
            decision_fn=decision_fn,
            backend=args.backend,
            randomize=args.randomize,
            seed=args.seed,
            max_steps=args.max_steps,
            title=args.title,
        )
        render_result = render_replay(
            episode,
            args.output,
            poster_path=args.poster,
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
        print(
            json.dumps(
                {
                    "policy": args.policy,
                    "backend": episode.backend,
                    "scenario": episode.scenario_name,
                    "segments": len(episode.segments),
                    "total_reward": episode.total_reward,
                    "termination_reason": episode.termination_reason,
                    **render_result,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "ffa-train":
        from .training.ffa import train_ffa
        from .training.ppo import PPOConfig

        init_checkpoint = None if args.from_scratch else args.init_checkpoint
        use_residual = bool(args.residual and init_checkpoint is not None)
        learning_rate = args.learning_rate
        if learning_rate is None:
            learning_rate = 5e-4 if use_residual else 5e-5
        if args.config:
            config = PPOConfig.from_json(args.config)
        else:
            config = PPOConfig(
                total_steps=args.steps,
                num_envs=args.num_envs,
                rollout_steps=args.rollout_steps,
                seed=args.seed,
                gamma=args.gamma,
                eval_episodes=args.eval_episodes,
                behavior_coef=args.behavior_coef,
                ent_coef=args.ent_coef,
                epochs=args.epochs,
                learning_rate=learning_rate,
                target_kl=args.target_kl,
                eval_interval=args.eval_interval,
                save_interval=args.save_interval,
            )

        def ffa_report(row: dict) -> None:
            eval_text = ""
            if "eval" in row:
                evaluation = row["eval"]
                eval_text = (
                    f" eval_win={evaluation['win_rate']:.2f}"
                    f" eval_kills={evaluation['mean_kills']:.2f}"
                )
            print(
                f"iter={row['iteration']:03d} steps={row['env_steps']:06d} "
                f"return={row['mean_episode_return']:.2f} "
                f"win={row['success_rate']:.2f} "
                f"kl={row['approx_kl']:.4f}{eval_text}"
            )

        result = train_ffa(
            config,
            args.output,
            n_agents=args.n_agents,
            init_checkpoint=init_checkpoint,
            init_action_std=args.init_std,
            selfplay_fraction=args.selfplay_fraction,
            snapshot_interval=args.snapshot_interval,
            duel_fraction=args.duel_fraction,
            residual_actor=use_residual,
            opponent_load_factor_range=(
                args.opponent_min_g,
                args.opponent_max_g,
            ),
            control_mode=args.control_mode,
            turn_rate_gain=args.turn_rate_gain,
            fleet_selfplay=args.fleet_selfplay,
            target_selection_mode=args.target_selection_mode,
            reward_mode=args.reward_mode,
            league_checkpoints=args.league_checkpoints,
            league_size=args.league_size,
            progress_callback=ffa_report,
        )
        print(
            json.dumps(
                {
                    "checkpoint": result.checkpoint_path,
                    "best_checkpoint": result.best_checkpoint_path,
                    "env_steps": result.env_steps,
                    "pre_train_eval": result.pre_train_eval,
                    "final_eval": result.final_eval,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "ffa-eval":
        from .training.ffa import (
            evaluate_ffa_policy,
            evaluate_ffa_random,
            evaluate_ffa_rule,
        )
        from .training.policy import load_policy_checkpoint

        policy, metadata = load_policy_checkpoint(args.checkpoint)
        control_mode = args.control_mode or metadata.get("control_mode", "heading")
        turn_rate_gain = (
            args.turn_rate_gain
            if args.turn_rate_gain is not None
            else float(metadata.get("turn_rate_gain", 1.0))
        )
        target_selection_mode = (
            args.target_selection_mode
            or metadata.get("target_selection_mode", "nearest")
        )
        reward_mode = args.reward_mode or metadata.get("reward_mode", "combat")
        common = {
            "episodes": args.episodes,
            "seed": args.seed,
            "n_agents": args.n_agents,
            "control_mode": control_mode,
            "turn_rate_gain": turn_rate_gain,
            "target_selection_mode": target_selection_mode,
            "reward_mode": reward_mode,
        }
        report_data = {
            "learned": evaluate_ffa_policy(policy, **common),
            "rule": evaluate_ffa_rule(**common),
            "random": evaluate_ffa_random(**common),
        }
        print(json.dumps(report_data, indent=2))
        return 0

    if args.command == "ffa-replay":
        from .replay.ffa import render_ffa_checkpoint_replay

        result = render_ffa_checkpoint_replay(
            args.checkpoint,
            args.output,
            seed=args.seed,
            n_agents=args.n_agents,
            poster_path=args.poster,
            width=args.width,
            height=args.height,
            fps=args.fps,
            title=args.title,
            control_mode=args.control_mode,
            turn_rate_gain=args.turn_rate_gain,
            target_selection_mode=args.target_selection_mode,
            reward_mode=args.reward_mode,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "bvr-train":
        from .training.bvr import train_bvr
        from .core.bvr import BVRRewardConfig
        from .training.ppo import PPOConfig

        if args.config:
            config = PPOConfig.from_json(args.config)
        else:
            config = PPOConfig(
                total_steps=args.steps,
                num_envs=args.num_envs,
                rollout_steps=args.rollout_steps,
                epochs=args.epochs,
                seed=args.seed,
                gamma=args.gamma,
                learning_rate=args.learning_rate,
                behavior_coef=args.behavior_coef,
                eval_episodes=args.eval_episodes,
                eval_interval=args.eval_interval,
                save_interval=args.save_interval,
                randomize=not args.no_randomize,
            )

        def bvr_report(row: dict) -> None:
            eval_text = ""
            if "eval" in row:
                evaluation = row["eval"]
                eval_text = (
                    f" eval_win={evaluation['win_rate']:.2f}"
                    f" eval_hit={evaluation['missile_hit_rate']:.2f}"
                    f" eval_transition={evaluation['wvr_transition_rate']:.2f}"
                )
            print(
                f"iter={row['iteration']:03d} steps={row['env_steps']:06d} "
                f"return={row['mean_episode_return']:.2f} "
                f"win={row['success_rate']:.2f} "
                f"kl={row['approx_kl']:.4f}{eval_text}"
            )

        result = train_bvr(
            config,
            args.output,
            init_checkpoint=args.init_checkpoint,
            bc_steps=args.bc_steps,
            bc_epochs=args.bc_epochs,
            dagger_rounds=args.dagger_rounds,
            dagger_steps=args.dagger_steps,
            dagger_epochs=args.dagger_epochs,
            init_action_std=args.init_std,
            reward_config=BVRRewardConfig(
                wvr_transition_bonus=args.wvr_transition_bonus,
            ),
            observation_mode=args.observation_mode,
            progress_callback=bvr_report,
        )
        print(
            json.dumps(
                {
                    "checkpoint": result.checkpoint_path,
                    "best_checkpoint": result.best_checkpoint_path,
                    "env_steps": result.env_steps,
                    "pre_train_eval": result.pre_train_eval,
                    "final_eval": result.final_eval,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "bvr-eval":
        from .training.bvr import (
            evaluate_bvr_policy,
            evaluate_bvr_random,
            evaluate_bvr_rule,
        )
        from .training.policy import load_policy_checkpoint

        from .core.sensors import SensorConfig

        policy, metadata = load_policy_checkpoint(args.checkpoint)
        observation_mode = metadata.get("observation_mode", "privileged")
        sensor_config = SensorConfig(
            **dict(metadata.get("sensor_config", {}))
        )
        randomize = not args.no_randomize
        common = {
            "episodes": args.episodes,
            "seed": args.seed,
            "randomize": randomize,
            "observation_mode": observation_mode,
            "sensor_config": sensor_config,
        }
        report_data = {
            "learned": evaluate_bvr_policy(policy, **common),
            "rule": evaluate_bvr_rule(**common),
            "random": evaluate_bvr_random(**common),
        }
        if args.output:
            from pathlib import Path

            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report_data, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(report_data, indent=2))
        return 0

    if args.command == "bvr-replay":
        from .replay.bvr import render_bvr_checkpoint_replay

        result = render_bvr_checkpoint_replay(
            args.checkpoint,
            args.output,
            seed=args.seed,
            poster_path=args.poster,
            width=args.width,
            height=args.height,
            fps=args.fps,
            title=args.title,
            view_aircraft=(
                None if args.view_aircraft == "none" else args.view_aircraft
            ),
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "bvr-viewer":
        from .replay.bvr_interactive import build_bvr_checkpoint_viewer

        result = build_bvr_checkpoint_viewer(
            args.checkpoint,
            args.output,
            seed=args.seed,
            initial_view=args.initial_view,
            initial_aircraft=args.initial_aircraft,
            title=args.title,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "bvr-duel-train":
        from .training.bvr_duel import DuelPPOConfig, train_option_policy

        config = DuelPPOConfig(
            total_steps=args.steps,
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            bc_steps=args.bc_steps,
            bc_epochs=args.bc_epochs,
            bc_launch_weight=args.bc_launch_weight,
            dagger_rounds=args.dagger_rounds,
            dagger_steps=args.dagger_steps,
            dagger_epochs=args.dagger_epochs,
            learning_rate=args.learning_rate,
            behavior_coef=args.behavior_coef,
            entropy_coef=args.entropy_coef,
            eval_interval=args.eval_interval,
            eval_episodes_per_profile=args.eval_episodes,
            seed=args.seed,
            max_time_s=args.max_time,
            observation_schema=args.observation_schema,
        )

        def duel_report(row: dict) -> None:
            if "eval_direct_win_rate" in row:
                print(
                    f"iter={row['iteration']:03d} steps={row['env_steps']:06d} "
                    f"win={row['eval_direct_win_rate']:.3f} "
                    f"death={row['eval_death_rate']:.3f} "
                    f"merge={row['eval_merge_rate']:.3f} "
                    f"timeout={row['eval_timeout_rate']:.3f} "
                    f"pk={row['eval_shot_pk']:.3f}"
                )
            elif row["iteration"] % 4 == 0:
                print(
                    f"iter={row['iteration']:03d} steps={row['env_steps']:06d} "
                    f"reward={row['mean_rollout_reward']:.3f} "
                    f"kl={row['approx_kl']:.4f}"
                )

        summary = train_option_policy(
            config,
            args.output,
            init_checkpoint=args.init_checkpoint,
            progress_callback=duel_report,
        )
        print(
            json.dumps(
                {
                    "best_checkpoint": summary["best_checkpoint"],
                    "final_checkpoint": summary["final_checkpoint"],
                    "teacher_accuracy": summary["teacher_accuracy"],
                    "post_bc_eval": summary["post_bc_eval"],
                    "best_eval": summary["best_eval"],
                    "final_eval": summary["final_eval"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "bvr-duel-selfplay-train":
        from .training.bvr_duel import (
            DuelPPOConfig,
            train_selfplay_option_policy,
        )

        config = DuelPPOConfig(
            total_steps=args.steps,
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            bc_steps=args.bc_steps,
            bc_epochs=args.bc_epochs,
            learning_rate=args.learning_rate,
            behavior_coef=args.behavior_coef,
            entropy_coef=args.entropy_coef,
            eval_interval=args.eval_interval,
            eval_episodes_per_profile=args.eval_episodes,
            seed=args.seed,
            max_time_s=args.max_time,
            observation_schema=args.observation_schema,
        )

        def selfplay_report(row: dict) -> None:
            if "eval_direct_rate" in row:
                print(
                    f"iter={row['iteration']:03d} steps={row['env_steps']:06d} "
                    f"direct={row['eval_direct_rate']:.3f} "
                    f"both_launch={row['eval_both_launched_rate']:.3f} "
                    f"merge={row['eval_merge_rate']:.3f} "
                    f"timeout={row['eval_timeout_rate']:.3f}"
                )

        summary = train_selfplay_option_policy(
            config,
            args.output,
            frozen_opponent_fraction=args.frozen_opponent_fraction,
            progress_callback=selfplay_report,
        )
        print(
            json.dumps(
                {
                    "best_checkpoint": summary["best_checkpoint"],
                    "final_checkpoint": summary["final_checkpoint"],
                    "post_bc_eval": summary["post_bc_eval"],
                    "best_eval": summary["best_eval"],
                    "final_eval": summary["final_eval"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "bvr-duel-league-train":
        from .training.bvr_duel import LeagueConfig, train_selfplay_league

        config = LeagueConfig(
            generations=args.generations,
            candidates_per_generation=args.candidates,
            generation1_steps=args.generation1_steps,
            iteration_steps=args.iteration_steps,
            bc_steps=args.bc_steps,
            bc_epochs=args.bc_epochs,
            tournament_episodes=args.tournament_episodes,
            final_eval_episodes=args.final_eval_episodes,
            seed=args.seed,
            max_time_s=args.max_time,
            observation_schema=args.observation_schema,
        )

        def league_report(row: dict) -> None:
            if row.get("event") == "king_selected":
                print(
                    f"generation={row['generation']} "
                    f"king={row['king']} checkpoint={row['checkpoint']}"
                )
            elif row.get("event") == "train_start":
                print(
                    f"generation={row['generation']} "
                    f"training={row['candidate']} "
                    f"init={row['init_checkpoint']}"
                )

        summary = train_selfplay_league(
            config,
            args.output,
            initial_king_checkpoint=args.initial_king_checkpoint,
            progress_callback=league_report,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "bvr-duel-match":
        from pathlib import Path

        from .training.bvr_duel import (
            evaluate_policy_match,
            load_option_checkpoint,
        )

        policy_a, _metadata_a = load_option_checkpoint(args.checkpoint_a)
        policy_b, _metadata_b = load_option_checkpoint(args.checkpoint_b)
        report = evaluate_policy_match(
            policy_a,
            policy_b,
            paired=args.paired,
            episodes=args.episodes,
            seed=args.seed,
            max_time_s=args.max_time,
        )
        report = {
            "checkpoint_a": args.checkpoint_a,
            "checkpoint_b": args.checkpoint_b,
            **report,
        }
        if args.paired:
            report["pairing"].update(seed=args.seed, max_time_s=args.max_time)
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "pilot-bridge":
        import os
        from pathlib import Path

        from .core.airman import make_airman
        from .interface.bridge import PilotBridge, serve_bridge

        token = os.environ.get(args.token_env)
        if token is None:
            parser.error(f"Set {args.token_env} to a secret of at least 16 characters")
        try:
            airman = make_airman(args.policy, Path(args.weights))
            bridge = PilotBridge(
                airman,
                token=token,
                max_packet_age_s=args.max_packet_age,
                response_ttl_s=args.ttl,
            )
            serve_bridge(bridge, port=args.port)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        return 0

    if args.command == "bvr-duel-eval":
        from pathlib import Path

        from .training.bvr_duel import (
            evaluate_selfplay_policy,
            evaluate_option_policy,
            load_option_checkpoint,
        )

        policy, metadata = load_option_checkpoint(args.checkpoint)
        observation_schema = metadata.get("observation_schema", "bvr_world_v2")
        if args.self_play:
            report = evaluate_selfplay_policy(
                policy,
                episodes=args.episodes_per_profile,
                seed=args.seed,
                max_time_s=args.max_time,
                observation_schema=observation_schema,
            )
        else:
            report = evaluate_option_policy(
                policy,
                episodes_per_profile=args.episodes_per_profile,
                seed=args.seed,
                max_time_s=args.max_time,
                observation_schema=observation_schema,
            )
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "bvr-duel-replay":
        from .replay.bvr_duel import render_duel_checkpoint_replay

        result = render_duel_checkpoint_replay(
            args.checkpoint,
            args.output,
            seed=args.seed,
            opponent_checkpoint=args.opponent_checkpoint,
            opponent_profile=args.opponent_profile,
            self_play=args.self_play,
            poster_path=args.poster,
            width=args.width,
            height=args.height,
            fps=args.fps,
            title=args.title,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "bvr-duel-viewer":
        from .replay.bvr_duel import build_duel_checkpoint_viewer

        result = build_duel_checkpoint_viewer(
            args.checkpoint,
            args.output,
            seed=args.seed,
            opponent_profile=args.opponent_profile,
            self_play=args.self_play,
            initial_view=args.initial_view,
            initial_aircraft=args.initial_aircraft,
            title=args.title,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "bvr-team-train":
        from .training.bvr_team import TeamPPOConfig, train_team_bvr

        config = TeamPPOConfig(
            total_agent_steps=args.steps,
            num_envs=args.num_envs,
            n_per_side=args.n_per_side,
            seed=args.seed,
        )

        def team_report(row: dict) -> None:
            if "eval_score" in row:
                print(
                    f"iter={row['iteration']:03d} "
                    f"agent_steps={row['agent_steps']:06d} "
                    f"blue={row['eval_blue_win']:.3f} "
                    f"red={row['eval_red_win']:.3f} "
                    f"both_launch={row['eval_both_launched']:.3f} "
                    f"chaff={row['eval_chaff']:.2f}"
                )

        summary = train_team_bvr(
            config,
            args.output,
            init_checkpoint=args.init_checkpoint,
            progress_callback=team_report,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "bvr-team-eval":
        from pathlib import Path

        from .core.bvr_team import evaluate_team_bvr
        from .training.bvr_duel import load_option_checkpoint

        policy, _metadata = load_option_checkpoint(args.checkpoint)
        report = evaluate_team_bvr(
            policy,
            episodes=args.episodes,
            n_per_side=args.n_per_side,
            seed=args.seed,
            safety_supervisor=args.safety_supervisor,
        )
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "bvr-team-viewer":
        from .replay.bvr_team import export_team_bvr_interactive

        result = export_team_bvr_interactive(
            args.checkpoint,
            args.output,
            seed=args.seed,
            max_time_s=args.max_time,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "wvr-bfm-train":
        from .training.wvr_bfm import WvrBfmConfig, train_wvr_bfm

        config = WvrBfmConfig(
            total_steps=args.steps,
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            entropy_coef=args.entropy_coef,
            gamma=args.gamma,
            init_log_std=args.init_log_std,
            widen_exploration_on_resume=args.widen_exploration_on_resume,
            seed=args.seed,
            max_time_s=args.max_time,
            soft_timeout_s=args.soft_timeout,
            soft_timeout_penalty=args.soft_timeout_penalty,
            eval_interval=args.eval_interval,
            eval_episodes=args.eval_episodes,
            bc_steps=args.bc_steps,
            bc_epochs=args.bc_epochs,
            bc_action_clip=args.bc_action_clip,
            bc_teacher=args.bc_teacher,
            expert_lead_offset_deg=args.expert_lead_offset_deg,
            expert_speed_mps=args.expert_speed,
            expert_fpa_gain=args.expert_fpa_gain,
            potential_coef=args.potential_coef,
            win_bonus=args.win_bonus,
            death_penalty=args.death_penalty,
            mutual_penalty=args.mutual_penalty,
            timeout_penalty=args.timeout_penalty,
            gun_solution_bonus_per_step=args.gun_solution_bonus,
            reward_scale=args.reward_scale,
            training_energy_guard=args.training_energy_guard,
            stall_guard_speed_mps=args.stall_guard_speed,
            stall_heading_scale=args.stall_heading_scale,
            altitude_guard_m=args.altitude_guard,
            opponent_style=args.opponent_style,
            observation_schema=args.observation_schema,
        )
        summary = train_wvr_bfm(
            config,
            args.output,
            init_checkpoint=args.init_checkpoint,
            progress_callback=None,
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
        return 0

    if args.command == "wvr-bfm-eval":
        from pathlib import Path

        from .training.policy import load_policy_checkpoint
        from .training.wvr_bfm import evaluate_wvr_bfm

        policy, metadata = load_policy_checkpoint(args.checkpoint)
        schema = metadata.get("observation_schema")
        if schema not in {"continuous_local_v1", "continuous_local_v2"}:
            parser.error("Checkpoint is not a continuous WVR BFM policy")
        report = evaluate_wvr_bfm(
            policy,
            episodes=args.episodes,
            seed=args.seed,
            max_time_s=args.max_time,
            soft_timeout_s=args.soft_timeout,
            soft_timeout_penalty=args.soft_timeout_penalty,
            opponent_style=args.opponent_style,
            observation_schema=schema,
            energy_guard=args.energy_guard,
            stall_guard_speed_mps=args.stall_guard_speed,
            stall_heading_scale=args.stall_heading_scale,
            altitude_guard_m=args.altitude_guard,
        )
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "wvr-tactics-train":
        from .training.wvr_tactics import WvrPPOConfig, train_wvr_tactics

        config = WvrPPOConfig(
            total_steps=args.steps,
            bc_steps=args.bc_steps,
            bc_epochs=args.bc_epochs,
            seed=args.seed,
            observation_schema=args.observation_schema,
            teacher_opponent_probability=args.teacher_opponent_probability,
            potential_coef=args.potential_coef,
            win_bonus=args.win_bonus,
            death_penalty=args.death_penalty,
            timeout_penalty=args.timeout_penalty,
            gun_solution_bonus_per_step=args.gun_solution_bonus,
        )

        def wvr_report(row: dict) -> None:
            if "eval_score" in row:
                print(
                    f"iter={row['iteration']:03d} "
                    f"steps={row['env_steps']:06d} "
                    f"win={row['eval_win']:.3f} "
                    f"death={row['eval_death']:.3f} "
                    f"hit={row['eval_hit_rate']:.3f} "
                    f"energy={row['eval_energy']:.0f} "
                    f"speed={row['eval_speed']:.0f}"
                )

        summary = train_wvr_tactics(
            config,
            args.output,
            progress_callback=wvr_report,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "wvr-tactics-eval":
        from pathlib import Path

        from .training.wvr_tactics import (
            evaluate_wvr_tactics,
            load_wvr_moe_checkpoint,
            load_wvr_tactics_checkpoint,
        )

        try:
            policy, _metadata = load_wvr_moe_checkpoint(args.checkpoint)
        except ValueError:
            policy, _metadata = load_wvr_tactics_checkpoint(args.checkpoint)
        start_kind = None if args.start_kind == "standard" else args.start_kind
        report = evaluate_wvr_tactics(
            policy,
            episodes=args.episodes,
            seed=args.seed,
            observation_schema=args.observation_schema,
            start_kind=start_kind,
        )
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "wvr-tactics-replay":
        from .replay.wvr_tactics import (
            render_wvr_moe_replay,
            render_wvr_versus_replay,
        )

        if args.self_play or args.opponent_checkpoint is not None:
            result = render_wvr_versus_replay(
                args.checkpoint,
                args.output,
                opponent_checkpoint=args.opponent_checkpoint,
                seed=args.seed,
                start_kind=(
                    None if args.start_kind == "standard" else args.start_kind
                ),
                max_time_s=args.max_time,
                poster_path=args.poster,
                width=args.width,
                height=args.height,
                fps=args.fps,
                title=args.title,
            )
        else:
            result = render_wvr_moe_replay(
                args.checkpoint,
                args.output,
                seed=args.seed,
                poster_path=args.poster,
                width=args.width,
                height=args.height,
                fps=args.fps,
                title=args.title,
            )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "wvr-tactics-match":
        from pathlib import Path

        from .training.wvr_tactics import (
            evaluate_wvr_option_match,
            load_wvr_moe_checkpoint,
            load_wvr_tactics_checkpoint,
        )

        def load_option_policy(checkpoint: str):
            try:
                return load_wvr_tactics_checkpoint(checkpoint)[0]
            except ValueError:
                return load_wvr_moe_checkpoint(checkpoint)[0]

        policy_a = load_option_policy(args.checkpoint_a)
        policy_b = load_option_policy(args.checkpoint_b)
        report = evaluate_wvr_option_match(
            policy_a,
            policy_b,
            paired=args.paired,
            rotate_180=args.rotate_180,
            episodes=args.episodes,
            seed=args.seed,
            max_time_s=args.max_time,
            start_kind=(
                None if args.start_kind == "standard" else args.start_kind
            ),
            curriculum_mix=args.curriculum_mix,
            observation_schema=args.observation_schema,
        )
        report = {
            "checkpoint_a": args.checkpoint_a,
            "checkpoint_b": args.checkpoint_b,
            **report,
        }
        if args.paired:
            report["pairing"].update(seed=args.seed, max_time_s=args.max_time)
            report["pairing"].update(
                start_kind=args.start_kind, curriculum_mix=args.curriculum_mix
            )
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "wvr-league-train":
        from .training.wvr_league import (
            WvrLeagueConfig,
            train_wvr_selfplay_league,
        )

        config = WvrLeagueConfig(
            generations=args.generations,
            candidates_per_generation=args.candidates,
            iteration_steps=args.steps,
            num_envs=args.num_envs,
            rollout_steps=args.rollout_steps,
            learning_rate=args.learning_rate,
            entropy_coef=args.entropy_coef,
            tournament_episodes=args.tournament_episodes,
            final_eval_episodes=args.final_eval_episodes,
            eval_interval=args.eval_interval,
            eval_episodes=args.eval_episodes,
            max_time_s=args.max_time,
            seed=args.seed,
            randomize_rotation=args.randomize_rotation,
            observation_schema=args.observation_schema,
        )

        def wvr_league_report(row: dict) -> None:
            if row.get("event") == "king_selected":
                print(
                    f"generation={row['generation']} "
                    f"king={row['king']} checkpoint={row['checkpoint']}"
                )
            elif row.get("event") == "train_start":
                print(
                    f"generation={row['generation']} "
                    f"training={row['candidate']} "
                    f"init={row['init_checkpoint']}"
                )

        summary = train_wvr_selfplay_league(
            config,
            args.output,
            initial_king_checkpoint=args.initial_king_checkpoint,
            progress_callback=wvr_league_report,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "a2a-eval":
        from .core.sensors import SensorConfig
        from .training.a2a import (
            evaluate_a2a_hierarchical,
            load_hierarchical_policy,
        )

        seeds = list(args.seeds) if args.seeds else [args.seed]
        learned_policy, learned_metadata = load_hierarchical_policy(
            bvr_checkpoint=args.bvr_checkpoint,
            wvr_checkpoint=args.wvr_checkpoint,
            bvr_mode="ppo",
        )
        rule_policy, rule_metadata = load_hierarchical_policy(
            bvr_checkpoint=args.bvr_checkpoint,
            wvr_checkpoint=args.wvr_checkpoint,
            bvr_mode="rule",
        )
        learned_bvr_metadata = learned_metadata.get("bvr_metadata") or {}
        learned_wvr_metadata = learned_metadata.get("wvr_metadata") or {}
        resolve_bvr_mode = (
            args.bvr_observation_mode
            or learned_bvr_metadata.get("observation_mode", "privileged")
        )
        resolve_wvr_mode = (
            args.wvr_observation_mode
            or learned_wvr_metadata.get("observation_mode", "privileged")
        )
        raw_sensor_config = (
            learned_bvr_metadata.get("sensor_config")
            if resolve_bvr_mode == "sensor"
            else learned_wvr_metadata.get("sensor_config")
        )
        sensor_config = (
            SensorConfig(**dict(raw_sensor_config))
            if raw_sensor_config
            else None
        )
        common = {
            "episodes": args.episodes,
            "randomize": not args.no_randomize,
            "max_bvr_time_s": args.max_bvr_time,
            "max_wvr_time_s": args.max_wvr_time,
            "bvr_observation_mode": resolve_bvr_mode,
            "wvr_observation_mode": resolve_wvr_mode,
            "sensor_config": sensor_config,
        }
        per_seed: dict[str, dict] = {}
        for seed in seeds:
            learned = evaluate_a2a_hierarchical(
                learned_policy,
                seed=seed,
                **common,
            )
            rule = evaluate_a2a_hierarchical(
                rule_policy,
                seed=seed,
                **common,
            )
            per_seed[str(seed)] = {
                "learned_bvr_wvr": learned,
                "rule_bvr_wvr": rule,
            }

        aggregate: dict[str, dict] = {}
        for side in ("learned_bvr_wvr", "rule_bvr_wvr"):
            side_rows = [per_seed[str(seed)][side] for seed in seeds]
            aggregated: dict = {}
            for key in side_rows[0]:
                if key in {"episodes"}:
                    continue
                values = [
                    float(row[key])
                    for row in side_rows
                    if row[key] is not None
                ]
                aggregated[key] = float(sum(values) / len(values)) if values else None
            aggregated["episodes"] = args.episodes * len(seeds)
            aggregate[side] = aggregated
        report_data = {
            "mode": "zero_shot_frozen_bvr_and_wvr",
            "checkpoints": {
                "bvr": args.bvr_checkpoint,
                "wvr": args.wvr_checkpoint,
            },
            "metadata": {
                "learned": learned_metadata,
                "rule": rule_metadata,
            },
            "seeds": seeds,
            "episodes_per_seed": args.episodes,
            "max_bvr_time_s": args.max_bvr_time,
            "max_wvr_time_s": args.max_wvr_time,
            "bvr_observation_mode": resolve_bvr_mode,
            "wvr_observation_mode": resolve_wvr_mode,
            "aggregate": aggregate,
            "per_seed": per_seed,
        }
        if args.output:
            from pathlib import Path

            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report_data, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(report_data["aggregate"], indent=2))
        return 0

    scenario = SCENARIOS[args.scenario]
    result = run_episode(
        scenario,
        backend=args.backend,
        steps=args.steps,
        trace_path=args.trace,
    )
    for trace in result.traces:
        concepts = trace.concepts
        proposal = trace.proposal
        print(
            f"step={trace.step:02d} t={trace.time_s:6.1f}s "
            f"skill={trace.routing['selected_skill']:<9} "
            f"conf={trace.routing['confidence']:.2f} "
            f"range={concepts['range_km']:6.2f}km "
            f"angle_off={concepts['angle_off_deg']:5.1f}deg "
            f"target=({proposal['target']['heading_rad']:.2f},"
            f"{proposal['target']['altitude_m']:.0f}m,"
            f"{proposal['target']['speed_mps']:.0f}m/s)"
        )
        print(f"  rationale: {' '.join(proposal['rationale'])}")

    print(
        f"backend={result.backend} time={result.time_s:.1f}s "
        f"done={result.done} reason={result.termination_reason}"
    )
    if args.trace:
        print(f"trace={args.trace}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

