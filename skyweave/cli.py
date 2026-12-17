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

    subparsers.add_parser("list-skills", help="Print registered skill specifications.")

    train = subparsers.add_parser("train", help="Train the WVR guns PPO baseline.")
    train.add_argument(
        "--config",
        type=str,
        default=None,
        help="Load PPOConfig from a JSON file; other training options are ignored.",
    )
    train.add_argument("--backend", choices=("kinematic", "jsbsim"), default="kinematic")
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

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

        result = train_ppo(config, args.output, progress_callback=report)
        print(f"checkpoint={result.checkpoint_path} env_steps={result.env_steps}")
        if result.pre_train_eval is not None:
            print(json.dumps({"pre_train_eval": result.pre_train_eval}, indent=2))
        if result.final_eval is not None:
            print(json.dumps({"final_eval": result.final_eval}, indent=2))
        return 0

    if args.command == "eval":
        from .training.policy import load_policy_checkpoint
        from .training.ppo import (
            evaluate_policy,
            evaluate_random_baseline,
            evaluate_rule_baseline,
        )

        policy, _ = load_policy_checkpoint(args.checkpoint)
        randomize = not args.no_randomize
        common = {
            "episodes": args.episodes,
            "backend": args.backend,
            "randomize": randomize,
            "seed": args.seed,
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

