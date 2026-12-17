"""Command-line entry points for the first Skyweave vertical slice."""

from __future__ import annotations

import argparse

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

