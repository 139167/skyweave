"""Side assignment and reporting for the optional paired match protocol."""

from dataclasses import dataclass, field


@dataclass
class MatchSchedule:
    episodes: int
    seed: int
    paired: bool = False
    _games: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.paired and (self.episodes <= 0 or self.episodes % 2):
            raise ValueError("Paired matches require a positive even number of episodes.")

    def __iter__(self):
        for index in range(self.episodes):
            yield self.seed + (index // 2 if self.paired else index), bool(index % 2)

    def record(self, seed: int, swapped: bool, reason: str, winning_side: str | None):
        if self.paired:
            self._games.append({
                "seed": seed,
                "candidate_a_side": "red" if swapped else "blue",
                "termination_reason": reason,
                "winning_side": winning_side,
            })

    def report(self) -> dict:
        if not self.paired:
            return {}
        if len(self._games) != self.episodes:
            raise RuntimeError("Incomplete paired match.")
        by_side = {}
        for side in ("blue", "red"):
            games = [g for g in self._games if g["candidate_a_side"] == side]
            by_side[side] = {
                "episodes": len(games),
                "candidate_a_direct_wins": sum(g["winning_side"] == side for g in games),
                "candidate_b_direct_wins": sum(
                    g["winning_side"] is not None and g["winning_side"] != side
                    for g in games
                ),
            }
        return {"pairing": {
            "protocol": "same_seed_swap_v1",
            "pairs": self.episodes // 2,
            "by_candidate_a_side": by_side,
            "direct_wins_by_side": {
                side: sum(g["winning_side"] == side for g in self._games)
                for side in ("blue", "red")
            },
            "games": self._games,
        }}
