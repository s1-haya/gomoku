from dataclasses import dataclass


@dataclass
class CandidateStats:
    calls: int = 0
    generated: int = 0
    attempted: int = 0
    illegal: int = 0
    explored: int = 0
    pruned: int = 0
    limited: int = 0

    generation_time: float = 0.0
    ordering_time: float = 0.0


class CandidateAnalyzer:
    def __init__(self):
        self._stats: dict[int, CandidateStats] = {}

    def reset(self):
        self._stats.clear()

    def record_generation(
        self,
        count: int,
        generation_time: float,
        ordering_time: float,
    ) -> CandidateStats:
        stats = self._stats.get(count)

        if stats is None:
            stats = CandidateStats()
            self._stats[count] = stats

        stats.calls += 1
        stats.generated += count
        stats.generation_time += generation_time
        stats.ordering_time += ordering_time

        return stats

    def print_stats(self):
        print("\n--- Candidate Analysis ---")

        print(
            f"{'Count':>6} "
            f"{'Calls':>8} "
            f"{'Gen(us)':>10} "
            f"{'Order(us)':>10} "
            f"{'Explored':>10} "
            f"{'Pruned':>10} "
            f"{'Limited':>10}"
        )

        for count, stats in sorted(self._stats.items()):
            generation_us = (
                stats.generation_time / stats.calls * 1e6
            )
            ordering_us = (
                stats.ordering_time / stats.calls * 1e6
            )

            print(
                f"{count:>6} "
                f"{stats.calls:>8} "
                f"{generation_us:>10.2f} "
                f"{ordering_us:>10.2f} "
                f"{stats.explored:>10} "
                f"{stats.pruned:>10} "
                f"{stats.limited:>10}"
            )
