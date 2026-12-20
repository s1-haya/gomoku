from collections.abc import Iterator
from typing import Protocol

from srcs.game.base_state import GameStateT_contra


class CandidateGenerator(Protocol[GameStateT_contra]):
    """Generate candidate moves in lazy stages."""

    def generate(
        self,
        state: GameStateT_contra,
    ) -> Iterator[list[tuple[int, int]]]:
        """Yield candidate stages in deterministic order."""
        ...
