from typing import Protocol

from srcs.game.base_state import GameStateT_contra


class CandidateGenerator(Protocol[GameStateT_contra]):
    """Generate candidate moves from a game state."""

    def generate(
        self,
        state: GameStateT_contra,
    ) -> list[tuple[int, int]]:
        """Return candidate moves in deterministic order."""
        ...
