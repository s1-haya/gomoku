from typing import Protocol
from srcs.game.base_state import GameStateT_contra


class Evaluator(Protocol[GameStateT_contra]):
    """Define the interface for move and board evaluation.

    Implementations provide two types of heuristic evaluation:

    - Move evaluation ranks candidate moves by their potential value.
    - Board evaluation estimates the advantage of a game state
      from the specified player's perspective.

    AIPlayer uses this interface without depending on a specific
    evaluation strategy.
    """

    def score_move(
        self,
        state: GameStateT_contra,
        move: tuple[int, int],
        stone: int,
    ) -> float:
        """Score a candidate move for the given stone."""

    def score_moves(
        self,
        state: GameStateT_contra,
        moves: list[tuple[int, int]],
        stone: int,
    ) -> list[float]:
        """Score multiple candidate moves in input order."""
        ...

    def score_board(
        self,
        state: GameStateT_contra,
        stone: int,
    ) -> float:
        """Evaluate the board from the given player's perspective."""

    def initialize(
    self,
    state: GameStateT_contra,
    ) -> None:
        ...

    def make(
        self,
        next_state: GameStateT_contra,
        move: tuple[int, int],
        captured_positions: tuple[tuple[int, int], ...],
    ) -> None:
        ...

    def unmake(self) -> None:
        ...
