import numpy as np

from typing import Protocol
from srcs.game.base_state import GameStateT

class GameRule(Protocol[GameStateT]):
    """Manage move validation, captures and winning conditions."""

    def is_legal_move(
        self,
        state: GameStateT,
        move: tuple[int, int],
        stone: int,
    ) -> bool:
        """Check whether a move satisfies the game rules."""


    def apply_move(
        self,
        state: GameStateT,
        move: tuple[int, int],
        stone: int,
    ) -> GameStateT:
        """Return a new game state after applying a legal move."""


    def get_winner(
        self,
        state: GameStateT,
    ) -> int | None:
        """Return the winning stone, or None if no winner exists."""


    def is_terminal(
        self,
        state: GameStateT,
    ) -> bool:
        """Check whether the game has ended."""

    def try_apply_move(
        self,
        state: GameStateT,
        move: tuple[int, int],
        stone: int,
    ) -> tuple[GameStateT, tuple[tuple[int, int], ...] | None]:
        """Apply a legal move or return None if it is illegal."""
        ...
