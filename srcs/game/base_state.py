from typing import Protocol, TypeVar


class GameState(Protocol):
    """Define the minimum state interface required by the AI."""

    @property
    def current_turn(self) -> int:
        ...

    def stone_at(self, row: int, col: int) -> int:
        ...

GameStateT = TypeVar(
    "GameStateT",
    bound=GameState,
)

GameStateT_contra = TypeVar(
    "GameStateT_contra",
    bound=GameState,
    contravariant=True,
)