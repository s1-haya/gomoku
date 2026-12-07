import numpy as np

from typing import Protocol
from srcs.game.base_rule import GameRule
from srcs.game.array_board.state import ArrayBoardGameState
from srcs.check_line import check_line
from srcs.check_three_double import check_three_double
from srcs.update_board import update_board
from dataclasses import replace
from srcs.constants import (
    BLACK,
    WHITE,
)

CAPTURE_GOAL = 10
EMPTY_CELL = 0


class ArrayBoardGameRule(GameRule[ArrayBoardGameState]):
    """Manage move validation, captures and winning conditions."""

    def is_legal_move(
        self,
        state: ArrayBoardGameState,
        move: tuple[int, int],
        stone: int,
    ) -> bool:
        """Check whether a move satisfies the game rules."""
        row, col = move
        rows, cols = state.board.shape

        if not (
            stone in (1, WHITE)
            and 0 <= row < rows
            and 0 <= col < cols
            and state.board[row, col] == EMPTY_CELL
        ):
            return False

        board, _ = update_board(
            state.board,
            move,
            current_player=stone,
        )

        return not check_three_double(board, move, stone)

    def apply_move(
        self,
        state: ArrayBoardGameState,
        move: tuple[int, int],
        stone: int,
    ) -> ArrayBoardGameState:
        """Return a new game state after applying a legal move."""
        if state.winner is not None:
            raise ValueError("The game has already ended")

        if stone != state.current_turn:
            raise ValueError("Invalid turn")

        board, captured = update_board(
            state.board,
            move,
            current_player=stone,
        )

        if not self.is_legal_move(state, move, stone):
            return replace(state, board=board, winner=-stone)
            # raise ValueError(f"Illegal move: {move}")

        black_captured, white_captured = state.captures

        if stone == 1:
            black_captured += captured
        else:
            white_captured += captured

        next_state = ArrayBoardGameState(
            board=board,
            captures=(black_captured, white_captured),
            current_turn=-stone,
            pending_winner=state.pending_winner,
        )

        return self._resolve_game_state(next_state, stone)

    def get_winner(
        self,
        state: ArrayBoardGameState,
    ) -> int | None:
        """Return the winning stone, or None if no winner exists."""
        black_captured, white_captured = state.captures

        if black_captured >= CAPTURE_GOAL:
            return BLACK

        if white_captured >= CAPTURE_GOAL:
            return WHITE

        if check_line(state.board, BLACK):
            return BLACK

        if check_line(state.board, WHITE):
            return WHITE

        return None

    def is_terminal(
        self,
        state: ArrayBoardGameState,
    ) -> bool:
        """Check whether the game has ended."""
        return self.get_winner(state) is not None or not np.any(
            state.board == EMPTY_CELL
        )

    def _resolve_game_state(
        self,
        state: ArrayBoardGameState,
        stone: int,
    ) -> ArrayBoardGameState:
        """Resolve capture and alignment winning conditions."""
        black_captured, white_captured = state.captures

        if black_captured >= CAPTURE_GOAL:
            return replace(
                state,
                winner=1,
                pending_winner=None,
            )

        if white_captured >= CAPTURE_GOAL:
            return replace(
                state,
                winner=-1,
                pending_winner=None,
            )

        if state.pending_winner is not None:
            if check_line(state.board, state.pending_winner):
                return replace(
                    state,
                    winner=state.pending_winner,
                    pending_winner=None,
                )

        if check_line(state.board, stone):
            return replace(
                state,
                pending_winner=stone,
            )

        return replace(
            state,
            pending_winner=None,
        )
