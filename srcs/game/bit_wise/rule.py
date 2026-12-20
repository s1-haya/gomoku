from dataclasses import replace

from srcs.constants import BLACK, WHITE, CAPTURE_GOAL
from srcs.game.base_rule import GameRule
from srcs.game.bit_wise.state import BitBoardGameState
from srcs.game.bit_wise.operations import (
    update_bit_board,
    check_bit_board_line,
    generate_capture_candidates,
    is_full,
)


class BitBoardGameRule(GameRule[BitBoardGameState]):
    """Manage game rules using directional bitboards."""

    def is_legal_move(
        self,
        state: BitBoardGameState,
        move: tuple[int, int],
        stone: int,
    ) -> bool:
        """Check whether a move satisfies the game rules."""

        if (
            state.winner is not None
            or stone != state.current_turn
        ):
            return False

        return update_bit_board(
            state.board,
            move,
            stone,
        ) is not None

    def apply_move(
        self,
        state: BitBoardGameState,
        move: tuple[int, int],
        stone: int,
    ) -> BitBoardGameState:
        """Return a new game state after applying a legal move."""
        result = self.try_apply_move(state, move, stone)

        if result is None:
            raise ValueError(f"Illegal move: {move}")

        next_state, _ = result

        return next_state

    def get_winner(
        self,
        state: BitBoardGameState,
    ) -> int | None:
        """Return the winning stone, or None if no winner exists."""

        return state.winner

    def is_terminal(
        self,
        state: BitBoardGameState,
    ) -> bool:
        """Check whether the game has ended."""

        return (
            state.winner is not None
            or is_full(state.board)
        )

    def try_apply_move(
        self,
        state: BitBoardGameState,
        move: tuple[int, int],
        stone: int,
    ) -> tuple[
        BitBoardGameState, 
        tuple[tuple[int, int], ...] 
    ] | None :
        if state.winner is not None:
            return None

        if stone != state.current_turn:
            return None

        result = update_bit_board(
            state.board, move, stone
        )

        if result is None:
            return None

        board, captured_positions = result
        captured_count = len(captured_positions)
        black_captured, white_captured = state.captures
        black_count, white_count = state.stone_counts

        if stone == BLACK:
            black_captured += captured_count
            black_count += 1
            white_count -= captured_count
        else:
            white_captured += captured_count
            white_count += 1
            black_count -= captured_count

        next_state = replace(
            state,
            board=board,
            captures=(black_captured, white_captured),
            current_turn=-stone,
            last_move=move,
            stone_counts=(black_count, white_count)
        )

        return self._resolve_game_state(next_state, stone), captured_positions

    def _resolve_game_state(
        self,
        state: BitBoardGameState,
        stone: int,
    ) -> BitBoardGameState:
        """Resolve capture and alignment winning conditions."""

        black_captured, white_captured = state.captures

        # Capture victory.
        if black_captured >= CAPTURE_GOAL:
            return replace(
                state,
                winner=BLACK,
                pending_winner=None,
            )

        if white_captured >= CAPTURE_GOAL:
            return replace(
                state,
                winner=WHITE,
                pending_winner=None,
            )

        # Resolve the previous player's pending alignment.
        pending = state.pending_winner

        if pending is not None:
            if check_bit_board_line(state.board, pending):
                return replace(
                    state,
                    winner=pending,
                    pending_winner=None,
                )

        # Check the current player's alignment.
        if not check_bit_board_line(state.board, stone):
            if pending is None:
                return state

            return replace(
                state,
                pending_winner=None,
            )

        # Check whether the opponent can prevent the victory.
        can_break, can_win_by_capture = (
            self._check_endgame_capture(state, stone)
        )

        if can_win_by_capture:
            return replace(
                state,
                winner=-stone,
                pending_winner=None,
            )

        if can_break:
            return replace(
                state,
                pending_winner=stone,
            )

        # The alignment cannot be broken.
        return replace(
            state,
            winner=stone,
            pending_winner=None,
        )

    def _check_endgame_capture(
        self,
        state: BitBoardGameState,
        stone: int,
    ) -> tuple[bool, bool]:
        """Check whether the opponent can break or defeat an alignment.

        Returns:
            can_break:
                Whether the opponent can remove all winning alignments.

            can_win_by_capture:
                Whether the opponent can reach the capture goal.
        """

        opponent = -stone

        captured_count = state.captures[
            0 if opponent == BLACK else 1
        ]

        candidates = generate_capture_candidates(
            state.board,
            opponent,
        )

        can_break = False

        for move in candidates:

            result = update_bit_board(
                state.board,
                move,
                opponent,
            )

            if result is None:
                continue

            board, captured_positions = result
            if not captured_positions:
                continue

            # Capture victory takes priority.
            if captured_count + len(captured_positions) >= CAPTURE_GOAL:
                return can_break, True

            # Check whether all winning alignments are broken.
            if not check_bit_board_line(board, stone):
                can_break = True

        return can_break, False
