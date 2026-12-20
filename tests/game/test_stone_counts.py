"""Regression tests for incremental stone counts.

Run from the repository root:
    python -m unittest discover -s tests/game -p test_stone_counts.py -v
"""
import random
import unittest
from dataclasses import FrozenInstanceError

from srcs.constants import BLACK, WHITE, GRID_SIZE
from srcs.game.bit_wise.state import BitBoardGameState
from srcs.game.bit_wise.rule import BitBoardGameRule


class TestStoneCounts(unittest.TestCase):
    def setUp(self):
        self.rules = BitBoardGameRule()
        self.initial = BitBoardGameState.initial()

    def assert_counts(self, state, expected=None):
        horizontal = state.board.horizontal
        actual = (
            sum(int(bits).bit_count() for bits in horizontal.black),
            sum(int(bits).bit_count() for bits in horizontal.white),
        )
        self.assertEqual(state.stone_counts, actual)
        if expected is not None:
            self.assertEqual(state.stone_counts, expected)
        self.assertTrue(all(count >= 0 for count in state.stone_counts))

    def play(self, state, move):
        self.assert_counts(state)
        before = state.stone_counts
        board_before = state.board
        result = self.rules.try_apply_move(state, move, state.current_turn)
        self.assertIsNotNone(result, f'Illegal fixture move: {move}')
        child, captured = result
        self.assert_counts(child)
        self.assertEqual(state.stone_counts, before)
        self.assertEqual(state.board, board_before)
        self.assert_counts(state)
        return child, captured

    def position(self, moves):
        state = self.initial
        for move in moves:
            state, _ = self.play(state, move)
        return state

    def test_empty_board(self):
        self.assert_counts(self.initial, (0, 0))

    def test_black_placement(self):
        child, captured = self.play(self.initial, (9, 9))
        self.assertFalse(captured)
        self.assert_counts(child, (1, 0))

    def test_white_placement(self):
        state = self.position([(9, 9)])
        child, captured = self.play(state, (0, 0))
        self.assertFalse(captured)
        self.assert_counts(child, (1, 1))

    def test_black_capture(self):
        state = self.position([(9, 6), (9, 7), (0, 0), (9, 8)])
        child, captured = self.play(state, (9, 9))
        self.assertEqual(set(captured), {(9, 7), (9, 8)})
        self.assert_counts(child, (3, 0))
        self.assertEqual(child.captures, (2, 0))

    def test_white_capture(self):
        state = self.position([(9, 7), (9, 6), (9, 8)])
        child, captured = self.play(state, (9, 9))
        self.assertEqual(set(captured), {(9, 7), (9, 8)})
        self.assert_counts(child, (0, 2))
        self.assertEqual(child.captures, (0, 2))

    def test_multiple_captures(self):
        state = self.position([
            (9, 6), (9, 7), (6, 9), (9, 8),
            (0, 0), (7, 9), (0, 2), (8, 9),
        ])
        child, captured = self.play(state, (9, 9))
        self.assertEqual(set(captured), {(9, 7), (9, 8), (7, 9), (8, 9)})
        self.assert_counts(child, (5, 0))
        self.assertEqual(child.captures, (4, 0))

    def test_reuse_captured_square(self):
        state = self.position([(9, 6), (9, 7), (0, 0), (9, 8), (9, 9)])
        child, _ = self.play(state, (9, 7))
        self.assert_counts(child, (3, 1))

    def test_illegal_moves_preserve_state(self):
        state = self.position([(9, 9)])
        for move in [(9, 9), (-1, 0), (GRID_SIZE, 0), (0, GRID_SIZE)]:
            with self.subTest(move=move):
                self.assertIsNone(self.rules.try_apply_move(state, move, state.current_turn))
                self.assert_counts(state, (1, 0))

    def test_double_three_preserves_state(self):
        state = self.position([
            (9, 8), (0, 0), (9, 10), (0, 2),
            (8, 9), (0, 4), (10, 9), (0, 6),
        ])
        self.assertIsNone(self.rules.try_apply_move(state, (9, 9), BLACK))
        self.assert_counts(state, (4, 4))

    def test_sibling_states_are_independent(self):
        parent = self.position([(9, 6), (9, 7), (0, 0), (9, 8)])
        capture_child, _ = self.play(parent, (9, 9))
        quiet_child, _ = self.play(parent, (2, 2))
        self.assert_counts(parent, (2, 2))
        self.assert_counts(capture_child, (3, 0))
        self.assert_counts(quiet_child, (3, 2))

    def test_state_is_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            self.initial.stone_counts = (1, 1)
        with self.assertRaises(TypeError):
            self.initial.stone_counts[0] = 1

    def test_random_legal_sequences(self):
        rng = random.Random(42)
        for game in range(3):
            state = self.initial
            for ply in range(60):
                if state.winner is not None:
                    break
                moves = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
                rng.shuffle(moves)
                for move in moves:
                    result = self.rules.try_apply_move(state, move, state.current_turn)
                    if result is None:
                        continue
                    child, captured = result
                    black, white = state.stone_counts
                    n = len(captured)
                    expected = (black + 1, white - n) if state.current_turn == BLACK else (black - n, white + 1)
                    with self.subTest(game=game, ply=ply, move=move):
                        self.assert_counts(child, expected)
                        self.assert_counts(state, (black, white))
                    state = child
                    break
                else:
                    break


if __name__ == '__main__':
    unittest.main()
