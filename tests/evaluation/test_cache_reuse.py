"""Regression tests for cached line scores in batch move ordering.

Run from the repository root:
    python -m unittest discover -s tests/evaluation -p test_cache_reuse.py -v
"""
import unittest

import numpy as np

from srcs.constants import BLACK, WHITE, GRID_SIZE
from srcs.evaluation.numba_evaluator import NumbaBatchEvaluator
from srcs.game.bit_wise.state import BitBoardGameState
from srcs.game.bit_wise.rule import BitBoardGameRule


class TestCacheReuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator = NumbaBatchEvaluator()
        cls.rules = BitBoardGameRule()

    def setUp(self):
        self.state = BitBoardGameState.initial()
        self.evaluator.initialize(self.state)

    def _play(self, state, move):
        result = self.rules.try_apply_move(state, move, state.current_turn)
        self.assertIsNotNone(result, f"Illegal fixture move: {move}")
        return result

    def _position(self, moves):
        state = self.state
        for move in moves:
            state, _ = self._play(state, move)
        self.evaluator.initialize(state)
        return state

    def _assert_scores(self, state, moves):
        for stone in (BLACK, WHITE):
            with self.subTest(stone=stone):
                expected = [self.evaluator.score_move(state, m, stone) for m in moves]
                actual = self.evaluator.score_moves(state, moves, stone)
                self.assertEqual(actual, expected)
                self.assertEqual(
                    sorted(moves, key=dict(zip(moves, actual)).__getitem__, reverse=True),
                    sorted(moves, key=dict(zip(moves, expected)).__getitem__, reverse=True),
                )

    def _snapshot(self):
        e = self.evaluator
        return (e._line_scores.copy(), e._total_score, e._capture_score, len(e._undo_stack))

    def _assert_snapshot(self, snapshot):
        scores, total, capture, depth = snapshot
        e = self.evaluator
        np.testing.assert_array_equal(e._line_scores, scores)
        self.assertEqual(e._total_score, total)
        self.assertEqual(e._capture_score, capture)
        self.assertEqual(len(e._undo_stack), depth)

    def test_score_moves_after_initialize(self):
        state = self._position([(9, 7), (8, 8), (9, 8), (8, 9)])
        self._assert_scores(state, [(9, 6), (9, 9), (8, 7), (10, 8)])

    def test_score_moves_empty_board(self):
        self._assert_scores(self.state, [(0, 0), (9, 9), (GRID_SIZE-1, GRID_SIZE-1)])

    def test_score_moves_empty_candidates(self):
        self.assertEqual(self.evaluator.score_moves(self.state, [], BLACK), [])

    def test_score_moves_after_make_unmake(self):
        state = self._position([(9, 7), (0, 0), (9, 8), (0, 2)])
        moves = [(9, 6), (8, 8), (10, 8)]
        snapshot = self._snapshot()
        self._assert_scores(state, moves)
        child, captured = self._play(state, (9, 9))
        self.assertFalse(captured)
        self.evaluator.make(child, (9, 9), captured)
        try:
            self._assert_scores(child, moves)
        finally:
            self.evaluator.unmake()
        self._assert_snapshot(snapshot)
        self._assert_scores(state, moves)

    def test_score_moves_after_capture(self):
        state = self._position([(9, 6), (9, 7), (0, 0), (9, 8)])
        snapshot = self._snapshot()
        parent_moves = [(9, 9), (8, 7), (10, 8)]
        self._assert_scores(state, parent_moves)
        child, captured = self._play(state, (9, 9))
        self.assertEqual(set(captured), {(9, 7), (9, 8)})
        self.evaluator.make(child, (9, 9), captured)
        try:
            self._assert_scores(child, [(9, 7), (9, 8), (8, 7), (10, 8)])
        finally:
            self.evaluator.unmake()
        self._assert_snapshot(snapshot)
        self._assert_scores(state, parent_moves)

    def test_score_moves_sibling_nodes(self):
        state = self._position([(9, 7), (0, 0), (9, 8), (0, 2)])
        snapshot = self._snapshot()
        moves = [(9, 6), (9, 9), (8, 8), (10, 8)]
        for move in moves:
            with self.subTest(move=move):
                child, captured = self._play(state, move)
                self.evaluator.make(child, move, captured)
                try:
                    self._assert_scores(child, [m for m in moves if m != move])
                finally:
                    self.evaluator.unmake()
                self._assert_snapshot(snapshot)
                self._assert_scores(state, moves)

    def test_score_moves_does_not_modify_cache(self):
        state = self._position([(9, 7), (8, 8), (9, 8), (8, 9)])
        snapshot = self._snapshot()
        self._assert_scores(state, [(9, 6), (9, 9), (8, 7)])
        self._assert_snapshot(snapshot)

    def test_score_moves_nested_make_unmake(self):
        state = self._position([(9, 7), (8, 7)])
        snapshot = self._snapshot()
        child, captured = self._play(state, (9, 8))
        self.evaluator.make(child, (9, 8), captured)
        try:
            child_snapshot = self._snapshot()
            grandchild, captured = self._play(child, (8, 8))
            self.evaluator.make(grandchild, (8, 8), captured)
            try:
                self._assert_scores(grandchild, [(9, 9), (8, 9), (10, 8)])
            finally:
                self.evaluator.unmake()
            self._assert_snapshot(child_snapshot)
            self._assert_scores(child, [(9, 9), (8, 8), (10, 8)])
        finally:
            self.evaluator.unmake()
        self._assert_snapshot(snapshot)
        self._assert_scores(state, [(9, 8), (8, 8), (10, 8)])


if __name__ == '__main__':
    unittest.main()
