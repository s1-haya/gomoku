import unittest
import numpy as np

from srcs.game.array_board.operations import check_three_double

class TestCheckThreeDouble(unittest.TestCase):
    def setUp(self):
        self.size = 19

    def empty_board(self):
        return np.zeros((self.size, self.size), dtype=int)

    def test_empty_or_single_stone(self):
        board = self.empty_board()
        board[9, 9] = 1
        self.assertFalse(check_three_double(board, (9, 9), 1))

    def test_single_free_three_is_false(self):
        # Horizontal free three: (0, 0, 1, 1, 1, 0) at cols 6..11, move at (9, 8)
        board = self.empty_board()
        board[9, 8:11] = 1
        self.assertFalse(check_three_double(board, (9, 8), 1))

    def test_double_three_horizontal_and_vertical(self):
        # Intersection at (9, 9):
        # Horizontal: (9, 8), (9, 9), (9, 10) open on both ends
        # Vertical: (8, 9), (9, 9), (10, 9) open on both ends
        board = self.empty_board()
        board[9, 8:11] = 1
        board[8:11, 9] = 1
        self.assertTrue(check_three_double(board, (9, 9), 1))

    def test_double_three_diagonal_and_anti_diagonal(self):
        # Intersection at (9, 9):
        # (1, 1) diagonal: (8, 8), (9, 9), (10, 10)
        # (1, -1) anti-diagonal: (8, 10), (9, 9), (10, 8)
        board = self.empty_board()
        for d in (-1, 0, 1):
            board[9 + d, 9 + d] = 1
            board[9 + d, 9 - d] = 1
        self.assertTrue(check_three_double(board, (9, 9), 1))

    def test_jump_free_three_in_double_three(self):
        # Horizontal jump three: (9, 7), (9, 9), (9, 10) -> (0, 1, 0, 1, 1, 0)
        # Vertical three: (8, 9), (9, 9), (10, 9)
        board = self.empty_board()
        board[9, 7] = 1
        board[9, 9:11] = 1
        board[8:11, 9] = 1
        self.assertTrue(check_three_double(board, (9, 9), 1))

    def test_blocked_end_is_not_free_three(self):
        # Horizontal has opponent stone blocking right end at (9, 11)
        # Vertical is a free three
        board = self.empty_board()
        board[9, 8:11] = 1
        board[9, 11] = 2
        board[8:11, 9] = 1
        self.assertFalse(check_three_double(board, (9, 9), 1))

    def test_edge_boundary_blocks_free_three(self):
        # Out-of-bounds is treated as -1 (blocked), so top edge (row 0) cannot form free three
        board = self.empty_board()
        board[0:3, 0] = 1
        board[0, 0:3] = 1
        self.assertFalse(check_three_double(board, (0, 0), 1))

    def test_different_player_stones_ignored(self):
        board = self.empty_board()
        board[9, 8:11] = 1
        board[8:11, 9] = 2
        self.assertFalse(check_three_double(board, (9, 9), 1))


if __name__ == "__main__":
    unittest.main()