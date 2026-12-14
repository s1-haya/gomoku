import unittest
import numpy as np

# Paste or import check_line here:
# from your_module import check_line
from srcs.game.array_board.operations import check_line

class TestCheckLine(unittest.TestCase):
    def setUp(self):
        self.size = 19

    def empty_board(self):
        return np.zeros((self.size, self.size), dtype=int)

    def test_empty_board(self):
        board = self.empty_board()
        self.assertFalse(check_line(board, 1))
        self.assertFalse(check_line(board, 2))

    def test_four_in_a_row_is_false(self):
        board = self.empty_board()
        board[5, 2:6] = 1
        self.assertFalse(check_line(board, 1))

    def test_horizontal_five(self):
        board = self.empty_board()
        board[10, 4:9] = 1
        self.assertTrue(check_line(board, 1))
        self.assertFalse(check_line(board, 2))

    def test_vertical_five(self):
        board = self.empty_board()
        board[2:7, 14] = 2
        self.assertTrue(check_line(board, 2))
        self.assertFalse(check_line(board, 1))

    def test_main_diagonal_down_right(self):
        board = self.empty_board()
        for i in range(5):
            board[3 + i, 7 + i] = 1
        self.assertTrue(check_line(board, 1))

    def test_anti_diagonal_up_right(self):
        board = self.empty_board()
        for i in range(5):
            board[12 - i, 2 + i] = 2
        self.assertTrue(check_line(board, 2))

    def test_edge_boundaries(self):
        # Top-right corner along (-1, 1) is out-of-bounds for 5 stones,
        # so 4 stones touching the top edge should stay False.
        board = self.empty_board()
        for i in range(4):
            board[3 - i, 15 + i] = 1
        self.assertFalse(check_line(board, 1))

        # Bottom-right horizontal edge (cols 14..18)
        board2 = self.empty_board()
        board2[18, 14:19] = 1
        self.assertTrue(check_line(board2, 1))

    def test_six_in_a_row_returns_true(self):
        board = self.empty_board()
        board[0, 0:6] = 1
        self.assertTrue(check_line(board, 1))

    def test_interrupted_line_is_false(self):
        board = self.empty_board()
        board[8, 1:4] = 1
        board[8, 4] = 2  # blocker
        board[8, 5:7] = 1
        self.assertFalse(check_line(board, 1))

    def test_nested_list_input(self):
        board = [[0] * 19 for _ in range(19)]
        for r in range(5):
            board[r][0] = 1
        self.assertTrue(check_line(board, 1))


if __name__ == "__main__":
    unittest.main()