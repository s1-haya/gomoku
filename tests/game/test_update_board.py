import unittest
import numpy as np

from srcs.game.array_board.operations import update_board

class TestUpdateBoard(unittest.TestCase):
    def setUp(self):
        self.size = 19

    def empty_board(self):
        return np.zeros((self.size, self.size), dtype=int)

    def test_place_stone_without_capture(self):
        board = self.empty_board()
        new_board, captured = update_board(board, (9, 9), current_player=1)
        self.assertEqual(captured, 0)
        self.assertEqual(new_board[9, 9], 1)
        self.assertEqual(board[9, 9], 0)

    def test_single_direction_capture(self):
        board = self.empty_board()
        board[9, 10] = -1
        board[9, 11] = -1
        board[9, 12] = 1

        new_board, captured = update_board(board, (9, 9), current_player=1)
        self.assertEqual(captured, 2)
        self.assertEqual(new_board[9, 9], 1)
        self.assertEqual(new_board[9, 10], 0)
        self.assertEqual(new_board[9, 11], 0)
        self.assertEqual(new_board[9, 12], 1)

    def test_diagonal_capture(self):
        board = self.empty_board()
        board[8, 10] = -1
        board[7, 11] = -1
        board[6, 12] = 1

        new_board, captured = update_board(board, (9, 9), current_player=1)
        self.assertEqual(captured, 2)
        self.assertEqual(new_board[8, 10], 0)
        self.assertEqual(new_board[7, 11], 0)

    def test_multiple_directions_capture(self):
        board = self.empty_board()
        # Right capture
        board[9, 10:12] = -1
        board[9, 12] = 1
        # Down capture
        board[10:12, 9] = -1
        board[12, 9] = 1

        new_board, captured = update_board(board, (9, 9), current_player=1)
        self.assertEqual(captured, 4)
        self.assertTrue(np.all(new_board[9, 10:12] == 0))
        self.assertTrue(np.all(new_board[10:12, 9] == 0))

    def test_incomplete_pair_not_captured(self):
        board = self.empty_board()
        board[9, 10] = -1
        board[9, 11] = 1  # only 1 opponent stone before own stone

        new_board, captured = update_board(board, (9, 9), current_player=1)
        self.assertEqual(captured, 0)
        self.assertEqual(new_board[9, 10], -1)
        self.assertEqual(new_board[9, 11], 1)

    def test_unflanked_pair_not_captured(self):
        board = self.empty_board()
        board[9, 10] = -1
        board[9, 11] = -1
        board[9, 12] = 0

        new_board, captured = update_board(board, (9, 9), current_player=1)
        self.assertEqual(captured, 0)
        self.assertEqual(new_board[9, 10], -1)
        self.assertEqual(new_board[9, 11], -1)

    def test_occupied_cell_rejected(self):
        board = self.empty_board()
        board[9, 9] = -1

        new_board, captured = update_board(board, (9, 9), current_player=1)
        self.assertEqual(captured, 0)
        self.assertEqual(new_board[9, 9], -1)

    def test_out_of_bounds_rejected(self):
        board = self.empty_board()
        new_board, captured = update_board(board, (-1, 5), current_player=1)
        self.assertEqual(captured, 0)
        self.assertTrue(np.array_equal(new_board, board))

        new_board2, captured2 = update_board(board, (9, 19), current_player=1)
        self.assertEqual(captured2, 0)
        self.assertTrue(np.array_equal(new_board2, board))

    def test_invalid_player_rejected(self):
        board = self.empty_board()
        new_board, captured = update_board(board, (9, 9), current_player=2)
        self.assertEqual(captured, 0)
        self.assertEqual(new_board[9, 9], 0)

    def test_player_minus_one_capture(self):
        board = self.empty_board()
        board[5, 6] = 1
        board[5, 7] = 1
        board[5, 8] = -1

        new_board, captured = update_board(board, (5, 5), current_player=-1)
        self.assertEqual(captured, 2)
        self.assertEqual(new_board[5, 6], 0)
        self.assertEqual(new_board[5, 7], 0)


if __name__ == "__main__":
    unittest.main()