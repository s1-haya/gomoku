import unittest


def make_line_from_str(pattern: str) -> tuple[int, int, int]:
    """
    Convert a visual line string into (my_bits, opp_bits, length).
    Characters:
      '.' -> empty
      '1' -> own stone
      '2' -> opponent stone
    Bit 0 corresponds to index 0 (leftmost character).
    """
    my = 0
    opp = 0
    for idx, ch in enumerate(pattern):
        if ch == "1":
            my |= 1 << idx
        elif ch == "2":
            opp |= 1 << idx
    return my, opp, len(pattern)


LINE_MASKS = tuple((1 << length) - 1 for length in range(20))

# Bitmasks of starting indices `i` for jump-3 A (010110) that include `p`
# as one of its three stones: i+1, i+3, or i+4.
J3A_POS_MASK = tuple(
    (
        (1 << (p - 1) if p >= 1 else 0)
        | (1 << (p - 3) if p >= 3 else 0)
        | (1 << (p - 4) if p >= 4 else 0)
    )
    for p in range(19)
)

# Bitmasks of starting indices `i` for jump-3 B (011010) that include `p`
# as one of its three stones: i+1, i+2, or i+4.
J3B_POS_MASK = tuple(
    (
        (1 << (p - 1) if p >= 1 else 0)
        | (1 << (p - 2) if p >= 2 else 0)
        | (1 << (p - 4) if p >= 4 else 0)
    )
    for p in range(19)
)


def _is_open4_at(my2: int, empty2: int, start: int) -> bool:
    """Return True if the 6 cells starting at `start` form a true open-4 (011110)."""
    return bool(
        ((empty2 >> start) & 1)
        and (((my2 >> (start + 1)) & 0b1111) == 0b1111)
        and ((empty2 >> (start + 5)) & 1)
    )


def count_new_j3_a(my: int, opponent: int, pos: int, length: int = 19) -> int:
    """
    Return the number of true jump-3 A patterns (010110) on this line (0 or 1)
    that include the newly placed stone at `pos` and can become an open-4 (011110).
    """
    empty = ~(my | opponent) & LINE_MASKS[length]

    # 1. Detect all 010110 patterns (empty at i, i+2, i+5; stones at i+1, i+3, i+4).
    j3_a = empty & (my >> 1) & (empty >> 2) & (my >> 3) & (my >> 4) & (empty >> 5)

    # 2. Keep only patterns that include the newly placed stone at `pos`.
    j3_a &= J3A_POS_MASK[pos]
    if not j3_a:
        return 0

    # At most one jump-3 A on a single line can contain `pos`.
    i = (j3_a & -j3_a).bit_length() - 1

    # 3. Filling the gap at `i + 2` must produce a true open-4 (011110) at `i..i+5`.
    gap = 1 << (i + 2)
    if _is_open4_at(my | gap, empty & ~gap, i):
        return 1

    return 0


def count_new_j3_b(my: int, opponent: int, pos: int, length: int = 19) -> int:
    """
    Return the number of true jump-3 B patterns (011010) on this line (0 or 1)
    that include the newly placed stone at `pos` and can become an open-4 (011110).
    """
    empty = ~(my | opponent) & LINE_MASKS[length]

    # 1. Detect all 011010 patterns (empty at i, i+3, i+5; stones at i+1, i+2, i+4).
    j3_b = empty & (my >> 1) & (my >> 2) & (empty >> 3) & (my >> 4) & (empty >> 5)

    # 2. Keep only patterns that include the newly placed stone at `pos`.
    j3_b &= J3B_POS_MASK[pos]
    if not j3_b:
        return 0

    # At most one jump-3 B on a single line can contain `pos`.
    i = (j3_b & -j3_b).bit_length() - 1

    # 3. Filling the gap at `i + 3` must produce a true open-4 (011110) at `i..i+5`.
    gap = 1 << (i + 3)
    if _is_open4_at(my | gap, empty & ~gap, i):
        return 1

    return 0


class TestCountNewJump3(unittest.TestCase):
    def test_valid_jump3_a(self) -> None:
        # ".1.11." -> true jump-3 A when placing at index 1, 3, or 4.
        my, opp, length = make_line_from_str(".1.11.")
        print(bin(my), bin(opp), length)
        for pos in (1, 3, 4):
            with self.subTest(pos=pos):
                self.assertEqual(count_new_j3_a(my, opp, pos, length), 1)

    # def test_valid_jump3_b(self) -> None:
    #     # ".11.1." -> true jump-3 B when placing at index 1, 2, or 4.
    #     my, opp, length = make_line_from_str(".11.1.")
    #     for pos in (1, 2, 4):
    #         with self.subTest(pos=pos):
    #             self.assertEqual(count_new_j3_b(my, opp, pos, length), 1)

    # def test_same_line_double_jump3_01011010(self) -> None:
    #     # ".1.11.1." (indices 0..7):
    #     # - jump-3 A at i=0 (".1.11.") uses stones at 1, 3, 4.
    #     # - jump-3 B at i=2 (".11.1.") uses stones at 3, 4, 6.
    #     my, opp, length = make_line_from_str(".1.11.1.")
    #     self.assertEqual(count_new_j3_a(my, opp, 1, length), 1)
    #     self.assertEqual(count_new_j3_a(my, opp, 6, length), 0)
    #     self.assertEqual(count_new_j3_b(my, opp, 6, length), 1)
    #     self.assertEqual(count_new_j3_b(my, opp, 1, length), 0)
    #     # Placing at a shared stone (pos=3 or 4) activates both A and B on this line.
    #     self.assertEqual(
    #         count_new_j3_a(my, opp, 3, length) + count_new_j3_b(my, opp, 3, length),
    #         2,
    #     )

    # def test_blocked_by_opponent_stone_or_edge(self) -> None:
    #     # Left end blocked by opponent stone '2'.
    #     my_a, opp_a, len_a = make_line_from_str("21.11.")
    #     self.assertEqual(count_new_j3_a(my_a, opp_a, 3, len_a), 0)

    #     # Right end blocked by opponent stone '2'.
    #     my_b, opp_b, len_b = make_line_from_str(".11.12")
    #     self.assertEqual(count_new_j3_b(my_b, opp_b, 4, len_b), 0)

    # def test_existing_pattern_not_counted_for_unrelated_move(self) -> None:
    #     # Jump-3 A exists at i=0 (".1.11."), unrelated stone placed at index 8.
    #     my, opp, length = make_line_from_str(".1.11...1.")
    #     self.assertEqual(count_new_j3_a(my, opp, 8, length), 0)


if __name__ == "__main__":
    test=TestCountNewJump3()
    test.test_valid_jump3_a()