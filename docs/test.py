
lsb = x & -x
bit_pos = lsb.bit_length() - 1  # x > 0 前提
print(bit_pos)

BOARD_SIZE = 19
NUM_CELLS = BOARD_SIZE * BOARD_SIZE  # 361
LINE_MASKS = tuple((1 << i) - 1 for i in range(BOARD_SIZE + 1))


def _build_line_table() -> tuple[tuple[int, int, int, int, int, int, int, int], ...]:
    table = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            d1 = r + c
            len1 = BOARD_SIZE - abs(d1 - (BOARD_SIZE - 1))
            pos1 = c if d1 < BOARD_SIZE else (BOARD_SIZE - 1 - r)

            d2 = r - c + (BOARD_SIZE - 1)
            len2 = BOARD_SIZE - abs(d2 - (BOARD_SIZE - 1))
            pos2 = c if d2 >= (BOARD_SIZE - 1) else r

            table.append((r, c, d1, len1, pos1, d2, len2, pos2))
    return tuple(table)


LINE_TABLE = _build_line_table()

# ビットボード本体
rows = [[0] * 19, [0] * 19]
cols = [[0] * 19, [0] * 19]
diag1 = [[0] * 37, [0] * 37]  # r + c (ビット位置増分 = -18: 右上方向)
diag2 = [[0] * 37, [0] * 37]  # r - c + 18 (ビット位置増分 = +20: 右下方向)
board = [-1] * NUM_CELLS  # -1: 空, 0: 黒, 1: 白


def place_stone(player: int, idx: int) -> None:
    r, c, d1, _, pos1, d2, _, pos2 = LINE_TABLE[idx]
    board[idx] = player
    rows[player][r] |= 1 << c
    cols[player][c] |= 1 << r
    diag1[player][d1] |= 1 << pos1
    diag2[player][d2] |= 1 << pos2


def remove_stone(player: int, idx: int) -> None:
    r, c, d1, _, pos1, d2, _, pos2 = LINE_TABLE[idx]
    board[idx] = -1
    rows[player][r] &= ~(1 << c)
    cols[player][c] &= ~(1 << r)
    diag1[player][d1] &= ~(1 << pos1)
    diag2[player][d2] &= ~(1 << pos2)


def has_five_or_more(stone: int) -> bool:
    m = stone & (stone >> 1)
    m = m & (m >> 2)
    return (m & (stone >> 4)) != 0


def count_all_open3(my: int, opponent: int, length: int) -> int:
    empty = ~(my | opponent) & LINE_MASKS[length]
    c3 = (empty << 1) & my & (my >> 1) & (my >> 2) & (empty >> 3)
    j3_a = (empty << 1) & my & (empty >> 1) & (my >> 2) & (my >> 3) & (empty >> 4)
    j3_b = (empty << 1) & my & (my >> 1) & (empty >> 2) & (my >> 3) & (empty >> 4)
    return c3.bit_count() + j3_a.bit_count() + j3_b.bit_count()


def _check_and_capture_line(
    my_line: int,
    opp_line: int,
    pos: int,
    length: int,
    idx: int,
    step: int,
    opp: int,
    captured: list[int],
) -> None:
    # 上位ビット側 (pos+1, pos+2 が相手、pos+3 が自分)
    if pos + 3 < length:
        if ((opp_line >> (pos + 1)) & 0b11) == 0b11 and ((my_line >> (pos + 3)) & 1):
            c1, c2 = idx + step, idx + step * 2
            remove_stone(opp, c1)
            remove_stone(opp, c2)
            captured.extend((c1, c2))

    # 下位ビット側 (pos-1, pos-2 が相手、pos-3 が自分)
    if pos >= 3:
        if ((opp_line >> (pos - 2)) & 0b11) == 0b11 and ((my_line >> (pos - 3)) & 1):
            c1, c2 = idx - step, idx - step * 2
            remove_stone(opp, c1)
            remove_stone(opp, c2)
            captured.extend((c1, c2))



def make_move(player: int, idx: int) -> tuple[bool, bool, list[int]]:
    """
    player が idx に着手する。
    戻り値: (合法手だったか, 5連勝利したか, 取った相手石のidxリスト)
    """
    if board[idx] != -1:
        return False, False, []

    opp = 1 - player
    r, c, d1, len1, pos1, d2, len2, pos2 = LINE_TABLE[idx]

    # 1. 仮置き
    place_stone(player, idx)

    # 2. キャプチャ判定＆除去（ステップ幅: 横=1, 縦=19, 右斜め=-18, 左斜め=+20）
    captured: list[int] = []
    _check_and_capture_line(rows[player][r], rows[opp][r], c, 19, idx, 1, opp, captured)
    _check_and_capture_line(cols[player][c], cols[opp][c], r, 19, idx, 19, opp, captured)
    _check_and_capture_line(diag1[player][d1], diag1[opp][d1], pos1, len1, idx, -18, opp, captured)
    _check_and_capture_line(diag2[player][d2], diag2[opp][d2], pos2, len2, idx, 20, opp, captured)

    # 3. 5連以上判定（キャプチャ後の盤面でチェック）
    is_win = (
        has_five_or_more(rows[player][r])
        or has_five_or_more(cols[player][c])
        or has_five_or_more(diag1[player][d1])
        or has_five_or_more(diag2[player][d2])
    )
    if is_win:
        return True, True, captured

    # 4. 三々（3-3）判定（5連でない場合のみ）
    open3_count = (
        count_all_open3(rows[player][r], rows[opp][r], 19)
        + count_all_open3(cols[player][c], cols[opp][c], 19)
        + count_all_open3(diag1[player][d1], diag1[opp][d1], len1)
        + count_all_open3(diag2[player][d2], diag2[opp][d2], len2)
    )
    if open3_count >= 2:
        # 禁じ手なのでロールバック
        for cap_idx in captured:
            place_stone(opp, cap_idx)
        remove_stone(player, idx)
        return False, False, []

    return True, False, captured

         11111111112
12345678901234567890

111     -> 7
