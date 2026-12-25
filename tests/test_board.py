import numpy as np
import pytest

from seabattle.board import (
    COLUMN, ROW, Board, RuleError, format_cell, format_sector, halo, parse_cell,
    parse_sector, random_board, sector_of, shot_zone,
)
from tests.conftest import parked_placement


def cells(cfg, *names):
    return tuple(parse_cell(x, cfg) for x in names)


def test_coordinates(cfg):
    assert parse_cell("47-13", cfg) == 4713
    assert format_cell(4713, cfg) == "47-13"
    assert format_cell(5, cfg) == "00-05"
    assert format_sector(sector_of(4713, cfg), cfg) == "4-1"
    assert parse_sector("4-1", cfg) == sector_of(4713, cfg)
    for bad in ("4-13", "100-00", "47 13", "47-1a", "", "-1-00", "٤٧-13"):
        with pytest.raises(RuleError):
            parse_cell(bad, cfg)
    for bad in ("10-0", "4", "a-b", "04-1"):
        with pytest.raises(RuleError):
            parse_sector(bad, cfg)


@pytest.mark.parametrize("kind,axis,inside,at_corner", [
    ("normal", None, 1, 1), ("caliber", None, 9, 4), ("main_caliber", None, 25, 9),
    ("last_word", None, 25, 9), ("torpedo", ROW, 21, 11), ("torpedo", COLUMN, 21, 11),
])
def test_zone_and_board_edge(cfg, kind, axis, inside, at_corner):
    assert len(shot_zone(kind, 5050, cfg, axis)) == inside
    corner = shot_zone(kind, 9999, cfg, axis)
    assert len(corner) == at_corner
    assert all(0 <= x < 10000 for x in corner)


def test_zone_does_not_wrap_to_next_row(cfg):
    assert set(shot_zone("caliber", 1000, cfg)) == {900, 901, 1000, 1001, 1100, 1101}
    assert set(shot_zone("torpedo", 1005, cfg, ROW)) == set(range(1000, 1016))
    assert set(shot_zone("torpedo", 505, cfg, COLUMN)) == set(range(5, 1600, 100))


def test_torpedo_needs_axis(cfg):
    with pytest.raises(RuleError):
        shot_zone("torpedo", 5050, cfg)


def test_random_boards_follow_placement_rules(fleet, cfg):
    rng = np.random.default_rng(3)
    for _ in range(30):
        board = random_board(fleet, cfg, rng)  # Board проверяет расстановку сам
        ships = [x for c in board.placement.values() for x in c]
        assert len(ships) == len(set(ships)) == 360
        assert board.mines.isdisjoint(ships) and len(board.mines) == 5
        for c in board.placement.values():
            assert halo(c, 100).isdisjoint(ships)


def test_random_board_depends_only_on_seed(fleet, cfg):
    a, b, c = (random_board(fleet, cfg, np.random.default_rng(s)) for s in (1, 1, 2))
    assert (a.placement, a.mines) == (b.placement, b.mines)
    assert a.placement != c.placement


def test_bad_placements_are_rejected(fleet, cfg):
    good, mines = parked_placement(fleet, cfg), range(9900, 9905)
    Board(fleet, cfg, good, mines)
    alone = {**good, 1: (5000, 5001)}
    Board(fleet, cfg, alone, mines)
    bad = [
        ({**alone, 33: (5102,)}, mines),   # касание углом
        ({**alone, 33: (5002,)}, mines),   # касание стороной
        ({**alone, 33: (5001,)}, mines),   # пересечение
        ({**good, 1: (5000, 5002)}, mines),
        ({**good, 1: (9999, 10000)}, mines),
        ({k: v for k, v in good.items() if k != 1}, mines),
        (good, range(9900, 9904)),
        (good, [good[1][0], 9900, 9901, 9902, 9903]),
    ]
    for placement, m in bad:
        with pytest.raises(RuleError):
            Board(fleet, cfg, placement, m)
