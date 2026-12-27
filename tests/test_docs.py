"""Устав обязан совпадать с движком: пример хода разыгрывается по таблице из текста."""
import re
from pathlib import Path

import pytest

from seabattle.board import Board, format_cell, parse_cell, parse_sector
from seabattle.printing import SKILL_TITLES
from seabattle.rules import ReconAnswered, ShotAnswered
from tests.conftest import Match, parked_placement

ROOT = Path(__file__).resolve().parents[1]
RULES = (ROOT / "docs" / "rules_ru.md").read_text(encoding="utf-8")


def table_rows(section):
    text = RULES.split(section, 1)[1].split("\n## ", 1)[0]
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in text.splitlines() if line.startswith("|")]
    return rows[2:]


def place(ship, corner, cfg):
    start = parse_cell(corner, cfg)
    return tuple(start + r * cfg.board_size + c for r, c in ship.cells)


@pytest.fixture
def example(fleet, cfg, make_board):
    """Противник: «Меркурий», «Кобуксон» и «Ямато» стоят в условленных местах."""
    placement = parked_placement(fleet, cfg)
    for ship_id, corner in ((16, "47-13"), (5, "41-17"), (25, "71-52")):
        placement[ship_id] = place(fleet.by_id[ship_id], corner, cfg)
    enemy = Board(fleet, cfg, placement, range(9900, 9905))
    match = Match(fleet, cfg, (make_board(), enemy))
    match.at(cfg.recon_every)
    return match


def describe(event, fleet, cfg):
    if isinstance(event, ReconAnswered):
        return "есть" if event.found else "нет"
    a = event.answer
    parts = []
    if a.hits:
        parts.append(("поражены " if len(a.hits) > 1 else "поражена ") + ", ".join(format_cell(x, cfg) for x in a.hits))
    for s in a.sunk:
        parts.append(f"потоплен «{fleet.by_id[s.ship_id].name}», контур "
                     + ", ".join(format_cell(x, cfg) for x in s.cells))
    if a.ricochet:
        parts.append("рикошет")
    if a.mine:
        parts.append("мина")
    return "; ".join(parts) or "промах"


def test_example_turn_is_what_the_engine_does(example, fleet, cfg):
    rows = table_rows("## 7. Пример хода")
    player = example.players[0]
    by_name = {s.name: s.id for s in fleet.ships}
    salvo = []
    for action, target, _ in rows:
        if action == "Разведка":
            player.sectors.append(parse_sector(target.removeprefix("сектор "), cfg))
        elif action.startswith("Залп"):
            name = re.search(r"«(.+)»", action)[1]
            salvo.append((by_name[name], parse_cell(target, cfg)))
            size = {"main_caliber": "5×5", "caliber": "3×3"}[fleet.by_id[salvo[-1][0]].skill]
            assert action.endswith(size)
        else:
            assert action == "Обычный выстрел"
            player.shots.append(parse_cell(target, cfg))
    player.choose_salvo = lambda ready: salvo.pop(0)
    example.play()
    events = [e for e in player.events if isinstance(e, (ReconAnswered, ShotAnswered))]
    assert [describe(e, fleet, cfg) for e in events] == [row[2] for row in rows]
    kinds = {re.match(r"\w+", row[0])[0] for row in rows}
    assert kinds == {"Разведка", "Залп", "Обычный"}
    assert any("потоплен" in row[2] for row in rows)


def test_rules_quote_config_numbers(cfg):
    for phrase in (
        f"не менее {cfg.victory_area} клеток из {cfg.fleet_area}",
        f"После {cfg.max_plies}-го хода партии ({cfg.max_plies // 2} ходов каждого)",
        f"| Разведка | на {cfg.recon_every}-м ходу | {cfg.recon_every} ходов |",
        f"| Ядерный удар | на {cfg.nuke_every}-м ходу | {cfg.nuke_every} ходов |",
        f"| Общий залп | на {cfg.salvo_every}-м ходу | {cfg.salvo_every} ходов |",
        f"| Торпеда | на {cfg.torpedo_from_turn}-м ходу |",
        f"{cfg.mine_count} мин; мина занимает одну клетку",
        f"линия 1×{cfg.torpedo_length} ",
        f"снять до {cfg.repair_cells} попаданий",
        f"один выстрел {cfg.main_caliber_size}×{cfg.main_caliber_size}",
        f"один выстрел {cfg.caliber_size}×{cfg.caliber_size}",
        f"сразу делает выстрел {cfg.last_word_size}×{cfg.last_word_size}",
        f"{cfg.ship_count} кораблей общей площадью {cfg.fleet_area} клеток",
        f"полем {cfg.board_size}×{cfg.board_size} клеток",
    ):
        assert phrase in RULES, phrase


def test_rules_list_right_ships_for_every_skill(fleet):
    listed = {row[0]: row[1].split(", ") for row in table_rows("## 5. Потопление и навыки")}
    assert listed == {
        title: [s.name for s in fleet.with_skill(skill)] for skill, title in SKILL_TITLES.items()
    }
