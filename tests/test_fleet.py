import dataclasses

import pytest

from seabattle.fleet import (
    SKILLS, Fleet, FleetError, is_connected, load_config, load_fleet, validate,
)

# Таблица из раздела 3 плана: площадь и навык каждого корабля.
TABLE = [
    (2, None), (8, None), (6, None), (2, None), (4, "armor"), (3, None), (3, None),
    (1, "last_word"), (3, None), (5, "caliber"), (6, None), (4, None), (1, None),
    (4, None), (3, None), (2, None), (3, "armor"), (5, None), (1, "torpedo"),
    (12, "armor"), (6, None), (6, None), (6, None), (10, "caliber"),
    (30, "main_caliber"), (24, "caliber"), (16, "caliber"), (5, None),
    (24, "aviation"), (3, "torpedo"), (4, "mines"), (7, "repair"), (1, None),
    (40, "aviation"), (33, "aviation"), (14, "torpedo"), (20, "caliber"),
    (9, None), (14, None), (10, "stealth"),
]


def test_fleet_has_40_ships_and_360_cells(fleet):
    assert len(fleet.ships) == 40
    assert sum(len(s.cells) for s in fleet.ships) == 360
    assert [(s.area, s.skill) for s in fleet.ships] == TABLE


def test_every_shape_is_connected(fleet):
    assert all(is_connected(s.cells) for s in fleet.ships)
    assert not is_connected([(0, 0), (1, 1)])


def test_every_fact_has_source_or_mark(fleet):
    for s in fleet.ships:
        assert s.year and s.country and s.fact
        assert s.source.startswith("https://") or s.status == "unconfirmed", s.name


def test_every_skill_is_used(fleet):
    assert {s.skill for s in fleet.ships} - {None} == set(SKILLS)


def test_config_matches_approved_numbers(cfg):
    assert (cfg.recon_every, cfg.salvo_every, cfg.nuke_every, cfg.torpedo_from_turn) == (20, 10, 50, 21)
    assert (cfg.victory_area, cfg.max_plies, cfg.mine_count) == (270, 700, 5)


def test_orientations(fleet):
    by_name = {s.name: s for s in fleet.ships}
    assert len(by_name["Ханли"].orientations) == 1
    assert len(by_name["Кобуксон"].orientations) == 1
    assert len(by_name["Ямато"].orientations) == 2
    assert len(by_name["Индепенденс"].orientations) == 4
    assert len(by_name["Замволт"].orientations) == 8


@pytest.mark.parametrize("change", [
    {"shape": "#.#"}, {"shape": "###"}, {"skill": "teleport"}, {"id": 7}, {"name": "Васа"},
])
def test_validation_rejects_broken_fleet(fleet, cfg, change):
    ships = (dataclasses.replace(fleet.ships[0], **change), *fleet.ships[1:])
    with pytest.raises(FleetError):
        validate(Fleet(ships), cfg)


def test_validation_rejects_even_blast():
    with pytest.raises(FleetError):
        dataclasses.replace(load_config(), caliber_size=4)


def test_load_fleet_default():
    assert load_fleet().area == load_config().fleet_area
