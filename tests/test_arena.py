"""Арена: честная изоляция и устойчивость к чужому коду."""
import json

import numpy as np
import pytest

from seabattle import arena
from seabattle.botkit import HIT, SUNK, UNKNOWN, WATER, BaseBot, best_cell, box_sum

HEAD = "from seabattle.botkit import BaseBot\nimport time\nclass Bot(BaseBot):\n"


@pytest.fixture
def write(tmp_path):
    def make(body, name="bot.py"):
        path = tmp_path / name
        path.write_text(HEAD + body, encoding="utf-8")
        return str(path)
    return make


@pytest.fixture
def base(fleet, cfg):
    return BaseBot(arena.game_info(fleet, cfg), 1)


def shot(hits=(), zone=(), sunk=(), ricochet=False, mine=True):
    return {"type": "shot", "mine": mine, "kind": "normal", "axis": None, "center": [0, 0],
            "zone": [list(c) for c in zone], "hits": [list(c) for c in hits],
            "sunk": [{"id": i, "cells": [list(c) for c in cells]} for i, cells in sunk],
            "ricochet": ricochet, "mine_hit": False}


def test_plain_bot_plays_without_faults(write):
    result = arena.play(write("    pass\n"), "simple", 3)
    assert result.faults == ([], []) and result.plies > 100
    assert result.names == ("bot", "simple")


def test_same_seed_same_game(write):
    path = write("    pass\n")
    a, b = arena.play(path, "simple", 5), arena.play(path, "simple", 5)
    assert (a.winner, a.plies, a.area) == (b.winner, b.plies, b.area)
    assert arena.play(path, "simple", 6).area != a.area


@pytest.mark.parametrize("body,expected", [
    ("    def choose_shot(self): return 1 / 0\n", "ZeroDivisionError"),
    ("    def choose_shot(self): return (100, 0)\n", "вне поля"),
    ("    def choose_shot(self): return None\n", "choose_shot"),
    ("    def choose_shot(self): return (1.5, 0)\n", "целыми"),
    ("    def choose_salvo(self, ids): return 1, (5, 5)\n", "не стреляет"),
    ("    def choose_torpedo(self, ids): return ids[0], (5, 5), 'up'\n", "row или column"),
    ("    def choose_skill(self, ready): return 'laser'\n", "не готово"),
    ("    def choose_repair(self): return [(0, 0), (99, 99)]\n", "ремонт"),
    ("    def place(self): return {1: [(0, 0)]}, []\n", "place"),
    ("    def choose_sector(self): return (10, 0)\n", "вне поля"),
])
def test_bad_answers_are_replaced_and_recorded(write, body, expected):
    result = arena.play(write(body), "simple", 2)
    assert result.plies > 100
    assert result.faults[0] and expected in result.faults[0][0]
    assert not result.faults[1]


def test_slow_and_dead_bots_do_not_stop_the_game(write, monkeypatch):
    monkeypatch.setattr(arena, "GAME_SECONDS", 0.5)
    slow = arena.play(write("    def choose_shot(self): time.sleep(9)\n", "slow.py"), "simple", 2)
    assert "время бота вышло" in slow.faults[0][-1] and len(slow.faults[0]) == 1
    busy = arena.play(write("    def choose_shot(self):\n        end = time.process_time() + 0.1\n"
                            "        while time.process_time() < end: pass\n"
                            "        return super().choose_shot()\n", "busy.py"), "simple", 2)
    assert "время бота вышло" in busy.faults[0][-1] and 0.5 <= busy.seconds[0] < 1
    dead = arena.play(write("    def choose_shot(self): raise SystemExit\n", "dead.py"), "simple", 2)
    assert "завершился" in dead.faults[0][-1] and dead.plies > 100


def test_print_does_not_break_the_protocol(write):
    path = write("    def on_event(self, e): print('шум', e)\n")
    assert arena.play(path, "simple", 2).faults[0] == []


@pytest.mark.parametrize("line", [
    "import os", "import subprocess", "from seabattle.bot import Bot as B", "import seabattle",
    "x = open('a')", "x = eval('1')", "import numpy as np\nx = np.load('a')",
    "x = ().__class__", "from . import arena", "import socket",
])
def test_forbidden_code_is_not_admitted(line):
    with pytest.raises(arena.BotError):
        arena.check_source(line + "\nclass Bot: pass\n")


def test_source_without_bot_is_not_admitted():
    with pytest.raises(arena.BotError):
        arena.check_source("x = 1")
    with pytest.raises(arena.BotError):
        arena.check_source("def broken(")
    arena.check_source("import math, numpy as np\nfrom collections import deque\nclass Bot: pass")


def test_bot_gets_only_announcements(write, fleet, cfg, monkeypatch):
    """В сообщениях боту нет ничего о чужом поле, кроме объявленного."""
    sent = []
    original = arena.Local.ask
    monkeypatch.setattr(arena.Local, "ask",
                        lambda self, m, s: (sent.append(json.dumps(m)), original(self, m, s))[1])
    boards = []
    arena.play(write("    pass\n"), "simple", 4, lambda game, b: boards.extend(b))
    events = [e for m in sent for e in json.loads(m)["events"]]
    assert {e["type"] for e in events} >= {"placed", "turn", "shot", "recon"}
    announced = {tuple(c) for e in events if e["type"] == "shot" and e["mine"]
                 for c in e["hits"]}
    placed = [e for e in events if e["type"] == "placed"]
    own = {tuple(c) for cells in placed[0]["ships"].values() for c in cells}
    enemy = {divmod(x, 100) for cells in boards[0].placement.values() for x in cells}
    assert len(placed) == 1 and own != enemy and announced <= enemy
    assert len(announced) < 360


def test_map_keeping(base):
    base.observe(shot(hits=[(5, 5)], zone=[(5, 4), (5, 5), (5, 6)]))
    assert (base.sea[5, 4], base.sea[5, 5], base.sea[0, 0]) == (WATER, HIT, UNKNOWN)
    assert base.wounds() == [[(5, 5)]]
    base.observe({"type": "repair", "mine": False, "cells": [[5, 5]]})
    assert base.sea[5, 5] == UNKNOWN and base.wounds() == [[(5, 5)]]
    base.observe(shot(hits=[(5, 5)], zone=[(5, 5)], sunk=[(33, [(5, 5)])]))
    assert base.sea[5, 5] == SUNK and (base.sea[4:7, 4:7] != UNKNOWN).all()
    assert 33 not in base.enemy_alive and base.my_area == 1 and base.wounds() == []
    base.observe(shot(zone=[(50, 50)], ricochet=True))
    assert base.sea[50, 50] == UNKNOWN and base.suspects == [[(50, 50)]]
    base.observe(shot(hits=[(50, 50)], zone=[(50, 50)]))
    assert base.suspects == []


def test_helpers(base):
    values = np.random.default_rng(0).random((100, 100))
    total = box_sum(values, 3, 5)
    assert total[50, 50] == pytest.approx(values[49:52, 48:53].sum())
    assert total[0, 0] == pytest.approx(values[:2, :3].sum())
    assert best_cell(np.eye(100)[::-1] * np.arange(100)) == (0, 99)
    base.sea[0, 3] = WATER
    assert base.fits([(0, 0), (0, 1)])[0, :5].tolist() == [True, True, False, False, True]


def test_standings_and_pairs():
    def result(winner, area):
        return arena.Result(("a", "b"), winner, "area", 400, area, ([], ["x"]), (1.0, 2.0))
    table = arena.standings([result(0, (270, 100)), result(None, (200, 200))])
    assert [(r["name"], r["share"], r["faults"]) for r in table] == [("a", .75, 0), ("b", .25, 2)]
    assert arena.pair_jobs("a", "b", 3, 10) == [("a", "b", 10), ("b", "a", 11), ("a", "b", 12)]


def test_command_line(write, tmp_path, capsys):
    good = write("    pass\n", "good.py")
    assert arena.main(["check", good]) == 0
    assert "Допущен" in capsys.readouterr().out
    write("    pass\n", "other.py")
    out = tmp_path / "r.json"
    assert arena.main(["tournament", str(tmp_path), "--games", "2", "--with", "simple",
                       "--out", str(out)]) == 0
    assert len(json.loads(out.read_text())) == 6
    (tmp_path / "bad.py").write_text("import os\nclass Bot: pass")
    assert arena.main(["check", str(tmp_path / "bad.py")]) == 1
