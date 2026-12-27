"""HTML-версия обязана играть по тем же правилам, что и Python-движок."""
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from seabattle.board import random_board
from seabattle.bot import STALE_LIMIT, Bot, Strategy, load_strategy
from seabattle.rules import (
    Game, GameOver, ReconAnswered, Repaired, ShotAnswered, TurnStarted,
)

ROOT = Path(__file__).resolve().parents[1]
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="нужен Node.js")
STRATEGIES = (Strategy(), Strategy(guns=0.5, carriers=0.4, size=-0.2, recon_cells=0.3, reading=0.4))


def plain(e):
    if isinstance(e, TurnStarted):
        return ["turn", e.side, e.own_turn, e.ply, e.shot_lost]
    if isinstance(e, ReconAnswered):
        return ["recon", e.side, e.sector, e.found]
    if isinstance(e, ShotAnswered):
        a = e.answer
        return ["shot", e.side, e.shot.kind, len(e.shot.zone), a.hits,
                [s.ship_id for s in a.sunk], a.ricochet, a.mine]
    if isinstance(e, Repaired):
        return ["repair", e.side, e.cells]
    if isinstance(e, GameOver):
        return ["over", e.winner, e.reason, e.plies, e.sunk_area, e.hit_count]
    return None


class Tape:
    """Записывает решения бота в том виде, в каком их ждёт JS."""

    def __init__(self, bot, side, decisions, events):
        self._bot, self._side, self._decisions, self._events = bot, side, decisions, events

    def observe(self, event):
        self._bot.observe(event)
        if self._side == 0 and plain(event):
            self._events.append(plain(event))

    def __getattr__(self, name):
        def call(*args):
            entry = {"side": self._side, "kind": name.removeprefix("choose_")}
            if len(self._decisions) % 60 == 0:
                model = self._bot.model
                model._stale, model._local_stale = STALE_LIMIT, True
                entry["map"] = model.probabilities().ravel().round(6).tolist()
            value = getattr(self._bot, name)(*args)
            entry["value"] = value
            if value and entry["kind"] == "salvo":
                entry["value"] = {"ship": value[0], "center": value[1]}
            if value and entry["kind"] == "torpedo":
                entry["value"] = {"ship": value[0], "center": value[1], "axis": value[2]}
            self._decisions.append(entry)
            return value
        return call


@needs_node
def test_js_replays_python_games(fleet, cfg):
    games = []
    for seed, strategy in enumerate(STRATEGIES * 2):
        rng = np.random.default_rng([seed, 5])
        boards = random_board(fleet, cfg, rng), random_board(fleet, cfg, rng)
        decisions, events = [], []
        players = [Tape(Bot(fleet, cfg, s, boards[s], rng, strategy), s, decisions, events)
                   for s in (0, 1)]
        Game(fleet, cfg, players, boards).run()
        games.append({
            "strategy": asdict(strategy), "decisions": decisions, "events": events,
            "boards": [{"ships": b.placement, "mines": sorted(b.mines)} for b in boards]})
    data = json.dumps({"config": asdict(cfg), "games": games, "ships": json.loads(
        (ROOT / "data" / "fleet.json").read_text(encoding="utf-8"))["ships"]})
    run = subprocess.run(["node", str(ROOT / "tests" / "web_parity.js")], input=data,
                         capture_output=True, encoding="utf-8", timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "совпало: партий 4" in run.stdout
    print(run.stdout)


@needs_node
def test_network_game_without_server(cfg):
    """Две стороны знают только свои поля, но играют одну и ту же партию."""
    data = json.dumps({"config": asdict(cfg), "strategy": asdict(load_strategy()), "ships": json.loads(
        (ROOT / "data" / "fleet.json").read_text(encoding="utf-8"))["ships"]})
    run = subprocess.run(["node", str(ROOT / "tests" / "web_net.js")], input=data,
                         capture_output=True, encoding="utf-8", timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "сеть: партий 2" in run.stdout


def test_page_is_one_self_contained_file(tmp_path, cfg):
    from seabattle.web import build
    page = build(tmp_path / "game.html").read_text(encoding="utf-8")
    assert "/*ENGINE*/" not in page and "/*NET*/" not in page and f'"victory_area": {cfg.victory_area}' in page
    assert "Джеральд Форд" in page and 'src="' not in page
