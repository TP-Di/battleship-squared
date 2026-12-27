"""Арена: турнир ботов, написанных кем угодно.

    python -m seabattle.arena check  мой_бот.py
    python -m seabattle.arena duel   мой_бот.py simple --games 20
    python -m seabattle.arena tournament папка_с_ботами --games 10

Каждый бот работает в отдельном процессе и получает только объявления, поэтому
поле противника ему недоступно. Встроенные соперники: simple (заготовка из
`botkit`) и trained (обученный бот проекта).
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
import os
import select
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .board import COLUMN, ROW, Board, RuleError, random_board
from .bot import Bot, load_strategy, place_fleet
from .botkit import BaseBot
from .fleet import Config, Fleet, load_config, load_fleet
from .rules import (
    Event, Game, GameOver, ReconAnswered, Repaired, ShotAnswered, TurnStarted,
)

GAME_SECONDS = 6.0    # процессорное время бота на партию
WALL_FACTOR = 5.0     # во столько раз дольше можно ждать по часам: машина бывает занята
START_SECONDS = 10.0  # запуск процесса и расстановка
BUILTIN = ("simple", "trained")
ALLOWED_MODULES = {
    "__future__", "bisect", "collections", "copy", "dataclasses", "enum", "functools", "heapq",
    "itertools", "math", "numpy", "operator", "random", "statistics", "time", "typing",
    "seabattle.botkit",
}
FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
    "breakpoint", "getattr", "setattr", "delattr", "memoryview",
}
FORBIDDEN_ATTRIBUTES = {
    "load", "loadtxt", "genfromtxt", "fromfile", "memmap", "save", "savez", "savetxt", "tofile",
    "ctypeslib", "f2py", "distutils", "testing", "DataSource",
}


class BotError(ValueError):
    """Файл бота не допущен к игре."""


def check_source(source: str) -> None:
    """Допуск: только разрешённые модули и никакого доступа к файлам и системе."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise BotError(f"синтаксическая ошибка: {error}") from error
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "." * node.level]
        for name in names:
            if name not in ALLOWED_MODULES and name.split(".")[0] not in ("numpy", "collections"):
                raise BotError(f"строка {node.lineno}: модуль {name} запрещён")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise BotError(f"строка {node.lineno}: {node.id} запрещено")
        if isinstance(node, ast.Attribute) and (
                node.attr in FORBIDDEN_ATTRIBUTES
                or node.attr.startswith("__") and node.attr != "__init__"):
            raise BotError(f"строка {node.lineno}: .{node.attr} запрещено")
    if not any(isinstance(n, ast.ClassDef) and n.name == "Bot" for n in tree.body):
        raise BotError("в файле нет класса Bot")


# --- перевод между движком и ботами ----------------------------------------

def _pair(cell: int, size: int) -> list[int]:
    return list(divmod(cell, size))


def _index(value, size: int) -> int:
    r, c = value
    if isinstance(r, bool) or isinstance(c, bool) or int(r) != r or int(c) != c:
        raise RuleError("координаты должны быть целыми")
    if not (0 <= r < size and 0 <= c < size):
        raise RuleError(f"координаты {r}, {c} вне поля")
    return int(r) * size + int(c)


def game_info(fleet: Fleet, cfg: Config) -> dict:
    return {"config": asdict(cfg), "ships": [
        {"id": s.id, "name": s.name, "area": s.area, "skill": s.skill, "forms": s.orientations}
        for s in fleet.ships]}


def describe(event: Event, side: int, cfg: Config) -> dict | None:
    """Событие в том виде, в каком его получает бот."""
    n = cfg.board_size
    if isinstance(event, TurnStarted):
        return {"type": "turn", "mine": event.side == side, "turn": event.own_turn,
                "ply": event.ply, "shot_lost": event.shot_lost}
    if isinstance(event, ReconAnswered):
        return {"type": "recon", "mine": event.side == side, "found": event.found,
                "sector": _pair(event.sector, cfg.sectors_per_side)}
    if isinstance(event, ShotAnswered):
        shot, answer = event.shot, event.answer
        return {"type": "shot", "mine": event.side == side, "kind": shot.kind, "axis": shot.axis,
                "center": _pair(shot.center, n), "zone": [_pair(x, n) for x in shot.zone],
                "hits": [_pair(x, n) for x in answer.hits], "ricochet": answer.ricochet,
                "mine_hit": answer.mine,
                "sunk": [{"id": s.ship_id, "cells": [_pair(x, n) for x in s.cells]}
                         for s in answer.sunk]}
    if isinstance(event, Repaired):
        return {"type": "repair", "mine": event.side == side,
                "cells": [_pair(x, n) for x in event.cells]}
    return None


class Remote:
    """Процесс с ботом. Обмен – строки JSON."""

    def __init__(self, path: Path, info: dict, seed: int) -> None:
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        self._process = subprocess.Popen(
            [sys.executable, "-I", "-m", "seabattle.arena_worker", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        self._buffer = b""
        self.cpu = 0.0  # израсходовано ботом, по его собственному счётчику
        self._first = {"info": info, "seed": seed}

    def ask(self, message: dict, seconds: float):
        """Ответ бота. TimeoutError – не успел, RuntimeError – ошибка в боте."""
        if self._first:
            message, self._first = {**self._first, **message}, None
        try:
            self._process.stdin.write(json.dumps(message).encode() + b"\n")
            self._process.stdin.flush()
        except OSError as error:
            raise ConnectionError("процесс бота завершился") from error
        stream = self._process.stdout.fileno()
        deadline = time.monotonic() + seconds
        while b"\n" not in self._buffer:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([stream], [], [], left)[0]:
                raise TimeoutError("время бота вышло")
            chunk = os.read(stream, 1 << 16)
            if not chunk:
                raise ConnectionError("процесс бота завершился")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        answer = json.loads(line)
        self.cpu = answer["cpu"]
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer["value"]

    def close(self) -> None:
        self._process.kill()
        self._process.communicate()


class Local:
    """Встроенный бот на той же заготовке, без отдельного процесса."""

    cpu = 0.0

    def __init__(self, bot: BaseBot) -> None:
        self._bot = bot

    def ask(self, message: dict, seconds: float):
        for event in message["events"]:
            self._bot.observe(event)
        return getattr(self._bot, message["ask"])(*message["args"])

    def close(self) -> None:
        pass


class Entrant:
    """Участник арены как игрок движка.

    Ошибка, недопустимый ответ или нехватка времени не прерывают партию: за
    бота в этот раз решает заготовка, а нарушение записывается.
    """

    def __init__(self, link, fleet: Fleet, cfg: Config, side: int, seed: int) -> None:
        self._link, self._fleet, self._cfg, self._side = link, fleet, cfg, side
        self._spare = BaseBot(game_info(fleet, cfg), seed)
        self._events: list[dict] = []
        self._start_cpu = 0.0  # запуск и расстановка в лимит партии не входят
        self.faults: list[str] = []
        self.alive = True

    def _ask(self, name: str, convert, *args, seconds: float | None = None):
        if self.alive:
            try:
                if self.left <= 0:
                    raise TimeoutError("время бота вышло")
                events, self._events = self._events, []
                value = self._link.ask({"events": events, "ask": name, "args": args},
                                       self.left * WALL_FACTOR if seconds is None else seconds)
                return convert(value)
            except (TimeoutError, ConnectionError) as error:
                self.alive = False
                self.faults.append(f"{name}: {error}; дальше играет заготовка")
            except Exception as error:  # ответ чужого кода может быть любым
                self.faults.append(f"{name}: {error}")
        return convert(getattr(self._spare, name)(*args))

    @property
    def left(self) -> float:
        """Остаток процессорного времени на партию."""
        return GAME_SECONDS - (self._link.cpu - self._start_cpu)

    def place(self) -> Board:
        def convert(value) -> Board:
            ships, mines = value
            n = self._cfg.board_size
            return Board(self._fleet, self._cfg,
                         {int(i): [_index(c, n) for c in cells] for i, cells in ships.items()},
                         [_index(c, n) for c in mines])

        board = self._ask("place", convert, seconds=START_SECONDS)
        self._start_cpu = self._link.cpu
        n = self._cfg.board_size
        self._tell({"type": "placed",
                    "ships": {i: [_pair(x, n) for x in c] for i, c in board.placement.items()}})
        return board

    def _tell(self, event: dict) -> None:
        self._spare.observe(event)
        self._events.append(event)

    def observe(self, event: Event) -> None:
        data = describe(event, self._side, self._cfg)
        if data:
            self._tell(data)

    def _cell(self, value) -> int:
        return _index(value, self._cfg.board_size)

    def _sector(self, value) -> int:
        return _index(value, self._cfg.sectors_per_side)

    def _ship(self, value, allowed: Sequence[int]) -> int:
        if value not in allowed:
            raise RuleError(f"корабль {value} сейчас не стреляет")
        return int(value)

    def choose_skill(self, ready: tuple[str, ...]) -> str | None:
        def convert(value):
            if value is not None and value not in ready:
                raise RuleError(f"умение {value} сейчас не готово")
            return value

        return self._ask("choose_skill", convert, list(ready))

    def choose_sector(self) -> int:
        return self._ask("choose_sector", self._sector)

    def choose_nuke(self) -> int:
        return self._ask("choose_nuke", self._sector)

    def choose_shot(self) -> int:
        return self._ask("choose_shot", self._cell)

    def choose_last_word(self) -> int:
        return self._ask("choose_last_word", self._cell)

    def choose_salvo(self, ship_ids: tuple[int, ...]) -> tuple[int, int]:
        return self._ask("choose_salvo",
                         lambda v: (self._ship(v[0], ship_ids), self._cell(v[1])), list(ship_ids))

    def choose_torpedo(self, ship_ids: tuple[int, ...]) -> tuple[int, int, str] | None:
        def convert(value):
            if value is None:
                return None
            ship, center, axis = value
            if axis not in (ROW, COLUMN):
                raise RuleError("направление торпеды – row или column")
            return self._ship(ship, ship_ids), self._cell(center), axis

        return self._ask("choose_torpedo", convert, list(ship_ids))

    def choose_repair(self) -> tuple[int, ...] | None:
        def convert(value):
            if not value:
                return None
            cells = [self._cell(c) for c in value]
            hit = [self._cell(c) for c in self._spare.my_hits
                   if self._spare.my_cells[c] in self._spare.my_alive]
            owners = {self._spare.my_cells[divmod(c, self._cfg.board_size)]
                      for c in cells if c in hit}
            if len(set(cells)) != len(cells) or len(cells) > self._cfg.repair_cells \
                    or not set(cells) <= set(hit) or len(owners) != 1:
                raise RuleError("ремонт: до 3 поражённых клеток одного живого корабля")
            return tuple(cells)

        return self._ask("choose_repair", convert)

    def close(self) -> None:
        self._link.close()


# --- партии ----------------------------------------------------------------

@dataclass(frozen=True)
class Result:
    names: tuple[str, str]
    winner: int | None
    reason: str
    plies: int
    area: tuple[int, int]
    faults: tuple[list[str], list[str]]
    seconds: tuple[float, float]


def title(entry: str) -> str:
    return entry if entry in BUILTIN else Path(entry).stem


def play(first: str, second: str, seed: int, on_event=None) -> Result:
    """Партия двух участников: имён встроенных ботов или путей к файлам."""
    cfg = load_config()
    fleet = load_fleet(cfg=cfg)
    info = game_info(fleet, cfg)
    seeds = np.random.SeedSequence(seed).generate_state(4)
    players, boards, entrants = [], [], []
    try:
        for side, entry in enumerate((first, second)):
            own_seed = int(seeds[side])
            if entry == "trained":
                rng = np.random.default_rng(own_seed)
                strategy = load_strategy()
                boards.append(place_fleet(fleet, cfg, rng, strategy))
                players.append(Bot(fleet, cfg, side, boards[side], rng, strategy))
                entrants.append(None)
                continue
            link = (Local(BaseBot(info, own_seed)) if entry == "simple"
                    else Remote(Path(entry).resolve(), info, own_seed))
            entrant = Entrant(link, fleet, cfg, side, int(seeds[2 + side]))
            entrants.append(entrant)
            boards.append(entrant.place())
            players.append(entrant)
        game = Game(fleet, cfg, tuple(players), tuple(boards))
        if on_event:
            on_event(game, boards)
        over: GameOver = game.run()
    finally:
        for entrant in entrants:
            if entrant:
                entrant.close()
    return Result(
        (title(first), title(second)), over.winner, over.reason, over.plies, over.sunk_area,
        tuple(e.faults if e else [] for e in entrants),
        tuple(round(GAME_SECONDS - e.left, 2) if e else 0.0 for e in entrants))


def _play_job(job: tuple[str, str, int]) -> Result:
    return play(*job)


def pair_jobs(a: str, b: str, games: int, seed: int) -> list[tuple[str, str, int]]:
    """Партии пары: первый ход чередуется."""
    return [((a, b) if i % 2 == 0 else (b, a)) + (seed + i,) for i in range(games)]


def standings(results: Sequence[Result]) -> list[dict]:
    """Таблица: доля побед (ничья – половина), средний перевес, нарушения."""
    rows: dict[str, dict] = {}
    for r in results:
        for side, name in enumerate(r.names):
            row = rows.setdefault(name, {"name": name, "games": 0, "points": 0.0, "margin": 0,
                                         "faults": 0, "seconds": 0.0, "crashed": 0})
            row["games"] += 1
            row["points"] += 0.5 if r.winner is None else float(r.winner == side)
            row["margin"] += r.area[side] - r.area[1 - side]
            row["faults"] += len(r.faults[side])
            row["crashed"] += any("дальше играет" in f for f in r.faults[side])
            row["seconds"] += r.seconds[side]
    for row in rows.values():
        n = row["games"]
        share = row["points"] / n
        row.update(share=share, margin=row["margin"] / n, seconds=row["seconds"] / n,
                   error=1.96 * math.sqrt(share * (1 - share) / n))
    return sorted(rows.values(), key=lambda row: (-row["share"], -row["margin"]))


def run(jobs: Sequence[tuple[str, str, int]], processes: int | None = None) -> list[Result]:
    with Pool(processes or os.cpu_count()) as pool:
        return pool.map(_play_job, jobs, chunksize=1)


def _print_table(results: Sequence[Result]) -> None:
    print(f"{'бот':28} побед         перевес  нарушений  сек/партия")
    for row in standings(results):
        print(f"{row['name']:28} {row['share']:5.1%} ±{row['error']:5.1%} {row['margin']:+8.0f}"
              f"  {row['faults'] / row['games']:9.2f}  {row['seconds']:10.2f}")


def _entry(text: str) -> str:
    if text in BUILTIN:
        return text
    path = Path(text)
    if not path.is_file():
        raise BotError(f"нет файла {text}")
    try:
        check_source(path.read_text(encoding="utf-8"))
    except BotError as error:
        raise BotError(f"{path.name}: {error}") from error
    return str(path.resolve())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m seabattle.arena", description="Арена ботов")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("check", help="проверить допуск и сыграть пробную партию")
    p.add_argument("bot")
    p = commands.add_parser("duel", help="серия партий двух ботов")
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--processes", type=int, default=None)
    p = commands.add_parser("tournament", help="круговой турнир всех ботов папки")
    p.add_argument("folder", type=Path)
    p.add_argument("--games", type=int, default=10, help="партий на пару")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--with", dest="extra", nargs="*", default=[], choices=BUILTIN)
    p.add_argument("--out", type=Path, default=None, help="сохранить все партии в JSON")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            result = play(_entry(args.bot), "simple", 1)
            print(f"Допущен. Пробная партия: потоплено {result.area[0]}:{result.area[1]}, "
                  f"ходов {result.plies}, время {result.seconds[0]} с из {GAME_SECONDS}.")
            for fault in dict.fromkeys(result.faults[0]):
                print("НАРУШЕНИЕ", fault)
            return int(bool(result.faults[0]))
        if args.command == "duel":
            jobs = pair_jobs(_entry(args.first), _entry(args.second), args.games, args.seed)
            results = run(jobs, args.processes)
        else:
            entries = [_entry(str(f)) for f in sorted(args.folder.glob("*.py"))] + args.extra
            if len(entries) < 2:
                raise BotError("для турнира нужны хотя бы два бота")
            results = run([job for i, (a, b) in enumerate(itertools.combinations(entries, 2))
                           for job in pair_jobs(a, b, args.games, args.seed + 1000 * i)])
        _print_table(results)
        for r in results:
            for name, faults in zip(r.names, r.faults):
                if faults:
                    print(f"нарушение {name}: {faults[0]}")
                    break
            else:
                continue
            break
        if args.command == "tournament" and args.out:
            args.out.write_text(json.dumps([asdict(r) for r in results], ensure_ascii=False),
                                encoding="utf-8")
    except BotError as error:
        print(f"Не допущен: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
