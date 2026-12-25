"""Массовый прогон партий «бот против бота».

    python -m seabattle.simulate --games 1000 --seed 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from multiprocessing import Pool

import numpy as np

from .board import random_board
from .bot import Bot
from .fleet import Config, Fleet, load_config, load_fleet
from .rules import Game, GameOver

GOAL_FINISHED = 0.95      # доля партий, завершённых победой, а не пределом ходов
INFO_RANGE = (400, 500)   # отрезок длины для справки


def _new_game(fleet: Fleet, cfg: Config, seed: int, index: int) -> Game:
    boards_rng, *bot_rngs = (
        np.random.default_rng(s) for s in np.random.SeedSequence([seed, index]).spawn(3))
    boards = (random_board(fleet, cfg, boards_rng), random_board(fleet, cfg, boards_rng))
    bots = tuple(Bot(fleet, cfg, side, boards[side], bot_rngs[side]) for side in (0, 1))
    return Game(fleet, cfg, bots, boards)


def play_game(fleet: Fleet, cfg: Config, seed: int, index: int) -> GameOver:
    """Одна партия. Итог зависит только от seed и номера партии."""
    return _new_game(fleet, cfg, seed, index).run()


def play_thresholds(fleet: Fleet, cfg: Config, seed: int, index: int,
                    areas: tuple[int, ...]) -> list[GameOver]:
    """Одна партия, рассмотренная при нескольких порогах победы.

    Решения бота не зависят от порога, поэтому партия с меньшим порогом –
    это начало партии с наибольшим. Победитель здесь определяется на конец хода.
    """
    game = _new_game(fleet, replace(cfg, victory_area=max(areas)), seed, index)
    results: dict[int, GameOver] = {}
    while len(results) < len(set(areas)):
        game.play_turn()
        sunk = (game.records[1].sunk_area, game.records[0].sunk_area)
        hits = (game.records[1].hit_count, game.records[0].hit_count)
        for area in areas:
            if area not in results and (max(sunk) >= area or game.result):
                score = [(sunk[i], hits[i]) for i in (0, 1)]
                winner = None if score[0] == score[1] else int(score[1] > score[0])
                reason = "area" if max(sunk) >= area else "limit"
                results[area] = GameOver(winner, reason, game.ply, sunk, hits)
    return [results[area] for area in areas]


def _map(function, games: int, processes: int | None) -> list:
    processes = processes or os.cpu_count() or 1
    with Pool(processes) as pool:
        return pool.map(function, range(games), chunksize=max(1, games // (processes * 16)))


def simulate(games: int, seed: int, cfg: Config | None = None,
             processes: int | None = None) -> list[GameOver]:
    cfg = cfg or load_config()
    return _map(partial(play_game, load_fleet(cfg=cfg), cfg, seed), games, processes)


def simulate_thresholds(games: int, seed: int, areas: tuple[int, ...],
                        cfg: Config | None = None,
                        processes: int | None = None) -> dict[int, list[GameOver]]:
    """Те же партии при разных порогах победы."""
    cfg = cfg or load_config()
    rows = _map(partial(play_thresholds, load_fleet(cfg=cfg), cfg, seed, areas=areas),
                games, processes)
    return {area: [row[i] for row in rows] for i, area in enumerate(areas)}


@dataclass(frozen=True)
class Summary:
    games: int
    finished: float
    finished_low: float
    finished_high: float
    share_in_range: float
    median: float
    p10: float
    p90: float
    shortest: int
    longest: int
    first_wins: float
    second_wins: float
    draws: float


def _wilson(share: float, n: int, z: float = 1.96) -> tuple[float, float]:
    mid = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    return mid - half, mid + half


def summarize(results: Sequence[GameOver]) -> Summary:
    plies = np.array([r.plies for r in results])
    n = len(results)
    share = float(np.mean((plies >= INFO_RANGE[0]) & (plies <= INFO_RANGE[1])))
    finished = sum(r.reason == "area" for r in results) / n
    p10, median, p90 = (float(x) for x in np.percentile(plies, (10, 50, 90)))
    return Summary(
        n, finished, *_wilson(finished, n), share, median, p10, p90,
        int(plies.min()), int(plies.max()),
        sum(r.winner == 0 for r in results) / n,
        sum(r.winner == 1 for r in results) / n,
        sum(r.winner is None for r in results) / n,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Прогон партий «бот против бота»")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--processes", type=int, default=None)
    parser.add_argument("--victory-area", type=int, default=None, help="порог победы, клеток")
    parser.add_argument("--max-plies", type=int, default=None, help="предел ходов")
    parser.add_argument("--sweep", nargs="+", type=int, metavar="ПОРОГ",
                        help="сравнить несколько порогов победы на одних и тех же партиях")
    parser.add_argument("--json", action="store_true", help="вывести сводку в JSON")
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("нужна хотя бы одна партия")
    cfg = load_config()
    if args.victory_area is not None:
        cfg = replace(cfg, victory_area=args.victory_area)
    if args.max_plies is not None:
        cfg = replace(cfg, max_plies=args.max_plies)
    started = time.perf_counter()
    if args.sweep:
        print("| Порог | Завершены победой | 95% интервал | Медиана | 10% | 90% | В 400–500 ходов |")
        print("|---|---|---|---|---|---|---|")
        sweep = simulate_thresholds(args.games, args.seed, tuple(args.sweep), cfg, args.processes)
        for area, results in sweep.items():
            s = summarize(results)
            print(f"| {area} | {s.finished:.1%} | {s.finished_low:.1%}–{s.finished_high:.1%} "
                  f"| {s.median:.0f} | {s.p10:.0f} | {s.p90:.0f} | {s.share_in_range:.1%} |")
        return
    s = summarize(simulate(args.games, args.seed, cfg, args.processes))
    if args.json:
        print(json.dumps(asdict(s), ensure_ascii=False, indent=2))
        return
    verdict = "выполнен" if s.finished >= GOAL_FINISHED else "НЕ выполнен"
    print(f"Партий: {s.games}, seed {args.seed}, порог {cfg.victory_area}, предел {cfg.max_plies}")
    print(f"Завершены победой до предела: {s.finished:.1%} "
          f"(95% интервал {s.finished_low:.1%}–{s.finished_high:.1%})")
    print(f"Критерий «не менее {GOAL_FINISHED:.0%}»: {verdict}")
    print(f"Медиана: {s.median:.0f}; 10-й процентиль: {s.p10:.0f}; 90-й: {s.p90:.0f}")
    print(f"Самая короткая: {s.shortest}; самая длинная: {s.longest}")
    print(f"Длина {INFO_RANGE[0]}–{INFO_RANGE[1]} ходов: {s.share_in_range:.1%} партий")
    print(f"Победы первого / второго / ничьи: "
          f"{s.first_wins:.1%} / {s.second_wins:.1%} / {s.draws:.1%}")
    print(f"Время: {time.perf_counter() - started:.0f} с")


if __name__ == "__main__":
    main()
