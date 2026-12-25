"""Обучение стратегии бота в партиях с самим собой.

    python -m seabattle.train

Метод перекрёстной энтропии: случайные наборы весов играют против исходного
бота, лучшие задают распределение для следующего поколения. Нейросетей нет –
подбираются десять чисел из `bot.Strategy`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, fields
from functools import partial
from multiprocessing import Pool

import numpy as np

from .bot import STRATEGY_FILE, Bot, Strategy, place_fleet
from .fleet import Config, Fleet, load_config, load_fleet
from .rules import Game

NAMES = tuple(f.name for f in fields(Strategy) if f.name != "reading")
# Доверие к манере расстановки не обучается: в партиях бота с ботом читать нечего.
READING = 0.3
#         guns carr. size recon torp. late  rep. late  place edges
MEAN = (0.0, 0.0, 0.0, 0.0, 6.0, 120.0, 3.0, 150.0, 0.0, 0.0)
SPREAD = (0.7, 0.7, 0.4, 0.5, 2.5, 60.0, 3.0, 70.0, 1.0, 1.0)


def duel(fleet: Fleet, cfg: Config, seed: int, job: tuple[Strategy, Strategy, int]
         ) -> tuple[float, float]:
    """Партия двух стратегий: (очко первой, перевес первой в клетках)."""
    first, second, index = job
    side = index % 2  # стороны меняются через партию
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence([seed, index // 2]).spawn(4)]
    pair = (first, second) if side == 0 else (second, first)
    boards = tuple(place_fleet(fleet, cfg, rngs[i], pair[i]) for i in (0, 1))
    bots = tuple(Bot(fleet, cfg, i, boards[i], rngs[2 + i], pair[i]) for i in (0, 1))
    over = Game(fleet, cfg, bots, boards).run()
    point = 0.5 if over.winner is None else float(over.winner == side)
    return point, float(over.sunk_area[side] - over.sunk_area[1 - side])


def compare(pool, fleet, cfg, seed: int, games: int, pairs) -> np.ndarray:
    """Средние очко и перевес для каждой пары стратегий на одних и тех же партиях."""
    jobs = [(a, b, i) for a, b in pairs for i in range(games)]
    results = pool.map(partial(duel, fleet, cfg, seed), jobs, chunksize=4)
    return np.array(results).reshape(len(pairs), games, 2).mean(1)


def train(generations: int, population: int, games: int, seed: int) -> Strategy:
    cfg = load_config()
    fleet = load_fleet(cfg=cfg)
    rng = np.random.default_rng(seed)
    mean, spread = np.array(MEAN), np.array(SPREAD)
    base = Strategy()
    with Pool() as pool:
        for generation in range(generations):
            points = rng.normal(mean, spread, (population, len(NAMES)))
            points[0] = mean
            pairs = [(Strategy(*map(float, p)), base) for p in points]
            scores = compare(pool, fleet, cfg, seed + 1 + generation, games, pairs)
            # Перевес в клетках шумит меньше, чем победа или поражение.
            order = np.argsort(-(scores[:, 1] / 100 + scores[:, 0]))
            elite = points[order[:max(3, population // 4)]]
            mean = 0.3 * mean + 0.7 * elite.mean(0)
            spread = np.maximum(0.3 * spread + 0.7 * elite.std(0), np.array(SPREAD) * 0.1)
            print(f"поколение {generation + 1}: лучшие {scores[order[0], 0]:.0%}, "
                  f"средний перевес отобранных {scores[order[:len(elite)], 1].mean():+.0f} кл.; "
                  + ", ".join(f"{n} {v:.2f}" for n, v in zip(NAMES, mean)), flush=True)
    return Strategy(*(round(float(x), 3) for x in mean), reading=READING)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Обучение стратегии бота")
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--games", type=int, default=40, help="партий на каждый набор весов")
    parser.add_argument("--check", type=int, default=1000, help="партий в итоговой проверке")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    strategy = train(args.generations, args.population, args.games, args.seed)
    cfg = load_config()
    fleet = load_fleet(cfg=cfg)
    with Pool() as pool:  # новые партии, которых не было в обучении
        share, margin = compare(pool, fleet, cfg, args.seed + 10_000, args.check,
                                [(strategy, Strategy())])[0]
    error = 1.96 * math.sqrt(share * (1 - share) / args.check)
    print(f"Проверка на {args.check} новых партиях: {share:.1%} (±{error:.1%}), "
          f"перевес {margin:+.1f} кл.; время {time.perf_counter() - started:.0f} с")
    STRATEGY_FILE.write_text(json.dumps({
        "strategy": asdict(strategy),
        "check": {"games": args.check, "win_share": round(float(share), 4),
                  "error": round(error, 4), "margin_cells": round(float(margin), 1)},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
