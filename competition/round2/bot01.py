import time

import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _forms(info):
    if isinstance(info, dict):
        return info["forms"]
    return info.forms


def _skill(info):
    if isinstance(info, dict):
        return str(info.get("skill"))
    return str(info.skill)


_NEIGH = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


class Bot(BaseBot):
    """Плотность вероятности и добивание.

    Поиск: для каждого живого корабля перебираем все положения (формы x сдвиги),
    которые не задевают воду, потопленные клетки, раненые клетки (и не касаются
    их), не заходят в сектора «нет» (кроме stealth). Вес корабля делится на число
    его положений; сектора «есть» без найденного корабля поднимаются в весе.

    Добивание: для каждой группы раненых клеток перебираем положения живых
    кораблей, которые накрывают ВСЮ группу и не задевают чужих клеток; клетка
    получает долю таких положений, и она выбирается первой.
    """

    YES_BOOST = 3.0
    YES_HIT_BOOST = 1.5
    FIN_MULT = 4.0
    BUDGET = 4.5          # секунды процессорного времени на партию (запас до 6)
    EXPECT_TURNS = 700    # ходов на двоих, для расчёта темпа пересчёта
    MAX_STALE = 4         # не пересчитывать карту поиска реже, чем через столько ходов

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._t0 = time.process_time()
        self._heat = None
        self._heat_turn = -10**9
        self._heat_cost = 0.02
        self._fin_key = None
        self._fin = None

    # ---- карта поиска -------------------------------------------------

    def _enemy_groups(self):
        groups = {}
        for sid in self.enemy_alive:
            info = self.ships[sid]
            stealth = "stealth" in _skill(info)
            forms = tuple(sorted(set(
                tuple(sorted((int(r), int(c)) for r, c in f)) for f in _forms(info))))
            key = (stealth, forms)
            groups[key] = groups.get(key, 0) + 1
        return groups

    def _heat_now(self):
        turn = int(self.turn)
        stale = turn - self._heat_turn
        if self._heat is not None and stale < 1:
            return self._heat
        used = time.process_time() - self._t0
        affordable = used + self._heat_cost <= self.BUDGET * min(1.0, (turn + 1) / self.EXPECT_TURNS)
        if self._heat is not None and not (affordable or stale >= self.MAX_STALE):
            return self._heat
        t = time.process_time()
        self._heat = self._compute_heat(np.asarray(self.sea), np.asarray(self.recon))
        self._heat_cost = max(0.002, time.process_time() - t)
        self._heat_turn = turn
        return self._heat

    def _compute_heat(self, sea, recon):
        n = sea.shape[0]
        unknown = sea == UNKNOWN
        hit = sea == HIT
        near = hit.copy()
        near[1:] |= hit[:-1]
        near[:-1] |= hit[1:]
        near2 = near.copy()
        near2[:, 1:] |= near[:, :-1]
        near2[:, :-1] |= near[:, 1:]
        no_sec = np.repeat(np.repeat(recon == 0, 10, 0), 10, 1)
        yes_sec = np.repeat(np.repeat(recon == 1, 10, 0), 10, 1)
        known_sec = np.repeat(np.repeat(
            ((hit | (sea == SUNK)).reshape(10, 10, 10, 10)).any(axis=(1, 3)), 10, 0), 10, 1)
        base_norm = unknown & ~near2 & ~no_sec
        base_st = unknown & ~near2
        heat = np.zeros((n, n), dtype=np.float64)
        for (stealth, forms), count in self._enemy_groups().items():
            base = base_st if stealth else base_norm
            stored = []
            for cells in forms:
                h = max(r for r, _ in cells) + 1
                w = max(c for _, c in cells) + 1
                if h > n or w > n:
                    continue
                mh, mw = n - h + 1, n - w + 1
                valid = np.ones((mh, mw), dtype=bool)
                for dr, dc in cells:
                    valid &= base[dr:dr + mh, dc:dc + mw]
                if valid.any():
                    stored.append((cells, mh, mw, valid))
            total = sum(int(v.sum()) for _, _, _, v in stored)
            if total == 0:
                continue
            scale = count / total
            for cells, mh, mw, valid in stored:
                v = valid * scale
                for dr, dc in cells:
                    heat[dr:dr + mh, dc:dc + mw] += v
        factor = np.where(yes_sec, np.where(known_sec, self.YES_HIT_BOOST, self.YES_BOOST), 1.0)
        return heat * factor

    # ---- добивание ----------------------------------------------------

    def _finish_map(self):
        sea = np.asarray(self.sea)
        key = sea.tobytes() + np.asarray(self.recon).tobytes() + repr(tuple(self.enemy_alive)).encode()
        if self._fin_key == key:
            return self._fin
        n = sea.shape[0]
        fin = np.zeros((n, n), dtype=np.float64)
        wounds = [[(int(r), int(c)) for r, c in g] for g in self.wounds()]
        if wounds:
            recon = np.asarray(self.recon)
            no_sec = np.repeat(np.repeat(recon == 0, 10, 0), 10, 1)
            hit_set = set((int(r), int(c)) for r, c in np.argwhere(sea == HIT))
            ok_cell = (sea == UNKNOWN) | (sea == HIT)
            groups = self._enemy_groups()
            for g in wounds:
                gs = set(g)
                g0 = min(g)
                share = np.zeros((n, n), dtype=np.float64)
                any_placement = False
                for (stealth, forms), count in groups.items():
                    placements = []
                    for f in forms:
                        if len(f) < len(g):
                            continue
                        fset = set(f)
                        for a in f:
                            p = (g0[0] - a[0], g0[1] - a[1])
                            if any((x[0] - p[0], x[1] - p[1]) not in fset for x in g):
                                continue
                            cells = [(p[0] + dr, p[1] + dc) for dr, dc in f]
                            if not self._placement_ok(cells, gs, hit_set, ok_cell, no_sec, stealth, n):
                                continue
                            placements.append(cells)
                    if not placements:
                        continue
                    any_placement = True
                    per = count / len(placements)
                    for cells in placements:
                        for r, c in cells:
                            share[r, c] += per
                if any_placement and share.sum() > 0:
                    fin += share / share.sum()
        self._fin_key = key
        self._fin = fin
        return fin

    @staticmethod
    def _placement_ok(cells, gs, hit_set, ok_cell, no_sec, stealth, n):
        cs = set(cells)
        for r, c in cells:
            if not (0 <= r < n and 0 <= c < n):
                return False
            if not ok_cell[r, c]:
                return False
            if not stealth and no_sec[r, c]:
                return False
            if (r, c) in hit_set and (r, c) not in gs:
                return False
        for r, c in cells:
            for dr, dc in _NEIGH:
                q = (r + dr, c + dc)
                if q in hit_set and q not in cs:
                    return False
        return True

    # ---- общий счёт клеток ---------------------------------------------

    def _score(self):
        sea = np.asarray(self.sea)
        unknown = sea == UNKNOWN
        heat = self._heat_now()
        mass = float(heat[unknown].sum())
        base = heat / mass if mass > 0 else heat
        return np.where(unknown, base + self.FIN_MULT * self._finish_map(), -1.0)

    def choose_shot(self):
        score = self._score()
        score = score + self.rng.random(score.shape) * 1e-9
        r, c = np.unravel_index(np.argmax(score), score.shape)
        return int(r), int(c)

    def choose_salvo(self, ship_ids):
        score = np.maximum(self._score(), 0.0)
        sid = ship_ids[0]
        for s in ship_ids:
            if "main" in _skill(self.ships[s]):
                sid = s
                break
        size = 5 if "main" in _skill(self.ships[sid]) else 3
        box = box_sum(score, size, size)
        return sid, best_cell(box)

    def choose_nuke(self):
        score = np.maximum(self._score(), 0.0)
        sectors = score.reshape(10, 10, 10, 10).sum(axis=(1, 3))
        r, c = np.unravel_index(np.argmax(sectors), sectors.shape)
        return int(r), int(c)

    def choose_sector(self):
        score = np.maximum(self._score(), 0.0)
        sectors = score.reshape(10, 10, 10, 10).sum(axis=(1, 3))
        recon = np.asarray(self.recon)
        masked = np.where(recon == -1, sectors, -1.0)
        r, c = np.unravel_index(np.argmax(masked), masked.shape)
        return int(r), int(c)

    def choose_torpedo(self, ship_ids):
        score = np.maximum(self._score(), 0.0)
        best = None
        for orient, arr in (("row", score), ("column", score.T)):
            cum = np.concatenate([np.zeros((arr.shape[0], 1)), np.cumsum(arr, axis=1)], axis=1)
            win = cum[:, 21:] - cum[:, :-21]          # центр: столбец j+10, j в 0..79
            idx = np.unravel_index(np.argmax(win), win.shape)
            val = float(win[idx])
            if best is None or val > best[0]:
                i, j = int(idx[0]), int(idx[1]) + 10
                center = (i, j) if orient == "row" else (j, i)
                best = (val, center, orient)
        if best is None or best[0] <= 0:
            return None
        return ship_ids[0], best[1], best[2]
