import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

N = 100


class Bot(BaseBot):
    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._torp_used = 0
        self._sig = None
        self._cache = None
        self._score_sig = None
        self._dens_cache = None
        self._dens_alive = -1
        self._dens_turn = 0
        self._dens_hits = -1
        self._dens_recon = None
        self._score_cache = None

    # Ансамбль оценок клетки: каждая оценка голосует, итог – взвешенная сумма.
    # Главная оценка – число размещений ещё не потопленных кораблей,
    # которые проходят через клетку (с бонусом за раненые клетки).

    def _shape_table(self):
        table = {}
        for sid in self.enemy_alive:
            forms = self.ships[sid]['forms']
            w = 1.0 / max(1, len(forms))
            for f in forms:
                key = tuple(sorted((int(r), int(c)) for r, c in f))
                table[key] = table.get(key, 0.0) + w
        return table

    def _placement_density(self):
        alive = len(self.enemy_alive)
        hits = int(np.count_nonzero(self.sea == HIT))
        recon_key = self.recon.tobytes()
        stale = self.turn - self._dens_turn
        if (self._dens_cache is None or alive != self._dens_alive or recon_key != self._dens_recon
                or (hits != self._dens_hits and stale >= 12) or stale >= 40):
            self._dens_alive = alive
            self._dens_hits = hits
            self._dens_recon = recon_key
            self._dens_turn = self.turn
            self._dens_cache = self._compute_density()
        sea = self.sea
        dens = self._dens_cache
        # раненые клетки тянут к себе: корабль рядом с раной почти наверняка там
        hit = sea == HIT
        bonus = np.zeros((N, N))
        bonus += hit
        bonus[1:, :] += hit[:-1, :]
        bonus[:-1, :] += hit[1:, :]
        bonus[:, 1:] += hit[:, :-1]
        bonus[:, :-1] += hit[:, 1:]
        top = dens.max()
        return dens + (top * 0.5 * bonus if top > 0 else 0.0)

    def _compute_density(self):
        sea = self.sea
        hit = sea == HIT
        unk = sea == UNKNOWN
        ok = unk | hit
        # разведка: сектор «нет» – кораблей там нет, сектор «есть» – чуть важнее
        zone = np.kron((self.recon != 0).astype(np.float64), np.ones((10, 10))) > 0
        ok = ok & zone
        # клетки вокруг раненого (ещё не потопленного) корабля – только его же
        near = np.zeros((N, N), dtype=bool)
        near[1:, :] |= hit[:-1, :]
        near[:-1, :] |= hit[1:, :]
        near[:, 1:] |= hit[:, :-1]
        near[:, :-1] |= hit[:, 1:]
        near[1:, 1:] |= hit[:-1, :-1]
        near[:-1, :-1] |= hit[1:, 1:]
        near[1:, :-1] |= hit[:-1, 1:]
        near[:-1, 1:] |= hit[1:, :-1]
        dens = np.zeros((N, N))
        for key, w in self._shape_table().items():
            h = max(r for r, _ in key) + 1
            c = max(cc for _, cc in key) + 1
            ar, ac = N - h + 1, N - c + 1
            valid = ok[0:ar, 0:ac].copy()
            touch = near[0:ar, 0:ac].copy()
            hits = hit[0:ar, 0:ac].astype(np.int32)
            for dr, dc in key[1:]:
                valid &= ok[dr:dr + ar, dc:dc + ac]
                touch |= near[dr:dr + ar, dc:dc + ac]
                hits += hit[dr:dr + ar, dc:dc + ac]
            valid &= ~(touch & (hits == 0))
            vw = valid * w
            if not vw.any():
                continue
            for dr, dc in key:
                dens[dr:dr + ar, dc:dc + ac] += vw
        dens[~unk] = 0.0
        boost = 1.0 + 0.5 * np.kron((self.recon == 1).astype(np.float64), np.ones((10, 10)))
        return dens * boost

    def _wound_adjacent(self):
        sea = self.sea
        hit = sea == HIT
        adj = np.zeros((N, N))
        adj[1:, :] += hit[:-1, :]
        adj[:-1, :] += hit[1:, :]
        adj[:, 1:] += hit[:, :-1]
        adj[:, :-1] += hit[:, 1:]
        return ((adj > 0) & (sea == UNKNOWN)).astype(np.float64)

    def _score(self):
        sea = self.sea
        sig = (int(np.count_nonzero(sea == HIT)), int(np.count_nonzero(sea == SUNK)),
               len(self.enemy_alive))
        if sig != self._score_sig or self._score_cache is None:
            self._score_sig = sig
            dens = self._placement_density()
            top = dens.max()
            e1 = dens / top if top > 0 else dens
            e2 = box_sum(dens, 5, 5)
            mx = e2.max()
            e2 = e2 / mx if mx > 0 else e2
            e3 = self._wound_adjacent()
            self._score_cache = e1 + 0.4 * e2 + 1.5 * e3
        return np.where(sea == UNKNOWN, self._score_cache, 0.0)

    def choose_shot(self):
        score = self._score()
        if score.max() <= 0:
            return best_cell(self.sea == UNKNOWN)
        noise = self.rng.random((N, N)) * 1e-6
        return best_cell(score + noise)

    def choose_sector(self):
        score = self._score()
        best, best_val = (0, 0), -1.0
        for i in range(10):
            for j in range(10):
                if self.recon[i, j] == 0:
                    continue
                val = score[i * 10:(i + 1) * 10, j * 10:(j + 1) * 10].sum()
                if self.recon[i, j] == -1:
                    val *= 1.2
                if val > best_val:
                    best, best_val = (i, j), val
        return best

    def choose_nuke(self):
        score = self._score()
        best, best_val = (0, 0), -1.0
        for i in range(10):
            for j in range(10):
                val = score[i * 10:(i + 1) * 10, j * 10:(j + 1) * 10].sum()
                if val > best_val:
                    best, best_val = (i, j), val
        return best

    def choose_salvo(self, ship_ids):
        score = self._score()
        best_id = None
        best_rank = -1
        for sid in ship_ids:
            skill = self.ships[sid].get('skill')
            rank = 2 if skill == 'main_caliber' else (1 if skill == 'caliber' else 0)
            if rank > best_rank:
                best_id, best_rank = sid, rank
        size = 5 if best_rank == 2 else 3
        sums = box_sum(score, size, size)
        return best_id, best_cell(sums)

    def choose_torpedo(self, ship_ids):
        if not ship_ids or self._torp_used >= 3 or self.turn < 21:
            return None
        score = self._score()
        cs = np.cumsum(score, axis=1)
        pad = np.zeros((N, 1))
        cs = np.concatenate([pad, cs], axis=1)
        # окно из 21 клетки вдоль строки
        row_best = np.zeros((N, N))
        for c in range(N):
            lo = max(0, c - 10)
            hi = min(N, c + 11)
            row_best[:, c] = cs[:, hi] - cs[:, lo]
        cs2 = np.cumsum(score, axis=0)
        cs2 = np.concatenate([np.zeros((1, N)), cs2], axis=0)
        col_best = np.zeros((N, N))
        for r in range(N):
            lo = max(0, r - 10)
            hi = min(N, r + 11)
            col_best[r, :] = cs2[hi, :] - cs2[lo, :]
        r1, c1 = np.unravel_index(np.argmax(row_best), row_best.shape)
        r2, c2 = np.unravel_index(np.argmax(col_best), col_best.shape)
        if row_best[r1, c1] >= col_best[r2, c2]:
            res = (int(r1), int(c1)), "row"
        else:
            res = (int(r2), int(c2)), "column"
        self._torp_used += 1
        return ship_ids[0], res[0], res[1]

    def choose_last_word(self):
        score = self._score()
        return best_cell(box_sum(score, 5, 5))

    def choose_repair(self):
        return None

    def place(self):
        placement = self.random_placement()
        return placement, self.random_mines(placement)
