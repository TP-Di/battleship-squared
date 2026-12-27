import time
import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _forms_of(ship):
    try:
        return ship["forms"]
    except (TypeError, KeyError):
        return ship.forms


class Bot(BaseBot):
    """Бот 15: распознавание раненого корабля перебором размещений.

    Раненые: для каждой группы раненых клеток перебираем все повороты и
    сдвиги форм живых кораблей противника, которые накрывают группу, не
    задевают воду, потопленные и чужих раненых. Якорь – первая клетка
    группы: каждое размещение, содержащее её, перебирается ровно один раз
    (через клетку формы, стоящую на якоре). Вес клетки = число допустимых
    размещений, в которые она входит. Выстрел – в клетку с максимальным
    весом, то есть туда, где корабль накроет группу с наибольшим числом
    вариантов.
    Охота: плотность размещений всех живых кораблей по неизвестным клеткам,
    пересчитывается раз в несколько ходов (маска неизвестных клеток
    обновляется каждый ход).
    """

    HUNT_PERIOD = 10

    _hunt = None
    _hunt_turn = -100
    _P = None

    def _prep(self):
        if self._P is not None:
            return
        keys = {}
        ship_idx = {}
        for sid in self.enemy_alive:
            idxs = []
            for f in _forms_of(self.ships[sid]):
                key = tuple(sorted((int(a), int(b)) for a, b in f))
                if key not in keys:
                    keys[key] = len(keys)
                idxs.append(keys[key])
            ship_idx[sid] = idxs
        forms = list(keys.keys())
        F = len(forms)
        L = max(len(f) for f in forms)
        P = np.zeros((F, L, 2), dtype=np.int64)
        M = np.zeros((F, L), dtype=bool)
        for i, f in enumerate(forms):
            P[i, :len(f)] = np.array(f, dtype=np.int64)
            M[i, :len(f)] = True
        self._P = P
        self._M = M
        self._ship_idx = ship_idx
        self._fh = np.array([max(a for a, _ in f) + 1 for f in forms])
        self._fw = np.array([max(b for _, b in f) + 1 for f in forms])
        self._forms = forms

    def _alive_forms(self):
        self._prep()
        idx = set()
        for sid in self.enemy_alive:
            idx.update(self._ship_idx.get(sid, []))
        if not idx:
            return np.zeros(0, dtype=np.int64)
        return np.array(sorted(idx), dtype=np.int64)

    def _wound_group(self, g, sea, unk, hit_all, A, score):
        """Добавляет в score веса размещений, накрывающих группу g."""
        gm = np.zeros((100, 100), dtype=bool)
        for r, c in g:
            gm[int(r), int(c)] = True
        n = len(g)
        other = hit_all & ~gm
        near = np.zeros((100, 100), dtype=bool)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                sl_dst = (slice(max(0, -dr), 100 - max(0, dr)), slice(max(0, -dc), 100 - max(0, dc)))
                sl_src = (slice(max(0, dr), 100 - max(0, -dr)), slice(max(0, dc), 100 - max(0, -dc)))
                near[sl_dst] |= other[sl_src]
        free = (unk & ~near) | gm

        Pa = self._P[A]                 # (Fa, L, 2)
        Ma = self._M[A]                 # (Fa, L)
        p = np.array([int(g[0][0]), int(g[0][1])], dtype=np.int64)
        # якорь: клетка k формы ставится на p
        off = p[None, None, :] - Pa     # (Fa, L, 2) – сдвиг для каждого k
        pos = off[:, :, None, :] + Pa[:, None, :, :]   # (Fa, L, L, 2)
        valid = Ma[:, :, None] & Ma[:, None, :]        # (Fa, L, L)
        valid &= Ma[:, :, None]
        rr = pos[..., 0]
        cc = pos[..., 1]
        inb = (rr >= 0) & (rr < 100) & (cc >= 0) & (cc < 100)
        valid &= inb
        rr_c = np.clip(rr, 0, 99)
        cc_c = np.clip(cc, 0, 99)
        ok_cell = free[rr_c, cc_c]
        ok = np.all(ok_cell | ~valid, axis=2)           # (Fa, L): все клетки свободны
        cover = np.sum(gm[rr_c, cc_c] & valid, axis=2)  # сколько клеток группы накрыто
        ok &= (cover == n)
        # формы, у которых на якорной клетке ничего нет – не учитываются
        ok &= Ma
        if not ok.any():
            return
        sel = np.nonzero(ok)
        cells_r = rr_c[sel[0], sel[1], :][valid[sel[0], sel[1], :]]
        cells_c = cc_c[sel[0], sel[1], :][valid[sel[0], sel[1], :]]
        np.add.at(score, (cells_r, cells_c), 1.0)

    _wkey = None
    _wval = None
    _spent = 0.0
    SPEND_LIMIT = 2.5

    def _wound_score(self):
        sea = np.asarray(self.sea)
        key = (self.turn, int(np.count_nonzero(sea != UNKNOWN)))
        if key == self._wkey:
            return self._wval
        self._wkey = key
        if self._spent > self.SPEND_LIMIT:
            self._wval = None
            return None
        t0 = time.perf_counter()
        self._wval = self._wound_score_raw(sea)
        self._spent += time.perf_counter() - t0
        return self._wval

    def _wound_score_raw(self, sea):
        groups = self.wounds()
        if not groups:
            return None
        unk = sea == UNKNOWN
        hit_all = sea == HIT
        A = self._alive_forms()
        if A.size == 0:
            return None
        score = np.zeros((100, 100), dtype=np.float64)
        for g in groups:
            cells = [(int(r), int(c)) for r, c in g]
            self._wound_group(cells, sea, unk, hit_all, A, score)
        return score * unk

    def _hunt_density(self):
        if self._hunt is not None and self.turn - self._hunt_turn < self.HUNT_PERIOD:
            return self._hunt
        self._prep()
        sea = np.asarray(self.sea)
        unk = sea == UNKNOWN
        dens = np.zeros((100, 100), dtype=np.float64)
        picks = []
        for sid in self.enemy_alive:
            idxs = self._ship_idx.get(sid, [])
            if idxs:
                picks.append(idxs[int(self.rng.integers(len(idxs)))])
        for i in picks:
            form = self._forms[i]
            fh = int(self._fh[i])
            fw = int(self._fw[i])
            H, W = 100 - fh + 1, 100 - fw + 1
            V = np.ones((H, W), dtype=bool)
            for dr, dc in form:
                V &= unk[dr:dr + H, dc:dc + W]
            if not V.any():
                continue
            Vi = V.astype(np.float64)
            for dr, dc in form:
                dens[dr:dr + H, dc:dc + W] += Vi
        self._hunt = dens
        self._hunt_turn = self.turn
        return dens

    def _pick(self, score):
        best = score.max()
        cells = np.argwhere(score == best)
        r, c = cells[int(self.rng.integers(len(cells)))]
        return (int(r), int(c))

    def choose_shot(self):
        try:
            ws = self._wound_score()
        except Exception:
            ws = None
        if ws is not None and ws.max() > 0:
            return self._pick(ws)
        try:
            unk = (np.asarray(self.sea) == UNKNOWN).astype(np.float64)
            score = self._hunt_density() * unk
            if score.max() > 0:
                return self._pick(score)
        except Exception:
            pass
        return super().choose_shot()

    def choose_nuke(self):
        unk = (np.asarray(self.sea) == UNKNOWN).astype(np.float64)
        sums = np.array(self.sector_sum(unk), dtype=np.float64)
        best = np.argwhere(sums == sums.max())
        r, c = best[int(self.rng.integers(len(best)))]
        return (int(r), int(c))

    def choose_sector(self):
        unk = (np.asarray(self.sea) == UNKNOWN).astype(np.float64)
        sums = np.array(self.sector_sum(unk), dtype=np.float64)
        mask = np.array(self.recon) == -1
        masked = np.where(mask, sums, -1.0)
        if masked.max() >= 0:
            sums = masked
        best = np.argwhere(sums == sums.max())
        r, c = best[int(self.rng.integers(len(best)))]
        return (int(r), int(c))

    def choose_last_word(self):
        unk = (np.asarray(self.sea) == UNKNOWN).astype(np.float64)
        return self._pick(box_sum(unk, 5, 5))

    def choose_repair(self):
        return None

    def choose_torpedo(self, ship_ids):
        return None
