import time
import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _forms_of(ship):
    try:
        return ship["forms"]
    except (TypeError, KeyError):
        return ship.forms


def _skill_of(ship):
    try:
        s = ship["skill"]
    except (TypeError, KeyError):
        s = ship.skill
    return str(s).lower()


def _dilate(m):
    """Оба соседа по стороне и диагонали: сумма 3×3 вокруг каждой клетки."""
    out = m.copy()
    out[1:, :] |= m[:-1, :]
    out[:-1, :] |= m[1:, :]
    res = out.copy()
    res[:, 1:] |= out[:, :-1]
    res[:, :-1] |= out[:, 1:]
    return res


class Bot(BaseBot):
    """Бот 15: распознавание раненых и охота перебором размещений.

    Раненые: для каждой группы раненых клеток перебираем все повороты и
    сдвиги форм живых кораблей, которые накрывают группу и не задевают
    воду, потопленные, чужих раненых и (кроме stealth) пустые сектора.
    Вес размещения каждого корабля нормируется на число его размещений,
    вклады кораблей усредняются. Выстрел – в клетку с наибольшей долей.
    Охота: ожидаемая занятость клетки каждым живым кораблём (доля его
    размещений), по ней же выбираются залпы, ядерный удар, торпеда,
    разведка.
    """

    HUNT_PERIOD = 4
    SPEND_LIMIT = 4.0
    RECON_BOOST = 1.0
    WOUND_W = 1.0
    TORP_MIN = 0.0

    _hunt = None
    _hunt_turn = -100
    _pmap = None
    _pmap_key = None
    _wkey = None
    _wval = None
    _spent = 0.0
    _P = None

    # ---------- подготовка форм ----------

    def _prep(self):
        if self._P is not None:
            return
        keys = {}
        ship_idx = {}
        stealth = {}
        for sid in self.enemy_alive:
            idxs = []
            for f in _forms_of(self.ships[sid]):
                key = tuple(sorted((int(a), int(b)) for a, b in f))
                if key not in keys:
                    keys[key] = len(keys)
                idxs.append(keys[key])
            ship_idx[sid] = sorted(set(idxs))
            stealth[sid] = "stealth" in _skill_of(self.ships[sid])
        forms = list(keys.keys())
        self._forms = forms
        self._farr = [np.array(f, dtype=np.int64) for f in forms]
        self._fh = [max(a for a, _ in f) + 1 for f in forms]
        self._fw = [max(b for _, b in f) + 1 for f in forms]
        self._ship_idx = ship_idx
        self._stealth = stealth
        self._P = True

    def _ctx(self):
        sea = np.asarray(self.sea)
        unk = sea == UNKNOWN
        hit = sea == HIT
        rec = np.repeat(np.repeat(np.asarray(self.recon), 10, axis=0), 10, axis=1)
        return sea, unk, hit, rec != 0, rec

    def _ship_maps(self, sid, free):
        """Число размещений корабля sid по каждой клетке и их общее число."""
        cnt = np.zeros((100, 100), dtype=np.float64)
        total = 0
        for i in self._ship_idx.get(sid, []):
            f = self._forms[i]
            H = 100 - self._fh[i] + 1
            W = 100 - self._fw[i] + 1
            V = np.ones((H, W), dtype=bool)
            for dr, dc in f:
                V &= free[dr:dr + H, dc:dc + W]
            n = int(np.count_nonzero(V))
            if n == 0:
                continue
            total += n
            Vi = V.astype(np.float64)
            for dr, dc in f:
                cnt[dr:dr + H, dc:dc + W] += Vi
        return cnt, total

    def _hunt_density(self):
        if self._hunt is not None and self.turn - self._hunt_turn < self.HUNT_PERIOD:
            return self._hunt
        self._prep()
        sea, unk, hit, ok_rec, rec = self._ctx()
        base = unk & ~_dilate(hit)
        dens = np.zeros((100, 100), dtype=np.float64)
        for sid in self.enemy_alive:
            if self._stealth.get(sid):
                free = base
            else:
                free = base & ok_rec
            cnt, total = self._ship_maps(sid, free)
            if total:
                dens += cnt / total
        dens *= 1.0 + self.RECON_BOOST * (rec == 1)
        self._hunt = dens
        self._hunt_turn = self.turn
        return dens

    # ---------- раненые ----------

    def _wound_maps(self, sid, r0, c0, gm, n, free):
        """Размещения корабля sid, накрывающие группу (якорь r0,c0)."""
        cnt = np.zeros((100, 100), dtype=np.float64)
        T = 0
        for i in self._ship_idx.get(sid, []):
            f = self._farr[i]
            for k in range(len(f)):
                rr = f[:, 0] + (r0 - f[k, 0])
                cc = f[:, 1] + (c0 - f[k, 1])
                if rr.min() < 0 or cc.min() < 0 or rr.max() > 99 or cc.max() > 99:
                    continue
                if not free[rr, cc].all():
                    continue
                if int(gm[rr, cc].sum()) != n:
                    continue
                T += 1
                cnt[rr, cc] += 1.0
        return cnt, T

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
        self._prep()
        _, unk, hit, ok_rec, _ = self._ctx()
        ws = np.zeros((100, 100), dtype=np.float64)
        for g in groups:
            cells = [(int(r), int(c)) for r, c in g]
            if not cells:
                continue
            gm = np.zeros((100, 100), dtype=bool)
            for r, c in cells:
                gm[r, c] = True
            near = _dilate(hit & ~gm)
            base = unk & ~near
            free_ns = (base & ok_rec) | gm
            free_st = base | gm
            n = len(cells)
            r0, c0 = cells[0]
            acc = np.zeros((100, 100), dtype=np.float64)
            ships = 0
            for sid in self.enemy_alive:
                free = free_st if self._stealth.get(sid) else free_ns
                cnt, T = self._wound_maps(sid, r0, c0, gm, n, free)
                if T:
                    acc += cnt / T
                    ships += 1
            if ships:
                ws += acc / ships
        return ws * unk

    # ---------- общая карта вероятностей ----------

    def _prob(self):
        sea = np.asarray(self.sea)
        key = (self.turn, int(np.count_nonzero(sea != UNKNOWN)))
        if key == self._pmap_key:
            return self._pmap
        unk = (sea == UNKNOWN).astype(np.float64)
        P = self._hunt_density() * unk
        try:
            ws = self._wound_score()
        except Exception:
            ws = None
        if ws is not None and ws.max() > 0:
            P = P + self.WOUND_W * ws
        self._pmap_key = key
        self._pmap = P
        return P

    def _pick(self, score):
        best = score.max()
        cells = np.argwhere(score == best)
        r, c = cells[int(self.rng.integers(len(cells)))]
        return (int(r), int(c))

    # ---------- решения ----------

    def choose_shot(self):
        try:
            ws = self._wound_score()
        except Exception:
            ws = None
        if ws is not None and ws.max() > 0:
            return self._pick(ws)
        try:
            P = self._prob()
            if P.max() > 0:
                return self._pick(P)
        except Exception:
            pass
        return super().choose_shot()

    def choose_nuke(self):
        try:
            P = self._prob()
            sums = np.array(self.sector_sum(P), dtype=np.float64)
            if sums.max() > 0:
                best = np.argwhere(sums == sums.max())
                r, c = best[int(self.rng.integers(len(best)))]
                return (int(r), int(c))
        except Exception:
            pass
        unk = (np.asarray(self.sea) == UNKNOWN).astype(np.float64)
        sums = np.array(self.sector_sum(unk), dtype=np.float64)
        best = np.argwhere(sums == sums.max())
        r, c = best[int(self.rng.integers(len(best)))]
        return (int(r), int(c))

    def choose_sector(self):
        try:
            P = self._prob()
        except Exception:
            P = (np.asarray(self.sea) == UNKNOWN).astype(np.float64)
        sums = np.array(self.sector_sum(P), dtype=np.float64)
        mask = np.array(self.recon) == -1
        masked = np.where(mask, sums, -1.0)
        if masked.max() >= 0:
            sums = masked
        best = np.argwhere(sums == sums.max())
        r, c = best[int(self.rng.integers(len(best)))]
        return (int(r), int(c))

    def choose_last_word(self):
        try:
            P = self._prob()
            box = box_sum(P, 5, 5)
            if box.max() > 0:
                return self._pick(box)
        except Exception:
            pass
        unk = (np.asarray(self.sea) == UNKNOWN).astype(np.float64)
        return self._pick(box_sum(unk, 5, 5))

    def choose_repair(self):
        return None

    def choose_torpedo(self, ship_ids):
        if not ship_ids:
            return None
        try:
            P = self._prob()
        except Exception:
            return None
        # линия из 21 клетки, центр – средняя клетка; центры 10..89
        def line_best(M):
            cs = np.concatenate([np.zeros((100, 1)), np.cumsum(M, axis=1)], axis=1)
            return cs[:, 21:101] - cs[:, 0:80]
        rows = line_best(P)
        cols = line_best(P.T)
        vr = float(rows.max())
        vc = float(cols.max())
        if max(vr, vc) <= self.TORP_MIN:
            return None
        if vr >= vc:
            r, j = np.unravel_index(int(np.argmax(rows)), rows.shape)
            return (ship_ids[0], (int(r), int(j) + 10), "row")
        c, j = np.unravel_index(int(np.argmax(cols)), cols.shape)
        return (ship_ids[0], (int(j) + 10, int(c)), "column")
