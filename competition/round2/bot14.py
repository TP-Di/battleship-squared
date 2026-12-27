import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


N = 100
BONUS = 2.0  # вес положения, которое накрывает сектор «есть» без найденного корабля
OFFS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _dilate8(mask):
    p = np.pad(mask, 1)
    out = np.zeros_like(mask)
    n, m = mask.shape
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            if dr == 1 and dc == 1:
                continue
            out |= p[dr:dr + n, dc:dc + m]
    return out


def _tile(sectors):
    return np.repeat(np.repeat(sectors, 10, axis=0), 10, axis=1)


class Bot(BaseBot):
    """Охота по плотности с учётом ранений.

    Для каждого живого корабля перебираем его положения на поле, где нет
    промахов, потопленных клеток и секторов с ответом «нет» (кроме stealth),
    и которые не касаются чужих ранений. Вес каждого корабля нормируем на
    число его положений. Если есть раненый корабль, стреляем по клетке,
    которую накрывает наибольшая доля положений, допустимых для группы
    поражённых клеток. Залпы и торпеды выбираем по той же карте."""

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._key = None
        self._maps = None
        self._G = None
        self._G_turn = -10
        self._G_hits = -1
        self._ctx = None
        self._wc = {}

    # ---- служебное ----

    def _stealth(self, sid):
        try:
            return "stealth" in str(self.ships[sid]["skill"]).lower()
        except Exception:
            return False

    def _context(self, sea):
        recon = np.asarray(self.recon)
        rec0 = _tile(recon == 0)
        rec1 = _tile(recon == 1)
        known = (sea == HIT) | (sea == SUNK)
        sec_known = known.reshape(10, 10, 10, 10).any(axis=(1, 3))
        bonus = rec1 & ~_tile(sec_known)
        near = _dilate8((sea == HIT) | (sea == SUNK))
        base = (sea == UNKNOWN) & ~near
        ok_ns = base & ~rec0  # обычный корабль: сектор «нет» запрещён
        ok_st = base          # stealth: разведка его не видит
        return rec0, ok_ns, ok_st, bonus

    # ---- карта плотности по всем живым кораблям ----

    def _ship_density(self, forms, ok, bonus):
        contrib = np.zeros((N, N), dtype=np.float32)
        total = 0.0
        for form in forms:
            cells = [(int(r), int(c)) for r, c in form]
            mr = max(r for r, _ in cells)
            mc = max(c for _, c in cells)
            m, k = N - mr, N - mc
            if m <= 0 or k <= 0:
                continue
            fit = None
            for dr, dc in cells:
                sl = ok[dr:dr + m, dc:dc + k]
                fit = sl.copy() if fit is None else (fit & sl)
            if bonus is not None:
                tch = None
                for dr, dc in cells:
                    sl = bonus[dr:dr + m, dc:dc + k]
                    tch = sl.copy() if tch is None else (tch | sl)
                w = fit * np.where(tch, BONUS, 1.0).astype(np.float32)
            else:
                w = fit.astype(np.float32)
            wsum = float(w.sum())
            if wsum <= 0:
                continue
            total += wsum
            for dr, dc in cells:
                contrib[dr:dr + m, dc:dc + k] += w
        if total <= 0:
            return contrib
        return contrib / np.float32(total)

    def _general(self, ctx):
        _, ok_ns, ok_st, bonus = ctx
        dens = np.zeros((N, N))
        cache = {}
        counts = {}
        for sid in self.enemy_alive:
            st = self._stealth(sid)
            forms = self.ships[sid]["forms"]
            key = (st, tuple(sorted(
                tuple(sorted((int(r), int(c)) for r, c in f)) for f in forms)))
            counts[key] = counts.get(key, 0) + 1
            if key not in cache:
                if st:
                    cache[key] = self._ship_density(forms, ok_st, None)
                else:
                    cache[key] = self._ship_density(forms, ok_ns, bonus)
        for key, mult in counts.items():
            dens += mult * cache[key]
        return dens

    # ---- карта для раненых ----

    def _candidates(self, gset):
        """Все положения живых кораблей, накрывающие группу gset (без учёта поля)."""
        cache = self._wc
        key = (frozenset(gset), tuple(self.enemy_alive))
        if key in cache:
            return cache[key]
        gkey = key[0]
        g0 = next(iter(gkey))
        rows = []  # (индекс корабля, клетки)
        ids = []
        for idx, sid in enumerate(self.enemy_alive):
            st = self._stealth(sid)
            seen = set()
            for form in self.ships[sid]["forms"]:
                cells0 = [(int(r), int(c)) for r, c in form]
                for fr, fc in cells0:
                    dr, dc = g0[0] - fr, g0[1] - fc
                    cells = tuple(sorted((r + dr, c + dc) for r, c in cells0))
                    if cells in seen:
                        continue
                    seen.add(cells)
                    cs = set(cells)
                    if not gkey <= cs or len(cs) <= len(gkey):
                        continue
                    if any(not (0 <= r < N and 0 <= c < N) for r, c in cells):
                        continue
                    rows.append(cells)
                    ids.append((idx, st))
        if not rows:
            res = None
        else:
            K = max(len(x) for x in rows)
            n = len(rows)
            R = np.zeros((n, K), dtype=np.intp)
            C = np.zeros((n, K), dtype=np.intp)
            pad = np.ones((n, K), dtype=bool)
            for i, cells in enumerate(rows):
                for j, (r, c) in enumerate(cells):
                    R[i, j] = r
                    C[i, j] = c
                    pad[i, j] = False
            gmask = np.zeros((N, N), dtype=bool)
            for r, c in gkey:
                gmask[r, c] = True
            sidx = np.array([x[0] for x in ids], dtype=np.intp)
            stl = np.array([x[1] for x in ids], dtype=bool)
            in_g = gmask[R, C] & ~pad
            res = (R, C, pad, in_g, sidx, stl, len(self.enemy_alive), gmask)
        if len(cache) > 60:
            cache.clear()
        cache[key] = res
        return res

    def _wound_map(self, sea, ctx, groups):
        rec0 = ctx[0]
        H = (sea == HIT) | (sea == SUNK)
        P = np.zeros((N, N))
        for g in groups:
            gset = {(int(r), int(c)) for r, c in g}
            if not gset:
                continue
            cand = self._candidates(gset)
            if cand is None:
                continue
            R, C, pad, in_g, sidx, stl, nsh, gmask = cand
            # клетка, соседняя с чужим ранением или потоплением, не может быть частью
            other = H & ~gmask
            touch = _dilate8(other)
            unknown_ok = (sea[R, C] == UNKNOWN) | in_g
            bad = ~unknown_ok | touch[R, C]
            bad |= rec0[R, C] & ~in_g & ~stl[:, None]
            bad &= ~pad
            valid = ~bad.any(axis=1)
            if not valid.any():
                continue
            T = np.bincount(sidx[valid], minlength=nsh).astype(np.float64)
            n_ships = int(np.count_nonzero(T))
            wpl = np.where(valid, 1.0 / (np.maximum(T[sidx], 1.0) * n_ships), 0.0)
            cm = valid[:, None] & ~pad & ~in_g
            flat = (R * N + C)[cm]
            wts = np.broadcast_to(wpl[:, None], R.shape)[cm]
            P += np.bincount(flat, weights=wts, minlength=N * N).reshape(N, N)
        return P

    def _get_maps(self):
        """Возвращает (поле, карта для выстрела, карта для секторов).

        Карта раненых пересчитывается при каждом изменении поля. Общая карта
        нужна только без ранений или для секторов, поэтому считается лениво
        и не чаще раза в 3 хода (или сразу при новом попадании)."""
        sea = np.asarray(self.sea)
        turn = self.turn
        known = int(np.count_nonzero(sea != UNKNOWN))
        hits = int(np.count_nonzero((sea == HIT) | (sea == SUNK)))
        if self._key != known or self._maps is None:
            ctx = self._context(sea)
            W = None
            groups = self.wounds()
            if groups:
                W = self._wound_map(sea, ctx, groups)
                if W.max() <= 0:
                    W = None
            self._ctx = ctx
            self._maps = (sea, W)
            self._key = known
        return self._maps

    def _general_map(self):
        sea, W = self._get_maps()
        turn = self.turn
        hits = int(np.count_nonzero((sea == HIT) | (sea == SUNK)))
        if (self._G is None or turn - self._G_turn >= 3
                or hits != self._G_hits):
            self._G = self._general(self._ctx)
            self._G_turn = turn
            self._G_hits = hits
        return self._G

    def _shot_map(self):
        sea, W = self._get_maps()
        M = W if W is not None else self._general_map()
        return sea, M

    # ---- решения ----

    def choose_shot(self):
        try:
            sea, M = self._shot_map()
            score = np.where(sea == UNKNOWN, M, -1.0)
            if score.max() <= 0:
                return super().choose_shot()
            idx = np.unravel_index(int(np.argmax(score)), score.shape)
            return (int(idx[0]), int(idx[1]))
        except Exception:
            return super().choose_shot()

    def choose_sector(self):
        try:
            G = self._general_map()
            sums = np.asarray(self.sector_sum(G), dtype=np.float64)
            sums = np.where(np.asarray(self.recon) == -1, sums, -1.0)
            idx = np.unravel_index(int(np.argmax(sums)), sums.shape)
            return (int(idx[0]), int(idx[1]))
        except Exception:
            return super().choose_sector()

    def choose_nuke(self):
        try:
            G = self._general_map()
            sums = np.asarray(self.sector_sum(G), dtype=np.float64)
            idx = np.unravel_index(int(np.argmax(sums)), sums.shape)
            return (int(idx[0]), int(idx[1]))
        except Exception:
            return super().choose_nuke()

    def choose_salvo(self, ship_ids):
        try:
            if not ship_ids:
                return super().choose_salvo(ship_ids)
            sea, M = self._shot_map()
            best = None
            for sid in ship_ids:
                s = str(self.ships[sid].get("skill", "")).lower()
                if "main_caliber" in s:
                    k = 5
                elif "caliber" in s:
                    k = 3
                else:
                    k = 5
                win = np.asarray(box_sum(M, k, k), dtype=np.float64)
                idx = np.unravel_index(int(np.argmax(win)), win.shape)
                val = float(win[idx])
                if best is None or val > best[0]:
                    best = (val, sid, (int(idx[0]), int(idx[1])))
            if best is None:
                return super().choose_salvo(ship_ids)
            return (best[1], best[2])
        except Exception:
            return super().choose_salvo(ship_ids)

    def choose_torpedo(self, ship_ids):
        try:
            if not ship_ids:
                return None
            sea, M = self._shot_map()
            M = np.asarray(M, dtype=np.float64)
            best = None
            for orient, A in (("row", M), ("column", M.T)):
                C = np.concatenate([np.zeros((N, 1)), np.cumsum(A, axis=1)], axis=1)
                # центр c в 10..89: окно c-10..c+10 целиком на поле
                arr = C[:, 21:101] - C[:, 0:80]
                idx = np.unravel_index(int(np.argmax(arr)), arr.shape)
                val = float(arr[idx])
                if orient == "row":
                    r, c = int(idx[0]), int(idx[1]) + 10
                else:
                    c, r = int(idx[0]), int(idx[1]) + 10
                if best is None or val > best[0]:
                    best = (val, (r, c), orient)
            if best is None or best[0] <= 0:
                return None
            return (ship_ids[0], best[1], best[2])
        except Exception:
            return super().choose_torpedo(ship_ids)
