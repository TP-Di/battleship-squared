import time
import numpy as np
from collections import Counter
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

N = 100


def _forms(ship):
    try:
        return ship['forms']
    except Exception:
        return ship.forms


def _skill_of(ship):
    try:
        return str(ship['skill'])
    except Exception:
        return str(ship.skill)


def _dil8(a):
    """Клетки, совпадающие с a или соседствующие с ней по стороне или углу."""
    p = np.pad(a, 1)
    return (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])


def _components(hit):
    """Группы раненых клеток: связность по углу, так как корабли не касаются даже углами."""
    seen = np.zeros(hit.shape, dtype=bool)
    comps = []
    for r, c in np.argwhere(hit):
        if seen[r, c]:
            continue
        seen[r, c] = True
        stack = [(int(r), int(c))]
        comp = []
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < N and 0 <= xx < N and hit[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        comps.append(comp)
    return comps


class Bot(BaseBot):
    """Вероятностный бот: плотность кораблей противника по оставшимся формам,
    риск зависит от счёта, карта рекогносцировки и найденные корабли задают приоритет зон.
    Раненые корабли добиваются перебором положений живых кораблей, накрывающих всю группу."""

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._V = None
        self._vturn = -100
        self._spent = 0.0
        self._repaired = False

    # ---------- модель ----------
    def _behind(self):
        return self.enemy_area > self.my_area

    def _ahead(self):
        return self.my_area > self.enemy_area

    def _skill(self, sid):
        try:
            return _skill_of(self.ships[sid])
        except Exception:
            return ''

    def _nb_hit(self, hit):
        nb = np.zeros((N, N), dtype=bool)
        nb[1:, :] |= hit[:-1, :]
        nb[:-1, :] |= hit[1:, :]
        nb[:, 1:] |= hit[:, :-1]
        nb[:, :-1] |= hit[:, 1:]
        return nb

    def _ship_groups(self):
        groups = Counter()
        for sid in self.enemy_alive:
            forms = _forms(self.ships[sid])
            fk = tuple(sorted(tuple(sorted(map(tuple, f))) for f in forms))
            stealth = 'stealth' in self._skill(sid)
            groups[(fk, stealth)] += 1
        return groups

    def _model(self):
        sea = np.asarray(self.sea)
        unk = sea == UNKNOWN
        hit = sea == HIT
        nb = self._nb_hit(hit) & unk
        due = self._V is None or self.turn - self._vturn >= 2
        if due and self._spent < 3.0:
            t0 = time.perf_counter()
            self._V = self._full_model(unk, hit)
            self._vturn = self.turn
            self._spent += time.perf_counter() - t0
        V = self._V * unk
        if V.max() <= 0:
            V = unk.astype(float)
        V = V + nb * (2.0 * float(V.max()) + 1.0)
        return V * unk

    def _full_model(self, unk, hit):
        passable = unk | hit
        rec = np.asarray(self.recon)
        bad0 = np.kron(rec == 0, np.ones((10, 10), dtype=bool))
        passable_ns = passable & ~bad0

        V = np.zeros((N, N))
        for (fk, stealth), m in self._ship_groups().items():
            pas = passable if stealth else passable_ns
            cov = np.zeros((N, N))
            tot = 0.0
            for form in fk:
                arr = np.array(form, dtype=int)
                h = int(arr[:, 0].max()) + 1
                w = int(arr[:, 1].max()) + 1
                H, W = N - h + 1, N - w + 1
                if H <= 0 or W <= 0:
                    continue
                valid = np.ones((H, W), dtype=bool)
                hc = np.zeros((H, W))
                for dr, dc in arr:
                    valid &= pas[dr:dr + H, dc:dc + W]
                    hc += hit[dr:dr + H, dc:dc + W]
                wgt = valid * (1.0 + 4.0 * hc)
                tot += float(valid.sum())
                for dr, dc in arr:
                    cov[dr:dr + H, dc:dc + W] += wgt
            if tot > 0:
                V += m * cov / tot

        # районы: найденные корабли важнее, проверенная пустота хуже
        sea = np.asarray(self.sea)
        known = (sea == HIT) | (sea == SUNK)
        found = np.add.reduceat(np.add.reduceat(known.astype(int), range(0, N, 10), axis=0),
                                range(0, N, 10), axis=1) > 0
        yes_new = 2.2 if self._behind() else 1.8
        f_rec = np.where(rec == 1, np.where(found, 1.2, yes_new),
                         np.where(rec == 0, 0.4, 1.0))
        V *= np.kron(f_rec, np.ones((10, 10)))
        return V

    def _target(self):
        V = self._model()
        sea = np.asarray(self.sea)
        hit = sea == HIT
        if not hit.any():
            return V
        F = self._finish(sea == UNKNOWN, hit)
        if F is None or F.max() <= 0:
            return V
        return V / max(float(V.max()), 1e-12) + 3.0 * F / float(F.max())

    def _finish(self, unk, hit):
        """Добивание: для каждой группы раненых клеток перебираем положения живых кораблей,
        которые накрывают всю группу, не задевая воды, потопленных, соседей-раненых
        и секторов «нет» (кроме stealth), и содержат хотя бы одну непоражённую клетку.
        Вес каждого положения нормируем на число положений корабля данного типа."""
        comps = _components(hit)
        if not comps:
            return None
        rec = np.asarray(self.recon)
        bad0 = np.kron(rec == 0, np.ones((10, 10), dtype=bool))
        passable = unk | hit
        passable_ns = passable & ~bad0
        groups = self._ship_groups()
        F = np.zeros((N, N))
        for comp in comps:
            other = hit.copy()
            for r, c in comp:
                other[r, c] = False
            touch = _dil8(other)
            rs = [g[0] for g in comp]
            cs = [g[1] for g in comp]
            rmin, rmax, cmin, cmax = min(rs), max(rs), min(cs), max(cs)
            for (fk, stealth), m in groups.items():
                pas = (passable if stealth else passable_ns) & ~touch
                parts = []
                total = 0.0
                for form in fk:
                    arr = np.array(form, dtype=int)
                    h = int(arr[:, 0].max()) + 1
                    w = int(arr[:, 1].max()) + 1
                    # верхний левый угол положения должен лежать в окне, где накрывается группа
                    r_lo = max(0, rmin - (h - 1))
                    r_hi = min(N - h, rmax)
                    c_lo = max(0, cmin - (w - 1))
                    c_hi = min(N - w, cmax)
                    if r_hi < r_lo or c_hi < c_lo:
                        continue
                    Hl = r_hi - r_lo + 1
                    Wl = c_hi - c_lo + 1
                    valid = np.ones((Hl, Wl), dtype=bool)
                    uc = np.zeros((Hl, Wl), dtype=bool)
                    for dr, dc in arr:
                        valid &= pas[r_lo + dr:r_hi + dr + 1, c_lo + dc:c_hi + dc + 1]
                        uc |= unk[r_lo + dr:r_hi + dr + 1, c_lo + dc:c_hi + dc + 1]
                    valid &= uc
                    for gr, gc in comp:
                        if not valid.any():
                            break
                        cov = np.zeros((Hl, Wl), dtype=bool)
                        for dr, dc in arr:
                            y, x = gr - dr - r_lo, gc - dc - c_lo
                            if 0 <= y < Hl and 0 <= x < Wl:
                                cov[y, x] = True
                        valid &= cov
                    n = int(valid.sum())
                    if n:
                        parts.append((arr, valid, r_lo, c_lo))
                        total += n
                if total <= 0:
                    continue
                per = m / total
                for arr, valid, r_lo, c_lo in parts:
                    Hl, Wl = valid.shape
                    for dr, dc in arr:
                        F[r_lo + dr:r_lo + dr + Hl, c_lo + dc:c_lo + dc + Wl] += valid * per
        return F * unk

    def _random_unknown(self):
        sea = np.asarray(self.sea)
        cells = np.argwhere(sea == UNKNOWN)
        if len(cells) == 0:
            return (0, 0)
        r, c = cells[self.rng.integers(len(cells))]
        return (int(r), int(c))

    # ---------- решения ----------
    def choose_shot(self):
        sea = np.asarray(self.sea)
        unk = sea == UNKNOWN
        hit = sea == HIT
        if hit.any():
            F = self._finish(unk, hit)
            if F is not None and F.max() > 0:
                noise = self.rng.random((N, N)) * 1e-9
                idx = int(np.argmax(F + noise))
                r, c = divmod(idx, N)
                if unk[r, c]:
                    return (r, c)
        V = self._model()
        if V.max() <= 0:
            return self._random_unknown()
        noise = self.rng.random((N, N)) * 1e-9
        idx = int(np.argmax(V + noise))
        r, c = divmod(idx, N)
        if sea[r, c] != UNKNOWN:
            return self._random_unknown()
        return (r, c)

    def choose_sector(self):
        V = self._model()
        S = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                S[i, j] = V[i * 10:(i + 1) * 10, j * 10:(j + 1) * 10].sum()
        rec = np.asarray(self.recon)
        S = np.where(rec == -1, S, -1.0)
        if S.max() <= 0:
            S = np.asarray(self._model().reshape(10, 10, 10, 10).sum(axis=(1, 3)))
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        return (int(i), int(j))

    def choose_nuke(self):
        V = self._model()
        S = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                S[i, j] = V[i * 10:(i + 1) * 10, j * 10:(j + 1) * 10].sum()
        i, j = np.unravel_index(int(np.argmax(S)), S.shape)
        return (int(i), int(j))

    def choose_salvo(self, ship_ids):
        V = self._target()
        best = None
        b5 = box_sum(V, 5, 5)
        b3 = box_sum(V, 3, 3)
        for sid in ship_ids:
            sk = self._skill(sid)
            M = b5 if 'main_caliber' in sk else b3
            idx = int(np.argmax(M))
            val = float(M.flat[idx])
            if best is None or val > best[0]:
                best = (val, sid, divmod(idx, N))
        if best is None:
            return (ship_ids[0], self._random_unknown())
        return (best[1], (int(best[2][0]), int(best[2][1])))

    def choose_torpedo(self, ship_ids):
        if not ship_ids:
            return None
        V = self._model()
        unk_n = int(np.count_nonzero(np.asarray(self.sea) == UNKNOWN))
        if unk_n == 0:
            return None
        mean = V.sum() / unk_n
        rowsum = box_sum(V, 1, 21).copy()
        colsum = box_sum(V, 21, 1).copy()
        rowsum[:, :10] = 0
        rowsum[:, 90:] = 0
        colsum[:10, :] = 0
        colsum[90:, :] = 0
        rv = float(rowsum.max())
        cv = float(colsum.max())
        mult = 1.3 if self._behind() else 2.0
        thr = mult * 21 * mean
        if max(rv, cv) <= thr:
            return None
        if rv >= cv:
            r, c = divmod(int(np.argmax(rowsum)), N)
            return (ship_ids[0], (r, c), 'row')
        r, c = divmod(int(np.argmax(colsum)), N)
        return (ship_ids[0], (r, c), 'column')

    def choose_last_word(self):
        V = self._target()
        b = box_sum(V, 5, 5)
        if b.max() <= 0:
            return self._random_unknown()
        r, c = divmod(int(np.argmax(b)), N)
        return (r, c)

    def choose_repair(self):
        if self._repaired:
            return None
        try:
            hits = [tuple(h) for h in self.my_hits]
            by_ship = {}
            for h in hits:
                sid = self.my_cells.get(h)
                if sid is not None and sid in self.my_alive:
                    by_ship.setdefault(sid, []).append(h)
            if not by_ship:
                return None
            sid = max(by_ship, key=lambda k: len(by_ship[k]))
            cells = by_ship[sid][:3]
            self._repaired = True
            return cells
        except Exception:
            return None
