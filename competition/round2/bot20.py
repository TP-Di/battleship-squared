import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

N = 100
PADW = 60          # запас нулей вокруг поля для проверки форм без условий границ
TORPEDO_MIN = 1.5  # торпеда только при ожидаемом попадании не меньше этого
SECTOR_BOOST = 2.0  # сектор «есть», где ещё не найден корабль
FULL_EVERY = 1     # полный пересчёт карты вероятностей раз в столько ходов

_SHAPE_ARR = {}


def _dilate(mask):
    """Клетка и её 8 соседей."""
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    out[1:, 1:] |= mask[:-1, :-1]
    out[1:, :-1] |= mask[:-1, 1:]
    out[:-1, 1:] |= mask[1:, :-1]
    out[:-1, :-1] |= mask[1:, 1:]
    return out


def _shape_arr(f):
    a = _SHAPE_ARR.get(f)
    if a is None:
        a = np.array(f, dtype=np.int64)
        _SHAPE_ARR[f] = a
    return a


class Bot(BaseBot):
    _ht = 0
    _hv = None
    _sl_key = None
    _sl_val = None

    # ---------- общие данные ----------

    def _ship_list(self):
        """Живые корабли противника по группам: (невидим для разведки, набор форм) -> число."""
        key = tuple(sorted(self.enemy_alive))
        if self._sl_key == key:
            return self._sl_val
        groups = {}
        for sid in key:
            s = self.ships[sid]
            shapes = []
            for f in s["forms"]:
                cells = [(int(r), int(c)) for r, c in f]
                mr = min(r for r, _ in cells)
                mc = min(c for _, c in cells)
                shapes.append(tuple(sorted((r - mr, c - mc) for r, c in cells)))
            k = (s["skill"] == "stealth", tuple(sorted(set(shapes))))
            groups[k] = groups.get(k, 0) + 1
        self._sl_key, self._sl_val = key, groups
        return groups

    def _rec0(self):
        rec = np.asarray(self.recon)
        return np.repeat(np.repeat(rec == 0, 10, 0), 10, 1)

    # ---------- карта вероятностей (поиск) ----------

    def _heat(self):
        if self._hv is not None and int(self.turn) - self._ht < FULL_EVERY:
            return self._hv
        heat = self._heat_calc(np.asarray(self.sea))
        self._ht, self._hv = int(self.turn), heat
        return heat

    def _heat_calc(self, sea):
        rec = np.asarray(self.recon)
        rec1 = np.repeat(np.repeat(rec == 1, 10, 0), 10, 1)
        touch = _dilate((sea == HIT) | (sea == SUNK))
        free = (sea == UNKNOWN) & ~touch
        allowed = {False: free & ~self._rec0(), True: free}
        heat = np.zeros((N, N))
        cache = {}
        for (stealth, shapes), n in self._ship_list().items():
            A = allowed[stealth]
            G = np.zeros((N, N), dtype=np.int32)
            total = 0
            for f in shapes:
                key = (stealth, f)
                if key not in cache:
                    cache[key] = self._valid(A, f)
                v, cnt = cache[key]
                if cnt:
                    total += cnt
                    H, W = v.shape
                    for dr, dc in f:
                        G[dr:dr + H, dc:dc + W] += v
            if total:
                heat += (n / float(total)) * G
        if rec1.any():
            found = ((sea == HIT) | (sea == SUNK)).reshape(10, 10, 10, 10).any(axis=(1, 3))
            found = np.repeat(np.repeat(found, 10, 0), 10, 1)
            heat = np.where(rec1 & ~found, heat * SECTOR_BOOST, heat)
        return heat

    def _valid(self, A, f):
        maxr = max(r for r, _ in f)
        maxc = max(c for _, c in f)
        H = N - maxr
        W = N - maxc
        v = A[0:H, 0:W].copy()
        for dr, dc in f[1:]:
            v &= A[dr:dr + H, dc:dc + W]
        return v, int(np.count_nonzero(v))

    # ---------- добивание ----------

    def _hunt_all(self, groups):
        """Карта оценок по всем раненым группам: положения живых кораблей, покрывающих группу."""
        sea = np.asarray(self.sea)
        rec0 = self._rec0()
        hits = (sea == HIT) | (sea == SUNK)
        base_ok = (sea == UNKNOWN) | (sea == HIT)
        ships = self._ship_list()
        heat = np.zeros((N, N))
        for grp in groups:
            gcells = sorted(set(grp))
            garr = np.array(gcells, dtype=np.int64)
            others = hits.copy()
            others[garr[:, 0], garr[:, 1]] = False
            ok = base_ok & ~_dilate(others)
            allowed_p = {}
            for stealth in (False, True):
                a = ok if stealth else ok & ~rec0
                p = np.zeros((N + 2 * PADW, N + 2 * PADW), dtype=bool)
                p[PADW:PADW + N, PADW:PADW + N] = a
                allowed_p[stealth] = p
            g0 = garr[0]
            placed_all = []
            weights = []
            for (stealth, shapes), n in ships.items():
                allowed = allowed_p[stealth]
                found = []
                for f in shapes:
                    if len(f) <= len(gcells):
                        continue
                    a = _shape_arr(f)
                    anchors = g0[None, :] - a                 # (k, 2): f[k] ложится на g0
                    cells = anchors[:, None, :] + a[None, :, :]  # (k, len, 2)
                    ok_cells = allowed[cells[..., 0] + PADW, cells[..., 1] + PADW].all(axis=1)
                    if not ok_cells.any():
                        continue
                    eq = (cells[:, :, None, :] == garr[None, None, :, :]).all(axis=3)  # (k, len, g)
                    cov = eq.any(axis=1).all(axis=1)
                    good = ok_cells & cov
                    if good.any():
                        found.append(cells[good])
                if found:
                    cnt = sum(x.shape[0] for x in found)
                    for x in found:
                        placed_all.append(x.reshape(-1, 2))
                        weights.append(np.repeat(np.full(x.shape[0], n / float(cnt)), x.shape[1]))
            if placed_all:
                P = np.concatenate(placed_all, axis=0)
                W = np.concatenate(weights)
                np.add.at(heat, (P[:, 0], P[:, 1]), W)
        return heat

    # ---------- выбор выстрела ----------

    def choose_shot(self):
        sea = np.asarray(self.sea)
        groups = self.wounds()
        if groups:
            cells_groups = [[(int(r), int(c)) for r, c in g] for g in groups]
            score = self._hunt_all(cells_groups)
            if score.any():
                score = np.where(sea == UNKNOWN, score, -1.0)
                r, c = np.unravel_index(int(np.argmax(score)), score.shape)
                return (int(r), int(c))
            return super().choose_shot()
        heat = self._heat()
        score = np.where(sea == UNKNOWN, heat, -1.0)
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        return (int(r), int(c))

    # ---------- разведка, залпы, ядерный удар, торпеды ----------

    def _probs(self):
        """Свежая карта для залпов, торпед, ядерного удара и разведки (после каждого ответа)."""
        sea = np.asarray(self.sea)
        groups = self.wounds()
        if groups:
            m = self._hunt_all([[(int(r), int(c)) for r, c in g] for g in groups])
        else:
            m = self._heat_calc(sea)
        return np.where(sea == UNKNOWN, m, 0.0)

    def _skill_ship(self, ship_ids, skills):
        for sid in ship_ids:
            try:
                if self.ships[sid]["skill"] in skills:
                    return sid
            except Exception:
                continue
        return None

    def choose_sector(self):
        probs = self._probs()
        sums = probs.reshape(10, 10, 10, 10).sum(axis=(1, 3))
        rec = np.asarray(self.recon)
        score = np.where(rec == -1, sums, sums * 0.5)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        return (int(i), int(j))

    def choose_nuke(self):
        probs = self._probs()
        sums = probs.reshape(10, 10, 10, 10).sum(axis=(1, 3))
        i, j = np.unravel_index(int(np.argmax(sums)), sums.shape)
        return (int(i), int(j))

    def choose_salvo(self, ship_ids):
        probs = self._probs()
        sid = self._skill_ship(ship_ids, ("main_caliber",))
        if sid is not None:
            box = box_sum(probs, 5, 5)
        else:
            sid = self._skill_ship(ship_ids, ("caliber",))
            if sid is None:
                return super().choose_salvo(ship_ids)
            box = box_sum(probs, 3, 3)
        r, c = np.unravel_index(int(np.argmax(box)), box.shape)
        return (sid, (int(r), int(c)))

    def choose_torpedo(self, ship_ids):
        if self.turn < 21:
            return None
        sid = self._skill_ship(ship_ids, ("torpedo",))
        if sid is None:
            return None
        probs = self._probs()
        best = (-1.0, None)
        for orient in ("row", "column"):
            a = probs if orient == "row" else probs.T
            cs = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1)
            win = cs[:, 21:] - cs[:, :-21]   # окна из 21 клетки, старт 0..79
            r, start = np.unravel_index(int(np.argmax(win)), win.shape)
            val = float(win[r, start])
            if val > best[0]:
                center = (int(r), int(start) + 10)
                if orient == "column":
                    center = (center[1], center[0])
                best = (val, (sid, center, orient))
        if best[0] < TORPEDO_MIN:
            return None
        return best[1]
