import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK


def _box(m, r):
    """Сумма в окне (2r+1)x(2r+1) вокруг каждой клетки, быстрая через кумулятивные суммы."""
    n = m.shape[0]
    c = np.zeros((n + 1, n + 1), dtype=np.float64)
    c[1:, 1:] = m.cumsum(0).cumsum(1)
    idx = np.arange(n)
    lo = np.clip(idx - r, 0, n)
    hi = np.clip(idx + r + 1, 0, n)
    return c[hi][:, hi] - c[lo][:, hi] - c[hi][:, lo] + c[lo][:, lo]


def _line_sums(m, r):
    """Сумма вдоль строки в окне 2r+1 (для торпед по строкам)."""
    n = m.shape[1]
    c = np.zeros((m.shape[0], n + 1))
    c[:, 1:] = m.cumsum(1)
    idx = np.arange(n)
    lo = np.clip(idx - r, 0, n)
    hi = np.clip(idx + r + 1, 0, n)
    return c[:, hi] - c[:, lo]


def _cover_runs(m):
    """Для каждой клетки: сколько горизонтальных окон длины 3 из одних неизвестных её покрывают."""
    n = m.shape[1]
    w = np.zeros(m.shape, dtype=np.float64)
    w[:, : n - 2] = m[:, :-2] * m[:, 1:-1] * m[:, 2:]
    cov = w.copy()
    cov[:, 1:] += w[:, :-1]
    cov[:, 2:] += w[:, :-2]
    return cov


def _shift(a, dr, dc):
    """out[r, c] = a[r + dr, c + dc], вне поля – False/0."""
    n0, n1 = a.shape
    out = np.zeros_like(a)
    rs = slice(max(0, -dr), min(n0, n0 - dr))
    cs = slice(max(0, -dc), min(n1, n1 - dc))
    rd = slice(max(0, -dr) + dr, min(n0, n0 - dr) + dr)
    cd = slice(max(0, -dc) + dc, min(n1, n1 - dc) + dc)
    out[rs, cs] = a[rd, cd]
    return out


def _dilate(a):
    """Клетки, касающиеся (с углами) отмеченных клеток, включая сами отмеченные."""
    out = a.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            out |= _shift(a, -dr, -dc)
    return out


def _finish_bonus(sea):
    """Бонус клеткам вокруг раненых кораблей: концы линии у групп из 2+ попаданий, иначе все соседи."""
    n = sea.shape[0]
    bonus = np.zeros(sea.shape, dtype=np.float64)
    hit = set((int(r), int(c)) for r, c in np.argwhere(sea == HIT))
    seen = set()
    for start in hit:
        if start in seen:
            continue
        comp = []
        stack = [start]
        seen.add(start)
        while stack:
            r, c = stack.pop()
            comp.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (r + dr, c + dc)
                if nb in hit and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        rows = set(r for r, _ in comp)
        cols = set(c for _, c in comp)
        if len(comp) >= 2 and len(rows) == 1:
            r = next(iter(rows))
            cmin = min(c for _, c in comp)
            cmax = max(c for _, c in comp)
            for cc in (cmin - 1, cmax + 1):
                if 0 <= cc < n:
                    bonus[r, cc] += 20.0
        elif len(comp) >= 2 and len(cols) == 1:
            c = next(iter(cols))
            rmin = min(r for r, _ in comp)
            rmax = max(r for r, _ in comp)
            for rr in (rmin - 1, rmax + 1):
                if 0 <= rr < n:
                    bonus[rr, c] += 20.0
        else:
            for r, c in comp:
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        bonus[rr, cc] += 8.0
    return bonus


def _ship_skill(ship):
    try:
        return str(ship["skill"])
    except (TypeError, KeyError):
        return str(ship.skill)


def _ship_forms(ship):
    try:
        return ship["forms"]
    except (TypeError, KeyError):
        return ship.forms


class Bot(BaseBot):
    def __init__(self, info, seed):
        super().__init__(info, seed)
        self.torps_used = 0
        self._smap = None

    def _finish_map(self):
        """Доля положений живых кораблей, накрывающих клетку, для раненых групп.

        Положение: форма, которая накрывает всю группу раненых клеток; в нём нет воды,
        потопленных клеток, клеток рядом с чужими ранеными или потопленными, и хотя бы
        одна клетка ещё не поражена. Сектор «нет» запрещён для всех кроме stealth.
        Вес корабля нормирован на число его положений.
        """
        sea = np.asarray(self.sea)
        n = sea.shape[0]
        rec = np.asarray(self.recon)
        out = np.zeros((n, n), dtype=np.float64)
        groups = self.wounds()
        if not groups:
            return out
        unk = sea == UNKNOWN
        hit_all = (sea == HIT) | (sea == SUNK)
        rec_ok = np.kron(rec != 0, np.ones((10, 10), dtype=bool))
        for group in groups:
            gcells = [(int(r), int(c)) for r, c in group]
            gset = set(gcells)
            gmask = np.zeros((n, n), dtype=bool)
            for r, c in gcells:
                gmask[r, c] = True
            near_other = _dilate(hit_all & ~gmask)
            free = (unk | gmask) & ~near_other
            g0 = gcells[0]
            rest = [(r - g0[0], c - g0[1]) for r, c in gcells[1:]]
            for ship_id in self.enemy_alive:
                ship = self.ships[ship_id]
                stealth = "stealth" in _ship_skill(ship)
                ok = free if stealth else (free & rec_ok)
                placements = []
                for form in _ship_forms(ship):
                    fcells = [(int(a), int(b)) for a, b in form]
                    fset = set(fcells)
                    for f0r, f0c in fcells:
                        if not all((dr + f0r, dc + f0c) in fset for dr, dc in rest):
                            continue
                        ar, ac = g0[0] - f0r, g0[1] - f0c
                        cells = [(ar + fr, ac + fc) for fr, fc in fcells]
                        if not all(0 <= r < n and 0 <= c < n and ok[r, c] for r, c in cells):
                            continue
                        if all(cell in gset for cell in cells):
                            continue
                        placements.append(cells)
                if not placements:
                    continue
                w = 1.0 / len(placements)
                for cells in placements:
                    for r, c in cells:
                        if unk[r, c]:
                            out[r, c] += w
        return out

    def _search_map(self):
        """Вероятность накрытия клетки положениями живых кораблей; без раненых.

        Каждый корабль вносит суммарный вес 1, равномерно размазанный по его возможным
        положениям (нормировка на их число). Положение: форма без воды, потопленных и
        раненых клеток, без касаний раненых и потопленных; сектор «нет» запрещён
        для всех кроме stealth.
        """
        sea = np.asarray(self.sea)
        rec = np.asarray(self.recon)
        alive = tuple(sorted(self.enemy_alive))
        cache = self._smap
        if cache is not None and cache[0] == alive and self.turn - cache[1] < 8:
            return cache[2]
        n = sea.shape[0]
        unk = sea == UNKNOWN
        near_bad = _dilate((sea == HIT) | (sea == SUNK))
        base_s = unk & ~near_bad
        base_n = base_s & np.kron(rec != 0, np.ones((10, 10), dtype=bool))
        shifted = {}

        def sh(flag, fr, fc):
            k = (flag, fr, fc)
            if k not in shifted:
                shifted[k] = _shift(base_s if flag else base_n, fr, fc)
            return shifted[k]

        acc = {}
        seen_forms = {}
        for ship_id in self.enemy_alive:
            ship = self.ships[ship_id]
            flag = "stealth" in _ship_skill(ship)
            forms = _ship_forms(ship)
            anchors = []
            total = 0.0
            for form in forms:
                fcells = [(int(a), int(b)) for a, b in form]
                a = sh(flag, fcells[0][0], fcells[0][1]).copy()
                for fr, fc in fcells[1:]:
                    a &= sh(flag, fr, fc)
                if a.any():
                    anchors.append((fcells, a))
                    total += float(np.count_nonzero(a))
            if total <= 0:
                continue
            w = 1.0 / total
            for fcells, a in anchors:
                for fr, fc in fcells:
                    k = (fr, fc)
                    if k in acc:
                        acc[k] += w * a
                    else:
                        acc[k] = w * a
        out = np.zeros((n, n), dtype=np.float64)
        for (fr, fc), arr in acc.items():
            out += _shift(arr, -fr, -fc)
        self._smap = (alive, self.turn, out)
        return out

    def _heat(self):
        sea = np.asarray(self.sea)
        unknown = (sea == UNKNOWN).astype(np.float64)
        rec = np.asarray(self.recon)
        mult = np.kron(np.where(rec == 1, 2.0, 1.0), np.ones((10, 10)))
        sm = self._search_map()
        sm = sm / max(float(sm.max()), 1e-9)
        s = sm * mult + _finish_bonus(sea) / 20.0
        if (sea == HIT).any():
            fin = self._finish_map()
            if fin.max() > 0:
                s = np.where(fin > 0, 1000.0 + fin, s)
        s = s * unknown
        s = s + 1e-6 * self.rng.random(s.shape)
        return s

    def _best_xy(self, heat, r=0):
        h = _box(heat, r) if r else heat
        i = int(np.argmax(h))
        return divmod(i, heat.shape[1])

    def choose_shot(self):
        if (np.asarray(self.sea) == HIT).any():
            fin = self._finish_map()
            if fin.max() > 0:
                return self._best_xy(fin)
            return super().choose_shot()
        heat = self._heat()
        if heat.max() <= 0:
            return self._best_xy(np.asarray(self.sea == UNKNOWN, dtype=float))
        return self._best_xy(heat)

    def _unknown_per_sector(self):
        u = (np.asarray(self.sea) == UNKNOWN).astype(np.float64)
        return u.reshape(10, 10, 10, 10).sum(axis=(1, 3))

    def choose_sector(self):
        # разведываем непроверенные сектора с наибольшим незачищенным полем;
        # если все проверены – повторяем лучший сектор «есть»
        rec = np.asarray(self.recon)
        u = self._unknown_per_sector()
        s1 = u * (rec == -1)
        if s1.max() <= 0:
            s1 = u * (rec == 1)
        if s1.max() <= 0:
            s1 = u
        return divmod(int(np.argmax(s1)), 10)

    def choose_nuke(self):
        # ядерный удар по 10x10: лучше сектор с кораблём, без пустых
        rec = np.asarray(self.recon)
        u = self._unknown_per_sector()
        mult = np.where(rec == 0, 0.0, np.where(rec == 1, 3.0, 1.0))
        s = u * mult
        if s.max() <= 0:
            s = u
        return divmod(int(np.argmax(s)), 10)

    def choose_salvo(self, ship_ids):
        heat = self._heat()
        ship = ship_ids[0]
        r = 1
        for sid in ship_ids:
            if "main_caliber" in _ship_skill(self.ships[sid]):
                ship = sid
                r = 2
                break
        sea = np.asarray(self.sea)
        if (sea == HIT).any():
            fin = self._finish_map()
            if fin.max() > 0:
                heat = fin * 100.0 + heat * 0.01
        h = _box(heat, r)
        i = int(np.argmax(h))
        return ship, divmod(i, heat.shape[1])

    def choose_torpedo(self, ship_ids):
        if self.turn < 21 or not ship_ids or self.torps_used >= 3:
            return None
        if self.turn % 40 != 21 % 40:
            return None
        heat = self._heat()
        n = heat.shape[0]
        rows = _line_sums(heat, 10)
        cols = _line_sums(heat.T, 10)
        bi = int(np.argmax(rows))
        bj = int(np.argmax(cols))
        self.torps_used += 1
        if rows.flat[bi] >= cols.flat[bj]:
            r, c = divmod(bi, n)
            return ship_ids[0], (r, c), "row"
        a, b = divmod(bj, n)  # a - номер столбца, b - номер строки
        return ship_ids[0], (b, a), "column"

    def choose_last_word(self):
        heat = self._heat()
        h = _box(heat, 2)
        i = int(np.argmax(h))
        return divmod(i, heat.shape[1])
