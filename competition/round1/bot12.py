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


class Bot(BaseBot):
    def __init__(self, info, seed):
        super().__init__(info, seed)
        self.torps_used = 0

    def _heat(self):
        sea = np.asarray(self.sea)
        unknown = (sea == UNKNOWN).astype(np.float64)
        hits = (sea == HIT).astype(np.float64)
        # сколько окон длины 3 из неизвестных клеток покрывают клетку (по горизонтали и вертикали)
        h = _cover_runs(unknown)
        v = _cover_runs(unknown.T).T
        # широкое сглаживание плотности неизвестного: зоны с большим незачищенным массивом
        dens = _box(unknown, 4) / 81.0
        heat = h + v + 2.0 * dens
        heat = heat + 0.05 * self.rng.random(heat.shape)  # ничьи не решаем растром
        # добивание: раненый корабль – связная компания клеток HIT; продолжаем его по линии
        heat = heat + _finish_bonus(sea)
        # разведка: сектор «нет» пуст и не нужен, сектор «есть» содержит корабль
        rec = np.asarray(self.recon)
        mult = np.where(rec == 0, 0.0, np.where(rec == 1, 2.0, 1.0))
        heat = heat * np.kron(mult, np.ones((10, 10)))
        heat = heat * unknown  # по уже открытым клеткам стрелять смысла нет
        return heat

    def _best_xy(self, heat, r=0):
        h = _box(heat, r) if r else heat
        i = int(np.argmax(h))
        return divmod(i, heat.shape[1])

    def choose_shot(self):
        if (np.asarray(self.sea) == HIT).any():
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
