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


class Bot(BaseBot):
    """Вероятностный бот: плотность кораблей противника по оставшимся формам,
    риск зависит от счёта, карта рекогносцировки и найденные корабли задают приоритет зон."""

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

    def _nb_hit(self, hit):
        nb = np.zeros((N, N), dtype=bool)
        nb[1:, :] |= hit[:-1, :]
        nb[:-1, :] |= hit[1:, :]
        nb[:, 1:] |= hit[:, :-1]
        nb[:, :-1] |= hit[:, 1:]
        return nb

    def _model(self):
        sea = np.asarray(self.sea)
        unk = sea == UNKNOWN
        hit = sea == HIT
        nb = self._nb_hit(hit) & unk
        # полная модель пересчитывается раз в несколько ходов и в рамках бюджета времени
        due = self._V is None or self.turn - self._vturn >= 10
        if due and self._spent < 1.0:
            t0 = time.perf_counter()
            self._V = self._full_model(unk, hit)
            self._vturn = self.turn
            self._spent += time.perf_counter() - t0
        V = self._V * unk
        if V.max() <= 0:
            V = unk.astype(float)
        # раненые клетки: соседи раненого корабля проверяются первыми
        V = V + nb * (2.0 * float(V.max()) + 1.0)
        return V * unk

    def _full_model(self, unk, hit):
        passable = unk | hit
        self._behind_flag = self._behind()

        groups = Counter()
        for sid in self.enemy_alive:
            ship = self.ships[sid]
            forms = _forms(ship)
            fk = tuple(sorted(tuple(sorted(map(tuple, f))) for f in forms))
            groups[fk] += 1

        V = np.zeros((N, N))
        for fk, m in groups.items():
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
                    valid &= passable[dr:dr + H, dc:dc + W]
                    hc += hit[dr:dr + H, dc:dc + W]
                wgt = valid * (1.0 + 4.0 * hc)
                tot += float(valid.sum())
                for dr, dc in arr:
                    cov[dr:dr + H, dc:dc + W] += wgt
            if tot > 0:
                V += m * cov / tot

        # районы: найденные корабли важнее, проверенная пустота хуже
        rec = np.asarray(self.recon)
        f_rec = np.where(rec == 1, 1.8 if self._behind() else 1.4,
                         np.where(rec == 0, 0.4, 1.0))
        V *= np.kron(f_rec, np.ones((10, 10)))
        return V

    def _random_unknown(self):
        sea = np.asarray(self.sea)
        cells = np.argwhere(sea == UNKNOWN)
        if len(cells) == 0:
            return (0, 0)
        r, c = cells[self.rng.integers(len(cells))]
        return (int(r), int(c))

    def _skill(self, sid):
        try:
            return _skill_of(self.ships[sid])
        except Exception:
            return ''

    # ---------- решения ----------
    def choose_shot(self):
        V = self._model()
        if V.max() <= 0:
            return self._random_unknown()
        noise = self.rng.random((N, N)) * 1e-9
        idx = int(np.argmax(V + noise))
        r, c = divmod(idx, N)
        if np.asarray(self.sea)[r, c] != UNKNOWN:
            return self._random_unknown()
        return (r, c)

    def choose_sector(self):
        V = self._model()
        S = np.zeros((10, 10))
        for i in range(10):
            for j in range(10):
                S[i, j] = V[i * 10:(i + 1) * 10, j * 10:(j + 1) * 10].sum()
        rec = np.asarray(self.recon)
        S = S * np.where(rec == 1, 1.3, np.where(rec == 0, 0.3, 1.0))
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
        V = self._model()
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
        V = self._model()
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
