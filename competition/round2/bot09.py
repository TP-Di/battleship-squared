import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK


def _box(A, r):
    """Сумма по окну (2r+1)x(2r+1) вокруг каждой клетки, нули за краем."""
    n, m = A.shape
    P = np.pad(A.astype(float), r)
    C = np.zeros((P.shape[0] + 1, P.shape[1] + 1))
    C[1:, 1:] = P.cumsum(0).cumsum(1)
    s = 2 * r + 1
    return C[s:s + n, s:s + m] - C[0:n, s:s + m] - C[s:s + n, 0:m] + C[0:n, 0:m]


class Bot(BaseBot):
    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._fired = np.zeros((100, 100), dtype=bool)
        self._cover = None
        self._cover_turn = -100
        self._S_turn = -1
        self._act = 0
        self._S = None

    # ---------- модель поля ----------
    def _recon_factor(self):
        rec = np.asarray(self.recon)
        f = np.ones((10, 10))
        f[rec == 0] = 0.0      # в секторе нет кораблей
        f[rec == 1] = 1.6      # разведка нашла корабль
        return np.kron(f, np.ones((10, 10)))

    def _fleet_cover(self, U):
        """Уровень 2: сколько размещений живых кораблей противника покрывают клетку."""
        cover = np.zeros(U.shape)
        Ub = U > 0
        groups = {}
        for sid in self.enemy_alive:
            forms = self.ships[sid]["forms"]
            key = tuple(sorted(tuple(map(tuple, f)) for f in forms))
            groups[key] = groups.get(key, 0) + 1
        n, m = U.shape
        for key, k in groups.items():
            parts = []
            for f in key:
                F = np.asarray(f, dtype=int)
                h = int(F[:, 0].max()) + 1
                w = int(F[:, 1].max()) + 1
                if h > n or w > m:
                    continue
                V = np.ones((n - h + 1, m - w + 1), dtype=bool)
                for dr, dc in F:
                    V &= Ub[dr:dr + n - h + 1, dc:dc + m - w + 1]
                cnt = int(V.sum())
                if cnt == 0:
                    continue
                parts.append((F, V, cnt))
            # вес корабля делим на число его допустимых положений
            total = sum(cnt for _, _, cnt in parts)
            if total == 0:
                continue
            for F, V, cnt in parts:
                C = np.zeros(U.shape)
                Vf = V.astype(float) / total
                for dr, dc in F:
                    C[dr:dr + n - h + 1, dc:dc + m - w + 1] += 0
                h = int(F[:, 0].max()) + 1
                w = int(F[:, 1].max()) + 1
                for dr, dc in F:
                    C[dr:dr + n - h + 1, dc:dc + m - w + 1] += Vf
                cover += k * C
        return cover

    def _density(self):
        """Уровень клетки: насколько она похожа на корабль противника."""
        sea = np.asarray(self.sea)
        U = ((sea == UNKNOWN) & ~self._fired).astype(float)
        D = U * (1.0 + 0.15 * _box(U, 2) / 25.0)
        try:
            # покрытие флотом пересчитываем раз в несколько ходов (дорогое место)
            if self._cover is None or self.turn - self._cover_turn >= 4:
                self._cover = self._fleet_cover(U)
                self._cover_turn = self.turn
            D = D + U * self._cover * 4.0
        except Exception:
            pass
        Hh = (sea == HIT).astype(float)
        N4 = np.zeros_like(Hh)
        N4[1:, :] += Hh[:-1, :]
        N4[:-1, :] += Hh[1:, :]
        N4[:, 1:] += Hh[:, :-1]
        N4[:, :-1] += Hh[:, 1:]
        N8 = _box(Hh, 1)
        # вокруг раненого корабля: продолжение (4-соседи) важнее диагоналей
        D += U * (25.0 * (N4 > 0) + 6.0 * (N8 > 0))
        # шахматный порядок: любой корабль из двух и более клеток задевает обе чётности
        if self._multi_cell():
            rr, cc = np.indices(D.shape)
            par = (rr + cc) % 2
            left0 = float(U[par == 0].sum())
            left1 = float(U[par == 1].sum())
            good = 0 if left0 >= left1 else 1
            D = D * np.where(par == good, 1.0, 0.35)
        return D

    def _multi_cell(self):
        try:
            areas = [self.ships[sid]["area"] for sid in self.enemy_alive]
            return len(areas) > 0 and min(areas) >= 2
        except Exception:
            return False

    def _scored(self):
        if self._S is not None and self._S_turn == self._act:
            return self._S
        D = self._density()
        R = self._recon_factor()
        S = D * R
        if S.sum() <= 0:
            S = D
        if S.sum() <= 0:
            S = (np.asarray(self.sea) == UNKNOWN).astype(float) + 1e-9
        self._S = S
        self._S_turn = self._act
        return S

    def _sector_masses(self, S):
        return S.reshape(10, 10, 10, 10).sum(axis=(1, 3))

    def _pick_sector(self, S):
        M = self._sector_masses(S)
        noise = self.rng.random((10, 10)) * 1e-6
        k = int(np.argmax(M + noise))
        return k // 10, k % 10

    def _argmax_cell(self, A):
        noise = self.rng.random(A.shape) * 1e-6
        k = int(np.argmax(A + noise))
        return k // A.shape[1], k % A.shape[1]

    def _hunt_map(self):
        """Добивание: сколько допустимых размещений живых кораблей накрывают клетку
        и при этом покрывают всю раненую группу. None, если раненых нет."""
        try:
            groups = self.wounds()
        except Exception:
            return None
        if not groups:
            return None
        sea = np.asarray(self.sea)
        rec = np.asarray(self.recon)
        W = np.zeros((100, 100))
        found = False
        for G in groups:
            G = [(int(r), int(c)) for r, c in G]
            if not G:
                continue
            Gset = set(G)
            g0 = G[0]
            seen = set()
            for sid in self.enemy_alive:
                info = self.ships[sid]
                stealth = "stealth" in str(info.get("skill") or "")
                for form in info["forms"]:
                    F = [(int(a), int(b)) for a, b in form]
                    for fr, fc in F:
                        r0, c0 = g0[0] - fr, g0[1] - fc
                        key = (sid, r0, c0, tuple(F))
                        if key in seen:
                            continue
                        seen.add(key)
                        cells = [(r0 + a, c0 + b) for a, b in F]
                        cs = set(cells)
                        if not Gset <= cs:
                            continue
                        ok = True
                        new = []
                        for (r, c) in cells:
                            if not (0 <= r < 100 and 0 <= c < 100):
                                ok = False
                                break
                            if (r, c) in Gset:
                                continue
                            if sea[r, c] != UNKNOWN:
                                ok = False
                                break
                            if not stealth and rec[r // 10, c // 10] == 0:
                                ok = False
                                break
                            new.append((r, c))
                        if not ok:
                            continue
                        # корабли не касаются: соседи не должны быть ранеными вне группы
                        for (r, c) in cells:
                            for dr in (-1, 0, 1):
                                for dc in (-1, 0, 1):
                                    rr, cc = r + dr, c + dc
                                    if (0 <= rr < 100 and 0 <= cc < 100
                                            and (rr, cc) not in cs
                                            and sea[rr, cc] == HIT
                                            and (rr, cc) not in Gset):
                                        ok = False
                        if not ok or not new:
                            continue
                        found = True
                        for (r, c) in new:
                            W[r, c] += 1.0
        if not found:
            return None
        return W

    # ---------- решения ----------
    def choose_shot(self):
        self._act += 1
        S = self._scored()
        H = self._hunt_map()
        if H is not None and H.max() > 0:
            # добиваем клетку, которую накрывает больше всего допустимых положений
            r, c = self._argmax_cell(H)
        elif S.max() >= 20:
            # есть раненые: добиваем лучшие соседние клетки
            r, c = self._argmax_cell(S)
        else:
            # уровень 1: сектор, уровень 2: клетка внутри него
            i, j = self._pick_sector(S)
            sub = S[i * 10:(i + 1) * 10, j * 10:(j + 1) * 10]
            a, b = self._argmax_cell(sub)
            r, c = i * 10 + a, j * 10 + b
        self._fired[r, c] = True
        return (int(r), int(c))

    def choose_sector(self):
        self._act += 1
        return self._pick_sector(self._scored())

    def choose_nuke(self):
        self._act += 1
        return self._pick_sector(self._scored())

    def choose_salvo(self, ship_ids):
        self._act += 1
        S = self._scored()
        best = None
        for sid in ship_ids:
            skill = str(self.ships[sid].get("skill") or "")
            r = 2 if "main" in skill else 1
            B = _box(S, r)
            a, b = self._argmax_cell(B)
            v = B[a, b]
            if best is None or v > best[0]:
                best = (v, sid, (int(a), int(b)))
        return (best[1], best[2])

    def choose_torpedo(self, ship_ids):
        self._act += 1
        S = self._scored()
        # все линии длины 21: строки и столбцы, за один проход numpy
        rows = np.cumsum(np.pad(S, ((0, 0), (1, 0))), axis=1)
        W = rows[:, 21:] - rows[:, :-21]          # (100, 79)
        r1, c1 = np.unravel_index(int(np.argmax(W)), W.shape)
        v1 = W[r1, c1]
        cols = np.cumsum(np.pad(S, ((1, 0), (0, 0))), axis=0)
        W2 = cols[21:, :] - cols[:-21, :]         # (79, 100)
        r2, c2 = np.unravel_index(int(np.argmax(W2)), W2.shape)
        v2 = W2[r2, c2]
        if max(v1, v2) < 30 or not ship_ids:
            return None
        if v1 >= v2:
            return (ship_ids[0], (int(r1), int(c1) + 10), "row")
        return (ship_ids[0], (int(r2) + 10, int(c2)), "column")

    def choose_last_word(self):
        self._act += 1
        S = self._scored()
        a, b = self._argmax_cell(_box(S, 2))
        return (int(a), int(b))

    def choose_repair(self):
        return None
