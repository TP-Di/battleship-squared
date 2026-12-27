import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK

N = 100


def _info(ships, sid, key):
    rec = ships[sid]
    return rec[key]


def _box(M, r):
    """Sum over a (2r+1)x(2r+1) window centred on each cell, zero padded."""
    k = 2 * r + 1
    P = np.pad(M, r)
    n, m = M.shape
    C = np.zeros((P.shape[0] + 1, P.shape[1] + 1))
    C[1:, 1:] = P.cumsum(0).cumsum(1)
    return C[k:k + n, k:k + m] - C[0:n, k:k + m] - C[k:k + n, 0:m] + C[0:n, 0:m]


def _argmax2(M):
    idx = int(np.argmax(M))
    return divmod(idx, M.shape[1])


class Bot(BaseBot):
    """Hunter by probability density over enemy placements, endgame-aware.

    Density = sum over all legal placements of the still-alive enemy ships
    (exact forms, weighted by area) of the cells they cover. Ship area is the
    score, so big ships get extra weight once we are close to 270.
    """

    REFRESH = 6

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._raw = None
        self._raw_key = None
        self._torpedoes = 0
        self._tturn = None
        self._tdens = None

    def _turn_density(self):
        """Density shared by all decisions of one turn; cells already aimed
        at this turn are zeroed so that repeated calls spread the fire."""
        if self._tturn != self.turn or self._tdens is None:
            self._tturn = self.turn
            self._tdens = np.array(self._density(), dtype=float)
        return self._tdens

    @staticmethod
    def _zero_box(d, r0, c0, r1, c1):
        d[max(0, r0):min(N, r1), max(0, c0):min(N, c1)] = 0.0

    # ---- density -------------------------------------------------------
    @staticmethod
    def _cover(free, e):
        """How many straight windows of length e (horizontal or vertical,
        all cells free) contain each cell."""
        cov = np.zeros((N, N))
        if e > N:
            return cov
        idx = np.arange(N)
        hi = np.minimum(idx, N - e) + 1
        lo = np.maximum(idx - e + 1, 0)
        for F in (free, free.T):
            cs = np.zeros((N, N + 1))
            cs[:, 1:] = np.cumsum(F, axis=1)
            run = cs[:, e:] - cs[:, :N + 1 - e]
            W = (run == e).astype(float)
            ws = np.zeros((N, N - e + 2))
            ws[:, 1:] = np.cumsum(W, axis=1)
            part = ws[:, hi] - ws[:, lo]
            cov += part if F is free else part.T
        return cov

    def _raw_density(self):
        sea = np.asarray(self.sea)
        free = (sea == UNKNOWN) | (sea == HIT)
        power = 2.0 if self.my_area >= 170 else 1.0
        by_len = {}
        for sid in self.enemy_alive:
            area = float(_info(self.ships, sid, 'area') or 1)
            e = 1
            for form in _info(self.ships, sid, 'forms'):
                for r, c in form:
                    e = max(e, int(r) + 1, int(c) + 1)
            # straight extent of the longest side seen in any rotation
            by_len[e] = by_len.get(e, 0.0) + area ** power
        dens = np.zeros((N, N))
        for e, wgt in by_len.items():
            dens += wgt * self._cover(free, e)
        return dens

    def _density(self):
        key = (len(self.enemy_alive), self.enemy_area, self.my_area,
               self.turn // self.REFRESH)
        if self._raw is None or key != self._raw_key:
            self._raw = self._raw_density()
            self._raw_key = key
        sea = np.asarray(self.sea)
        d = np.where(sea == UNKNOWN, self._raw, 0.0)
        # scouting results: an empty sector cannot hold ships, a seen one must
        rec = np.repeat(np.repeat(np.asarray(self.recon), 10, axis=0), 10, axis=1)
        d = np.where(rec == 0, 0.0, np.where(rec == 1, d * 3.0, d))
        return d

    # ---- decisions -----------------------------------------------------
    def _finish(self, d, groups):
        """Aim at the orthogonal neighbours of wounded ships; the bigger the
        wounded group and the straighter the line, the higher the score."""
        sea = np.asarray(self.sea)
        best = None
        scale = float(d.max()) or 1.0
        for g in groups:
            cells = [(int(r), int(c)) for r, c in g]
            rows = set(r for r, _ in cells)
            cols = set(c for _, c in cells)
            aligned_h = len(cells) >= 2 and len(rows) == 1
            aligned_v = len(cells) >= 2 and len(cols) == 1
            for r, c in cells:
                for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < N and 0 <= nc < N):
                        continue
                    if sea[nr, nc] != UNKNOWN:
                        continue
                    sc = 100.0 * len(cells) + 10.0 * d[nr, nc] / scale
                    if (aligned_h and dr == 0) or (aligned_v and dc == 0):
                        sc += 50.0
                    if best is None or sc > best[0]:
                        best = (sc, nr, nc)
        return best

    def choose_shot(self):
        d = self._turn_density()
        groups = self.wounds()
        if groups:
            best = self._finish(d, groups)
            if best is not None:
                return (int(best[1]), int(best[2]))
            return super().choose_shot()
        r, c = _argmax2(d)
        if d[r, c] <= 0:
            return super().choose_shot()
        return (int(r), int(c))

    def _sectors(self, d):
        return d.reshape(10, 10, 10, 10).sum(axis=(1, 3))

    def choose_sector(self):
        d = self._turn_density()
        S = self._sectors(d)
        recon = np.asarray(self.recon)
        # scouting: prefer sectors not yet checked
        S = np.where(recon == -1, S, S * 0.2)
        r, c = _argmax2(S)
        self._zero_box(d, r * 10, c * 10, r * 10 + 10, c * 10 + 10)
        return (int(r), int(c))

    def choose_nuke(self):
        d = self._turn_density()
        r, c = _argmax2(self._sectors(d))
        self._zero_box(d, r * 10, c * 10, r * 10 + 10, c * 10 + 10)
        return (int(r), int(c))

    def choose_salvo(self, ship_ids):
        d = self._turn_density()
        best = (-1.0, None, None, 0)
        for sid in ship_ids:
            skill = _info(self.ships, sid, 'skill') or ''
            rad = 2 if 'main' in str(skill) else 1
            B = _box(d, rad)
            r, c = _argmax2(B)
            if B[r, c] > best[0]:
                best = (B[r, c], sid, (int(r), int(c)), rad)
        if best[1] is None:
            return (ship_ids[0], (50, 50))
        _, sid, (r, c), rad = best
        self._zero_box(d, r - rad, c - rad, r + rad + 1, c + rad + 1)
        return (sid, (r, c))

    def choose_torpedo(self, ship_ids):
        if self._torpedoes >= 3 or not ship_ids or self.turn < 21:
            return None
        d = self._turn_density()
        S = np.zeros((N, N + 1))
        S[:, 1:] = d.cumsum(axis=1)
        W = S[:, 21:] - S[:, :N - 20]          # rows: W[r, s] covers cols s..s+20
        T = np.zeros((N + 1, N))
        T[1:, :] = d.cumsum(axis=0)
        V = T[21:, :] - T[:N - 20, :]          # cols: V[s, c] covers rows s..s+20
        mw, mv = float(W.max()), float(V.max())
        if max(mw, mv) < 1.3 * float(d.sum()) / (N * N) * 21:
            return None
        sid = ship_ids[0]
        for cand in ship_ids:
            if 'torp' in str(_info(self.ships, cand, 'skill') or ''):
                sid = cand
                break
        self._torpedoes += 1
        if mw >= mv:
            r, s = _argmax2(W)
            self._zero_box(d, r, s, r + 1, s + 21)
            return (sid, (int(r), int(s) + 10), "row")
        s, c = _argmax2(V)
        self._zero_box(d, s, c, s + 21, c + 1)
        return (sid, (int(s) + 10, int(c)), "column")

    def choose_last_word(self):
        d = self._turn_density()
        r, c = _argmax2(_box(d, 2))
        return (int(r), int(c))
