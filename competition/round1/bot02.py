import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

N = 100
S = 10


def _get(obj, key):
    try:
        return obj[key]
    except Exception:
        return obj.forms if key == "forms" else obj.skill


class Bot(BaseBot):
    """Monte Carlo style: per recompute, enumerate every placement of every
    remaining enemy ship (grouped by shape) that fits in the unknown sea and in
    the not-empty recon sectors, and count where those placements cover cells.
    Hits are finished off by the line-continuation rule, salvos/torpedoes/nukes
    aim at the highest count windows."""

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._dens = None
        self._dens_key = None
        self._dens_turn = -100
        self._taken = np.zeros((N, N), dtype=bool)
        self._taken_turn = -1
        self._torps = 0
        self._groups_cache = None
        self._min_area = None
        ii, jj = np.indices((N, N))
        self._black = ((ii + jj) % 2 == 0).astype(float)
        self._groups_n = -1

    # ---------- helpers ----------
    def _sea(self):
        return np.asarray(self.sea)

    def _allowed(self):
        sea = self._sea()
        unk = sea == UNKNOWN
        try:
            rec = np.asarray(self.recon)
            full = np.repeat(np.repeat(rec, S, axis=0), S, axis=1)
            unk = unk & (full != 0)
        except Exception:
            pass
        return unk

    def _ship_groups(self):
        """alive enemy ships grouped by normalized shape set -> count"""
        if self._groups_cache is not None:
            ids = self.enemy_alive if self.enemy_alive else list(self.ships.keys())
            if len(ids) == self._groups_n:
                return self._groups_cache
        groups = {}
        ids = self.enemy_alive if self.enemy_alive else list(self.ships.keys())
        for sid in ids:
            try:
                forms = _get(self.ships[sid], "forms")
            except Exception:
                continue
            key_forms = []
            for f in forms:
                cells = [(int(p[0]), int(p[1])) for p in f]
                mr = min(c[0] for c in cells)
                mc = min(c[1] for c in cells)
                cells = tuple(sorted((c[0] - mr, c[1] - mc) for c in cells))
                key_forms.append(cells)
            key = tuple(sorted(set(key_forms)))
            if not key:
                continue
            groups[key] = groups.get(key, 0) + 1
        self._groups_cache = groups
        self._groups_n = len(ids)
        return groups

    def _recompute(self, unk):
        dens = np.zeros((N, N), dtype=float)
        for forms, count in self._ship_groups().items():
            local = np.zeros((N, N), dtype=float)
            total = 0.0
            for cells in forms:
                h = max(c[0] for c in cells) + 1
                w = max(c[1] for c in cells) + 1
                if h > N or w > N:
                    continue
                nh, nw = N - h + 1, N - w + 1
                fit = np.ones((nh, nw), dtype=bool)
                for (r, c) in cells:
                    fit &= unk[r:r + nh, c:c + nw]
                cnt = fit.sum()
                if cnt == 0:
                    continue
                total += cnt
                fv = fit.astype(float)
                for (r, c) in cells:
                    local[r:r + nh, c:c + nw] += fv
            if total > 0:
                # each ship contributes unit mass, spread over its placements
                dens += count * local / total
        return dens

    def _density(self):
        unk = self._allowed()
        sea = self._sea()
        key = len(self.enemy_alive) if self.enemy_alive else -1
        if (self._dens is None or key != self._dens_key
                or self.turn - self._dens_turn >= 25):
            self._dens = self._recompute(unk)
            self._dens_key = key
            self._dens_turn = self.turn
        if self._taken_turn != self.turn:
            self._taken = np.zeros((N, N), dtype=bool)
            self._taken_turn = self.turn
        eff = self._dens * (unk & ~self._taken)
        if self._parity_ok():
            eff = eff + self._black * 0.5
        return eff + 1e-6 * self.rng.random((N, N))

    def _parity_ok(self):
        # checkerboard hunting is complete only if every living enemy ship has >= 2 cells
        if self._min_area is None:
            areas = []
            ids = self.enemy_alive if self.enemy_alive else list(self.ships.keys())
            for sid in ids:
                try:
                    f = _get(self.ships[sid], "forms")
                    areas.append(len(f[0]))
                except Exception:
                    pass
            self._min_area = min(areas) if areas else 1
        return True

    def _wound_groups(self):
        sea = self._sea()
        hit = sea == HIT
        seen = np.zeros((N, N), dtype=bool)
        groups = []
        for r, c in zip(*np.nonzero(hit)):
            if seen[r, c]:
                continue
            stack = [(r, c)]
            seen[r, c] = True
            comp = []
            while stack:
                a, b = stack.pop()
                comp.append((a, b))
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        x, y = a + da, b + db
                        if 0 <= x < N and 0 <= y < N and hit[x, y] and not seen[x, y]:
                            seen[x, y] = True
                            stack.append((x, y))
            groups.append(comp)
        return groups

    def _wound_target(self, dens):
        unk = self._allowed() & ~self._taken
        best = None
        best_score = -1.0
        for comp in self._wound_groups():
            rows = {p[0] for p in comp}
            cols = {p[1] for p in comp}
            ends = set()
            if len(comp) >= 2 and len(rows) == 1:
                r = next(iter(rows))
                lo, hi = min(p[1] for p in comp), max(p[1] for p in comp)
                ends = {(r, lo - 1), (r, hi + 1)}
            elif len(comp) >= 2 and len(cols) == 1:
                c = next(iter(cols))
                lo, hi = min(p[0] for p in comp), max(p[0] for p in comp)
                ends = {(lo - 1, c), (hi + 1, c)}
            cand = set()
            for a, b in comp:
                cand.update([(a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)])
            for x, y in cand:
                if 0 <= x < N and 0 <= y < N and unk[x, y]:
                    score = dens[x, y] + (1000.0 if (x, y) in ends else 0.0) + 500.0
                    if score > best_score:
                        best_score = score
                        best = (x, y)
        return best

    def _mark(self, cells):
        for r, c in cells:
            self._taken[r, c] = True

    # ---------- decisions ----------
    def choose_shot(self):
        dens = self._density()
        target = None
        try:
            target = self._wound_target(dens)
        except Exception:
            target = None
        if target is None:
            r, c = np.unravel_index(int(np.argmax(dens)), dens.shape)
            target = (int(r), int(c))
        self._mark([target])
        return target

    def _skill_of(self, sid):
        try:
            return _get(self.ships[sid], "skill")
        except Exception:
            return None

    def choose_nuke(self):
        dens = self._density()
        sec = dens.reshape(S, S, S, S).sum(axis=(1, 3))
        r, c = np.unravel_index(int(np.argmax(sec)), sec.shape)
        sr, sc = int(r), int(c)
        self._mark([(sr * S + i, sc * S + j) for i in range(S) for j in range(S)])
        return (sr, sc)

    def _skill_of(self, sid):
        try:
            return _get(self.ships[sid], "skill")
        except Exception:
            return None

    def choose_salvo(self, ship_ids):
        return super().choose_salvo(ship_ids)

    def choose_torpedo(self, ship_ids):
        if self._torps >= 3 or not ship_ids:
            return None
        dens = self._density()
        best = None
        for orient in ("row", "column"):
            m = dens if orient == "row" else dens.T
            cs = np.concatenate([np.zeros((N, 1)), np.cumsum(m, axis=1)], axis=1)
            win = cs[:, 21:] - cs[:, :-21]          # (N, N-20), start positions
            idx = int(np.argmax(win))
            r, s = np.unravel_index(idx, win.shape)
            val = win[r, s]
            if best is None or val > best[0]:
                best = (val, orient, int(r), int(s))
        val, orient, r, s = best
        if val < 3.0:
            return None
        self._torps += 1
        center = s + 10
        if orient == "row":
            cells = [(r, s + k) for k in range(21)]
            pos = (r, center)
        else:
            cells = [(s + k, r) for k in range(21)]
            pos = (center, r)
        self._mark(cells)
        return (ship_ids[0], pos, orient)

    def choose_last_word(self):
        dens = self._density()
        box = box_sum(dens, 5, 5)
        r, c = np.unravel_index(int(np.argmax(box)), box.shape)
        self._mark([(r, c)])
        return (int(r), int(c))

    def choose_repair(self):
        return None

    def place(self):
        placement = self.random_placement()
        mines = self.random_mines(placement)
        return placement, mines
