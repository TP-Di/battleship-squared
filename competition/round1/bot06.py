import numpy as np

from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

N = 100
HUNT_K = 6          # охотимся за шестью самыми большими живыми кораблями противника
TORP_LIMIT = 3
USE_HIT_DENSITY = False
HIT_SHIPS = 3       # для добивания раненых берём три самых больших живых корабля (быстрее)
REFRESH = 6         # плотность пересчитывается при каждом новом попадании или раз в 4 хода


def _box(m, k):
    """Сумма в окне k×k вокруг каждой клетки (окно обрезается по краю поля)."""
    p = k // 2
    pad = np.pad(m, p)
    out = np.zeros_like(m, dtype=float)
    for di in range(k):
        for dj in range(k):
            out += pad[di:di + N, dj:dj + N]
    return out


class Bot(BaseBot):
    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._tkey = None
        self._targeted = np.zeros((N, N), dtype=bool)
        self._sector_used = []
        self._dens = None
        self._dturn = -100
        self._dknown = -1
        self._torps = 0
        self._hd_key = None
        self._hd = None
        self._sea_turn = None
        self._sea_arr = None
        self._rec_arr = None

    # ------------------------------------------------------------------
    # служебное
    # ------------------------------------------------------------------
    def _sync_turn(self):
        if self._tkey != self.turn:
            self._tkey = self.turn
            self._targeted = np.zeros((N, N), dtype=bool)  # уже выбрано в этом ходу
            self._sector_used = []

    def _attr(self, sid, key):
        s = self.ships[sid]
        if isinstance(s, dict):
            return s[key]
        return s.area if key == "area" else s.forms

    def _hunt_ids(self):
        alive = sorted(self.enemy_alive, key=lambda i: -self._attr(i, "area"))
        return alive[:HUNT_K]

    def _valid(self):
        """Клетки, где может стоять живой корабль противника."""
        valid = self._sea_np() == UNKNOWN
        rec = self._rec_np()
        # сектор, где разведка сказала «нет», пуст
        dead = np.kron((rec == 0).astype(np.uint8), np.ones((10, 10), dtype=np.uint8)).astype(bool)
        return valid & ~dead

    def _density(self):
        """Число размещений крупных живых кораблей, покрывающих клетку."""
        self._sync_turn()
        sea = self._sea_np()
        known = int(np.count_nonzero((sea == HIT) | (sea == SUNK)))
        if self._dens is not None and (self.turn - self._dturn < REFRESH and known == self._dknown):
            return self._dens
        self._dturn = self.turn
        self._dknown = known
        valid = self._valid()
        dens = np.zeros((N, N), dtype=float)
        for sid in self._hunt_ids():
            for form in self._attr(sid, "forms"):
                cells = np.asarray(form, dtype=int).reshape(-1, 2)
                h = int(cells[:, 0].max()) + 1
                w = int(cells[:, 1].max()) + 1
                H, W = N - h + 1, N - w + 1
                if H <= 0 or W <= 0:
                    continue
                ok = np.ones((H, W), dtype=bool)
                for i, j in cells:
                    ok &= valid[i:i + H, j:j + W]
                if not ok.any():
                    continue
                okf = ok.astype(float)
                for i, j in cells:
                    dens[i:i + H, j:j + W] += okf
        self._dens = dens
        return dens

    def _sea_np(self):
        if self._sea_turn != self.turn:
            self._sea_turn = self.turn
            self._sea_arr = np.asarray(self.sea)
            self._rec_arr = np.asarray(self.recon)
        return self._sea_arr

    def _rec_np(self):
        self._sea_np()
        return self._rec_arr

    def _hit_density(self):
        """Размещения живых кораблей, накрывающие хотя бы одну раненую клетку."""
        S = self._sea_np()
        hit = S == HIT
        if not hit.any():
            return None
        key = (self.turn // REFRESH, int(np.count_nonzero(hit)))
        if self._hd_key == key:
            return self._hd
        self._hd_key = key
        valid = ((S == UNKNOWN) | hit) & ~self._dead_mask()
        dens = np.zeros((N, N), dtype=float)
        for sid in self._hunt_ids()[:HIT_SHIPS]:
            for form in self._attr(sid, "forms"):
                cells = np.asarray(form, dtype=int).reshape(-1, 2)
                h = int(cells[:, 0].max()) + 1
                w = int(cells[:, 1].max()) + 1
                H, W = N - h + 1, N - w + 1
                if H <= 0 or W <= 0:
                    continue
                ok = np.ones((H, W), dtype=bool)
                touch = np.zeros((H, W), dtype=bool)
                for i, j in cells:
                    ok &= valid[i:i + H, j:j + W]
                    touch |= hit[i:i + H, j:j + W]
                ok &= touch
                if not ok.any():
                    continue
                okf = ok.astype(float)
                for i, j in cells:
                    dens[i:i + H, j:j + W] += okf
        self._hd = dens
        return dens

    def _dead_mask(self):
        rec = self._rec_np()
        return np.kron((rec == 0).astype(np.uint8), np.ones((10, 10), dtype=np.uint8)).astype(bool)

    def _free(self):
        """Клетки, по которым ещё можно стрелять в этом ходу."""
        self._sync_turn()
        return (self._sea_np() == UNKNOWN) & ~self._targeted

    def _score(self):
        s = self._density() * self._free()
        return s + self.rng.random((N, N)) * 1e-6

    def _pick(self, score):
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        return int(r), int(c)

    def _mark(self, r, c, radius=0):
        self._sync_turn()
        r0, r1 = max(0, r - radius), min(N, r + radius + 1)
        c0, c1 = max(0, c - radius), min(N, c + radius + 1)
        self._targeted[r0:r1, c0:c1] = True

    def _sector_scores(self):
        dens = self._density() * self._free()
        return dens.reshape(10, 10, 10, 10).sum(axis=(1, 3))

    # ------------------------------------------------------------------
    # выстрелы
    # ------------------------------------------------------------------
    def choose_shot(self):
        self._sync_turn()
        if self.wounds():
            hd = self._hit_density() if USE_HIT_DENSITY else None
            if hd is not None:
                score = hd * self._free()
                if score.max() > 1e-3:
                    r, c = self._pick(score + self.rng.random((N, N)) * 1e-6)
                    self._mark(r, c)
                    return (r, c)
            cell = super().choose_shot()     # запасной вариант – как в заготовке
            self._mark(int(cell[0]), int(cell[1]))
            return cell
        score = self._score()
        if score.max() <= 1e-3:              # охота ничего не знает – просто свободная клетка
            free = self._free()
            if not free.any():
                return (0, 0)
            score = np.where(free, self.rng.random((N, N)), -1.0)
        r, c = self._pick(score)
        self._mark(r, c)
        return (r, c)

    def choose_sector(self):
        self._sync_turn()
        sec = self._sector_scores()
        rec = self._rec_np()
        bonus = np.where(rec == -1, 1.0, 0.3)   # непроверенные сектора разведываем в первую очередь
        sec = sec * bonus + self.rng.random((10, 10)) * 1e-6
        for u in self._sector_used:
            sec[u] = -1.0
        r, c = self._pick(sec)
        self._sector_used.append((r, c))
        return (r, c)

    def choose_nuke(self):
        sec = self._sector_scores() + self.rng.random((10, 10)) * 1e-6
        return self._pick(sec)

    def choose_salvo(self, ship_ids):
        window = _box(self._density() * self._free(), 5) + self.rng.random((N, N)) * 1e-6
        r, c = self._pick(window)
        self._mark(r, c, radius=2)
        return (ship_ids[0], (r, c))

    def choose_torpedo(self, ship_ids):
        self._sync_turn()
        if not ship_ids or self.turn < 21:
            return None
        if self._torps >= TORP_LIMIT:
            return None
        if (self.turn - 21) % 40 != 0:
            return None
        D = self._density() * self._free()
        C = np.concatenate([np.zeros((N, 1)), np.cumsum(D, axis=1)], axis=1)
        rows = C[:, 21:] - C[:, :-21]          # горизонтальные линии 21 клетка: (N, 80)
        Ct = np.concatenate([np.zeros((N, 1)), np.cumsum(D.T, axis=1)], axis=1)
        cols = Ct[:, 21:] - Ct[:, :-21]        # вертикальные линии (80 × N)
        rr, rs = np.unravel_index(int(np.argmax(rows)), rows.shape)
        cr, cs = np.unravel_index(int(np.argmax(cols)), cols.shape)
        if rows[rr, rs] >= cols[cr, cs]:
            center = (int(rr), int(rs) + 10)
            direction = "row"
            cells = [(center[0], center[1] - 10 + k) for k in range(21)]
        else:
            center = (int(cs) + 10, int(cr))
            direction = "column"
            cells = [(center[0] - 10 + k, center[1]) for k in range(21)]
        for r, c in cells:
            self._targeted[r, c] = True
        self._torps += 1
        return (ship_ids[0], center, direction)

    def choose_last_word(self):
        window = _box(self._density() * self._free(), 5) + self.rng.random((N, N)) * 1e-6
        r, c = self._pick(window)
        self._mark(r, c, radius=2)
        return (r, c)

    # ------------------------------------------------------------------
    # расстановка
    # ------------------------------------------------------------------
    def place(self):
        placement = self.random_placement()
        mines = self.random_mines(placement)
        return placement, mines
