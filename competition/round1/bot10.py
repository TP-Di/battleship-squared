import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _area(ship):
    try:
        return ship['area']
    except (TypeError, KeyError):
        return ship.area


def _forms(ship):
    try:
        return ship['forms']
    except (TypeError, KeyError):
        return ship.forms


def _skill(ship):
    try:
        return ship['skill']
    except (TypeError, KeyError):
        return ship.skill


class Bot(BaseBot):
    """Бот «Темп»: вероятностная карта по живым кораблям противника.

    Каждый ход считаем, сколько ожидаемо клеток можно выбить в каждой точке
    (сумма по всем допустимым размещениям живых кораблей). Все решения –
    выстрел, залп, ядерный удар, торпеда, разведка – берут максимум этой
    карты в своей геометрии. Раненые клетки получают приоритет добивания.
    """

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._prob = None
        self._prob_key = None
        self._prob_turn = -100
        self._torps = 0
        self._anchors = []
        self._linked_key = None
        self._linked_turn = -100
        self._linked = None

    # ---- вероятностная карта ------------------------------------------
    def _probability(self):
        sea = np.asarray(self.sea)
        alive = tuple(sorted(self.enemy_alive))
        key = alive
        mask = (sea == UNKNOWN).astype(float)
        if self._prob is not None and (key == self._prob_key or self.turn - self._prob_turn < 12):
            return self._prob * mask
        prob = np.zeros((100, 100))
        self._anchors = []
        for sid in alive:
            ship = self.ships[sid]
            area = float(_area(ship))
            acc = np.zeros((100, 100))
            for form in _forms(ship):
                anchors = np.asarray(self.fits(form), dtype=float)
                h, w = anchors.shape
                self._anchors.append((form, anchors))
                for dr, dc in form:
                    acc[dr:dr + h, dc:dc + w] += anchors
            acc *= mask
            s = acc.sum()
            if s > 0:
                prob += acc / s * area
        prob = np.clip(prob, 0.0, 1.0)
        self._prob = prob
        self._prob_key = key
        self._prob_turn = self.turn
        return prob * mask

    def _linked_map(self):
        """Размещения живых кораблей, накрывающие хотя бы одну раненую клетку."""
        sea = np.asarray(self.sea)
        hit = (sea == HIT)
        acc = np.zeros((100, 100))
        if not hit.any() or not self._anchors:
            return acc
        key = (int(np.count_nonzero(hit)), id(self._anchors))
        if self._linked is not None and (key == self._linked_key or self.turn - self._linked_turn < 3):
            return self._linked
        self._linked_key = key
        self._linked_turn = self.turn
        mask = (sea == UNKNOWN).astype(float)
        for form, anchors in self._anchors:
            h, w = anchors.shape
            touch = np.zeros((h, w), dtype=bool)
            for dr, dc in form:
                touch |= hit[dr:dr + h, dc:dc + w]
            if not touch.any():
                continue
            sub = anchors * touch
            for dr, dc in form:
                acc[dr:dr + h, dc:dc + w] += sub
        acc *= mask
        m = acc.max()
        self._linked = acc / m if m > 0 else acc
        return self._linked

    def _hunt_bonus(self):
        """Бонус соседним неизвестным клеткам раненых кораблей (лини́я важнее)."""
        sea = np.asarray(self.sea)
        hit = (sea == HIT)
        bonus = np.zeros((100, 100))
        if not hit.any():
            return bonus
        nb = np.zeros((100, 100), dtype=bool)
        nb[1:, :] |= hit[:-1, :]
        nb[:-1, :] |= hit[1:, :]
        nb[:, 1:] |= hit[:, :-1]
        nb[:, :-1] |= hit[:, 1:]
        bonus[nb] += 1.0
        # продолжение линии из двух попаданий
        v = np.zeros((100, 100), dtype=bool)
        v[2:, :] |= hit[1:-1, :] & hit[:-2, :]
        v[:-2, :] |= hit[1:-1, :] & hit[2:, :]
        h = np.zeros((100, 100), dtype=bool)
        h[:, 2:] |= hit[:, 1:-1] & hit[:, :-2]
        h[:, :-2] |= hit[:, 1:-1] & hit[:, 2:]
        bonus[v | h] += 2.0
        return bonus

    def _score(self):
        sea = np.asarray(self.sea)
        mask = (sea == UNKNOWN).astype(float)
        return self._probability() + self._hunt_bonus() * mask * 2.0 + self._linked_map() * 3.0

    def _fallback_cell(self):
        sea = np.asarray(self.sea)
        cells = np.argwhere(sea == UNKNOWN)
        r, c = cells[self.rng.integers(len(cells))]
        return (int(r), int(c))

    # ---- решения --------------------------------------------------------
    def choose_shot(self):
        try:
            score = self._score()
            if score.max() <= 0:
                return self._fallback_cell()
            r, c = np.unravel_index(int(np.argmax(score)), score.shape)
            return (int(r), int(c))
        except Exception:
            return self._fallback_cell()

    def choose_sector(self):
        try:
            prob = self._probability()
            sec = prob.reshape(10, 10, 10, 10).sum(axis=(1, 3))
            recon = np.asarray(self.recon)
            weight = np.where(recon == -1, 1.0, np.where(recon == 1, 0.6, 0.25))
            score = sec * weight
            r, c = np.unravel_index(int(np.argmax(score)), score.shape)
            return (int(r), int(c))
        except Exception:
            return (int(self.rng.integers(10)), int(self.rng.integers(10)))

    def choose_nuke(self):
        try:
            prob = self._probability()
            sec = prob.reshape(10, 10, 10, 10).sum(axis=(1, 3))
            r, c = np.unravel_index(int(np.argmax(sec)), sec.shape)
            return (int(r), int(c))
        except Exception:
            return (int(self.rng.integers(10)), int(self.rng.integers(10)))

    def choose_salvo(self, ship_ids):
        try:
            score = self._score()
            best = None
            for sid in ship_ids:
                skill = str(_skill(self.ships[sid]))
                k = 5 if 'main' in skill else 3
                w = box_sum(score, k, k)
                r, c = np.unravel_index(int(np.argmax(w)), w.shape)
                val = w[r, c]
                if best is None or val > best[0]:
                    best = (val, sid, (int(r), int(c)))
            return (best[1], best[2])
        except Exception:
            return (ship_ids[0], (int(self.rng.integers(100)), int(self.rng.integers(100))))

    def choose_torpedo(self, ship_ids):
        if self.turn < 21 or self._torps >= 3 or not ship_ids:
            return None
        try:
            prob = self._probability()
            cs_h = np.cumsum(np.pad(prob, ((0, 0), (1, 0))), axis=1)
            H = cs_h[:, 21:101] - cs_h[:, 0:80]          # центры c = 10..89
            cs_v = np.cumsum(np.pad(prob, ((1, 0), (0, 0))), axis=0)
            V = cs_v[21:101, :] - cs_v[0:80, :]          # центры r = 10..89
            bh = np.unravel_index(int(np.argmax(H)), H.shape)
            bv = np.unravel_index(int(np.argmax(V)), V.shape)
            vh, vv = H[bh], V[bv]
            if max(vh, vv) < 4.0:
                return None
            self._torps += 1
            if vh >= vv:
                r, c = int(bh[0]), int(bh[1]) + 10
                return (ship_ids[0], (r, c), "row")
            r, c = int(bv[0]) + 10, int(bv[1])
            return (ship_ids[0], (r, c), "column")
        except Exception:
            return None
