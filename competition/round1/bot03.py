import math
import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _skill(ship):
    return str(ship["skill"] or "").lower()




class Bot(BaseBot):
    """Бот «Информация»: каждое решение максимизирует ожидаемую информацию.

    Главная модель – плотность вероятности: для каждого живого корабля противника
    перебираем все размещения его форм на ещё неизвестных клетках (с бонусом за
    размещения, накрывающие известные попадания). Разведка и ядерный удар выбирают
    сектор с наибольшей энтропией (наибольшей неопределённостью по ответу «есть/нет»),
    залпы и торпеды – окна с наибольшим ожидаемым числом попаданий.
    """

    HIT_BONUS = 25.0
    REFRESH = 5

    def __init__(self, info, seed):
        super().__init__(info, seed)
        self._state_turn = None
        self._used = set()
        self._dens_turn = None
        self._dens = None

    def _init_turn_state(self):
        if self._state_turn != self.turn:
            self._state_turn = self.turn
            self._used = set()

    def _remaining_cells(self):
        total = 0
        for sid in self.enemy_alive:
            total += int(self.ships[sid]["area"])
        return max(total, 1)

    def _density(self):
        sea = np.asarray(self.sea)
        unknown = sea == UNKNOWN
        if self._dens is not None and self.turn - self._dens_turn < self.REFRESH:
            return self._dens * unknown
        hitm = sea == HIT
        allowed = unknown | hitm
        H, W = sea.shape
        dens = np.zeros((H, W), dtype=np.float32)
        for sid in self.enemy_alive:
            seen = set()
            for form in self.ships[sid]["forms"]:
                cells = tuple(sorted((int(r), int(c)) for r, c in form))
                if cells in seen:
                    continue
                seen.add(cells)
                h = max(r for r, _ in cells) + 1
                w = max(c for _, c in cells) + 1
                if h > H or w > W:
                    continue
                nh, nw = H - h + 1, W - w + 1
                ok = np.ones((nh, nw), dtype=bool)
                hc = np.zeros((nh, nw), dtype=np.float32)
                for r, c in cells:
                    ok &= allowed[r:r + nh, c:c + nw]
                    hc += hitm[r:r + nh, c:c + nw]
                wgt = ok * (np.float32(1.0) + np.float32(self.HIT_BONUS) * hc)
                if not wgt.any():
                    continue
                for r, c in cells:
                    dens[r:r + nh, c:c + nw] += wgt
        dens = dens * unknown
        self._dens = dens
        self._dens_turn = self.turn
        return dens

    def _expected_cells(self, dens):
        tot = dens.sum()
        if tot <= 0:
            return np.zeros_like(dens)
        return dens / tot * self._remaining_cells()

    # ----- разведка -----
    def choose_sector(self):
        self._init_turn_state()
        dens = self._density()
        exp_cells = self._expected_cells(dens).reshape(10, 10, 10, 10).sum(axis=(1, 3))
        recon = np.asarray(self.recon)
        best, best_score = None, -1.0
        for i in range(10):
            for j in range(10):
                if (i, j) in self._used:
                    continue
                if recon[i, j] != -1:
                    continue
                lam = exp_cells[i, j] / 9.0
                p = 1.0 - math.exp(-lam)
                if p <= 0.0 or p >= 1.0:
                    score = 0.0
                else:
                    score = -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
                if score > best_score:
                    best, best_score = (i, j), score
        if best is None:
            # все сектора уже проверены – берём самый плотный
            flat = int(np.argmax(exp_cells))
            best = (flat // 10, flat % 10)
        self._used.add(best)
        return best

    # ----- ядерный удар -----
    def choose_nuke(self):
        self._init_turn_state()
        dens = self._density()
        exp_cells = self._expected_cells(dens).reshape(10, 10, 10, 10).sum(axis=(1, 3))
        flat = int(np.argmax(exp_cells))
        return (flat // 10, flat % 10)

    # ----- залпы -----
    def choose_salvo(self, ship_ids):
        self._init_turn_state()
        dens = self._density().copy()
        best_id, best_r, best_v = None, None, -1.0
        for sid in ship_ids:
            sk = _skill(self.ships[sid]) if sid in self.ships else ""
            if "main" in sk:
                size = 5
            elif "caliber" in sk:
                size = 3
            else:
                continue
            if self._radius_used(size):
                continue
            score = box_sum(dens, size, size)
            score = np.asarray(score, dtype=float)
            score[:2, :] = 0
            score[-2:, :] = 0
            score[:, :2] = 0
            score[:, -2:] = 0
            flat = int(np.argmax(score))
            r, c = flat // 100, flat % 100
            v = score[r, c]
            if v > best_v:
                best_id, best_r, best_v = sid, (r, c), v
        if best_id is None:
            if not ship_ids:
                return None
            sid = ship_ids[0]
            flat = int(np.argmax(dens))
            best_id, best_r = sid, (flat // 100, flat % 100)
            size = 3
        else:
            size = 5 if "main" in _skill(self.ships[best_id]) else 3
        r, c = best_r
        r = min(max(r, 2), 97)
        c = min(max(c, 2), 97)
        half = size // 2
        self._mark_used_box(r, c, half)
        return (best_id, (r, c))

    def _radius_used(self, size):
        return False

    def _mark_used_box(self, r, c, half):
        for dr in range(-half, half + 1):
            for dc in range(-half, half + 1):
                self._used.add(("cell", r + dr, c + dc))

    # ----- выстрел -----
    def choose_shot(self):
        self._init_turn_state()
        if self.wounds():
            return super().choose_shot()
        dens = self._density().copy()
        for key in self._used:
            if isinstance(key, tuple) and len(key) == 3 and key[0] == "cell":
                rr, cc = key[1], key[2]
                if 0 <= rr < 100 and 0 <= cc < 100:
                    dens[rr, cc] = 0.0
        if dens.max() <= 0:
            return best_cell(np.asarray(self.sea) == UNKNOWN)
        flat = int(np.argmax(dens + 1e-9 * self.rng.random(dens.shape)))
        return (flat // 100, flat % 100)

    # ----- торпеды -----
    def choose_torpedo(self, ship_ids):
        self._init_turn_state()
        if self.turn < 21 or not ship_ids:
            return None
        dens = self._density()
        exp_cells = self._expected_cells(dens)
        best = (-1.0, None)
        for orient in ("row", "column"):
            m = exp_cells if orient == "row" else exp_cells.T
            cs = np.concatenate([np.zeros((m.shape[0], 1)), np.cumsum(m, axis=1)], axis=1)
            win = cs[:, 21:] - cs[:, :-21]  # shape (100, 80)
            flat = int(np.argmax(win))
            r, s = flat // win.shape[1], flat % win.shape[1]
            v = win[r, s]
            if v > best[0]:
                if orient == "row":
                    best = (v, (r, s + 10), "row")
                else:
                    best = (v, (s + 10, r), "column")
        v, center, orient = best
        if v < 8.0:
            return None
        return (ship_ids[0], center, orient)
