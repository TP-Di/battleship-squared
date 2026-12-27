import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum

# Идея бота: обезоружить противника. Плотность вероятности строится по ещё живым
# кораблям противника, а корабли с калибром и авианосцы получают больший вес,
# поэтому залпы и разведка идут туда, где сидят его главные орудия.
W_CALIBER = {"main_caliber": 4.0, "caliber": 2.5, "aviation": 3.0}


def _skill(info):
    try:
        return info["skill"] if isinstance(info, dict) else info.skill
    except Exception:
        return None


class Bot(BaseBot):
    _cache = None
    _cache_key = None
    _cache_turn = -100

    def _weight(self, ship_id):
        sk = _skill(self.ships[ship_id])
        if sk is None:
            return 1.0
        return W_CALIBER.get(str(sk), 1.0)

    def _density(self):
        """Плотность: сколько раз клетка попадает в места ещё живых кораблей противника.

        Пересчитывается раз в несколько ходов (или когда меняется состав живых), чтобы
        уложиться в лимит времени; между пересчётами маска известных клеток обновляется.
        """
        key = frozenset(self.enemy_alive)
        if (
            self._cache is not None
            and self._cache_key == key
            and self.turn - self._cache_turn < 6
        ):
            return self._cache
        dens = self._compute_density()
        self._cache, self._cache_key, self._cache_turn = dens, key, self.turn
        return dens

    def _compute_density(self):
        dens = np.zeros((100, 100), dtype=float)
        for sid in self.enemy_alive:
            w = self._weight(sid)
            info = self.ships[sid]
            forms = info["forms"] if isinstance(info, dict) else info.forms
            for form in forms:
                f = np.asarray(self.fits(form), dtype=float) * w
                # каждая клетка формы получает вес placement'а, а не только якорь
                for r, c in form:
                    dens[r : r + f.shape[0], c : c + f.shape[1]] += f
        return dens

    def _unknown_density(self):
        dens = self._density()
        dens[self.sea != UNKNOWN] = 0.0
        return dens

    def choose_shot(self):
        if self.wounds():
            return super().choose_shot()
        dens = self._unknown_density()
        if dens.max() <= 0:
            return super().choose_shot()
        return best_cell(dens)

    def choose_sector(self):
        dens = self._unknown_density()
        sec = self.sector_sum(dens)
        return tuple(int(x) for x in np.unravel_index(int(np.argmax(sec)), sec.shape))

    def choose_nuke(self):
        dens = self._unknown_density()
        sec = self.sector_sum(dens)
        return tuple(int(x) for x in np.unravel_index(int(np.argmax(sec)), sec.shape))

    def choose_repair(self):
        return super().choose_repair()

    def choose_torpedo(self, ship_ids):
        return super().choose_torpedo(ship_ids)

    def place(self):
        placement = self.random_placement()
        return placement, self.random_mines(placement)
