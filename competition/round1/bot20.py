import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


# Числовые веса. Подбирались сериями дуэлей против simple.
W = {
    "density": 1.0,   # вес плотности неизвестных клеток в окне 5x5
    "parity": 0.35,   # бонус клеткам шахматного узора (кораблю нужен зазор)
    "near_hit": 2.0,  # бонус клеткам рядом с раненым кораблём
}


def _window_sum(a, k):
    """Сумма в окне k×k вокруг каждой клетки (окно обрезается по краю поля)."""
    h, w = a.shape
    r = k // 2
    pad = np.pad(a.astype(np.float64), r, mode="constant")
    cs = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)), mode="constant")
    return cs[k:k + h, k:k + w] - cs[0:h, k:k + w] - cs[k:k + h, 0:w] + cs[0:h, 0:w]


class Bot(BaseBot):
    def _unknown(self):
        return np.asarray(self.sea) == UNKNOWN

    def _heat(self, k=5):
        """Оценка вероятности корабля: плотность неизвестных, шахматный узор, близость раны."""
        unk = self._unknown()
        dens = _window_sum(unk, k) / float(k * k)
        ii, jj = np.indices(unk.shape)
        parity = ((ii + jj) % 2 == 0).astype(np.float64)
        heat = W["density"] * dens + W["parity"] * parity * dens
        wounds = np.asarray(self.sea) == HIT
        if wounds.any():
            heat = heat + W["near_hit"] * (_window_sum(wounds, 3) > 0)
        return heat, unk

    def choose_shot(self):
        # Раненый, но не потопленный корабль добивает штатная логика базового класса.
        if self.wounds():
            return super().choose_shot()
        heat, unk = self._heat(5)
        score = np.where(unk, heat, -1e9)
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        return (int(r), int(c))
