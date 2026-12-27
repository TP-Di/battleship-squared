import numpy as np
from seabattle.botkit import BaseBot, UNKNOWN, WATER, HIT, SUNK, best_cell, box_sum


def _line_sums(mask, length, orient):
    """Sum of mask over every line of `length` cells, indexed by (row, start)
    for 'row' or (start, column) for 'column'."""
    if orient == "row":
        cs = np.cumsum(np.pad(mask, ((0, 0), (1, 0))), axis=1)
        return cs[:, length:] - cs[:, :-length]
    cs = np.cumsum(np.pad(mask, ((1, 0), (0, 0))), axis=0)
    return cs[length:, :] - cs[:-length, :]


class Bot(BaseBot):
    """Тяжёлое оружие: ядерные удары по секторам с максимальной
    неизвестной площадью, залпы калибра по плотным окнам,
    торпеды по линиям из 21 клетки с максимумом неизвестных клеток,
    последнее слово по самому плотному окну 5x5."""

    def _unknown(self):
        return (self.sea == UNKNOWN).astype(float)

    def _sector_scores(self):
        u = self._unknown()
        # неизвестные клетки по секторам 10x10
        return u.reshape(10, 10, 10, 10).sum(axis=(1, 3))

    def choose_sector(self):
        scores = self._sector_scores()
        # разведка: сектор, по которому ещё не известно, и где много неизвестного
        rec = np.asarray(self.recon)
        scores = np.where(rec == -1, scores, -1.0)
        if scores.max() < 0:
            scores = self._sector_scores()
        i, j = np.unravel_index(int(np.argmax(scores)), scores.shape)
        return int(i), int(j)

    def choose_nuke(self):
        # ядерный удар стирает сектор целиком: приоритет – сектора с известным
        # кораблём (разведка), с ранеными и с большим числом неизвестных клеток
        scores = self._sector_scores()
        rec = np.asarray(self.recon)
        score = scores + 40.0 * (rec == 1)
        for w in self.wounds():
            for (r, c) in w:
                score[r // 10, c // 10] += 15.0
        score = np.where(scores == 0, -1e9, score)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        return int(i), int(j)

    def choose_torpedo(self, ship_ids):
        if self.turn < 21:
            return None
        u = self._unknown()
        bestv, best = 0, None
        for orient in ("row", "column"):
            sums = _line_sums(u, 21, orient)
            idx = int(np.argmax(sums))
            v = sums.flat[idx]
            if v > bestv:
                k, s = np.unravel_index(idx, sums.shape)
                if orient == "row":
                    center = (int(k), int(s) + 10)
                else:
                    center = (int(k) + 10, int(s))
                bestv, best = v, (center, orient)
        if best is None or bestv < 8 or not ship_ids:
            return None
        center, orient = best
        return ship_ids[0], center, orient

    def choose_last_word(self):
        u = self._unknown()
        score = box_sum(u, 5, 5)
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        return int(r), int(c)

