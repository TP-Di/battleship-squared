"""Партия человека с ботом.

    python -m seabattle.cli play

Человек ведёт игру на бумаге. Программа знает только то, что он объявил:
его флот заменяет `PaperFleet`, которая задаёт вопросы и проверяет ответы.
Партия хранится как журнал решений обеих сторон; продолжение и отмена – это
повторное проигрывание журнала.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import itertools
import json
import os
import re
import secrets
import sys
import zlib
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .board import (
    COLUMN, ROW, Answer, Board, RuleError, SunkShip, check_repair_count, format_cell,
    format_sector, neighbours, parse_cell, parse_sector, sector_of,
)
from .bot import Bot, EnemyModel, load_strategy, place_fleet
from .fleet import Config, Fleet, load_config, load_fleet, normalize
from .rules import (
    Event, Game, GameOver, PublicRecord, ReconAnswered, Repaired, Shot, ShotAnswered,
    ShotFired, TurnStarted,
)

SAVE_FORMAT = 2
DEFAULT_SAVE = "seabattle_save.json"
KIND_NAMES = {
    "normal": "обычный выстрел", "caliber": "залп", "main_caliber": "залп главным калибром",
    "nuke": "ядерный удар", "torpedo": "торпеда", "last_word": "последнее слово брандера",
}
SKILL_NAMES = {"recon": "разведка", "nuke": "удар", "salvo": "залп", "torpedo": "торпеда"}
AXES = {"стр": ROW, "строка": ROW, "стл": COLUMN, "столбец": COLUMN}
AXIS_NAMES = {ROW: "по строке", COLUMN: "по столбцу"}

HELP = """
Ответ на выстрел бота – слова через пробел:
  мимо            попаданий нет
  47-13 47-14     поражённые клетки (только новые)
  47-13..49-16    все клетки прямоугольника между двумя углами
  п10             потоплен корабль № 10; контур программа выведет сама
  п10:47-13       то же с указанием любой клетки контура, если программа попросит
  р               рикошет: сработала броня
  м               мина: выстрел накрыл мину, пока жив «Амур»
  +47-13          ремонт «Вестала»: снять попадание (до трёх клеток, раз за партию)
Пример: 47-13 47-14 п16 м
Ответ на разведку: есть / нет.
Свои выстрелы: 47-13. В залпе можно указать корабль: 25 47-13.
Умения: разведка, залп, удар, торпеда. Готовое применяют в начале своего хода по
желанию, хватает первых букв; Enter – сразу обычный выстрел. Перезарядка идёт с
применения.
Торпеда: 47-13 стр (по строке) или 47-13 стл (по столбцу); Enter – отложить
до следующего хода.

Команды в любой момент:
  счёт     потопленная площадь и живые корабли
  отмена   вернуться к последнему своему ответу боту и дать его заново
  помощь   эта справка
  выход    прервать партию; она сохраняется после каждого ввода
"""


class Quit(Exception):
    """Игрок прервал партию."""


class Undo(Exception):
    """Игрок отменил последний ответ."""


class SaveError(ValueError):
    """Файл сохранения непригоден."""


# --- журнал партии ---------------------------------------------------------

def _fleet_mark(fleet: Fleet) -> str:
    text = json.dumps([(s.id, s.shape, s.skill) for s in fleet.ships])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _pack_board(board: Board) -> str:
    """Расстановка бота в сжатом виде, чтобы не прочитать её случайно."""
    raw = json.dumps({"ships": board.placement, "mines": sorted(board.mines)})
    return base64.b64encode(zlib.compress(raw.encode())).decode()


def _unpack_board(text: str, fleet: Fleet, cfg: Config) -> Board:
    raw = json.loads(zlib.decompress(base64.b64decode(text)))
    return Board(fleet, cfg, {int(k): v for k, v in raw["ships"].items()}, raw["mines"])


class Session:
    """Журнал решений, ввод и вывод."""

    def __init__(self, path: Path, data: dict, read: Callable[[str], str],
                 write: Callable[[str], None]) -> None:
        self.path, self.data = path, data
        self._read, self._write = read, write
        self._position = 0
        self._greet = bool(data["log"])  # при продолжении напомнить положение
        self.score: Callable[[], str] = lambda: ""

    @property
    def log(self) -> list:
        return self.data["log"]

    @property
    def replaying(self) -> bool:
        return self._position < len(self.log)

    def rewind(self) -> None:
        self._position = 0

    def say(self, text: str) -> None:
        if not self.replaying:
            self._write(text)

    def _go_live(self) -> None:
        if self._greet:
            self._greet = False
            self._write(self.score())

    def _next(self, who: str, kind: str):
        entry = self.log[self._position]
        if entry[0] != who or entry[1] != kind:
            raise SaveError("журнал партии не соответствует правилам")
        self._position += 1
        return entry[2]

    def _record(self, who: str, kind: str, value) -> None:
        self.log.append([who, kind, value])
        self._position += 1
        self.save()

    def save(self) -> None:
        """Записывает файл целиком и только потом заменяет прежний."""
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self.path)

    def bot(self, kind: str, decide: Callable):
        if self.replaying:
            return self._next("bot", kind)
        self._go_live()
        value = decide()
        self._record("bot", kind, value)
        return value

    def human(self, kind: str, prompt: str, parse: Callable):
        """Спрашивает, пока ввод не пройдёт проверку. В журнал идёт сам текст."""
        if self.replaying:
            return parse(self._next("human", kind))
        self._go_live()
        while True:
            try:
                text = self._read(prompt + " ").strip().lower().replace("ё", "е")
            except EOFError:
                raise Quit from None
            if text in ("выход", "quit", "exit"):
                raise Quit
            if text in ("отмена", "undo"):
                raise Undo
            if text in ("помощь", "help", "?"):
                self._write(HELP)
                continue
            if text in ("счет", "score"):
                self._write(self.score())
                continue
            try:
                value = parse(text)
            except RuleError as error:
                self._write(f"  Не принято: {error}")
                continue
            self._record("human", kind, text)
            return value

    def undo(self) -> str | None:
        """Обрезает журнал перед последним ответом человека боту."""
        for i in range(len(self.log) - 1, -1, -1):
            who, kind, value = self.log[i]
            if who == "human" and kind in ("recon_answer", "shot_answer"):
                del self.log[i:]
                self.save()
                return value
        return None


# --- бот -------------------------------------------------------------------

class LoggedBot:
    """Бот, решения которого пишутся в журнал и берутся из него при повторе."""

    def __init__(self, bot: Bot, session: Session) -> None:
        self._bot, self._session = bot, session

    def observe(self, event: Event) -> None:
        self._bot.observe(event)

    def choose_skill(self, ready):
        return self._session.bot("skill", lambda: self._bot.choose_skill(ready))

    def choose_sector(self):
        return self._session.bot("sector", self._bot.choose_sector)

    def choose_nuke(self):
        return self._session.bot("nuke", self._bot.choose_nuke)

    def choose_salvo(self, ship_ids):
        return tuple(self._session.bot("salvo", lambda: self._bot.choose_salvo(ship_ids)))

    def choose_shot(self):
        return self._session.bot("shot", self._bot.choose_shot)

    def choose_torpedo(self, ship_ids):
        return self._session.bot("torpedo", lambda: self._bot.choose_torpedo(ship_ids))

    def choose_last_word(self):
        return self._session.bot("last_word", self._bot.choose_last_word)

    def choose_repair(self):
        return self._session.bot("repair", self._bot.choose_repair)


# --- человек: решения ------------------------------------------------------

class HumanPlayer:
    """Спрашивает ходы у человека и сообщает ему объявления бота."""

    def __init__(self, session: Session, fleet: Fleet, cfg: Config, side: int) -> None:
        self._session, self._fleet, self._cfg, self._side = session, fleet, cfg, side
        self.pending_repair: tuple[int, ...] | None = None
        self._shot_lost = False

    def _cells(self, cells) -> str:
        return " ".join(format_cell(x, self._cfg) for x in cells)

    def observe(self, event: Event) -> None:
        say, mine = self._session.say, getattr(event, "side", None) == self._side
        if isinstance(event, TurnStarted):
            who = "ВАШ ХОД" if mine else "ХОД БОТА"
            say(f"\n=== Ход {event.ply} из {self._cfg.max_plies}. {who} № {event.own_turn} ===")
            if mine:
                self._shot_lost = event.shot_lost
            if event.shot_lost:
                say("Обычный выстрел в этом ходу потерян: прежде была накрыта мина.")
        elif isinstance(event, ReconAnswered) and mine:
            answer = "ЕСТЬ" if event.found else "НЕТ"
            say(f"  Сектор {format_sector(event.sector, self._cfg)}: {answer}")
        elif isinstance(event, ShotAnswered):
            if mine:
                say("  Ответ: " + self._describe(event.answer))
            else:
                for ship in event.answer.sunk:
                    name = self._fleet.by_id[ship.ship_id].name
                    say(f"  Записано: потоплен ваш корабль «{name}», контур {self._cells(ship.cells)}")
        elif isinstance(event, Repaired):
            who = "Ваш ремонт записан" if mine else "Бот провёл ремонт, снова целы клетки"
            say(f"  {who}: {self._cells(event.cells)}")
        elif isinstance(event, GameOver):
            say(self._outcome(event))

    def _describe(self, answer: Answer) -> str:
        parts = [f"попадание {self._cells(answer.hits)}" if answer.hits else "мимо"]
        for ship in answer.sunk:
            info = self._fleet.by_id[ship.ship_id]
            parts.append(f"ПОТОПЛЕН «{info.name}» (№ {info.id}, {info.area} кл.), "
                         f"контур {self._cells(ship.cells)}")
        if answer.ricochet:
            parts.append("РИКОШЕТ")
        if answer.mine:
            parts.append("МИНА: в следующем ходу обычного выстрела нет")
        return "; ".join(parts)

    def _outcome(self, over: GameOver) -> str:
        me, bot = self._side, 1 - self._side
        title = {me: "ВЫ ПОБЕДИЛИ", bot: "ПОБЕДИЛ БОТ", None: "НИЧЬЯ"}[over.winner]
        reason = ("достигнут порог потопленной площади" if over.reason == "area"
                  else "исчерпан предел ходов")
        return (f"\n*** {title}: {reason}, ходов {over.plies}. ***\n"
                f"Вы потопили {over.sunk_area[me]} кл., поразили {over.hit_count[me]}. "
                f"Бот потопил {over.sunk_area[bot]} кл., поразил {over.hit_count[bot]}.")

    def _cell(self, text: str) -> int:
        return parse_cell(text, self._cfg)

    def choose_skill(self, ready: tuple[str, ...]) -> str | None:
        def parse(text: str) -> str | None:
            if text in ("", "нет", "-"):
                return None
            found = [s for s in ready if SKILL_NAMES[s].startswith(text)]
            if len(found) != 1:
                raise RuleError("сейчас готовы: " + ", ".join(SKILL_NAMES[s] for s in ready))
            return found[0]

        skip = "закончить ход" if self._shot_lost else "обычный выстрел"
        return self._session.human(
            "skill", f"Готовы умения: {', '.join(SKILL_NAMES[s] for s in ready)}. "
            f"Какое применить? Enter – {skip}:", parse)

    def choose_sector(self) -> int:
        return self._session.human(
            "sector", "Разведка, сектор (например 4-1):", lambda t: parse_sector(t, self._cfg))

    def choose_nuke(self) -> int:
        return self._session.human(
            "nuke", "Ядерный удар, сектор (например 4-1):", lambda t: parse_sector(t, self._cfg))

    def choose_shot(self) -> int:
        return self._session.human("shot", "Обычный выстрел, клетка:", self._cell)

    def choose_last_word(self) -> int:
        size = self._cfg.last_word_size
        return self._session.human(
            "last_word", f"Ваш брандер потоплен. Ответный выстрел {size}×{size}, центр:", self._cell)

    def _name(self, ship_id: int) -> str:
        return f"№ {ship_id} «{self._fleet.by_id[ship_id].name}»"

    def choose_salvo(self, ship_ids: tuple[int, ...]) -> tuple[int, int]:
        def parse(text: str) -> tuple[int, int]:
            words = text.split()
            ship_id = ship_ids[0]
            if len(words) == 2:
                ship_id = self._ship(words.pop(0), ship_ids)
            if len(words) != 1:
                raise RuleError("нужна одна клетка, например 47-13 или 25 47-13")
            return ship_id, self._cell(words[0])

        size = (self._cfg.main_caliber_size
                if self._fleet.by_id[ship_ids[0]].skill == "main_caliber"
                else self._cfg.caliber_size)
        rest = ", ".join(str(x) for x in ship_ids[1:])
        return self._session.human(
            "salvo", f"Залп, стреляет {self._name(ship_ids[0])}, {size}×{size}"
            + (f" (ещё ждут: {rest})" if rest else "") + ", центр:", parse)

    @staticmethod
    def _ship(word: str, allowed: Sequence[int]) -> int:
        if not word.isdecimal() or int(word) not in allowed:
            raise RuleError("номер корабля должен быть из списка: "
                            + ", ".join(str(x) for x in allowed))
        return int(word)

    def choose_torpedo(self, ship_ids: tuple[int, ...]) -> tuple[int, int, str] | None:
        def parse(text: str) -> tuple[int, int, str] | None:
            if text in ("", "нет", "-"):
                return None
            words = text.split()
            ship_id = ship_ids[0]
            if len(words) == 3:
                ship_id = self._ship(words.pop(0), ship_ids)
            if len(words) != 2 or words[1] not in AXES:
                raise RuleError("нужны клетка и направление: 47-13 стр или 47-13 стл")
            return ship_id, self._cell(words[0]), AXES[words[1]]

        ready = ", ".join(self._name(x) for x in ship_ids)
        return self._session.human("torpedo", f"Торпеда ({ready}); Enter – отложить до следующего хода:", parse)

    def choose_repair(self) -> tuple[int, ...] | None:
        cells, self.pending_repair = self.pending_repair, None
        return cells


# --- человек: ответы за бумажный флот --------------------------------------

class PaperFleet:
    """Флот человека. Проверяет, что ответы не противоречат прежним."""

    def __init__(self, session: Session, fleet: Fleet, cfg: Config,
                 model: EnemyModel, player: HumanPlayer) -> None:
        self._session, self._fleet, self._cfg = session, fleet, cfg
        self._model, self._player = model, player
        self.record: PublicRecord  # назначается после создания партии
        self.shot: Shot            # последний объявленный выстрел бота
        self._covered: set[int] = set()
        self._ricochets = 0
        self._mines = 0

    def _name(self, cell: int) -> str:
        return format_cell(cell, self._cfg)

    # --- разведка ---

    def answer_recon(self, sector: int) -> bool:
        def parse(text: str) -> bool:
            if text not in ("есть", "нет", "да", "е", "н"):
                raise RuleError("ответьте «есть» или «нет»")
            found = text in ("есть", "да", "е")
            self._check_recon(sector, found)
            return found

        return self._session.human(
            "recon_answer",
            f"Бот ведёт разведку: сектор {format_sector(sector, self._cfg)}. Есть корабли? (есть/нет)",
            parse)

    def _check_recon(self, sector: int, found: bool) -> None:
        model = copy.deepcopy(self._model)
        if found:
            cells = model._sector_cells(sector)
            if (model.water[cells] | model.stealth_only[cells]).all():
                raise RuleError("по прежним ответам этот сектор пуст")
        else:
            model.recon(sector, False)
            self._check_groups(model, "в секторе есть раненый корабль, ответ «нет» невозможен")

    def _check_groups(self, model: EnemyModel, message: str) -> None:
        if not all(model.explainable(group) for group in model.components()):
            raise RuleError(message)

    # --- выстрел ---

    def answer_shot(self, zone: Sequence[int]) -> Answer:
        answer, repair = self._session.human(
            "shot_answer", f"Бот: {self._announce(self.shot)}. Ваш ответ:",
            lambda text: self._parse_answer(text, zone))
        self._covered.update(zone)
        self._ricochets += answer.ricochet
        self._mines += answer.mine
        self._player.pending_repair = repair
        return answer

    def _announce(self, shot: Shot) -> str:
        if shot.kind == "nuke":
            sector = format_sector(sector_of(shot.center, self._cfg), self._cfg)
            return (f"{KIND_NAMES[shot.kind]}, сектор {sector}, зона от {self._name(shot.zone[0])} "
                    f"до {self._name(shot.zone[-1])}")
        text = f"{KIND_NAMES[shot.kind]} {self._name(shot.center)}"
        if shot.axis:
            text += f" {AXIS_NAMES[shot.axis]}"
        if shot.ship_id is not None:
            text += f" («{self._fleet.by_id[shot.ship_id].name}»)"
        if len(shot.zone) > 1:
            text += f", зона от {self._name(shot.zone[0])} до {self._name(shot.zone[-1])}"
        return text

    def _parse_answer(self, text: str, zone: Sequence[int]
                      ) -> tuple[Answer, tuple[int, ...] | None]:
        hits: list[int] = []
        sunk_ids: dict[int, int | None] = {}  # номер → клетка контура, если указана
        repair: list[int] = []
        ricochet = mine = miss = False
        words = text.replace(",", " ").split()
        if not words:
            raise RuleError("пустой ответ; если попаданий нет, напишите «мимо»")
        for word in words:
            if word in ("мимо", "-"):
                miss = True
            elif word in ("р", "рикошет"):
                ricochet = True
            elif word in ("м", "мина"):
                mine = True
            elif word[0] == "+":
                repair.append(parse_cell(word[1:], self._cfg))
            elif m := re.fullmatch(r"п([0-9]+)(?::(.+))?", word):
                if int(m[1]) in sunk_ids:
                    raise RuleError("корабль указан дважды")
                sunk_ids[int(m[1])] = parse_cell(m[2], self._cfg) if m[2] else None
            elif ".." in word:
                hits += self._rectangle(word)
            else:
                hits.append(parse_cell(word, self._cfg))
        if miss and hits:
            raise RuleError("«мимо» и поражённые клетки вместе не пишут")
        if len(set(hits)) != len(hits):
            raise RuleError("клетка указана дважды")
        self._check_hits(hits, zone)
        self._check_ricochet(ricochet, hits, zone)
        self._check_mine(mine, hits, zone)
        answer, model = self._choose_contours(hits, sunk_ids, zone, ricochet, mine)
        return answer, self._check_repair(repair, answer, model)

    def _rectangle(self, word: str) -> list[int]:
        first, last = (parse_cell(x, self._cfg) for x in word.split("..", 1))
        (r1, c1), (r2, c2) = (divmod(x, self._cfg.board_size) for x in (first, last))
        if r1 > r2 or c1 > c2:
            raise RuleError("в записи с «..» сначала левый верхний угол, затем правый нижний")
        return [r * self._cfg.board_size + c for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]

    def _choose_contours(self, hits: list[int], sunk_ids: dict[int, int | None],
                         zone: Sequence[int], ricochet: bool, mine: bool
                         ) -> tuple[Answer, EnemyModel]:
        """Единственный контур, при котором остальные попадания объяснимы."""
        found: dict[frozenset, tuple[Answer, EnemyModel]] = {}
        for sunk in self._contours(hits, sunk_ids):
            cells = frozenset(x for ship in sunk for x in ship.cells)
            if cells in found:
                continue  # корабли одной формы потоплены вместе: порядок безразличен
            answer = Answer(tuple(sorted(hits)), sunk, ricochet, mine)
            model = copy.deepcopy(self._model)
            model.shot(zone, answer.hits, answer.sunk, ricochet)
            if all(model.explainable(group) for group in model.components()):
                found[cells] = answer, model
        if not found:
            raise RuleError("попадания не складываются ни в один живой корабль. Проверьте клетки "
                            "и не потоплен ли корабль (п и номер); если ошибка была в прежнем "
                            "ответе, наберите «отмена»")
        if len(found) > 1:
            raise RuleError("контур потопленного определяется неоднозначно; добавьте к номеру "
                            "любую его клетку, например п9:47-13")
        return next(iter(found.values()))

    def _check_hits(self, hits: list[int], zone: Sequence[int]) -> None:
        model = self._model
        for cell in hits:
            index = model._p([cell])[0]
            if cell not in zone:
                raise RuleError(f"{self._name(cell)} вне зоны этого выстрела")
            if cell in self.record.hits:
                raise RuleError(f"{self._name(cell)} уже поражена; указывают только новые попадания")
            if model.water[index]:
                raise RuleError(f"{self._name(cell)} по прежним ответам пуста; "
                                "если ошибка была раньше, наберите «отмена»")
        for cell in zone:
            index = model._p([cell])[0]
            if model.known[index] and not model.hit[index] and cell not in hits:
                raise RuleError(f"{self._name(cell)} – клетка отремонтированного корабля, "
                                "её надо указать как поражённую")

    def _check_ricochet(self, ricochet: bool, hits: list[int], zone: Sequence[int]) -> None:
        if not ricochet:
            return
        if not self.record.alive("armor") or self._ricochets >= len(self._fleet.with_skill("armor")):
            raise RuleError("броня всех кораблей уже сработала")
        index = self._model._p([x for x in zone if x not in hits] or [0])
        if len(hits) == len(zone) or (self._model.water | self._model.known)[index].all():
            raise RuleError("рикошет невозможен: в зоне не осталось клеток для корабля с бронёй")

    def _check_mine(self, mine: bool, hits: list[int], zone: Sequence[int]) -> None:
        if not mine:
            return
        if not self.record.alive("mines"):
            raise RuleError("«Амур» потоплен, мины не действуют")
        if self._mines >= self._cfg.mine_count:
            raise RuleError("все мины уже сработали")
        if not set(zone) - set(hits) - self._covered:
            raise RuleError("все клетки зоны уже накрывались, мины там быть не может")

    def _contours(self, hits: list[int], sunk_ids: dict[int, int | None]
                  ) -> list[tuple[SunkShip, ...]]:
        """Все способы сопоставить потопленные корабли связным группам попаданий."""
        rest = self.record.wounded_cells | set(hits)
        groups = []
        for start in hits:
            if start not in rest:
                continue
            rest.remove(start)
            group, stack = [start], [start]
            while stack:
                for cell in neighbours(stack.pop(), self._cfg.board_size):
                    if cell in rest:
                        rest.remove(cell)
                        group.append(cell)
                        stack.append(cell)
            groups.append(tuple(sorted(group)))
        options = []
        for sid, cell in sunk_ids.items():
            ship = self._fleet.by_id.get(sid)
            if ship is None:
                raise RuleError(f"корабля № {sid} нет")
            if sid in self.record.sunk:
                raise RuleError(f"«{ship.name}» уже потоплен")
            fitting = [
                SunkShip(sid, group) for group in groups
                if (cell is None or cell in group)
                and normalize(divmod(x, self._cfg.board_size) for x in group) in ship.orientations
                and self._allowed(ship, group)
            ]
            if not fitting:
                raise RuleError(f"«{ship.name}»: поражённые клетки не образуют его полный контур")
            options.append(fitting)
        result = [choice for choice in itertools.product(*options)
                  if len({s.cells for s in choice}) == len(choice)]
        if not result:
            raise RuleError("для указанных потопленных кораблей не хватает поражённых клеток")
        return result

    def _allowed(self, ship, group: tuple[int, ...]) -> bool:
        index = self._model._p(group)
        return ((ship.skill == "stealth" or not self._model.stealth_only[index].any())
                and (ship.skill == "armor" or not self._model.armor_only[index].any())
                and (ship.skill != "armor" or self._model.ricochet[index].any()))

    def _check_repair(self, cells: list[int], answer: Answer,
                      model: EnemyModel) -> tuple[int, ...] | None:
        if not cells:
            return None
        check_repair_count(cells, self._cfg)
        sunk_now = {s.ship_id for s in answer.sunk}
        if self.record.repair_used or not set(self.record.alive("repair")) - sunk_now:
            raise RuleError("ремонт невозможен: он уже использован или «Вестал» потоплен")
        index = model._p(cells)
        if not model.hit[index].all():
            raise RuleError("ремонтируют только поражённые клетки непотопленного корабля")
        groups = [g for g in model.components() if np.isin(index, g).any()]
        if not model.explainable(np.concatenate(groups)):
            raise RuleError("ремонтируют только один корабль")
        return tuple(sorted(cells))

    def apply_repair(self, cells: Sequence[int]) -> None:
        """Попадания снимает сам движок; на бумаге это делает человек."""


class _ShotRelay:
    """Передаёт бумажному флоту объявленный выстрел до запроса ответа."""

    def __init__(self, player: HumanPlayer, paper: PaperFleet, side: int) -> None:
        self._player, self._paper, self._side = player, paper, side

    def __getattr__(self, name):
        return getattr(self._player, name)

    def observe(self, event: Event) -> None:
        if isinstance(event, ShotFired) and event.side != self._side:
            self._paper.shot = event.shot
        self._player.observe(event)


# --- партия ----------------------------------------------------------------

def new_save(fleet: Fleet, cfg: Config, seed: int, human_first: bool) -> dict:
    board = place_fleet(fleet, cfg, np.random.default_rng([seed, 0]), load_strategy())
    return {
        "format": SAVE_FORMAT, "seed": seed, "human_first": human_first,
        "fleet": _fleet_mark(fleet), "config": asdict(cfg),
        "bot_board": _pack_board(board), "log": [],
    }


def load_save(path: Path, fleet: Fleet) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["format"] != SAVE_FORMAT or data["fleet"] != _fleet_mark(fleet):
            raise SaveError("сохранение сделано другой версией игры или другим флотом")
        cfg = Config(**data["config"])
        _unpack_board(data["bot_board"], fleet, cfg)
        valid = (
            isinstance(data["log"], list) and isinstance(data["human_first"], bool)
            and type(data["seed"]) is int and data["seed"] >= 0
            and all(isinstance(e, list) and len(e) == 3 and e[0] in ("bot", "human")
                    and (e[0] == "bot" or isinstance(e[2], str)) for e in data["log"]))
        if not valid:
            raise SaveError("файл сохранения повреждён")
        return data
    except SaveError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, zlib.error) as error:
        raise SaveError(f"файл сохранения не читается: {error}") from error


def _build(session: Session, fleet: Fleet) -> tuple[Game, Board]:
    data = session.data
    cfg = Config(**data["config"])
    human_side = 0 if data["human_first"] else 1
    board = _unpack_board(data["bot_board"], fleet, cfg)
    bot = Bot(fleet, cfg, 1 - human_side, board, np.random.default_rng([data["seed"], 1]),
              load_strategy())
    human = HumanPlayer(session, fleet, cfg, human_side)
    paper = PaperFleet(session, fleet, cfg, bot.model, human)
    players = (_ShotRelay(human, paper, human_side), LoggedBot(bot, session))
    defences = (paper, board)
    if human_side:
        players, defences = players[::-1], defences[::-1]
    game = Game(fleet, cfg, players, defences)
    paper.record = game.records[human_side]
    session.score = lambda: _score(game, fleet, human_side)
    return game, board


def _score(game: Game, fleet: Fleet, human_side: int) -> str:
    own, enemy = game.records[human_side], game.records[1 - human_side]

    def alive(record: PublicRecord) -> str:
        return ", ".join(f"{s.id} {s.name}" for s in fleet.ships if s.id not in record.sunk)

    return (f"Ход {game.ply} из {game.cfg.max_plies}, порог победы {game.cfg.victory_area} кл.\n"
            f"Вы потопили {enemy.sunk_area} кл., поражено клеток {enemy.hit_count}.\n"
            f"Бот потопил {own.sunk_area} кл., поражено клеток {own.hit_count}.\n"
            f"Живы у бота: {alive(enemy)}.\nЖивы у вас: {alive(own)}.")


def _reveal(board: Board, fleet: Fleet, cfg: Config) -> str:
    lines = ["\nРасстановка бота для сверки:"]
    lines += [f"  {sid:2d} {fleet.by_id[sid].name}: "
              + " ".join(format_cell(x, cfg) for x in cells)
              for sid, cells in sorted(board.placement.items())]
    lines.append("  Мины: " + " ".join(format_cell(x, cfg) for x in sorted(board.mines)))
    return "\n".join(lines)


def play(path: Path, data: dict, read: Callable[[str], str] = input,
         write: Callable[[str], None] = print) -> GameOver | None:
    """Ведёт партию до конца. None, если игрок прервал её."""
    fleet = load_fleet()
    session = Session(path, data, read, write)
    session.save()
    while True:
        session.rewind()
        game, board = _build(session, fleet)
        try:
            try:
                while game.result is None:
                    game.play_turn()
            except (RuleError, TypeError) as error:
                # Живой ввод проверен раньше, значит, испорчен сам журнал.
                raise SaveError(f"журнал партии нарушает правила: {error}") from error
        except Undo:
            value = session.undo()
            if value is None:
                write("Отменять нечего: вы ещё не отвечали боту.")
            else:
                write(f"Отменён ответ «{value}». Дайте его заново; сделанные после него "
                      "ходы тоже повторите.")
            continue
        except Quit:
            write(f"\nПартия сохранена: {path}")
            return None
        write(_reveal(board, fleet, game.cfg))
        return game.result


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m seabattle.cli",
                                     description="Морской бой 100×100")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("play", help="начать или продолжить партию с ботом")
    p.add_argument("--save", type=Path, default=Path(DEFAULT_SAVE), help="файл партии")
    p.add_argument("--new", action="store_true",
                   help="начать новую партию; прежний файл получит окончание .bak")
    p.add_argument("--bot-first", action="store_true", help="первым ходит бот")
    p.add_argument("--seed", type=int, default=None, help="число для повторяемой расстановки")
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("seed не может быть отрицательным")
    try:
        fleet = load_fleet()
        if args.save.exists() and not args.new:
            data = load_save(args.save, fleet)
            print(f"Продолжение партии из {args.save}. Новая партия: ключ --new.")
        else:
            if args.save.exists():
                os.replace(args.save, args.save.with_name(args.save.name + ".bak"))
            seed = args.seed if args.seed is not None else secrets.randbits(63)
            data = new_save(fleet, load_config(), seed, not args.bot_first)
            print("Новая партия. Расставьте на своём поле 40 кораблей и отметьте мины.")
            print("Справка: помощь. Прервать: выход. Партия сохраняется сама.")
        play(args.save, data)
    except (SaveError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"\nПартия сохранена: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
