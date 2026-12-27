"""Партия через CLI: «бумажный» игрок читает только текст программы."""
import json
import re
import subprocess
import sys

import numpy as np
import pytest

from seabattle import cli
from seabattle.board import (
    COLUMN, ROW, format_cell, parse_cell, parse_sector, random_board, sector_cells, shot_zone,
)

KINDS = {name: kind for kind, name in cli.KIND_NAMES.items()}


class PaperHuman:
    """Отвечает за свой настоящий флот, разбирая подсказки регулярными выражениями."""

    def __init__(self, fleet, cfg, targets=None, stop_after=None):
        self.fleet, self.cfg = fleet, cfg
        self.board = random_board(fleet, cfg, np.random.default_rng(77))
        self.targets = targets or [format_cell(x, cfg) for x in range(0, 10000, 37)]
        self.lines, self.prompts, self.inputs = [], [], []
        self.stop_after = stop_after
        self.repair_used = False
        self.extra = {}  # номер вопроса → команда, которую ввести сначала

    def write(self, text):
        self.lines.append(text)

    def target(self):
        return self.targets.pop(0) if self.targets else "99-99"

    def read(self, prompt):
        number = len(self.prompts)
        if self.stop_after is not None and number >= self.stop_after:
            self.stop_after = None
            return "выход"
        if number in self.extra:
            return self.extra.pop(number)
        self.prompts.append(prompt)
        self.inputs.append(self.reply(prompt))
        return self.inputs[-1]

    def reply(self, prompt):
        if m := re.search(r"сектор (\d-\d)\. Есть", prompt):
            return "есть" if self.board.answer_recon(parse_sector(m[1], self.cfg)) else "нет"
        if prompt.startswith("Бот: "):
            if self.lines and "неоднозначно" in self.lines[-1]:
                # Программа просит уточнить контур: указать клетку потопленного.
                return re.sub(r"п(\d+)", lambda m: f"п{m[1]}:" + format_cell(
                    self.board.placement[int(m[1])][0], self.cfg), self.inputs[-1])
            return self.answer(prompt)
        if prompt.startswith(("Разведка", "Ядерный")):
            return f"{len(self.prompts) % 10}-{len(self.prompts) // 10 % 10}"
        if prompt.startswith("Готовы"):
            return re.search(r"умения: (\w+)", prompt)[1]
        if prompt.startswith("Торпеда"):
            return self.target() + " стр" if self.targets else ""
        return self.target()

    def answer(self, prompt):
        kind = next(k for name, k in sorted(KINDS.items(), key=lambda x: -len(x[0]))
                    if name in prompt)
        axis = ROW if "по строке" in prompt else COLUMN if "по столбцу" in prompt else None
        if kind == "nuke":
            center = parse_sector(re.search(r"сектор (\d-\d)", prompt)[1], self.cfg)
            center = sector_cells(center, self.cfg)[0]
        else:
            center = parse_cell(re.search(r"\d\d-\d\d", prompt)[0], self.cfg)
        a = self.board.answer_shot(shot_zone(kind, center, self.cfg, axis))
        words = [format_cell(x, self.cfg) for x in a.hits]
        words += [f"п{s.ship_id}" for s in a.sunk]
        words += ["р"] * a.ricochet + ["м"] * a.mine
        if not self.repair_used and self.board.is_alive(32):
            for hits in self.board.damaged().values():
                if len(hits) >= 3:
                    self.board.apply_repair(hits[:3])
                    words += ["+" + format_cell(x, self.cfg) for x in hits[:3]]
                    self.repair_used = True
                    break
        return " ".join(words) or "мимо"


def start(tmp_path, fleet, cfg, **options):
    path = tmp_path / "party.json"
    return path, cli.new_save(fleet, cfg, options.get("seed", 5), options.get("human_first", True))


@pytest.mark.parametrize("human_first", [True, False])
def test_full_game_with_save_and_load(tmp_path, fleet, cfg, human_first):
    path, data = start(tmp_path, fleet, cfg, human_first=human_first)
    human = PaperHuman(fleet, cfg, stop_after=60)
    result, sessions = cli.play(path, data, human.read, human.write), 1
    while result is None:  # каждые 60 ответов партию прерывают и загружают с диска
        human.stop_after = len(human.prompts) + 60
        loaded = cli.load_save(path, fleet)
        before = list(loaded["log"])
        result = cli.play(path, loaded, human.read, human.write)
        assert json.loads(path.read_text())["log"][:len(before)] == before
        sessions += 1
    assert sessions > 3
    bot = 1 if human_first else 0
    assert (result.reason, result.winner) == ("area", bot)
    # Счёт программы совпадает с тем, что произошло на бумаге.
    assert result.sunk_area[bot] == sum(fleet.by_id[s].area for s in human.board.sunk)
    assert result.hit_count[bot] == len(human.board.hits)
    assert any("ПОБЕДИЛ БОТ" in line for line in human.lines)


def test_human_can_win(tmp_path, fleet, cfg, monkeypatch):
    path, data = start(tmp_path, fleet, cfg)
    boards, unpack = [], cli._unpack_board

    def spy(*args):
        boards.append(unpack(*args))
        return boards[-1]

    monkeypatch.setattr(cli, "_unpack_board", spy)

    class Seer(PaperHuman):
        """Знает поле бота: сначала мина и брандер, затем корабли по убыванию."""

        def target(self):
            board = boards[-1]
            if board._live_mines == board.mines:
                return format_cell(min(board.mines), self.cfg)
            order = sorted(self.fleet.by_id, key=lambda s: (s != 8, s != 5, -fleet.by_id[s].area))
            alive = next(s for s in order if board.is_alive(s))
            return format_cell(next(x for x in board.placement[alive] if x not in board.hits),
                               self.cfg)

    human = Seer(fleet, cfg)
    result = cli.play(path, data, human.read, human.write)
    text = "\n".join(human.lines)
    assert result.winner == 0
    for phrase in ("ВЫ ПОБЕДИЛИ", "РИКОШЕТ", "МИНА", "ПОТОПЛЕН «Антверпенский брандер»",
                   "Обычный выстрел в этом ходу потерян", "Расстановка бота"):
        assert phrase in text
    assert any("последнее слово брандера" in p for p in human.prompts)


def test_undo_returns_to_last_answer(tmp_path, fleet, cfg):
    path, data = start(tmp_path, fleet, cfg)
    human = PaperHuman(fleet, cfg)
    human.extra = {2: "отмена", 4: "счёт", 5: "помощь", 7: "выход"}
    assert cli.play(path, data, human.read, human.write) is None
    # Вопросы: выстрел, ответ, [отмена], тот же ответ, выстрел…
    assert human.prompts[1] == human.prompts[2] and human.prompts[1].startswith("Бот: ")
    assert any("Отменён ответ" in x for x in human.lines)
    assert any("порог победы" in x for x in human.lines)
    log = json.loads(path.read_text())["log"]
    assert [e[1] for e in log[:4]] == ["shot", "shot", "shot_answer", "shot"]


def test_undo_with_nothing_to_undo(tmp_path, fleet, cfg):
    path, data = start(tmp_path, fleet, cfg)
    human = PaperHuman(fleet, cfg)
    human.extra = {0: "отмена", 1: "выход"}
    assert cli.play(path, data, human.read, human.write) is None
    assert any("Отменять нечего" in x for x in human.lines)


class Dialogue:
    """Вводит заготовленные строки и запоминает отказы."""

    def __init__(self, *inputs):
        self.inputs, self.lines = list(inputs), []

    def read(self, prompt):
        return self.inputs.pop(0) if self.inputs else "выход"

    def write(self, text):
        self.lines.append(text)

    @property
    def refusals(self):
        return [x for x in self.lines if "Не принято" in x]


def first_bot_shot(data, fleet, cfg):
    from seabattle.bot import Bot, load_strategy
    bot = Bot(fleet, cfg, 1, None, np.random.default_rng([data["seed"], 1]), load_strategy())
    return bot.choose_shot()


@pytest.mark.parametrize("answer,reason", [
    ("", "пустой ответ"), ("да", "не клетка"), ("{far}", "вне зоны"),
    ("{hit} {hit}", "дважды"), ("мимо {hit}", "вместе не пишут"),
    ("{hit} р", "рикошет невозможен"), ("{hit} м", "мины там быть не может"),
    ("п1", "полный контур"), ("{hit} п1", "полный контур"), ("{hit} п99", "№ 99 нет"),
    ("мимо +{hit}", "только поражённые"), ("{hit} +{hit} +{hit}", "от 1 до 3"),
])
def test_wrong_answers_are_refused(tmp_path, fleet, cfg, answer, reason):
    path, data = start(tmp_path, fleet, cfg)
    shot = first_bot_shot(data, fleet, cfg)
    names = {"hit": format_cell(shot, cfg), "far": format_cell((shot + 5000) % 10000, cfg)}
    talk = Dialogue("00-00", answer.format(**names), "мимо")
    cli.play(path, data, talk.read, talk.write)
    assert len(talk.refusals) == 1 and reason in talk.refusals[0]


def test_contradictions_with_earlier_answers_are_refused(tmp_path, fleet, cfg):
    path, data = start(tmp_path, fleet, cfg)
    shot = format_cell(first_bot_shot(data, fleet, cfg), cfg)
    # «Ханли» потоплен; тот же корабль нельзя потопить второй раз.
    talk = Dialogue("00-00", f"{shot} п19", "00-01", "мимо")
    cli.play(path, data, talk.read, talk.write)
    assert not talk.refusals
    assert any("потоплен ваш корабль «Ханли»" in x for x in talk.lines)
    data = cli.load_save(path, fleet)
    second = format_cell(data["log"][4][2], cfg)
    data["log"] = data["log"][:5]  # второй выстрел бота сделан, ответа ещё нет
    talk = Dialogue(f"{second} п19")
    cli.play(path, data, talk.read, talk.write)
    assert "уже потоплен" in talk.refusals[0]


@pytest.fixture
def paper(tmp_path, fleet, cfg):
    """Проверка ответов без партии: задаём прежние выстрелы и разбираем новый ответ."""
    from seabattle.bot import EnemyModel
    from seabattle.rules import PublicRecord

    class Paper(cli.PaperFleet):
        def tell(self, center, text, kind="caliber"):
            zone = shot_zone(kind, parse_cell(center, cfg), cfg)
            answer, _ = self._parse_answer(text, zone)
            self._model.shot(zone, answer.hits, answer.sunk, answer.ricochet)
            self.record.apply(answer)
            self._covered.update(zone)
            self._ricochets += answer.ricochet
            return {s.ship_id: format_cell(s.cells[0], cfg) for s in answer.sunk}

    p = Paper(None, fleet, cfg, EnemyModel(fleet, cfg), None)
    p.record = PublicRecord(fleet)
    return p


def test_ambiguous_contour_is_asked_for(paper):
    """«Васа» потоплена, рядом той же формы ранен «Уорриор»: программа не угадывает."""
    answer = "09-09 09-10 09-11 11-09 11-10 11-11 п9"
    with pytest.raises(cli.RuleError, match="неоднозначно"):
        paper.tell("10-10", answer)
    assert paper.tell("10-10", answer + ":11-10") == {9: "11-09"}
    assert paper.tell("09-12", "09-12", "normal") == {}


def test_rectangle_of_hits(paper):
    assert paper.tell("40-10", "40-10..43-19 п34", "nuke") == {34: "40-10"}
    with pytest.raises(cli.RuleError, match="левый верхний"):
        paper.tell("60-10", "63-19..60-10", "nuke")


@pytest.mark.parametrize("order", ["п17 п6", "п6 п17"])
def test_double_sinking_does_not_depend_on_order(paper, order):
    paper.tell("50-50", "р", "normal")
    for cell in ("50-50", "50-51", "52-50", "52-51"):
        paper.tell(cell, cell, "normal")
    assert paper.tell("51-52", f"52-52 50-52 {order}") == {17: "50-50", 6: "52-50"}


def test_own_input_is_checked(tmp_path, fleet, cfg):
    path, data = start(tmp_path, fleet, cfg)
    talk = Dialogue("100-00", "47", "47 13", "47-13")
    cli.play(path, data, talk.read, talk.write)
    assert len(talk.refusals) == 3


def test_broken_saves_are_reported(tmp_path, fleet, cfg):
    path, data = start(tmp_path, fleet, cfg)
    for text in ("", "{}", "[]", json.dumps({**data, "bot_board": "xx"}),
                 json.dumps({**data, "fleet": "other"}), json.dumps({**data, "seed": -1}),
                 json.dumps({**data, "human_first": None}), json.dumps({**data, "log": [1]}),
                 json.dumps({**data, "log": [["human", "shot", None]]})):
        path.write_text(text)
        with pytest.raises(cli.SaveError):
            cli.load_save(path, fleet)
    data["log"] = [["bot", "shot", 1]]
    with pytest.raises(cli.SaveError):
        cli.play(path, data, lambda _: "", lambda _: None)


def test_command_line_start_resume_and_new(tmp_path):
    def run(text, *args):
        return subprocess.run(
            [sys.executable, "-m", "seabattle.cli", "play", "--save", "p.json", *args],
            input=text, capture_output=True, encoding="utf-8", cwd=tmp_path, timeout=60)

    first = run("47-13\nвыход\n", "--seed", "3")
    assert first.returncode == 0 and "Новая партия" in first.stdout
    second = run("выход\n")
    assert "Продолжение партии" in second.stdout and "Ход 2 из 700" in second.stdout
    assert run("", "--new", "--seed", "-1").returncode == 2
    assert (tmp_path / "p.json").exists()  # прежняя партия на месте
    third = run("", "--new", "--bot-first")  # конец ввода – то же, что «выход»
    assert third.returncode == 0 and (tmp_path / "p.json.bak").exists()
    (tmp_path / "p.json").write_text("мусор", encoding="utf-8")
    assert run("").returncode == 1
