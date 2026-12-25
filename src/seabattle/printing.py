"""Печатные материалы: поля, карточки кораблей, журнал боя, устав.

    python -m seabattle.printing

Печатать на А4 в масштабе 100% («фактический размер»), без подгонки.
"""
from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

from .fleet import Config, Fleet, Ship, load_config, load_fleet

CELL = 3.8 * mm          # сторона клетки поля на печати
CARD_CELL = 3.8 * mm     # клетка силуэта на карточке
PAGE_W, PAGE_H = A4
GREY = 0.55
FONT, BOLD = "SeaBattle", "SeaBattle-Bold"
FONT_FILES = {FONT: "LiberationSans-Regular.ttf", BOLD: "LiberationSans-Bold.ttf"}
ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = ROOT / "data" / "fonts"
RULES_SOURCE = ROOT / "docs" / "rules_ru.md"

SKILL_TITLES = {
    "main_caliber": "Главный калибр", "caliber": "Калибр", "aviation": "Авиация",
    "armor": "Броня", "torpedo": "Торпеда", "mines": "Минное заграждение",
    "repair": "Ремонт", "stealth": "Скрытность", "last_word": "Последнее слово",
}


def skill_text(skill: str, cfg: Config) -> str:
    """Краткое действие навыка для карточки. Числа берутся из конфигурации."""
    main, cal, last = cfg.main_caliber_size, cfg.caliber_size, cfg.last_word_size
    return {
        "main_caliber": f"В общем залпе один выстрел {main}×{main}.",
        "caliber": f"В общем залпе один выстрел {cal}×{cal}.",
        "aviation": "Ещё один сектор при каждой разведке.",
        "armor": "Первый выстрел, накрывший корабль, не наносит ему урона. Объявить «Рикошет».",
        "torpedo": f"Раз за партию: линия 1×{cfg.torpedo_length} по строке или столбцу, "
                   f"с {cfg.torpedo_from_turn}-го своего хода.",
        "mines": "Пока корабль жив, накрывший мину теряет обычный выстрел в следующем ходу.",
        "repair": f"Раз за партию, сразу после выстрела противника: снять до {cfg.repair_cells} "
                  "попаданий с одного непотопленного корабля.",
        "stealth": "Не учитывается в ответе на разведку.",
        "last_word": f"При потоплении владелец сразу делает выстрел {last}×{last}.",
    }[skill]


def register_fonts() -> None:
    for name, file in FONT_FILES.items():
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))


def wrap(text: str, font: str, size: float, width: float) -> list[str]:
    """Разбивает текст на строки не шире width."""
    lines: list[str] = []
    for word in text.split():
        joined = f"{lines[-1]} {word}" if lines else word
        if lines and pdfmetrics.stringWidth(joined, font, size) <= width:
            lines[-1] = joined
        elif pdfmetrics.stringWidth(word, font, size) > width:
            raise ValueError(f"слово «{word}» не помещается по ширине")
        else:
            lines.append(word)
    return lines


def _canvas(path: Path, title: str) -> Canvas:
    register_fonts()
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(path), pagesize=A4, invariant=1, initialFontName=FONT)
    canvas.setTitle(title)
    canvas.setAuthor("Морской бой 100×100")
    # Просмотрщики, которые это учитывают, не будут масштабировать страницу.
    canvas.setViewerPreference("PrintScaling", "None")
    return canvas


# --- поле ------------------------------------------------------------------

SHEET_CELLS = 50
FIELD_X = (PAGE_W - SHEET_CELLS * CELL) / 2
FIELD_Y = 76 * mm


def _field_sheet(c: Canvas, cfg: Config, title: str, part_r: int, part_c: int) -> None:
    n, x0, y0 = SHEET_CELLS, FIELD_X, FIELD_Y
    side = n * CELL
    top = y0 + side
    r0, c0 = part_r * n, part_c * n
    number = part_r * 2 + part_c + 1
    c.setFont(BOLD, 13)
    c.drawString(x0, PAGE_H - 13 * mm, title)
    c.setFont(FONT, 9)
    c.drawString(x0, PAGE_H - 18.5 * mm,
                 f"Лист {number} из 4: строки {r0:02d}–{r0 + n - 1}, столбцы {c0:02d}–{c0 + n - 1}")
    c.drawRightString(x0 + side, PAGE_H - 18.5 * mm, "Координата: строка-столбец, например 47-13")

    # Номера секторов – бледным фоном под сеткой.
    k = cfg.sector_size
    c.setFillGray(0.86)
    c.setFont(BOLD, 30)
    for sr in range(n // k):
        for sc in range(n // k):
            c.drawCentredString(x0 + (sc + 0.5) * k * CELL, top - (sr + 0.5) * k * CELL - 10,
                                f"{r0 // k + sr}-{c0 // k + sc}")
    c.setFillGray(0)

    c.setStrokeGray(GREY)
    c.setLineWidth(0.25)
    for i in range(n + 1):
        c.line(x0 + i * CELL, y0, x0 + i * CELL, top)
        c.line(x0, y0 + i * CELL, x0 + side, y0 + i * CELL)
    c.setStrokeGray(0)
    c.setLineWidth(1.3)
    for i in range(0, n + 1, k):
        c.line(x0 + i * CELL, y0 - 0.65, x0 + i * CELL, top + 0.65)
        c.line(x0 - 0.65, y0 + i * CELL, x0 + side + 0.65, y0 + i * CELL)

    size = 6.2
    c.setFont(FONT, size)
    for i in range(n):
        x = x0 + (i + 0.5) * CELL
        c.drawCentredString(x, top + 1.2 * mm, f"{c0 + i:02d}")
        c.drawCentredString(x, y0 - 3.0 * mm, f"{c0 + i:02d}")
        y = top - (i + 0.5) * CELL - size * 0.35
        c.drawRightString(x0 - 1.2 * mm, y, f"{r0 + i:02d}")
        c.drawString(x0 + side + 1.2 * mm, y, f"{r0 + i:02d}")

    # Контрольный отрезок и схема склейки.
    y = 62 * mm
    c.setLineWidth(0.8)
    c.line(x0, y, x0 + 10 * CELL, y)
    for x in (x0, x0 + 10 * CELL):
        c.line(x, y - 1.5 * mm, x, y + 1.5 * mm)
    c.setFont(FONT, 8)
    c.drawString(x0 + 10 * CELL + 3 * mm, y - 1 * mm,
                 "Контроль масштаба: отрезок равен 38 мм (10 клеток по 3,8 мм). Печатать в масштабе 100%.")
    c.drawString(x0, 54 * mm, "Знаки: корабль – контур, попадание – крест, промах – точка, мина – «М».")
    box = 5 * mm
    bx, by = x0 + side - 2 * box, 47 * mm
    for i in range(4):
        cx, cy = bx + (i % 2) * box, by + (1 - i // 2) * box
        c.setFillGray(0.75 if i + 1 == number else 1)
        c.rect(cx, cy, box, box, fill=1, stroke=1)
        c.setFillGray(0)
        c.drawCentredString(cx + box / 2, cy + box / 2 - 2.8, str(i + 1))
    c.drawRightString(bx - 2 * mm, by + box - 2.8, "Расположение листов")
    c.drawString(x0, 40 * mm, "Заметки")
    c.setLineWidth(0.25)
    for i in range(4):
        c.line(x0, (32 - 7 * i) * mm, x0 + side, (32 - 7 * i) * mm)


def make_field(path: Path, cfg: Config) -> None:
    """Два комплекта по 4 листа: своё поле и поле противника."""
    if cfg.board_size != 2 * SHEET_CELLS:
        raise ValueError("разметка листов рассчитана на поле 100×100")
    c = _canvas(path, "Морской бой 100×100. Поля")
    for title in ("СВОЁ ПОЛЕ", "ПОЛЕ ПРОТИВНИКА"):
        for part_r in (0, 1):
            for part_c in (0, 1):
                _field_sheet(c, cfg, title, part_r, part_c)
                c.showPage()
    c.save()


# --- карточки --------------------------------------------------------------

CARD_COLS, CARD_ROWS = 2, 4
CARD_W, CARD_H = 95 * mm, 68 * mm
CARDS_X = (PAGE_W - CARD_COLS * CARD_W) / 2
CARDS_Y = (PAGE_H - CARD_ROWS * CARD_H) / 2


def _card(c: Canvas, ship: Ship, cfg: Config, x: float, y: float) -> None:
    pad = 4 * mm
    left, right, width = x + pad, x + CARD_W - pad, CARD_W - 2 * pad
    c.setLineWidth(0.6)
    c.setStrokeGray(0.4)
    c.rect(x, y, CARD_W, CARD_H)
    c.setStrokeGray(0)

    top = y + CARD_H - pad
    c.setFont(BOLD, 11)
    c.drawString(left, top - 9, f"{ship.id}. {ship.name}")
    c.setFont(BOLD, 9)
    c.drawRightString(right, top - 9, f"{ship.area} кл.")
    cursor = top - 9
    c.setFont(FONT, 7.5)
    for line in wrap(f"{ship.country}; {ship.year} ({ship.year_kind})", FONT, 7.5, width):
        cursor -= 9.5
        c.drawString(left, cursor, line)
    c.setLineWidth(0.4)
    cursor -= 4
    c.line(left, cursor, right, cursor)

    # Силуэт: каждая клетка корпуса – место для отметки попадания.
    rows, cols = len(ship.rows), len(ship.rows[0])
    cell = 5 * mm if rows <= 4 else CARD_CELL
    box_top = cursor - 2.5 * mm
    c.setLineWidth(0.9)
    c.setFillGray(0.93)
    for r, col in ship.cells:
        c.rect(left + col * cell, box_top - (r + 1) * cell, cell, cell, fill=1)
    c.setFillGray(0)
    if cols * cell > width:
        raise ValueError(f"{ship.name}: силуэт шире карточки")

    # Навык и факт прижаты к нижнему краю.
    lines: list[tuple[str, str]] = []
    if ship.skill:
        title = f"{SKILL_TITLES[ship.skill]}. {skill_text(ship.skill, cfg)}"
        lines += [(BOLD, t) for t in wrap(title, BOLD, 8, width)]
    else:
        lines.append((FONT, "Навыка нет."))
    fact = ship.fact if ship.status == "confirmed" else f"{ship.fact} (не подтверждено)"
    lines += [(FONT, t) for t in wrap(fact, FONT, 8, width)]
    bottom = y + pad
    text_top = bottom + len(lines) * 10
    marks = 5 * mm
    if text_top + marks > box_top - rows * cell:
        raise ValueError(f"{ship.name}: текст не помещается на карточке")
    for i, (font, text) in enumerate(lines):
        c.setFont(font, 8)
        c.drawString(left, text_top - 10 * (i + 1) + 3, text)

    # Отметки состояния корабля.
    c.setFont(FONT, 7)
    c.setLineWidth(0.6)
    marks_y = text_top + 1.5 * mm
    labels = ["потоплен"]
    if ship.skill == "armor":
        labels.append("броня сработала")
    elif ship.skill in ("torpedo", "repair"):
        labels.append("навык использован")
    pos = left
    for label in labels:
        c.rect(pos, marks_y, 2.6 * mm, 2.6 * mm)
        c.drawString(pos + 3.6 * mm, marks_y + 0.5 * mm, label)
        pos += 3.6 * mm + pdfmetrics.stringWidth(label, FONT, 7) + 5 * mm
    if ship.skill == "mines":
        c.drawString(pos, marks_y + 0.5 * mm, "мины:")
        pos += 9 * mm
        for _ in range(cfg.mine_count):
            c.rect(pos, marks_y, 2.6 * mm, 2.6 * mm)
            pos += 3.8 * mm


def make_cards(path: Path, fleet: Fleet, cfg: Config) -> None:
    c = _canvas(path, "Морской бой 100×100. Карточки кораблей")
    per_page = CARD_COLS * CARD_ROWS
    for i, ship in enumerate(fleet.ships):
        slot = i % per_page
        if i and not slot:
            c.showPage()
        row, col = divmod(slot, CARD_COLS)
        _card(c, ship, cfg, CARDS_X + col * CARD_W, CARDS_Y + (CARD_ROWS - 1 - row) * CARD_H)
    c.showPage()
    c.save()


# --- журнал боя ------------------------------------------------------------

LOG_ROWS = 25
LOG_COLUMNS = (          # заголовок, ширина в мм
    ("Ход", 10), ("Разведка: сектор, ответ", 32), ("Залп: центры и ответы", 52),
    ("Обычный", 19), ("Торпеда", 17), ("Потоплено, №", 21), ("Итог, кл.", 14),
    ("Примечания", 27),
)


def make_log(path: Path, cfg: Config) -> None:
    """Журнал своих ходов; выделены ходы разведки и общего залпа."""
    c = _canvas(path, "Морской бой 100×100. Журнал боя")
    own_turns = cfg.max_plies // 2
    total = sum(w for _, w in LOG_COLUMNS) * mm
    x0 = (PAGE_W - total) / 2
    head, top = 7 * mm, PAGE_H - 27 * mm
    pages = -(-own_turns // LOG_ROWS)
    for page in range(pages):
        first = page * LOG_ROWS + 1
        last = min(first + LOG_ROWS - 1, own_turns)
        c.setFont(BOLD, 13)
        c.drawString(x0, PAGE_H - 13 * mm, "ЖУРНАЛ БОЯ")
        c.setFont(FONT, 9)
        c.drawRightString(x0 + total, PAGE_H - 13 * mm,
                          f"Свои ходы {first}–{last}. Лист {page + 1} из {pages}")
        c.setFont(FONT, 8)
        c.drawString(x0, PAGE_H - 18.5 * mm,
                     f"Общий залп – каждый {cfg.salvo_every}-й ход, разведка – каждый "
                     f"{cfg.recon_every}-й; ЯУ – ядерный удар, каждый {cfg.nuke_every}-й. "
                     f"Победа: {cfg.victory_area} кл. из {cfg.fleet_area}.")
        c.drawString(x0, PAGE_H - 23 * mm,
                     "Итог – потопленная площадь противника нарастающим счётом. "
                     "Примечания: мина, ответ брандера, ремонт.")
        lines = [top - head]
        for turn in range(first, last + 1):
            # В строку залпа входят до шести выстрелов, поэтому она выше.
            row_h = (14.5 if turn % cfg.salvo_every == 0 else 8) * mm
            y = lines[-1] - row_h
            lines.append(y)
            events = (turn % cfg.salvo_every == 0) + (turn % cfg.recon_every == 0)
            shade = (None, 0.94, 0.84)[events]
            if shade:
                c.setFillGray(shade)
                c.rect(x0, y, total, row_h, fill=1, stroke=0)
                c.setFillGray(0)
            c.setFont(BOLD if shade else FONT, 9)
            middle = x0 + LOG_COLUMNS[0][1] * mm / 2
            nuke = turn % cfg.nuke_every == 0
            c.drawCentredString(middle, y + row_h / 2 - 3 + (6 if nuke else 0), str(turn))
            if nuke:
                c.drawCentredString(middle, y + row_h / 2 - 9, "ЯУ")
        c.setLineWidth(0.4)
        for y in (top, *lines):
            c.line(x0, y, x0 + total, y)
        bottom = lines[-1]
        x = x0
        for title, width in LOG_COLUMNS:
            c.line(x, bottom, x, top)
            if pdfmetrics.stringWidth(title, BOLD, 7) > (width - 1) * mm:
                raise ValueError(f"заголовок «{title}» шире своей графы")
            c.setFont(BOLD, 7)
            c.drawCentredString(x + width * mm / 2, top - head / 2 - 2.5, title)
            x += width * mm
        c.line(x, bottom, x, top)
        c.setFont(FONT, 9)
        c.drawString(x0, bottom - 8 * mm, "Итог листа: потоплено ________ кл.; "
                     "поражено клеток противника ________; потеряно своих ________ кл.")
        c.showPage()
    c.save()


# --- устав -----------------------------------------------------------------

def make_rules(path: Path, source: Path) -> None:
    """Печатает устав. Понимает только ту разметку, которая в нём есть."""
    register_fonts()
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD, italic=FONT, boldItalic=BOLD)
    body = ParagraphStyle("body", fontName=FONT, fontSize=9.5, leading=12, spaceAfter=3.5)
    cell = ParagraphStyle("cell", body, fontSize=8.5, leading=10, spaceAfter=0)
    item = ParagraphStyle("item", body, leftIndent=5 * mm, bulletIndent=1.5 * mm, spaceAfter=1.5,
                          bulletFontName=FONT)
    heads = {
        "# ": ParagraphStyle("h1", fontName=BOLD, fontSize=15, leading=19, spaceAfter=5),
        "## ": ParagraphStyle("h2", fontName=BOLD, fontSize=11.5, leading=14, spaceBefore=6,
                              spaceAfter=3, keepWithNext=1),
    }

    def text(raw: str, style: ParagraphStyle, **options) -> Paragraph:
        marked = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(raw.strip()))
        return Paragraph(marked, style, **options)

    width = PAGE_W - 36 * mm
    story: list = []
    table: list[list[str]] = []

    def close_table() -> None:
        if not table:
            return
        rows = [table[0], *table[2:]]  # вторая строка – разделитель разметки
        longest = [max(max(len(r[i]) for r in rows) ** 0.6, 4) for i in range(len(rows[0]))]
        story.append(Table(
            [[text(f"**{x}**" if not i else x, cell) for x in r] for i, r in enumerate(rows)],
            colWidths=[width * x / sum(longest) for x in longest], repeatRows=1,
            style=[("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                   ("FONTNAME", (0, 0), (-1, -1), FONT),
                   ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.92, 0.92, 0.92)),
                   ("VALIGN", (0, 0), (-1, -1), "TOP"),
                   ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
        story.append(Spacer(1, 4))
        table.clear()

    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            table.append([x.strip() for x in line.strip("|").split("|")])
            continue
        close_table()
        head = next((h for h in heads if line.startswith(h)), None)
        if head:
            story.append(text(line[len(head):], heads[head]))
        elif line.startswith("- "):
            story.append(text(line[2:], item, bulletText="–"))
        elif line.strip():
            story.append(text(line, body))
    close_table()

    def number(canvas, doc) -> None:
        canvas.setFont(FONT, 8)
        canvas.drawCentredString(PAGE_W / 2, 9 * mm, str(doc.page))

    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
        bottomMargin=15 * mm, title="Морской бой 100×100. Устав", author="Морской бой 100×100",
        initialFontName=FONT, invariant=1,
    ).build(story, onFirstPage=number, onLaterPages=number)


def make_all(out: Path) -> list[Path]:
    cfg = load_config()
    fleet = load_fleet(cfg=cfg)
    paths = [out / name for name in ("field.pdf", "cards.pdf", "battle_log.pdf", "rules.pdf")]
    make_field(paths[0], cfg)
    make_cards(paths[1], fleet, cfg)
    make_log(paths[2], cfg)
    make_rules(paths[3], RULES_SOURCE)
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Генерация PDF для печати")
    parser.add_argument("--out", type=Path, default=Path("out"))
    for path in make_all(parser.parse_args(argv).out):
        print(path)


if __name__ == "__main__":
    main()
