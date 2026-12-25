import re

import pytest
from reportlab import rl_config
from reportlab.lib.units import mm

from seabattle import printing


@pytest.fixture(scope="module")
def pdfs(tmp_path_factory):
    old, rl_config.pageCompression = rl_config.pageCompression, 0
    try:
        paths = printing.make_all(tmp_path_factory.mktemp("out"))
    finally:
        rl_config.pageCompression = old
    return {p.stem: p.read_bytes().decode("latin-1") for p in paths}


def pages(pdf):
    return len(re.findall(r"/Type /Page\b", pdf))


def test_page_counts(pdfs):
    assert pages(pdfs["field"]) == 8         # два комплекта по 4 листа
    assert pages(pdfs["cards"]) == 5         # 40 карточек по 8
    assert pages(pdfs["battle_log"]) == 14   # 350 ходов по 25
    assert 2 <= pages(pdfs["rules"]) <= 3


def test_cell_is_3_8_mm_on_a4(pdfs):
    assert "/MediaBox [ 0 0 595.2756 841.8898 ]" in pdfs["field"]
    assert "/PrintScaling /None" in pdfs["field"]
    page = next(p for p in pdfs["field"].split("endstream") if " l S" in p)
    lines = re.findall(r"n (\S+) (\S+) m (\S+) (\S+) l S", page)
    xs = sorted({float(x1) for x1, y1, x2, y2 in lines
                 if x1 == x2 and float(y2) - float(y1) > 100 * mm})
    assert len(xs) == 51
    for a, b in zip(xs, xs[1:]):
        assert (b - a) / mm == pytest.approx(3.8, abs=0.001)
    assert xs[0] / mm == pytest.approx(10, abs=0.01)
    assert (xs[-1]) / mm == pytest.approx(200, abs=0.01)


def test_fonts_are_embedded(pdfs):
    for name, pdf in pdfs.items():
        assert "/FontFile2" in pdf and "Helvetica" not in pdf, name


def test_wrap_keeps_all_words_and_rejects_long_ones():
    printing.register_fonts()
    text = "Потопленный корабль ремонту не подлежит"
    lines = printing.wrap(text, printing.FONT, 8, 60)
    assert len(lines) > 1 and " ".join(lines) == text
    with pytest.raises(ValueError):
        printing.wrap(text, printing.FONT, 8, 10)
