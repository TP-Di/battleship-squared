"""Сборка HTML-игры в один файл.

    python -m seabattle.web

Берёт код из папки web/, а данные – из data/, поэтому правила и флот те же,
что в Python-версии.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from .bot import load_strategy
from .fleet import DATA_DIR, load_config, load_fleet

WEB_DIR = DATA_DIR.parent / "web"


def build(path: Path) -> Path:
    cfg = load_config()
    data = {
        "config": asdict(cfg),
        "strategy": asdict(load_strategy()),
        "ships": [{"id": s.id, "name": s.name, "shape": s.shape, "skill": s.skill}
                  for s in load_fleet(cfg=cfg).ships],
    }
    parts = {
        "ENGINE": (WEB_DIR / "engine.js").read_text(encoding="utf-8"),
        "BOT": (WEB_DIR / "bot.js").read_text(encoding="utf-8"),
        "NET": (WEB_DIR / "net.js").read_text(encoding="utf-8"),
        "DATA": "const DATA = " + json.dumps(data, ensure_ascii=False) + ";",
        "UI": (WEB_DIR / "ui.js").read_text(encoding="utf-8"),
    }
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    for name, text in parts.items():
        marker = f"/*{name}*/"
        if page.count(marker) != 1 or "</script" in text.lower():
            raise ValueError(f"не удаётся вставить {name} в страницу")
        page = page.replace(marker, "\n" + text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Сборка HTML-игры")
    parser.add_argument("--out", type=Path, default=Path("out/seabattle.html"))
    print(build(parser.parse_args(argv).out))


if __name__ == "__main__":
    main()
