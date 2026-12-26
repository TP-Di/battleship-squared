"""Процесс, в котором арена запускает чужого бота. Обмен – строки JSON."""
from __future__ import annotations

import json
import os
import resource
import runpy
import sys
import time
import traceback

import numpy as np

from . import botkit  # noqa: F401  бот импортирует заготовку; модуль уже загружен

MEMORY = 2 << 30


def _plain(value):
    """Приводит ответ бота к обычным типам: numpy-числа и массивы JSON не знает."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(_plain(k)): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    return value


def main() -> None:
    # Настоящий вывод занят обменом; print бота уходит в никуда.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    bot = None
    module = None
    for line in sys.stdin:
        message = json.loads(line)
        try:
            if bot is None:
                module = module or runpy.run_path(sys.argv[1])
                bot = module["Bot"](message["info"], message["seed"])
            for event in message["events"]:
                bot.observe(event)
            answer = {"value": _plain(getattr(bot, message["ask"])(*message["args"])),
                      "cpu": time.process_time()}
            text = json.dumps(answer)
        except Exception as error:
            where = traceback.extract_tb(error.__traceback__)[-1]
            text = json.dumps({"error": f"{type(error).__name__}: {error} (строка {where.lineno})",
                               "cpu": time.process_time()})
        out.write(text + "\n")
        out.flush()


if __name__ == "__main__":
    main()
