"""Сервер игры: собирается в один файл и связывает двух игроков."""
import asyncio
import base64
import gzip
import os
import re
import runpy
import struct

import pytest

from seabattle.web import build, build_server


@pytest.fixture(scope="module")
def module(tmp_path_factory):
    folder = tmp_path_factory.mktemp("server")
    path = build_server(build(folder / "game.html"), folder / "game_server.py")
    return runpy.run_path(str(path))


def session(module, work):
    """Запускает сервер на свободном порту и выполняет work(server, port)."""
    async def run():
        page = module["zlib"].decompress(base64.b64decode(module["GAME"]))
        server = module["Server"](page)
        server.dress(["http://192.168.1.5:8000"])
        listener = await asyncio.start_server(server.serve, "127.0.0.1", 0)
        async with listener:
            await asyncio.wait_for(work(server, listener.sockets[0].getsockname()[1]), 20)
    asyncio.run(run())


async def ask(port, text):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(text.encode() + b"\r\n\r\n")
    answer = await reader.read()
    writer.close()
    return answer


class Player:
    @classmethod
    async def join(cls, server, port, seat, table="/", build=None):
        me = cls()
        me.reader, me.writer = await asyncio.open_connection("127.0.0.1", port, limit=1 << 22)
        me.writer.write((f"GET {table}?build={build or server.build}&seat={seat} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n"
                         "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n").encode())
        head = await me.reader.readuntil(b"\r\n\r\n")
        assert b" 101 " in head and b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" in head     # пример из RFC 6455
        return me

    def say(self, text, code=1, last=True):
        data, mask = text.encode(), os.urandom(4)
        size = bytes([128 | len(data)]) if len(data) < 126 else struct.pack("!BH", 254, len(data)) if len(data) < 65536 else struct.pack("!BQ", 255, len(data))
        self.writer.write(bytes([(128 if last else 0) | code]) + size + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    async def hear(self):
        """Следующее сообщение; код закрытия – числом, оборванная связь – None."""
        try:
            first, size = await self.reader.readexactly(2)
            if size > 125:
                size = int.from_bytes(await self.reader.readexactly(2 if size == 126 else 8), "big")
            data = await self.reader.readexactly(size)
        except (EOFError, OSError):
            return None
        return int.from_bytes(data, "big") if first & 15 == 8 else data.decode()


def test_page_is_served(module):
    async def work(server, port):
        plain = await ask(port, "GET / HTTP/1.1")
        assert b" 200 " in plain and b"window.SEA_SERVER=" in plain and b"192.168.1.5" in plain
        packed = await ask(port, "GET /stol HTTP/1.1\r\nAccept-Encoding: gzip")
        assert gzip.decompress(packed.partition(b"\r\n\r\n")[2]) == plain.partition(b"\r\n\r\n")[2]
        assert b" 404 " in await ask(port, "GET /favicon.ico HTTP/1.1")
        assert b" 404 " in await ask(port, "GET /../../etc/passwd HTTP/1.1")
        assert b" 405 " in await ask(port, "POST / HTTP/1.1")
        assert await ask(port, "мусор") == b""
    session(module, work)


def test_two_players_meet_and_talk(module):
    async def work(server, port):
        a = await Player.join(server, port, "a")
        assert await a.hear() == "-"
        b = await Player.join(server, port, "b")
        now = await a.hear()
        assert re.fullmatch(r"\+\d+", now) and await b.hear() == now
        n = now[1:]
        for text in ("привет", "я" * 100, "x" * 70_000):
            a.say(f"{n}|{text}")
            assert await b.hear() == f"{n}|{text}"
        b.say(f"{n}|по", last=False)
        b.say("частям", code=0)
        assert await a.hear() == f"{n}|почастям"

        third = await Player.join(server, port, "c")
        assert await third.hear() == module["FULL"]
        other = await Player.join(server, port, "c", table="/%D0%B4%D0%B0%D1%87%D0%B0")
        assert await other.hear() == "-"
        old = await Player.join(server, port, "d", table="/z", build="old")
        assert await old.hear() == module["OLD"]

        b.writer.close()
        assert await a.hear() == "-"
        back = await Player.join(server, port, "b")
        fresh = await a.hear()
        assert fresh != now and await back.hear() == fresh
        a.say(f"{n}|опоздавшее")                       # послано до обрыва: доставлять нельзя
        a.say(f"{fresh[1:]}|новое")
        assert await back.hear() == f"{fresh[1:]}|новое"

        again = await Player.join(server, port, "a")    # тот же игрок, а старая связь ещё числится живой
        newest = await again.hear()
        assert newest.startswith("+") and await back.hear() == newest and await a.hear() is None
        again.say("x" * (module["MOST_MESSAGE"] + 1))
        assert await back.hear() == "-"
        back.writer.close()
        other.writer.close()
        for _ in range(100):
            if not server.tables and not server.clients:
                break
            await asyncio.sleep(0.02)
        assert not server.tables and not server.clients
    session(module, work)


def test_silent_player_is_dropped(module):
    async def work(server, port):
        play = server.play.__func__.__globals__
        kept = play["SILENCE"], play["BEAT"]
        play["SILENCE"], play["BEAT"] = 0.4, 0.1
        try:
            a, b = await Player.join(server, port, "a"), await Player.join(server, port, "b")
            assert await b.hear() == "+1"
            while (word := await b.hear()) == ".":      # b отвечает на проверку связи, a молчит
                b.say(".")
            assert word == "-" and a
        finally:
            play["SILENCE"], play["BEAT"] = kept
    session(module, work)
