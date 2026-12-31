"""Ход сбора в stderr: строка состояния в терминале, редкие записи — в файле или журнале.

Показывает не только долю выполненного, но и признаки жизни: давно ли был ответ, сколько запросов ждут
ответа, идёт ли пауза из-за 429. Строку перерисовывает таймер, поэтому она меняется и без новых ответов.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import sys
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from backend_fingerprint.client import ChatClient

REDRAW_S = 0.5
PLAIN_EVERY_S = 30.0   # без терминала: одна строка в полминуты
SILENCE_S = 30.0       # дольше — строка прямо говорит, что ответа нет
BAR = 20
SPINNER = "|/-\\"


def clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"


class Tracker:
    """Состояние одного сбора. Сам ничего не печатает, поэтому collect может вести его всегда."""

    def __init__(self, label: str = ""):
        self.label = label
        self.started = time.monotonic()
        self.stage = "подготовка"
        self.repeat = False
        self.done = self.total = self.errors = 0
        self._client: ChatClient | None = None

    def begin(self, client: ChatClient) -> None:
        self._client, self.stage, self.done, self.total, self.errors = client, "подготовка", 0, 0, 0

    def plan(self, total: int) -> None:
        self.done, self.total = 0, total

    def step(self) -> None:
        self.done = min(self.done + 1, self.total)

    @property
    def share(self) -> float:
        return self.done / self.total if self.total else 0.0

    def health(self) -> list[str]:
        """Признаки жизни, самые важные — первыми: длинная строка обрезается справа."""
        if self._client is None:
            return []
        a, out = self._client.activity, []
        pause = self._client.gate.pause_left()
        if pause >= 1:
            out.append(f"429, пауза {pause:.0f} с")
        elif self._client.gate.slowed:
            out.append("темп снижен")
        silence = time.monotonic() - max(a.last_reply or 0.0, self.started)
        if a.in_flight and silence >= SILENCE_S:
            out.append(f"ответа нет {clock(silence)}")
        elif a.last_reply:
            out.append(f"ответ {silence:.0f} с назад")
        out.append(f"ждём {a.in_flight}")
        if self.errors:
            out.append(f"ошибок {self.errors}")
        if a.retries:
            out.append(f"повторов {a.retries}")
        return out

    def render(self, *, bar: tuple[str, str] | None = None) -> str:
        stage = ("повторный снимок: " if self.repeat else "") + self.stage
        head = []
        if self.total:
            if bar:
                filled = int(BAR * self.share)
                head.append(bar[0] * filled + bar[1] * (BAR - filled))
            head.append(f"{int(100 * self.share)}% {self.done}/{self.total}")
        head.append(clock(time.monotonic() - self.started))
        return " · ".join([" ".join(head), stage, *self.health()])


class Display:
    """Вывод хода сбора. Сбой вывода не должен останавливать сбор."""

    def __init__(self, stream: TextIO | None = None, *, enabled: bool = True):
        self.stream = stream or sys.stderr
        self.enabled = enabled
        self.live = enabled and self.stream.isatty() and os.environ.get("TERM") != "dumb"
        utf = "utf" in (getattr(self.stream, "encoding", None) or "").lower()
        self._bar = ("█", "░") if utf else ("#", "-")
        self._trackers: list[Tracker] = []
        self._task: asyncio.Task[None] | None = None
        self._handlers: list[logging.Handler] = []
        self._shown = False
        self._tick = 0

    @contextlib.contextmanager
    def track(self, label: str = "") -> Iterator[Tracker]:
        tracker = Tracker(label)
        self._trackers.append(tracker)
        try:
            yield tracker
        finally:
            self._trackers.remove(tracker)

    def say(self, message: str) -> None:
        """Обычная строка: строка состояния стирается и потом рисуется заново под ней."""
        self._clear()
        self._write(message + "\n")

    def line(self) -> str:
        if len(self._trackers) == 1:
            t = self._trackers[0]
            return (f"{t.label}: " if t.label else "") + t.render(bar=self._bar if self.live else None)
        return " | ".join(f"{t.label} {int(100 * t.share)}%"
                          + (f", {h[0]}" if (h := t.health()) else "") for t in self._trackers)

    def _write(self, text: str) -> None:
        if not self.enabled:
            return
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError):  # терминал закрыт
            self.enabled = False

    def _clear(self) -> None:
        if self._shown:
            self._write("\r\x1b[K")
            self._shown = False

    def draw(self) -> None:
        if not self._trackers:
            self._clear()
            return
        if not self.live:
            self._write(f"{self.line()}\n")
            return
        self._tick += 1
        text = f"{SPINNER[self._tick % len(SPINNER)]} {self.line()}"
        width = max(20, shutil.get_terminal_size().columns - 1)  # перенос на вторую строку уже не стереть
        self._write("\r" + (text if len(text) <= width else text[:width - 1] + "…") + "\x1b[K")
        self._shown = True

    def filter(self, _record: logging.LogRecord) -> bool:
        """Фильтр обработчиков logging: убирает строку состояния перед записью журнала."""
        self._clear()
        return True

    async def _loop(self) -> None:
        while self.enabled:
            await asyncio.sleep(REDRAW_S if self.live else PLAIN_EVERY_S)
            self.draw()

    async def __aenter__(self) -> "Display":
        if self.enabled:
            if self.live:
                self._handlers = list(logging.getLogger().handlers)
                for h in self._handlers:
                    h.addFilter(self.filter)
            self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        for h in self._handlers:
            h.removeFilter(self.filter)
        self._clear()
