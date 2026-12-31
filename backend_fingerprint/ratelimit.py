"""Общий для всех параллельных запросов ограничитель темпа.

429 относится к ключу, а не к отдельному запросу. Поэтому пауза общая, а темп
снижается сам: лимит провайдера обычно неизвестен.
"""
from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

MIN_PENALTY_S = 0.25   # первый 429 без заданного rpm: не чаще 4 запросов в секунду
MAX_INTERVAL_S = 30.0
RECOVERY = 0.98        # после каждого успеха интервал понемногу сокращается


def retry_after_s(headers: Mapping[str, str]) -> float | None:
    """Retry-After: секунды или HTTP-дата; retry-after-ms — нестандартный, но частый вариант."""
    try:
        if ms := headers.get("retry-after-ms"):
            return max(0.0, float(ms) / 1000)
        raw = headers.get("retry-after")
        if not raw:
            return None
        try:
            return max(0.0, float(raw))
        except ValueError:
            when = parsedate_to_datetime(raw)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


class RateGate:
    def __init__(self, rpm: float | None = None):
        if rpm is not None and not rpm > 0:
            raise ValueError("rpm должен быть больше нуля")
        self.base_interval = 60.0 / rpm if rpm else 0.0
        self.interval = self.base_interval
        self.hits = 0        # сколько раз получен 429
        self._next = 0.0
        self._paused_until = 0.0
        self._last_penalty = float("-inf")

    async def wait(self) -> float:
        """Ждёт своей очереди, возвращает момент отправки (для penalize)."""
        while True:
            now = time.monotonic()
            if now < self._paused_until:
                await asyncio.sleep(self._paused_until - now)
                continue
            if now >= self._next:
                self._next = now + self.interval
                return now
            await asyncio.sleep(self._next - now)

    @property
    def slowed(self) -> bool:
        """Темп заметно снижен после 429, поэтому запросы уходят с промежутками."""
        return self.interval >= self.base_interval + MIN_PENALTY_S

    def pause_left(self) -> float:
        """Сколько секунд осталось до конца общей паузы после 429."""
        return max(0.0, self._paused_until - time.monotonic())

    def penalize(self, sent_at: float, delay: float) -> None:
        self.hits += 1
        now = time.monotonic()
        self._paused_until = max(self._paused_until, now + delay)
        # Запросы, ушедшие до прошлого снижения, говорят о старом темпе: дважды не наказываем.
        if sent_at > self._last_penalty:
            self.interval = min(MAX_INTERVAL_S, max(self.interval * 2, MIN_PENALTY_S))
            self._last_penalty = now

    def success(self) -> None:
        if self.interval > self.base_interval:
            self.interval = max(self.base_interval, self.interval * RECOVERY)


def default_delay(attempt: int) -> float:
    return min(60.0, 2.0 * 2**attempt) * (0.75 + random.random() / 2)
