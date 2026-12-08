"""Bound the number of model calls and pending requests in this application worker."""
from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import Future
from threading import Lock

from starlette.requests import ClientDisconnect
from starlette.types import Receive


class ModelBusy(Exception):
    """The waiting room is full or the client waited longer than configured."""


class GenerationSlot:
    def __init__(self, gate: GenerationCapacity) -> None:
        self._gate = gate

    def release(self) -> None:
        self._gate.release(self)


class GenerationCapacity:
    def __init__(self, max_active: int, max_queued: int, wait_seconds: float) -> None:
        self.max_active = max_active
        self.max_queued = max_queued
        self.wait_seconds = wait_seconds
        # Requests in different ASGI loops still share this worker's model budget.
        self._lock = Lock()
        self._slots: set[GenerationSlot] = set()
        self._waiting: deque[Future[GenerationSlot]] = deque()

    @property
    def occupancy(self) -> tuple[int, int]:
        with self._lock:
            return len(self._slots), len(self._waiting)

    def _available(self) -> GenerationSlot | None:
        if len(self._slots) >= self.max_active:
            return None
        slot = GenerationSlot(self)
        self._slots.add(slot)
        return slot

    def try_acquire(self) -> GenerationSlot | None:
        with self._lock:
            return self._available()

    def release(self, slot: GenerationSlot) -> None:
        with self._lock:
            if slot in self._slots:
                self._slots.remove(slot)
                if self._waiting:
                    # Transfer ownership before waking the oldest waiter. A new
                    # arrival can never overtake it, even on another event loop.
                    successor = GenerationSlot(self)
                    self._slots.add(successor)
                    self._waiting.popleft().set_result(successor)

    async def acquire(self, receive: Receive) -> GenerationSlot:
        with self._lock:
            slot = self._available()
            if slot is not None:
                return slot
            if len(self._waiting) >= self.max_queued:
                raise ModelBusy
            ticket: Future[GenerationSlot] = Future()
            self._waiting.append(ticket)
        ready = asyncio.wrap_future(ticket)
        disconnected = asyncio.create_task(wait_for_disconnect(receive))
        try:
            try:
                done, _ = await asyncio.wait(
                    (ready, disconnected), timeout=self.wait_seconds, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                disconnected.cancel()
                await asyncio.gather(disconnected, return_exceptions=True)
            if disconnected in done:
                raise ClientDisconnect
            if ready not in done:
                raise ModelBusy
            return ready.result()
        except BaseException:
            # A release can hand us a slot during cancellation or timeout.
            # Return that slot instead of silently losing capacity.
            with self._lock:
                if not ticket.done():
                    self._waiting.remove(ticket)
                    raise
            ticket.result().release()
            raise


async def wait_for_disconnect(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass
