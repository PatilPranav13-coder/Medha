"""Optional input/action policy seam for the separate safety implementation.

The default performs no classification and permits the input. A deployment may
inject an asynchronous policy into AgentWorker. It receives only an owner goal
or a canonical, validated tool proposal; an allow never grants tool permission
or replaces approval, budget, or sandbox controls. This is not an output filter.

Hooks are trusted application code and must cooperate with asyncio cancellation.
They must not log input text, return credentials, or block the event loop. This
module never imports or changes the repository's existing safety classifier.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

DEFAULT_SAFETY_TIMEOUT_SECONDS = 5.0
MAX_SAFETY_MESSAGE_BYTES = 1_048_576 + 4096


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    allowed: bool


SafetyHook = Callable[[str], Awaitable[SafetyDecision]]


class SafetyCheckError(Exception):
    def __init__(self, code: str):
        self.code = code if code in {"safety_blocked", "safety_unavailable"} else "safety_unavailable"
        super().__init__(self.code)


async def safety_check(message: str) -> SafetyDecision:
    """Default no-op hook. Its presence does not claim any measured safety capability."""
    return SafetyDecision(allowed=True)


def _consume(task: asyncio.Task) -> None:
    # A timed-out hook can finish during cancellation. Retrieve its exception so
    # asyncio cannot later log policy input embedded in an arbitrary exception.
    if not task.cancelled():
        task.exception()


async def evaluate_safety(
    message: str,
    hook: SafetyHook | None = None,
    *,
    timeout_seconds: float = DEFAULT_SAFETY_TIMEOUT_SECONDS,
) -> None:
    """Permit only an explicit valid allow before the deadline; otherwise stop.

    asyncio.wait_for can return a value if a callback suppresses cancellation.
    A separate deadline and discarded late results prevent that from authorizing
    work here. No decision or original exception text is persisted or prompted.
    """
    callback = safety_check if hook is None else hook
    task = None
    try:
        if (
            not isinstance(message, str)
            or len(message.encode("utf-8")) > MAX_SAFETY_MESSAGE_BYTES
            or type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 30
            or not (
                inspect.iscoroutinefunction(callback)
                or inspect.iscoroutinefunction(getattr(callback, "__call__", None))
            )
        ):
            raise SafetyCheckError("safety_unavailable")
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        task = asyncio.create_task(callback(message))
        done, _ = await asyncio.wait({task}, timeout=timeout_seconds)
        if not done or asyncio.get_running_loop().time() > deadline:
            if not task.done():
                task.cancel()
            task.add_done_callback(_consume)
            raise SafetyCheckError("safety_unavailable")
        if task.cancelled():
            raise SafetyCheckError("safety_unavailable")
        try:
            decision = task.result()
        except Exception:
            raise SafetyCheckError("safety_unavailable") from None
        if type(decision) is not SafetyDecision or type(decision.allowed) is not bool:
            raise SafetyCheckError("safety_unavailable")
        if not decision.allowed:
            raise SafetyCheckError("safety_blocked")
    except asyncio.CancelledError:
        if task is not None and not task.done():
            task.cancel()
            task.add_done_callback(_consume)
        raise
    except SafetyCheckError:
        raise
    except Exception:
        raise SafetyCheckError("safety_unavailable") from None
