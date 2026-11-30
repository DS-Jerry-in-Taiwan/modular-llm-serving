"""Owned resident engine lifecycle; transport and provider adapters plug in later."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import inspect
import threading
import time
from typing import Any, Callable, Hashable, Protocol


class EngineState(str, Enum):
    STOPPED = "stopped"; STARTING = "starting"; READY = "ready"; STOPPING = "stopping"; FAILED = "failed"


class SupervisorError(RuntimeError): pass


class Engine(Protocol):
    def start(self) -> None: ...
    def ready(self) -> bool: ...
    def stop(self) -> None: ...


#: Profile used by ``start()`` and by legacy zero-argument factories: the
#: single text engine served before engine profiles existed.
TEXT_PROFILE = "text"


@dataclass(frozen=True)
class EngineEvent:
    """One engine lifecycle event, recorded after it took effect.

    ``kind`` is ``"start"`` (engine ready), ``"stop"`` or ``"switch"``.  A
    switch event is recorded once the new engine is ready; ``from_profile`` is
    the profile key of the engine it replaced, ``started_at`` when the switch
    began (so ``at - started_at`` is the switch duration).  ``reason`` labels a
    stop (``"switch"``, ``"idle"``, ``"stop"``, ``"failed"``, ``"restart"``).
    Times come from the supervisor's clock.
    """

    kind: str
    profile: Hashable
    at: float
    from_profile: Hashable | None = None
    started_at: float | None = None
    reason: str | None = None


def profile_key(profile: Any) -> Hashable:
    """Stable identity of an engine profile.

    Profiles are opaque to the supervisor.  An object with a ``config_id``
    attribute is identified by it (two profiles with the same config ID are the
    same profile); any other hashable value is its own identity.
    """
    return getattr(profile, "config_id", profile)


def _accepts_no_arguments(factory: Callable) -> bool:
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return False
    try:
        signature.bind(None)
    except TypeError:
        try:
            signature.bind()
        except TypeError:
            return False
        return True
    return False


class ResidentSupervisor:
    """Own exactly one engine, built for one engine profile at a time.

    ``factory(profile) -> Engine`` builds an engine for a profile.  A legacy
    zero-argument factory is still accepted and serves only ``default_profile``.
    Terminal state changes happen after stop returns, and an engine switch
    stops the old engine fully before the new one is created, so two engines
    are never alive at once.

    An *engine switch* is an ``ensure`` that replaces a resident engine of a
    different profile.  Starting an engine when none is resident (first start,
    after an idle release or a failure) is not a switch.  ``switch_count`` and
    ``events`` expose this for tests and run evidence.
    """
    def __init__(self, factory, *, default_profile: Any = TEXT_PROFILE,
                 clock: Callable[[], float] = time.monotonic):
        self._legacy = _accepts_no_arguments(factory)
        self._factory = factory; self._default_profile = default_profile
        self._engine = None; self._profile = None
        self._state = EngineState.STOPPED; self._lock = threading.RLock()
        self._clock = clock; self._events: list[EngineEvent] = []; self._switch_count = 0

    # The read-only views below do not take ``_lock``: ``ensure`` holds it for
    # the whole engine start (minutes for a model load), and status readers
    # such as ``/api/v2/info`` must not wait for that.  Each view reads
    # single attributes (atomic under the GIL), so it may be one transition
    # old, never torn.

    @property
    def switch_count(self) -> int:
        """Number of completed engine switches (old engine stopped, new one ready)."""
        return self._switch_count

    @property
    def events(self) -> tuple[EngineEvent, ...]:
        """Snapshot of the engine lifecycle event log, oldest first."""
        return tuple(self._events)

    @property
    def state(self) -> EngineState:
        return self._state

    @property
    def current_profile(self) -> Any:
        """Profile of the ready resident engine, or ``None`` when none is ready."""
        state, profile = self._state, self._profile
        return profile if state is EngineState.READY else None

    def start(self) -> None:
        """Start the default profile unless an engine is already ready."""
        with self._lock:
            if self._state is EngineState.READY: return
            self._start_locked(self._default_profile)

    def ensure(self, profile: Any) -> Engine:
        """Return a ready engine for ``profile``, switching engines if needed.

        Same profile already ready: reused without restart.  Otherwise the
        owned engine (if any) is stopped first; if that stop fails the switch
        is abandoned in ``FAILED``.  A failed start leaves ``FAILED`` with no
        owned engine.
        """
        with self._lock:
            if (self._state is EngineState.READY and self._engine is not None
                    and profile_key(self._profile) == profile_key(profile)):
                return self._engine
            if self._state in {EngineState.STARTING, EngineState.STOPPING}: raise SupervisorError("engine transition in progress")
            previous = None; began = None
            if self._engine is not None:
                previous = profile_key(self._profile); began = self._clock()
                self._stop_locked("switch")
            self._start_locked(profile)
            if previous is not None:
                self._switch_count += 1
                self._events.append(EngineEvent("switch", profile_key(profile), self._clock(),
                                                from_profile=previous, started_at=began))
            return self._engine

    def _build(self, profile):
        if not self._legacy: return self._factory(profile)
        if profile_key(profile) != profile_key(self._default_profile):
            raise SupervisorError("engine factory does not accept profiles")
        return self._factory()

    def _start_locked(self, profile) -> None:
        if self._state in {EngineState.STARTING, EngineState.STOPPING}: raise SupervisorError("engine transition in progress")
        self._state = EngineState.STARTING
        engine = None
        try:
            engine = self._build(profile)
            if self._engine is not None: raise SupervisorError("owned engine already exists")
            self._engine = engine; self._profile = profile
            engine.start()
            if not engine.ready(): raise SupervisorError("engine is not ready")
            self._state = EngineState.READY
            self._events.append(EngineEvent("start", profile_key(profile), self._clock()))
        except Exception:
            self._state = EngineState.FAILED
            try:
                if engine is not None: engine.stop()
            finally:
                if self._engine is engine: self._engine = None; self._profile = None
            raise

    def mark_failed(self, engine: Engine) -> None:
        """Record that the owned ``engine`` broke while serving a job.

        Used when an engine could not restart itself (for example after an
        out-of-memory error).  The engine is stopped and the supervisor goes to
        ``FAILED`` with no owned engine, so the next ``ensure`` starts a fresh
        one.  A call for an engine the supervisor no longer owns does nothing.
        """
        with self._lock:
            if engine is None or engine is not self._engine: return
            profile = self._profile
            try:
                engine.stop()
            except Exception:
                pass  # the engine is already broken; FAILED is recorded either way
            finally:
                self._engine = None; self._profile = None; self._state = EngineState.FAILED
            self._events.append(EngineEvent("stop", profile_key(profile), self._clock(), reason="failed"))

    def restart_if_unhealthy(self, engine: Engine) -> bool:
        """Restart the owned ``engine`` between jobs when it reports ``needs_restart``.

        The queue calls this after a job ends, so a restart after an
        out-of-memory error or a lost interrupt is not charged to the next
        job.  The same engine is stopped and started again (events: ``stop``
        with reason ``"restart"``, then ``start``).  A failed restart stops the
        engine and leaves ``FAILED`` with no owned engine (a ``stop`` event
        with reason ``"failed"``); the next ``ensure`` starts a fresh one.
        Returns whether a restart was attempted.  Engines without a
        ``needs_restart`` attribute, and engines the supervisor no longer
        owns, are left alone.
        """
        with self._lock:
            if engine is None or engine is not self._engine or self._state is not EngineState.READY: return False
            if not getattr(engine, "needs_restart", False): return False
            key = profile_key(self._profile)
            self._state = EngineState.STARTING
            try:
                engine.stop()
                self._events.append(EngineEvent("stop", key, self._clock(), reason="restart"))
                engine.start()
                if not engine.ready(): raise SupervisorError("engine is not ready")
            except Exception:
                try:
                    engine.stop()
                except Exception:
                    pass  # the engine is already broken; FAILED is recorded either way
                self._engine = None; self._profile = None; self._state = EngineState.FAILED
                self._events.append(EngineEvent("stop", key, self._clock(), reason="failed"))
                return True
            self._state = EngineState.READY
            self._events.append(EngineEvent("start", key, self._clock()))
            return True

    def require_ready(self) -> Engine:
        with self._lock:
            if self._state is not EngineState.READY or self._engine is None: raise SupervisorError("engine is not ready")
            return self._engine

    def stop(self, *, reason: str = "stop") -> None:
        """Stop the owned engine; ``reason`` labels the recorded stop event."""
        with self._lock:
            if self._state is EngineState.STOPPED: return
            if self._state is EngineState.STOPPING: return
            self._stop_locked(reason)

    def _stop_locked(self, reason: str = "stop") -> None:
        engine = self._engine; profile = self._profile; self._state = EngineState.STOPPING
        try:
            if engine is not None: engine.stop()
        except Exception:
            self._state = EngineState.FAILED
            raise
        self._engine = None; self._profile = None; self._state = EngineState.STOPPED
        if engine is not None:
            self._events.append(EngineEvent("stop", profile_key(profile), self._clock(), reason=reason))
