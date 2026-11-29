"""Owned resident engine lifecycle; transport and provider adapters plug in later."""
from __future__ import annotations

from enum import Enum
import inspect
import threading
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
    """
    def __init__(self, factory, *, default_profile: Any = TEXT_PROFILE):
        self._legacy = _accepts_no_arguments(factory)
        self._factory = factory; self._default_profile = default_profile
        self._engine = None; self._profile = None
        self._state = EngineState.STOPPED; self._lock = threading.RLock()

    @property
    def state(self) -> EngineState:
        with self._lock: return self._state

    @property
    def current_profile(self) -> Any:
        """Profile of the ready resident engine, or ``None`` when none is ready."""
        with self._lock:
            return self._profile if self._state is EngineState.READY else None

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
            if self._engine is not None: self._stop_locked()
            self._start_locked(profile)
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
        except Exception:
            self._state = EngineState.FAILED
            try:
                if engine is not None: engine.stop()
            finally:
                if self._engine is engine: self._engine = None; self._profile = None
            raise

    def require_ready(self) -> Engine:
        with self._lock:
            if self._state is not EngineState.READY or self._engine is None: raise SupervisorError("engine is not ready")
            return self._engine

    def stop(self) -> None:
        with self._lock:
            if self._state is EngineState.STOPPED: return
            if self._state is EngineState.STOPPING: return
            self._stop_locked()

    def _stop_locked(self) -> None:
        engine = self._engine; self._state = EngineState.STOPPING
        try:
            if engine is not None: engine.stop()
        except Exception:
            self._state = EngineState.FAILED
            raise
        self._engine = None; self._profile = None; self._state = EngineState.STOPPED
