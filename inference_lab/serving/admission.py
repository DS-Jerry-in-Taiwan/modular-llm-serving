"""Bounded, local admission for the V2 resident inference engine.

The queue deliberately owns request admission and lifecycle bookkeeping, but not
the engine lifecycle.  :class:`ResidentSupervisor` remains the owner of the
engine; a worker starts it (when necessary) and obtains the ready engine through
``require_ready`` before invoking the injected deterministic runner.

This is a process-local seam for the V2 service.  It is intentionally not a
distributed queue and does not pretend to make an arbitrary, non-cooperative
engine cancellable.  Runners receive a ``threading.Event`` and must observe it
at useful interruption points.  A request becomes terminal only after its
runner and the optional cleanup hook have returned.

Media engines may additionally expose an optional ``interrupt()`` hook (see
:data:`INTERRUPT_HOOK`).  When the active media job is cancelled or its
deadline expires, the queue sets the job's cancel event and then calls
``engine.interrupt()`` once, outside the queue lock, so a non-cooperative
engine (ComfyUI ``POST /interrupt``) actually frees the GPU.

Request IDs: text and media share one request-ID namespace.  A request ID that
is already known (queued, running or terminal) is rejected with
:class:`DuplicateRequestId`, whose code is ``idempotency_conflict`` so the
media contract, ``HttpMediaClient`` and the HTTP route (409) need no new code;
a retry that should return the existing job must carry the same idempotency
key and payload.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import inspect
import logging
import math
import threading
import time
from typing import Any, Callable, Deque

from inference_lab.media_contract import ENGINE_START_FAILED, MediaGenerationRequest, request_fingerprint
from inference_lab.v2_contracts import InferenceRequest

from .supervisor import TEXT_PROFILE, EngineState, ResidentSupervisor

_LOG = logging.getLogger(__name__)


class AdmissionError(RuntimeError):
    """Base error for admission and request execution failures."""


class AdmissionRejected(AdmissionError):
    """The request did not enter the queue.

    ``code`` is stable enough for a transport adapter to map to an error
    envelope, while the exception itself remains useful to local callers.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class DuplicateRequestId(AdmissionRejected):
    """The request ID is already bound to another (text or media) job.

    It reuses the ``idempotency_conflict`` code: the request ID is an identity
    key exactly like an idempotency key, and a clash is a non-retryable 409.
    """

    def __init__(self, request_id: str) -> None:
        super().__init__("idempotency_conflict", "request_id is already in use")
        self.request_id = request_id


class AdmissionClosed(AdmissionRejected):
    def __init__(self) -> None:
        super().__init__("admission_closed", "admission queue is closed")


class AdmissionStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DEADLINE_EXCEEDED = "deadline_exceeded"

    @property
    def terminal(self) -> bool:
        return self in {
            AdmissionStatus.COMPLETED,
            AdmissionStatus.FAILED,
            AdmissionStatus.CANCELLED,
            AdmissionStatus.DEADLINE_EXCEEDED,
        }


@dataclass(frozen=True)
class AdmissionResult:
    """Immutable terminal (or observed) state returned by ``JobHandle.result``."""

    request_id: str
    run_id: str
    status: AdmissionStatus
    value: Any = None
    error: BaseException | None = None

    @property
    def terminal(self) -> bool:
        return self.status.terminal


#: Admission-time hook for media: ``validator(request) -> engine profile``.
#: It raises :class:`AdmissionRejected` (``unknown_config``,
#: ``unsupported_parameters``, ``asset_not_found``) to keep a request out.
MediaValidator = Callable[[MediaGenerationRequest], Any]
Request = InferenceRequest | MediaGenerationRequest

#: Name of the optional, zero-argument engine method the queue calls (once,
#: best effort) when the active media job is cancelled or its deadline expires.
INTERRUPT_HOOK = "interrupt"


@dataclass
class _Job:
    request: Request
    run_id: str
    deadline: float | None
    cancel_event: threading.Event
    done: threading.Event
    profile: Any = TEXT_PROFILE
    status: AdmissionStatus = AdmissionStatus.QUEUED
    value: Any = None
    error: BaseException | None = None
    cancellation_requested: bool = False
    deadline_requested: bool = False
    cleanup_done: bool = False
    #: Engine the job runs on, set once ``supervisor.ensure`` returned.
    engine: Any = None
    #: The runner has returned; no further engine interrupt may start.
    runner_done: bool = False
    interrupt_requested: bool = False
    interrupts_in_flight: int = 0
    #: Input asset IDs pinned at admission, released on the terminal state.
    pinned: tuple[str, ...] = ()

    @property
    def media(self) -> bool:
        return isinstance(self.request, MediaGenerationRequest)


def estimate_prompt_tokens(prompt: str) -> int:
    """Return a deterministic, conservative local token estimate.

    The real tokenizer is provider-specific and intentionally outside this
    admission seam.  Four UTF-8 bytes per token is a stable approximation for
    admission tests; deployments can inject their pinned tokenizer through
    ``token_counter``.
    """

    if not isinstance(prompt, str) or not prompt:
        return 0
    return max(1, (len(prompt.encode("utf-8")) + 3) // 4)


class JobHandle:
    """A thread-safe reference to one admitted request."""

    def __init__(self, queue: "AdmissionQueue", job: _Job):
        self._queue = queue
        self._job = job

    @property
    def request_id(self) -> str:
        return self._job.request.request_id

    @property
    def run_id(self) -> str:
        return self._job.run_id

    @property
    def request(self) -> Request:
        return self._job.request

    @property
    def profile(self) -> Any:
        """Engine profile this job runs on (``TEXT_PROFILE`` for text)."""
        return self._job.profile

    @property
    def idempotency_key(self) -> str | None:
        return self._job.request.idempotency_key

    @property
    def status(self) -> AdmissionStatus:
        with self._queue._condition:
            return self._job.status

    @property
    def done(self) -> bool:
        return self._job.done.is_set()

    def cancel(self) -> bool:
        """Request cancellation, returning whether this call changed state.

        Repeated cancellation is intentionally harmless and returns ``False``
        after the first request.  Active jobs remain non-terminal until the
        runner and cleanup hook return.
        """

        return self._queue.cancel(self.request_id)

    def result(self, timeout: float | None = None) -> AdmissionResult:
        if not self._job.done.wait(timeout):
            raise TimeoutError("inference request has not reached a terminal state")
        with self._queue._condition:
            return self._queue._result_locked(self._job)

    def wait(self, timeout: float | None = None) -> AdmissionResult:
        return self.result(timeout)


Runner = Callable[..., Any]
Cleanup = Callable[..., Any]


class AdmissionQueue:
    """FIFO admission with one active request and bounded queued backpressure.

    ``max_queue`` counts waiting requests, not the one active request.  A
    request's context budget is checked synchronously before it can start the
    supervisor or occupy a queue slot.  ``runner`` is called as
    ``runner(engine, request, cancel_event)``; for convenience, two- and
    one-argument runners and engine methods are accepted as well.

    Media requests (:class:`MediaGenerationRequest`) share the FIFO, the one
    active job and the request-ID/idempotency namespace.  Instead of token
    admission they pass ``media_validator``, which returns the engine profile
    the job needs; without a validator every media request is rejected as
    ``unknown_config``.  Media jobs run through ``media_runner(engine, request,
    cancel_event)`` or, by default, the engine's ``run`` method.  Before any
    job runs the worker calls ``supervisor.ensure(job_profile)``; text jobs use
    ``text_profile``.  Because only the worker calls ``ensure`` and it runs one
    job at a time, an engine switch happens only between jobs, never while a
    job is running.

    Idle release: once no job has been queued or running for ``idle_seconds``
    (default 600, ``None`` disables) measured on ``clock``, the worker stops
    the resident engine; the next job starts it again through ``ensure``.  The
    worker waits on its condition with a timeout computed from ``clock``,
    capped at ``idle_poll_seconds`` when given (so an injected clock that does
    not advance with real time is re-read).  :meth:`release_if_idle` performs
    the same check synchronously.

    Deadlines: media requests without ``deadline``/``timeout`` default to
    ``request.deadline_seconds``.  A watcher thread ends a *queued* job whose
    deadline passed as ``DEADLINE_EXCEEDED`` (removing it from the FIFO) and,
    for the *running* job, sets its cancel event and calls the engine's
    optional ``interrupt()`` hook (media only); the job ends
    ``DEADLINE_EXCEEDED`` once its runner returns.  The watcher re-reads
    ``clock`` at most every ``deadline_poll_seconds`` when given;
    :meth:`check_deadlines` performs the same check synchronously.

    Asset pins: ``media_assets`` (an object with ``pin(*ids)``/``unpin(*ids)``,
    such as ``AssetStore``) pins a media job's input assets inside the queue
    lock once the request is validated and admitted, and unpins them exactly
    once when the job reaches any terminal state.
    """

    def __init__(
        self,
        supervisor: ResidentSupervisor,
        *,
        context_size: int,
        max_queue: int = 16,
        runner: Runner | None = None,
        token_counter: Callable[[str], int] = estimate_prompt_tokens,
        cleanup: Cleanup | None = None,
        clock: Callable[[], float] = time.monotonic,
        media_validator: MediaValidator | None = None,
        media_runner: Runner | None = None,
        text_profile: Any = TEXT_PROFILE,
        idle_seconds: float | None = 600.0,
        idle_poll_seconds: float | None = None,
        deadline_poll_seconds: float | None = None,
        media_assets: Any = None,
    ) -> None:
        if not isinstance(supervisor, ResidentSupervisor):
            raise TypeError("supervisor must be a ResidentSupervisor")
        if type(context_size) is not int or context_size <= 0:
            raise ValueError("context_size must be a positive integer")
        if type(max_queue) is not int or max_queue < 0:
            raise ValueError("max_queue must be a non-negative integer")
        if not callable(token_counter) or (runner is not None and not callable(runner)):
            raise TypeError("token_counter and runner must be callable")
        if cleanup is not None and not callable(cleanup):
            raise TypeError("cleanup must be callable")
        if any(hook is not None and not callable(hook) for hook in (media_validator, media_runner)):
            raise TypeError("media_validator and media_runner must be callable")
        self._check_media_assets(media_assets)
        for name, value in (("idle_seconds", idle_seconds), ("idle_poll_seconds", idle_poll_seconds),
                            ("deadline_poll_seconds", deadline_poll_seconds)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be a positive finite number or None")

        self.supervisor = supervisor
        self.context_size = context_size
        self.max_queue = max_queue
        self.runner = runner
        self.token_counter = token_counter
        self.cleanup = cleanup
        self.clock = clock
        self.media_validator = media_validator
        self.media_runner = media_runner
        self.text_profile = text_profile
        self.idle_seconds = idle_seconds
        self.idle_poll_seconds = idle_poll_seconds
        self.deadline_poll_seconds = deadline_poll_seconds
        self.media_assets = media_assets
        self._idle_since = clock()
        lock = threading.RLock()
        self._condition = threading.Condition(lock)
        # Separate wake-up for the deadline watcher so ``notify()`` in submit
        # still reaches the worker.
        self._deadline_wakeup = threading.Condition(lock)
        self._pending: Deque[_Job] = deque()
        self._jobs: dict[str, _Job] = {}
        self._idempotency: dict[str, tuple[tuple[Any, ...], _Job]] = {}
        self._active: _Job | None = None
        self._closed = False
        self._worker = threading.Thread(target=self._work, name="v2-admission", daemon=True)
        self._worker.start()
        self._watcher = threading.Thread(target=self._watch_deadlines, name="v2-admission-deadlines", daemon=True)
        self._watcher.start()

    @staticmethod
    def _check_media_assets(media_assets: Any) -> None:
        if media_assets is not None and not all(
                callable(getattr(media_assets, name, None)) for name in ("pin", "unpin")):
            raise TypeError("media_assets must provide pin(*asset_ids) and unpin(*asset_ids)")

    def use_media_assets(self, media_assets: Any) -> None:
        """Attach the asset store whose pins protect media inputs.

        Attaching the same store again is harmless; replacing a different one
        is refused because existing pins would be released on the wrong store.
        """

        self._check_media_assets(media_assets)
        with self._condition:
            if self.media_assets is not None and self.media_assets is not media_assets:
                raise ValueError("queue already uses another media asset store")
            self.media_assets = media_assets

    @property
    def active(self) -> JobHandle | None:
        with self._condition:
            return JobHandle(self, self._active) if self._active is not None else None

    @property
    def queued(self) -> int:
        with self._condition:
            return sum(job.status is AdmissionStatus.QUEUED for job in self._pending)

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def submit(
        self,
        request: Request,
        *,
        deadline: float | None = None,
        timeout: float | None = None,
        prompt_tokens: int | None = None,
    ) -> JobHandle:
        """Admit a request or raise :class:`AdmissionRejected`.

        ``deadline`` is an absolute value from the queue's monotonic clock.
        ``timeout`` is a relative convenience and cannot be combined with it;
        media requests default to ``timeout=request.deadline_seconds``.
        An existing idempotency key returns its original handle, including
        after terminal completion; a changed request under that key is a
        conflict and is rejected.  A request ID already in use by any text or
        media job is rejected with :class:`DuplicateRequestId`.
        """

        media = isinstance(request, MediaGenerationRequest)
        if not media and not isinstance(request, InferenceRequest):
            raise TypeError("request must be an InferenceRequest or MediaGenerationRequest")
        if media and prompt_tokens is not None:
            raise ValueError("prompt_tokens applies to text requests only")
        if deadline is not None and timeout is not None:
            raise ValueError("deadline and timeout are mutually exclusive")
        if media and deadline is None and timeout is None:
            timeout = request.deadline_seconds
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout < 0:
                raise ValueError("timeout must be a non-negative number")
            deadline = self.clock() + timeout
        if deadline is not None and (isinstance(deadline, bool) or not isinstance(deadline, (int, float))):
            raise ValueError("deadline must be a monotonic timestamp")
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be a finite monotonic timestamp")

        fingerprint = self._fingerprint(request)
        if media:
            # Config-level validation may hash multi-GB model files, so it
            # runs outside the queue lock; the identity checks run again below.
            with self._condition:
                existing = self._existing_locked(request, fingerprint)
            if existing is not None:
                return existing
            profile = self._media_profile(request)
        with self._condition:
            existing = self._existing_locked(request, fingerprint)
            if existing is not None:
                return existing

            if deadline is not None and deadline <= self.clock():
                raise AdmissionRejected("deadline_exceeded", "request deadline has already expired")

            if not media:
                profile = self.text_profile
                tokens = self._prompt_tokens(request.prompt, prompt_tokens)
                if tokens + request.max_new_tokens > self.context_size:
                    raise AdmissionRejected(
                        "context_budget_exceeded",
                        f"request needs {tokens + request.max_new_tokens} tokens, context budget is {self.context_size}",
                    )
            # ``max_queue`` counts waiting work.  A zero-depth queue still
            # accepts a first request when the worker can take it directly;
            # once anything is pending or active, it applies backpressure.
            if len(self._pending) >= self.max_queue and (self._pending or self._active is not None):
                raise AdmissionRejected("queue_full", "inference admission queue is full")

            pinned = self._pin_inputs_locked(request) if media else ()
            job = _Job(
                request=request,
                run_id=request.request_id,
                deadline=deadline,
                cancel_event=threading.Event(),
                done=threading.Event(),
                profile=profile,
                pinned=pinned,
            )
            self._pending.append(job)
            self._jobs[request.request_id] = job
            if request.idempotency_key is not None:
                self._idempotency[request.idempotency_key] = (fingerprint, job)
            self._condition.notify()
            self._deadline_wakeup.notify_all()
            return JobHandle(self, job)

    def _existing_locked(self, request: Request, fingerprint: tuple[Any, ...]) -> JobHandle | None:
        """Idempotency, closed-queue and request-ID checks shared by both submit phases."""

        if request.idempotency_key is not None:
            previous = self._idempotency.get(request.idempotency_key)
            if previous is not None:
                old_fingerprint, job = previous
                if old_fingerprint != fingerprint:
                    raise AdmissionRejected("idempotency_conflict", "idempotency key is bound to another request")
                return JobHandle(self, job)
        if self._closed:
            raise AdmissionClosed()
        if request.request_id in self._jobs:
            raise DuplicateRequestId(request.request_id)
        return None

    def _pin_inputs_locked(self, request: MediaGenerationRequest) -> tuple[str, ...]:
        ids = tuple(ref.asset_id for ref in request.input_assets)
        if self.media_assets is None or not ids:
            return ()
        try:
            self.media_assets.pin(*ids)
        except Exception as exc:
            code = getattr(exc, "code", None)
            raise AdmissionRejected(code if isinstance(code, str) else "asset_not_found",
                                    "input asset could not be reserved") from exc
        return ids

    def cancel(self, request_id: str) -> bool:
        interrupt = None
        try:
            with self._condition:
                changed, interrupt = self._cancel_locked(request_id)
            return changed
        finally:
            self._send_interrupt(interrupt)

    def _cancel_locked(self, request_id: str) -> tuple[bool, Any]:
        job = self._jobs.get(request_id)
        if job is None or job.status.terminal:
            return False, None
        if job.status is AdmissionStatus.QUEUED:
            job.cancellation_requested = True
            job.cancel_event.set()
            try:
                self._pending.remove(job)
            except ValueError:
                # The worker may have dequeued it between the status check
                # and removal; in that case it will observe the event.
                pass
            self._finish_locked(job, AdmissionStatus.CANCELLED)
            self._condition.notify()
            self._deadline_wakeup.notify_all()
            return True, None
        if job.status is AdmissionStatus.RUNNING:
            if job.cancellation_requested:
                return False, None
            job.cancellation_requested = True
            job.cancel_event.set()
            return True, self._begin_interrupt_locked(job)
        return False, None

    def _begin_interrupt_locked(self, job: _Job) -> tuple[_Job, Callable[[], Any]] | None:
        """Reserve the one engine interrupt for a running media job, if possible."""

        if (not job.media or job.interrupt_requested or job.runner_done
                or job.status is not AdmissionStatus.RUNNING or job.engine is None):
            return None
        method = getattr(job.engine, INTERRUPT_HOOK, None)
        if not callable(method):
            return None
        job.interrupt_requested = True
        job.interrupts_in_flight += 1
        return job, method

    def _send_interrupt(self, reserved: tuple[_Job, Callable[[], Any]] | None) -> None:
        """Call a reserved interrupt outside the lock; failures are best effort."""

        if reserved is None:
            return
        job, method = reserved
        try:
            method()
        except Exception:
            # The cancel event is already set; a failed interrupt only means
            # the engine stops at its next cooperative check.
            pass
        finally:
            with self._condition:
                job.interrupts_in_flight -= 1
                self._condition.notify_all()

    def check_deadlines(self) -> int:
        """Expire queued and running jobs whose deadline passed; return how many.

        Queued jobs end ``DEADLINE_EXCEEDED`` immediately.  The running job
        gets its cancel event set and (media) its engine interrupted; it ends
        ``DEADLINE_EXCEEDED`` once its runner returns.
        """

        with self._condition:
            expired, interrupt = self._expire_due_locked()
        self._send_interrupt(interrupt)
        return expired

    def _expire_due_locked(self) -> tuple[int, Any]:
        now = self.clock()
        expired = 0
        for job in [job for job in self._pending
                    if job.status is AdmissionStatus.QUEUED and job.deadline is not None and job.deadline <= now]:
            self._pending.remove(job)
            job.deadline_requested = True
            job.cancel_event.set()
            self._finish_locked(job, AdmissionStatus.DEADLINE_EXCEEDED)
            expired += 1
        interrupt = None
        job = self._active
        if (job is not None and job.status is AdmissionStatus.RUNNING and not job.deadline_requested
                and job.deadline is not None and job.deadline <= now):
            job.deadline_requested = True
            job.cancel_event.set()
            interrupt = self._begin_interrupt_locked(job)
            expired += 1
        if expired:
            self._condition.notify_all()
        return expired, interrupt

    def _next_deadline_locked(self) -> float | None:
        deadlines = [job.deadline for job in self._pending
                     if job.status is AdmissionStatus.QUEUED and job.deadline is not None]
        job = self._active
        if job is not None and not job.deadline_requested and job.deadline is not None:
            deadlines.append(job.deadline)
        return min(deadlines) if deadlines else None

    def _watch_deadlines(self) -> None:
        while True:
            with self._condition:
                while True:
                    if self._closed and self._active is None and not self._pending:
                        return
                    expired, interrupt = self._expire_due_locked()
                    if interrupt is not None:
                        break
                    if expired:
                        continue
                    nearest = self._next_deadline_locked()
                    wait = None if nearest is None else max(0.0, nearest - self.clock())
                    if self.deadline_poll_seconds is not None:
                        wait = self.deadline_poll_seconds if wait is None else min(wait, self.deadline_poll_seconds)
                    self._deadline_wakeup.wait(wait)
            self._send_interrupt(interrupt)

    def get(self, request_id: str) -> JobHandle | None:
        with self._condition:
            job = self._jobs.get(request_id)
            return JobHandle(self, job) if job is not None else None

    def shutdown(self, *, stop_engine: bool = False, timeout: float | None = None) -> None:
        """Cancel waiting/active work and optionally stop the resident engine."""

        interrupt = None
        with self._condition:
            self._closed = True
            for job in self._pending:
                if job.status is AdmissionStatus.QUEUED:
                    job.cancel_event.set()
                    job.cancellation_requested = True
                    self._finish_locked(job, AdmissionStatus.CANCELLED)
            if self._active is not None and not self._active.status.terminal:
                self._active.cancel_event.set()
                self._active.cancellation_requested = True
                interrupt = self._begin_interrupt_locked(self._active)
            self._condition.notify_all()
            self._deadline_wakeup.notify_all()
        self._send_interrupt(interrupt)
        if timeout is not None:
            self._worker.join(timeout)
        else:
            self._worker.join()
        with self._condition:
            self._deadline_wakeup.notify_all()
        self._watcher.join(timeout)
        if stop_engine and self.supervisor.state is EngineState.READY:
            self.supervisor.stop()

    close = shutdown

    def release_if_idle(self) -> bool:
        """Stop the resident engine if the queue has been idle for ``idle_seconds``.

        Idle means no queued and no running job since the last job finished
        (or since the queue was created).  Returns whether an engine was
        stopped.  The check and the stop happen under the queue lock, so no
        job can start on the engine being released; the next job starts a
        fresh engine through ``supervisor.ensure``.
        """

        with self._condition:
            if self._idle_remaining_locked() != 0.0:
                return False
            if self.supervisor.state is not EngineState.READY:
                return False
            self.supervisor.stop(reason="idle")
            return True

    def _idle_remaining_locked(self) -> float | None:
        """Seconds until idle release is due; ``None`` when it cannot become due."""

        if self.idle_seconds is None or self._active is not None:
            return None
        if any(job.status is AdmissionStatus.QUEUED for job in self._pending):
            return None
        return max(0.0, self._idle_since + self.idle_seconds - self.clock())

    def _wait_for_work_locked(self) -> None:
        """Block until work arrives or the queue closes, releasing an idle engine."""

        while not self._pending and not self._closed:
            remaining = None
            if self.supervisor.state is EngineState.READY:
                remaining = self._idle_remaining_locked()
            if remaining == 0.0:
                try:
                    self.release_if_idle()
                except Exception:
                    # A failed stop leaves the supervisor FAILED (not READY);
                    # the next job's ``ensure`` reports and recovers from it.
                    pass
                continue
            if remaining is not None and self.idle_poll_seconds is not None:
                remaining = min(remaining, self.idle_poll_seconds)
            self._condition.wait(remaining)

    def _work(self) -> None:
        while True:
            with self._condition:
                self._wait_for_work_locked()
                if not self._pending and self._closed:
                    return
                job = self._pending.popleft()
                if job.status.terminal:
                    continue
                if job.deadline is not None and job.deadline <= self.clock():
                    self._finish_locked(job, AdmissionStatus.DEADLINE_EXCEEDED)
                    continue
                job.status = AdmissionStatus.RUNNING
                self._active = job
                self._deadline_wakeup.notify_all()
            self._execute(job)
            with self._condition:
                if self._active is job:
                    self._active = None
                self._idle_since = self.clock()
                self._condition.notify_all()
                self._deadline_wakeup.notify_all()

    def _execute(self, job: _Job) -> None:
        value: Any = None
        error: BaseException | None = None
        engine: Any = None

        # The deadline watcher interrupts this job while it runs.
        try:
            with self._condition:
                if job.deadline is not None and job.deadline <= self.clock():
                    job.deadline_requested = True
                    job.cancel_event.set()
            if not job.cancel_event.is_set():
                engine = self.supervisor.ensure(job.profile)
                with self._condition:
                    job.engine = engine
            if not job.cancel_event.is_set():
                value = self._invoke_runner(engine, job)
        except BaseException as exc:  # preserve runner failures in the result
            error = exc
        if (engine is not None and isinstance(job.request, MediaGenerationRequest)
                and getattr(error, "code", None) == ENGINE_START_FAILED):
            # The engine's fallback restart inside the job failed (the
            # between-job restart normally runs first): the supervisor must
            # not stay READY.
            self.supervisor.mark_failed(engine)

        with self._condition:
            # No interrupt may reach the engine once this job's work is over,
            # and one already sent must finish before the next job can start.
            job.runner_done = True
            while job.interrupts_in_flight:
                self._condition.wait()

            cancelled = job.cancellation_requested
            deadline = job.deadline_requested or (
                job.deadline is not None and job.deadline <= self.clock()
            )
            if deadline:
                job.deadline_requested = True
                job.cancel_event.set()
        try:
            if self.cleanup is not None:
                self._invoke_cleanup(job, value, error)
                job.cleanup_done = True
        except BaseException as exc:
            error = exc

        with self._condition:
            if deadline:
                status = AdmissionStatus.DEADLINE_EXCEEDED
            elif cancelled or job.cancel_event.is_set():
                status = AdmissionStatus.CANCELLED
            elif error is None:
                status = AdmissionStatus.COMPLETED
            else:
                status = AdmissionStatus.FAILED
            job.value = value
            job.error = error
            self._finish_locked(job, status)
        if engine is not None and isinstance(job.request, MediaGenerationRequest):
            # Restart an engine this job left unhealthy now, while the worker
            # is still busy with this job, so the restart is not counted in the
            # next job's run. Queue deadlines count from submit, so a waiting
            # job's clock still runs during the restart.
            try:
                self.supervisor.restart_if_unhealthy(engine)
            except Exception:
                # Engine start/stop errors are handled inside the supervisor
                # (it goes FAILED); anything reaching here is unexpected.  The
                # next job still recovers: a READY supervisor's engine uses its
                # in-run fallback restart, a FAILED one gets a fresh engine.
                _LOG.exception("between-job engine restart raised an unexpected error")

    def _invoke_runner(self, engine: Any, job: _Job) -> Any:
        if isinstance(job.request, MediaGenerationRequest):
            if self.media_runner is not None:
                return self._invoke_compatible(self.media_runner, engine, job.request, job.cancel_event)
            method = getattr(engine, "run", None)
            if callable(method):
                return self._invoke_compatible(method, job.request, job.cancel_event)
            raise AdmissionError("engine has no media run method")
        if self.runner is not None:
            return self._invoke_compatible(self.runner, engine, job.request, job.cancel_event)
        for name in ("generate", "infer", "complete"):
            method = getattr(engine, name, None)
            if callable(method):
                return self._invoke_compatible(method, job.request, job.cancel_event)
        if callable(engine):
            return self._invoke_compatible(engine, job.request, job.cancel_event)
        raise AdmissionError("engine has no generate/infer/complete runner")

    @staticmethod
    def _invoke_compatible(call: Callable[..., Any], *args: Any) -> Any:
        """Call local fake runners with 3-, 2-, or 1-argument signatures."""

        try:
            signature = inspect.signature(call)
        except (TypeError, ValueError):
            return call(*args)
        positional = [p for p in signature.parameters.values()
                      if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        variadic = any(p.kind is p.VAR_POSITIONAL for p in signature.parameters.values())
        if variadic or len(positional) >= len(args):
            return call(*args)
        return call(*args[:len(positional)]) if positional else call()

    def _invoke_cleanup(self, job: _Job, value: Any, error: BaseException | None) -> Any:
        return self._invoke_compatible(self.cleanup, job.request, value, error, job.cancel_event)  # type: ignore[arg-type]

    def _finish_locked(self, job: _Job, status: AdmissionStatus) -> None:
        if job.status.terminal:
            return
        job.status = status
        job.engine = None
        pinned, job.pinned = job.pinned, ()
        if pinned and self.media_assets is not None:
            try:
                self.media_assets.unpin(*pinned)
            except Exception:
                # Unpinning is bookkeeping; it must never block a terminal state.
                pass
        job.done.set()

    def _result_locked(self, job: _Job) -> AdmissionResult:
        return AdmissionResult(job.request.request_id, job.run_id, job.status, job.value, job.error)

    def _prompt_tokens(self, prompt: str, supplied: int | None) -> int:
        try:
            tokens = self.token_counter(prompt) if supplied is None else supplied
        except Exception as exc:
            raise AdmissionRejected("invalid_token_count", "prompt token count could not be determined") from exc
        if type(tokens) is not int or tokens < 0:
            raise AdmissionRejected("invalid_token_count", "prompt token count must be a non-negative integer")
        return tokens

    def _media_profile(self, request: MediaGenerationRequest) -> Any:
        if self.media_validator is None:
            raise AdmissionRejected("unknown_config", "no media engine profiles are configured")
        return self.media_validator(request)

    @staticmethod
    def _fingerprint(request: Request) -> tuple[Any, ...]:
        if isinstance(request, MediaGenerationRequest):
            return ("media", request_fingerprint(request))
        return (
            request.prompt,
            request.model_id,
            request.config_id,
            request.max_new_tokens,
            request.stream,
            request.contract_version,
        )


# A descriptive alias keeps transport code free to use either naming convention.
AdmissionController = AdmissionQueue


__all__ = [
    "AdmissionClosed",
    "AdmissionController",
    "AdmissionError",
    "AdmissionQueue",
    "AdmissionRejected",
    "AdmissionResult",
    "AdmissionStatus",
    "DuplicateRequestId",
    "INTERRUPT_HOOK",
    "JobHandle",
    "MediaValidator",
    "estimate_prompt_tokens",
]
