"""Supervisor engine-profile behaviour through its public interface (#45)."""
import unittest
from dataclasses import dataclass

from inference_lab.serving import EngineState, ResidentSupervisor, SupervisorError, TEXT_PROFILE


@dataclass(frozen=True)
class Profile:
    """Minimal stand-in for the later EngineProfile: identity is config_id."""
    config_id: str
    flags: tuple = ()


class RecordingEngine:
    def __init__(self, profile, log, *, fail_start=False, ready=True, fail_stop=False):
        self.profile, self.log = profile, log
        self.fail_start, self.ready_flag, self.fail_stop = fail_start, ready, fail_stop

    def _name(self):
        return getattr(self.profile, "config_id", self.profile)

    def start(self):
        self.log.append(("start", self._name()))
        if self.fail_start:
            raise RuntimeError("start failed")

    def ready(self):
        return self.ready_flag

    def stop(self):
        self.log.append(("stop", self._name()))
        if self.fail_stop:
            raise RuntimeError("stop failed")


class Harness:
    def __init__(self, **per_profile):
        self.log, self.engines, self.per_profile = [], [], per_profile

    def factory(self, profile):
        self.log.append(("create", getattr(profile, "config_id", profile)))
        options = self.per_profile.get(getattr(profile, "config_id", profile), {})
        engine = RecordingEngine(profile, self.log, **options)
        self.engines.append(engine)
        return engine

    def alive(self):
        alive = 0
        peak = 0
        for event, _ in self.log:
            if event == "start": alive += 1
            if event == "stop": alive -= 1
            peak = max(peak, alive)
        return peak


class SupervisorProfileTests(unittest.TestCase):
    def test_factory_receives_the_requested_profile(self):
        h = Harness(); s = ResidentSupervisor(h.factory)
        engine = s.ensure(Profile("h3"))
        self.assertIs(engine.profile, h.engines[0].profile)
        self.assertEqual(engine.profile, Profile("h3"))
        self.assertEqual(s.current_profile, Profile("h3"))
        self.assertIs(s.require_ready(), engine)
        self.assertEqual(s.state, EngineState.READY)

    def test_ensure_same_profile_reuses_resident_engine(self):
        h = Harness(); s = ResidentSupervisor(h.factory)
        first = s.ensure(Profile("h3"))
        # Equal identity, distinct object: still the same profile.
        second = s.ensure(Profile("h3"))
        self.assertIs(first, second)
        self.assertEqual(h.log, [("create", "h3"), ("start", "h3")])

    def test_ensure_different_profile_stops_old_before_starting_new(self):
        h = Harness(); s = ResidentSupervisor(h.factory)
        s.ensure(Profile("h3")); new = s.ensure(Profile("ltx"))
        self.assertEqual(h.log, [("create", "h3"), ("start", "h3"),
                                 ("stop", "h3"), ("create", "ltx"), ("start", "ltx")])
        self.assertEqual(h.alive(), 1)
        self.assertIs(s.require_ready(), new)
        self.assertEqual(s.current_profile, Profile("ltx"))

    def test_profiles_are_compared_by_config_id_not_other_fields(self):
        h = Harness(); s = ResidentSupervisor(h.factory)
        s.ensure(Profile("h3", ("--cache-none",)))
        s.ensure(Profile("h3", ("--cache-none",)))
        s.ensure(Profile("ltx", ("--cache-none",)))
        self.assertEqual([e for e in h.log if e[0] == "start"], [("start", "h3"), ("start", "ltx")])

    def test_plain_hashable_profiles_are_their_own_identity(self):
        h = Harness(); s = ResidentSupervisor(h.factory)
        s.ensure("text"); s.ensure("text"); s.ensure("media")
        self.assertEqual([e for e in h.log if e[0] == "start"], [("start", "text"), ("start", "media")])

    def test_failed_start_during_switch_leaves_no_engine_and_failed_state(self):
        h = Harness(ltx={"fail_start": True}); s = ResidentSupervisor(h.factory)
        s.ensure(Profile("h3"))
        with self.assertRaises(RuntimeError): s.ensure(Profile("ltx"))
        self.assertEqual(h.log, [("create", "h3"), ("start", "h3"), ("stop", "h3"),
                                 ("create", "ltx"), ("start", "ltx"), ("stop", "ltx")])
        self.assertEqual(s.state, EngineState.FAILED)
        self.assertIsNone(s.current_profile)
        with self.assertRaises(SupervisorError): s.require_ready()
        # A later ensure recovers by starting the requested profile afresh.
        engine = s.ensure(Profile("h3"))
        self.assertIs(s.require_ready(), engine)
        self.assertEqual(h.alive(), 1)

    def test_not_ready_during_switch_is_failed(self):
        h = Harness(ltx={"ready": False}); s = ResidentSupervisor(h.factory)
        s.ensure(Profile("h3"))
        with self.assertRaises(SupervisorError): s.ensure(Profile("ltx"))
        self.assertEqual(s.state, EngineState.FAILED)
        self.assertEqual(h.log[-1], ("stop", "ltx"))

    def test_failed_stop_of_old_engine_blocks_the_switch(self):
        h = Harness(h3={"fail_stop": True}); s = ResidentSupervisor(h.factory)
        s.ensure(Profile("h3"))
        with self.assertRaises(RuntimeError): s.ensure(Profile("ltx"))
        self.assertNotIn(("create", "ltx"), h.log)
        self.assertEqual(s.state, EngineState.FAILED)
        with self.assertRaises(SupervisorError): s.require_ready()

    def test_stop_then_ensure_restarts_requested_profile(self):
        h = Harness(); s = ResidentSupervisor(h.factory)
        s.ensure(Profile("h3")); s.stop()
        self.assertIsNone(s.current_profile)
        s.ensure(Profile("h3"))
        self.assertEqual([e for e in h.log if e[0] == "start"], [("start", "h3"), ("start", "h3")])

    def test_start_uses_default_text_profile(self):
        h = Harness(); s = ResidentSupervisor(h.factory)
        s.start()
        self.assertEqual(s.current_profile, TEXT_PROFILE)
        self.assertIs(s.ensure(TEXT_PROFILE), s.require_ready())
        self.assertEqual(h.log, [("create", TEXT_PROFILE), ("start", TEXT_PROFILE)])

    def test_custom_default_profile(self):
        h = Harness(); s = ResidentSupervisor(h.factory, default_profile=Profile("qwen"))
        s.start()
        self.assertEqual(s.current_profile, Profile("qwen"))

    def test_legacy_zero_argument_factory_serves_the_default_profile(self):
        log = []
        s = ResidentSupervisor(lambda: RecordingEngine("legacy", log))
        s.start()
        self.assertEqual(s.current_profile, TEXT_PROFILE)
        self.assertIs(s.ensure(TEXT_PROFILE), s.require_ready())
        self.assertEqual(log, [("start", "legacy")])


if __name__ == "__main__":
    unittest.main()
