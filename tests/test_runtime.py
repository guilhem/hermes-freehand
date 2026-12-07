from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from freehand import policy, runtime, settings


def _rt():
    return runtime.Runtime(SimpleNamespace(), settings.Settings({}.get), SimpleNamespace())


def _agent():
    return SimpleNamespace(session_id="live", model="gpt-6.2-astra", provider="p",
                           _parent_session_id="parent", _delegate_depth=1)


def test_explicit_route_wins_but_matching_agent_supplies_identity(monkeypatch):
    agent = _agent()
    monkeypatch.setattr(runtime, "_get_active_agent", lambda: agent)
    rt = _rt()
    caller = rt.caller(model="gpt-6-luna", provider="explicit")
    assert caller == runtime.Caller("live", "gpt-6-luna", "explicit", "parent", 1, agent,
                                    policy.BUILTIN_PRESETS["executor"])
    assert rt.caller("live").harness.name == "hybrid"


def test_mismatched_live_agent_does_not_leak_into_cached_or_unknown_caller(monkeypatch):
    monkeypatch.setattr(runtime, "_get_active_agent", _agent)
    rt = _rt()
    rt.note_route("cached", "gpt-6-luna", "cached-provider")
    caller = rt.caller("cached")
    assert caller == runtime.Caller("cached", "gpt-6-luna", "cached-provider", None, None, None,
                                    policy.BUILTIN_PRESETS["executor"])
    assert rt.caller("missing") == runtime.Caller("missing", None, None, None, None, None,
                                                  policy.BUILTIN_PRESETS["native"])


def test_existing_runtime_refreshes_force_at_most_once_per_second(monkeypatch):
    monkeypatch.setattr(runtime, "_get_active_agent", lambda: None)
    clock = [0.0]
    monkeypatch.setattr(settings, "monotonic", lambda: clock[0], raising=False)
    config = {"harness": {"force": "hybrid"}}
    reads = []

    def get_config(key, default):
        reads.append(key)
        return config.get(key, default)

    rt = runtime.Runtime(SimpleNamespace(), settings.Settings(get_config), SimpleNamespace())
    count = len(settings.DEFAULTS)
    assert rt.caller("root", model="gpt-6-luna").harness.name == "hybrid"
    config["harness"] = {"force": "freehand"}
    clock[0] = 0.9
    assert rt.caller("root", model="gpt-6-luna").harness.name == "hybrid"
    assert len(reads) == count
    clock[0] = 1.1
    assert rt.caller("root", model="gpt-6-luna").harness.name == "freehand"
    assert rt.caller("root", model="gpt-6-luna").harness.name == "freehand"
    assert len(reads) == 2 * count


def test_context_lookup_failure_still_allows_route_cache(monkeypatch):
    def fail():
        raise RuntimeError("no agent context")

    monkeypatch.setattr(runtime, "_get_active_agent", fail)
    rt = _rt()
    rt.note_route("session", "gpt-6-luna", None)
    assert rt.caller("session").harness.name == "executor"


def test_observed_children_ignore_root_force_without_live_agent(monkeypatch):
    monkeypatch.setattr(runtime, "_get_active_agent", lambda: None)
    monkeypatch.setenv("FREEHAND_FORCE", "hybrid")
    rt = _rt()
    rt.note_lineage("child", "root", None)
    rt.note_route("child", "gpt-6-luna", None)
    caller = rt.caller("child")
    assert caller.parent_session_id == "root"
    assert caller.depth == 1
    assert caller.harness.name == "executor"


@pytest.mark.parametrize(("session_id", "safe"), [("ab_C.12-run", "ab_C.12-run"), (None, "_unknown")])
def test_session_dir_is_profile_local_and_private(session_id, safe, monkeypatch, tmp_path):
    rt = _rt()
    for profile in (Path.home() / ".hermes", tmp_path / "other"):
        profile.mkdir(exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(profile))
        path = rt.session_dir(session_id)
        assert path == profile / "plugin-data" / "hermes-freehand" / "sessions" / safe
        assert path.is_dir()
        assert path.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize(("session_id", "prefix"), [
    ("A/B☃", "A_B_"), ("_unknown", "_unknown"), ("..", ".."), (".", "."), ("", ""),
    ("x" * 100 + "/", "x" * 80), ("y" * 256, "y" * 80),
])
def test_changed_or_reserved_session_id_uses_bounded_hash_name(session_id, prefix):
    rt = _rt()
    suffix = sha256(session_id.encode("utf-8")).hexdigest()[:16]
    path = rt.session_dir(session_id)
    assert path.name == f"{prefix}-{suffix}"
    assert path.parent == rt.data_dir() / "sessions"


def test_safe_ids_cannot_alias_reserved_or_hash_derived_names():
    rt = _rt()
    transformed = rt.session_dir("foo/bar")
    assert len({transformed, rt.session_dir("foo_bar"), rt.session_dir(transformed.name),
                rt.session_dir(None), rt.session_dir("_unknown")}) == 5


def test_elapsed_and_transcript_paths_are_session_scoped(monkeypatch, tmp_path):
    rt = _rt()
    clock = iter((1.0, 3.5, 5.0))
    monkeypatch.setattr(runtime, "monotonic", lambda: next(clock))
    rt.note_route("seen", "model", None)
    assert rt.elapsed_s("seen") == 2.5
    assert rt.elapsed_s("unseen") == 0.0
    path = tmp_path / "transcript.json"
    rt.set_transcript_path("seen", path)
    assert rt.transcript_path("seen") == path
    assert rt.transcript_path("unseen") is None
    rt.set_transcript_path("seen", None)
    assert rt.transcript_path("seen") is None
