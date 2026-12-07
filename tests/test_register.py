from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from freehand import ledger


class RecordingContext:
    def __init__(self):
        self.hooks = {}
        self.cli = None
        self.slash = None

    def get_config(self, key, default=None):
        return default

    def register_hook(self, hook_name, callback, *, hold_stream=False):
        self.hooks[hook_name] = callback

    def register_cli_command(self, name, help, setup_fn, handler_fn=None, description=""):
        self.cli = (name, setup_fn, handler_fn)

    def register_command(self, name, handler, description="", args_hint="", argument_mode=None, busy_policy=None):
        self.slash = (name, handler)


def _load_entry(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = spec_from_file_location("freehand_entry_test", root / "__init__.py", submodule_search_locations=[str(root)])
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _register(monkeypatch, caplog, *, cli_import_fails=False):
    module = _load_entry(monkeypatch)
    real_import = module.import_module
    imported = []
    installed = []

    def import_part(name, package):
        assert package == module.__name__
        assert name.startswith(".freehand.")
        part = name.rsplit(".", 1)[1]
        if part == "cli":
            if cli_import_fails:
                raise ImportError("CLI module broken")
            return real_import(name, package)
        imported.append(part)
        if part == "wire":
            raise ModuleNotFoundError("wire not yet present")
        if part == "execute":
            def fail(ctx, rt):
                raise RuntimeError("tool registration failed")
            return SimpleNamespace(install=fail)
        if part == "digest":
            return SimpleNamespace()
        return SimpleNamespace(install=lambda ctx, rt: installed.append((part, ctx, rt)))

    monkeypatch.setattr(module, "import_module", import_part)
    ctx = RecordingContext()
    module.register(ctx)
    assert imported == ["wire", "execute", "meter", "advisor", "engine", "digest"]
    assert [part for part, _, _ in installed] == ["meter", "advisor", "engine"]
    rt = installed[0][2]
    assert all(install_ctx is ctx and install_rt is rt for _, install_ctx, install_rt in installed)
    assert "wire" in caplog.text and "execute" in caplog.text
    return ctx, rt


def test_register_keeps_observers_and_commands_when_features_fail(monkeypatch, caplog):
    ctx, rt = _register(monkeypatch, caplog)
    assert set(ctx.hooks) == {"subagent_start", "pre_llm_call", "post_api_request"}
    assert ctx.cli[0] == ctx.slash[0] == "freehand"
    assert rt.ctx is ctx


def test_process_start_with_disable_only_registers_cli(monkeypatch, capsys):
    monkeypatch.setenv("FREEHAND_DISABLE", "1")
    module = _load_entry(monkeypatch)
    real_import = module.import_module
    imported = []

    def record_import(name, package):
        imported.append(name)
        if name == ".freehand.cli":
            return real_import(name, package)
        return SimpleNamespace(install=lambda ctx, rt: None)

    monkeypatch.setattr(module, "import_module", record_import)
    ctx = RecordingContext()
    module.register(ctx)
    assert imported == [".freehand.cli"]
    assert ctx.hooks == {} and ctx.slash is None
    assert ctx.cli is not None and ctx.cli[0] == "freehand"
    parser = ArgumentParser()
    ctx.cli[1](parser)
    ctx.cli[2](parser.parse_args(["status"]))
    assert "FREEHAND_DISABLE=1" in capsys.readouterr().out


def test_failing_cli_import_does_not_prevent_observers_or_features(monkeypatch, caplog):
    ctx, rt = _register(monkeypatch, caplog, cli_import_fails=True)
    assert ctx.cli is None and ctx.slash is None
    assert set(ctx.hooks) == {"subagent_start", "pre_llm_call", "post_api_request"}
    assert rt.ctx is ctx
    assert "CLI module broken" in caplog.text


def test_observer_chain_records_lineage_routes_and_per_call_usage(monkeypatch, caplog):
    ctx, rt = _register(monkeypatch, caplog)
    assert ctx.hooks["pre_llm_call"](session_id="r", parent_session_id="", model="gpt-6.2-astra",
                                      turn_id="t1", user_message="ignored") is None
    ctx.hooks["subagent_start"](parent_session_id="r", child_session_id="c", child_role="ignored")
    assert ctx.hooks["pre_llm_call"](session_id="c", parent_session_id="r", model="gpt-6-luna") is None
    ctx.hooks["post_api_request"](session_id="c", model="gpt-6-luna", provider="p", usage=None)
    assert rt.ledger.own("c")["by_kind"] == {}
    assert ctx.hooks["post_api_request"](session_id="c", model="gpt-6-luna", provider="p", usage={
        "input_tokens": 9, "cache_read_tokens": 4, "output_tokens": 3, "reasoning_tokens": 2,
        "cache_write_tokens": 1, "prompt_tokens": 14,
    }) is None
    # The independent ledger sees the same persisted records.
    store = ledger.Ledger()
    assert store.root_of("c") == "r"
    assert store.subtree("r")["by_kind"]["agent"] == {
        "calls": 1, "input_tokens": 9, "cache_read_tokens": 4, "cache_write_tokens": 1,
        "output_tokens": 3, "reasoning_tokens": 2, "cost_usd": 0.0, "cost_unknown": True,
    }
    assert rt.caller("c").provider == "p"
    assert rt.caller("c").depth == 1


def test_subscription_usage_is_included_only_for_the_matching_live_session(monkeypatch, caplog, capsys):
    ctx, rt = _register(monkeypatch, caplog)
    agent = SimpleNamespace(session_id="included", model="gpt-6.2-astra", provider="openai-codex",
                            session_cost_status="included")
    namespace = type(rt).__module__
    monkeypatch.setattr(sys.modules[namespace], "_get_active_agent", lambda: agent)
    for sid in ("included", "other"):
        ctx.hooks["post_api_request"](session_id=sid, model=agent.model, provider=agent.provider,
                                      usage={"input_tokens": 9, "output_tokens": 3})
    included = rt.ledger.own("included")["by_kind"]["agent"]
    assert included["cost_usd"] == 0.0 and included["cost_unknown"] is False
    assert rt.ledger.own("other")["by_kind"]["agent"]["cost_unknown"] is True
    assert ctx.cli is not None
    _, setup, run = ctx.cli
    assert run is not None
    parser = ArgumentParser()
    setup(parser)
    run(parser.parse_args(["usage", "--session", "included"]))
    assert capsys.readouterr().out.rstrip().endswith("; included")


def test_observer_errors_do_not_escape_to_host(monkeypatch, caplog):
    ctx, rt = _register(monkeypatch, caplog)

    def fail(*args, **kwargs):
        raise OSError("ledger unavailable")

    monkeypatch.setattr(rt.ledger, "note_agent", fail)
    assert ctx.hooks["pre_llm_call"](session_id="r", model="m") is None
    assert "pre_llm_call" in caplog.text


def test_cli_status_and_usage_with_or_without_session(monkeypatch, caplog, capsys):
    ctx, rt = _register(monkeypatch, caplog)
    _, setup, run = ctx.cli
    parser = ArgumentParser()
    setup(parser)
    assert run(parser.parse_args(["status"])) is None
    text = capsys.readouterr().out
    assert "default_timeout_s" in text
    assert "claude-mythos-*" in text and "freehand" in text
    rt.ledger.note_agent("older")
    rt.ledger.note_agent("newer", model="gpt-6-luna", harness="executor")
    rt.ledger.note_agent("child", parent_session_id="newer")
    for args in (["usage", "--json"], ["usage", "--json", "--session", "child"]):
        assert run(parser.parse_args(args)) is None
        rows = json.loads(capsys.readouterr().out)
        assert [node["session_id"] for node in rows] == ["newer", "child"]


def test_status_distinguishes_process_local_misses_from_no_observations(monkeypatch, caplog, capsys):
    ctx, rt = _register(monkeypatch, caplog)
    _, setup, run = ctx.cli
    parser = ArgumentParser()
    setup(parser)
    wire = SimpleNamespace(status=lambda rt: {"prompt_misses": rt._freehand_wire.misses})
    namespace = type(rt).__module__.rsplit(".", 1)[0]
    monkeypatch.setitem(sys.modules, f"{namespace}.wire", wire)
    monkeypatch.setattr(rt, "_freehand_wire", SimpleNamespace(misses=0), raising=False)
    run(parser.parse_args(["status"]))
    assert "Prompt replacement misses: none recorded in this process" in capsys.readouterr().out
    rt._freehand_wire.misses = 3
    run(parser.parse_args(["status"]))
    assert "Prompt replacement misses in this process: 3" in capsys.readouterr().out
    assert "Prompt replacement misses in this process: 3" in ctx.slash[1]("", session_id="root")


def test_usage_displays_one_cost_label_per_bucket(monkeypatch, caplog, capsys):
    ctx, rt = _register(monkeypatch, caplog)
    rt.ledger.add_usage("root", "agent", model="A", cost_usd=0, cost_status="included")
    rt.ledger.add_usage("root", "agent", model="B", cost_usd=0, cost_status="included")
    rt.ledger.add_usage("root", "digest", model="B", cost_usd=0.25)
    rt.ledger.add_usage("root", "advisor", model="C", cost_usd=0.5)
    rt.ledger.add_usage("root", "advisor", model="C")
    rt.ledger.note_agent("child", parent_session_id="root")
    rt.ledger.add_usage("child", "agent", model="A", cost_usd=0)
    _, setup, run = ctx.cli
    parser = ArgumentParser()
    setup(parser)
    run(parser.parse_args(["usage"]))
    labels = sorted((line.split(":", 1)[0].strip(), line.rsplit("; ", 1)[1])
                    for line in capsys.readouterr().out.splitlines() if "; " in line)
    assert labels == [("advisor", "unknown"), ("agent", "$0"), ("agent", "included"), ("digest", "$0.25")]
    slash = ctx.slash[1]("", session_id="root")
    assert "reasoning); $0\n" in slash and "known + unknown" not in slash


def test_slash_reports_current_harness_and_subtree(monkeypatch, caplog):
    ctx, rt = _register(monkeypatch, caplog)
    rt.note_route("r", "gpt-6.2-astra", "p")
    rt.ledger.note_agent("child", parent_session_id="r")
    rt.ledger.add_usage("child", "agent", model="gpt-6-luna", output_tokens=7)
    text = ctx.slash[1]("", session_id="r")
    assert "hybrid" in text and "2 agent" in text and "7 out" in text
