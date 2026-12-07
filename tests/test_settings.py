from freehand import settings


def test_defaults_and_dotted_lookup():
    seen = []

    def getter(key, default):
        seen.append(key)
        return default

    resolved = settings.Settings(getter)
    assert set(seen) == set(settings.DEFAULTS)
    assert resolved.get("execute.default_timeout_s") == 120
    assert resolved.get("context.emergency_threshold") == 0.95
    assert resolved.get("harness.default") == "native"
    assert resolved.get("harness.force") == ""
    assert resolved.get("harness.models.0.match", "missing") == "missing"
    assert resolved.get("unknown", 42) == 42


def test_reload_deep_merges_maps_and_replaces_model_list():
    config = {"execute": {"default_timeout_s": 30}, "harness": {"models": []}}
    resolved = settings.Settings(config.get)
    assert resolved.get("execute.default_timeout_s") == 30
    assert resolved.get("execute.max_timeout_s") == 86400
    assert resolved.get("harness.models") == []
    config["execute"] = {"head_lines": 5}
    assert resolved.get("execute.head_lines") == 20
    resolved.reload()
    assert resolved.get("execute.head_lines") == 5
    assert resolved.get("execute.default_timeout_s") == 120


def test_host_config_set_is_visible_to_existing_settings_after_refresh(monkeypatch):
    from hermes_cli.config import set_config_value
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    clock = [0.0]
    monkeypatch.setattr(settings, "monotonic", lambda: clock[0])
    ctx = PluginContext(PluginManifest(name="hermes-freehand"), PluginManager())
    resolved = settings.Settings(ctx.get_config)
    spec = "prompt=freehand,tools=execute"
    set_config_value("plugins.entries.hermes-freehand.settings.harness.force", spec)
    assert ctx.get_config("harness.force") == spec
    resolved.reload(throttled=True)
    assert resolved.get("harness.force") == ""
    clock[0] = 1.0
    resolved.reload(throttled=True)
    assert resolved.get("harness.force") == spec


def test_mutating_a_returned_value_cannot_change_defaults_or_snapshot():
    resolved = settings.Settings({}.get)
    resolved.get("harness.models")[0]["use"] = "native"
    assert resolved.get("harness.models")[0]["use"] == "freehand"
    assert settings.DEFAULTS["harness"]["models"][0]["use"] == "freehand"
