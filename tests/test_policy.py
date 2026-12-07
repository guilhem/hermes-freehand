import pytest

from freehand import policy, settings


@pytest.mark.parametrize(("model", "name"), [
    ("claude-mythos-5-2", "freehand"), ("gpt-6.2-astra-fast", "hybrid"),
    ("gpt-6.2-sol", "native"), ("gpt-6-luna", "executor"), ("other", "native"),
    ("Claude-mythos-5-2", "native"),
])
def test_model_globs_are_case_sensitive(model, name):
    assert policy.resolve_harness(settings.Settings({}.get), model, depth=1, env={}).name == name


def test_executor_resolves_to_its_structured_prompt_and_only_the_executor_tools():
    resolved = settings.Settings({}.get)
    expected = policy.Harness(
        "executor", "executor", ("terminal", "process_manage", "read_file", "write_file", "patch", "search_files"),
        "capture", False, "native", False,
    )
    assert policy.resolve_harness(resolved, "gpt-6-luna", depth=1, env={}) == expected
    assert policy.resolve_harness(resolved, "custom", depth=0, env={"FREEHAND_FORCE": "prompt=executor"}).prompt == "executor"


def test_model_rules_match_both_full_and_final_route_component_in_list_order():
    model = "router/openai-codex/gpt-6.2-astra"
    assert policy.resolve_harness(settings.Settings({}.get), model, depth=0, env={}).name == "hybrid"
    rules = [
        {"match": "gpt-6.2-astra*", "use": "executor"},
        {"match": "router/openai-codex/*", "use": "freehand"},
    ]
    resolved = settings.Settings({"harness": {"models": rules}}.get)
    assert policy.resolve_harness(resolved, model, depth=0, env={}).name == "executor"
    resolved = settings.Settings({"harness": {"models": rules[::-1]}}.get)
    assert policy.resolve_harness(resolved, model, depth=0, env={}).name == "freehand"


@pytest.mark.parametrize("force", ["freehand", "prompt=freehand,tools=execute,meter=on"])
def test_configured_force_has_same_root_scope_and_parsing_as_env(force):
    model = "gpt-6.2-astra"
    clean = settings.Settings({}.get)
    resolved = settings.Settings({"harness": {"force": force}}.get)
    for depth in (0, None):
        expect = policy.resolve_harness(clean, model, depth=depth, env={"FREEHAND_FORCE": force})
        assert policy.resolve_harness(resolved, model, depth=depth, env={}) == expect
    assert policy.resolve_harness(resolved, model, depth=1, env={}).name == "hybrid"
    assert policy.resolve_harness(resolved, model, depth=0, env={"FREEHAND_FORCE": "executor"}).name == "executor"
    assert policy.resolve_harness(resolved, model, depth=0, env={"FREEHAND_FORCE": ""}).name == "hybrid"
    assert policy.resolve_harness(resolved, model, depth=0, env={
        "FREEHAND_DISABLE": "1", "FREEHAND_FORCE": "executor",
    }).name == "native"


def test_first_match_overrides_default():
    resolved = settings.Settings({"harness": {"default": "hybrid", "models": [
        {"match": "gpt-*", "use": "executor"}, {"match": "gpt-6-luna", "use": "freehand"},
    ]}}.get)
    assert policy.resolve_harness(resolved, "gpt-6-luna", depth=0, env={}).name == "executor"
    assert policy.resolve_harness(resolved, "other", depth=0, env={}).name == "hybrid"


def test_operator_presets_overlay_builtins_and_can_add_new_preset():
    resolved = settings.Settings({"harness": {"presets": {
        "hybrid": {"tools": ["execute", "my_*"]},
        "custom": {"execute": "capture", "meter": True},
    }, "default": "custom"}}.get)
    hybrid = policy.resolve_harness(resolved, "gpt-6.2-astra", depth=0, env={})
    assert hybrid.tools == ("execute", "my_*")
    assert hybrid.execute == "luna"
    custom = policy.resolve_harness(resolved, "other", depth=0, env={})
    assert (custom.name, custom.prompt, custom.execute, custom.meter) == ("custom", "native", "capture", True)


def test_disable_and_bad_preset_fall_back_to_stock_native(caplog):
    resolved = settings.Settings({"harness": {"default": "typo", "presets": {
        "native": {"meter": True},
    }}}.get)
    native = policy.BUILTIN_PRESETS["native"]
    assert policy.resolve_harness(resolved, "gpt-6.2-astra", depth=0, env={
        "FREEHAND_DISABLE": "1", "FREEHAND_FORCE": "hybrid",
    }) == native
    for _ in range(3):
        assert policy.resolve_harness(resolved, "other", depth=0, env={}) == native
        assert policy.resolve_harness(resolved, None, depth=None, env={}) == native
    assert len(caplog.records) == 2


def test_inline_force_uses_native_base_and_only_applies_to_root():
    resolved = settings.Settings({}.get)
    env = {"FREEHAND_FORCE": "prompt=freehand,tools=execute+delegate_task,meter=on"}
    for depth in (0, None):
        h = policy.resolve_harness(resolved, "gpt-6-luna", depth=depth, env=env)
        assert (h.prompt, h.tools, h.execute, h.meter, h.context, h.advisor) == (
            "freehand", ("execute", "delegate_task"), "direct", True, "native", False,
        )
    assert policy.resolve_harness(resolved, "gpt-6-luna", depth=1, env=env).name == "executor"
    h = policy.resolve_harness(resolved, "gpt-6-luna", depth=0, env={"FREEHAND_FORCE": "tools=native"})
    assert h.tools is None
    assert policy.resolve_harness(resolved, "gpt-6-luna", depth=0, env={"FREEHAND_FORCE": "hybrid"}).name == "hybrid"


def test_invalid_inline_force_does_not_apply_partial_policy():
    resolved = settings.Settings({}.get)
    h = policy.resolve_harness(resolved, "gpt-6.2-astra", depth=0, env={
        "FREEHAND_FORCE": "prompt=freehand,meter=sometimes",
    })
    assert h == policy.BUILTIN_PRESETS["native"]
