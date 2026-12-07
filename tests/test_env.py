def test_hermes_core_imports():
    from agent.context_engine import ContextEngine
    from agent.context_compressor import ContextCompressor
    from agent.subagent_lifecycle import get_active_subagent_parent
    from plugins.plugin_storage import plugin_data_dir
    import hermes_cli.middleware
    from hermes_cli.plugins_context import PluginContext
    import tools.registry

    assert all(
        obj is not None
        for obj in (
            ContextEngine,
            ContextCompressor,
            get_active_subagent_parent,
            plugin_data_dir,
            hermes_cli.middleware,
            PluginContext,
            tools.registry,
        )
    )
