"""Expose engine helpers without initializing the physics engine during imports."""

__all__ = (
    "get_engine", "initialize_engine", "engine_initialized", "close_engine",
    "get_global_config", "set_global_random_seed",
)


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import engine_utils

    return getattr(engine_utils, name)
