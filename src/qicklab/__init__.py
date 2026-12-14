from importlib import import_module

__all__ = ["analysis", "config", "datahandling", "experiments", "hardware", "utils"]


def __getattr__(name):
    if name in __all__:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_all():
    """Import all top-level subpackages eagerly."""
    for name in __all__:
        __getattr__(name)
