"""Model plug-ins. Each model is one file in engine/providers/<kind>/ that registers itself with @provider.
`python -m engine.providers` writes providers.json, which Studio uses to build its dropdowns."""
import importlib, json, os, pkgutil

KINDS = ["brain", "voice", "footage", "images", "clips", "music"]
REGISTRY = {k: {} for k in KINDS}


def provider(kind, name, label, description="", options=None):
    """options: {field: {"type": "select|number|text|bool", "label": ..., "default": ..., "choices": [...]}}"""
    def wrap(cls):
        cls.kind, cls.name, cls.label, cls.description, cls.options = kind, name, label, description, options or {}
        REGISTRY[kind][name] = cls
        return cls
    return wrap


class Provider:
    """Base class. `cfg` is this kind's section of studio.yaml, `ctx` is the pipeline context (run folder, logger)."""
    def __init__(self, cfg, ctx):
        self.cfg, self.ctx = cfg, ctx
        for k, o in self.options.items():
            self.cfg.setdefault(k, o.get("default"))


def load_all():
    here = os.path.dirname(__file__)
    for kind in KINDS:
        for m in pkgutil.iter_modules([os.path.join(here, kind)]):
            importlib.import_module(f"engine.providers.{kind}.{m.name}")


def get(kind, cfg, ctx):
    load_all()
    name = (cfg or {}).get("provider", "none")
    if name not in REGISTRY[kind]:
        raise SystemExit(f"Unknown {kind} provider '{name}'. Known: {', '.join(REGISTRY[kind])}")
    return REGISTRY[kind][name](dict(cfg or {}), ctx)


def describe():
    load_all()
    return {kind: [{"name": n, "label": c.label, "description": c.description, "options": c.options}
                   for n, c in sorted(REGISTRY[kind].items())] for kind in KINDS}

