"""Backend registry for the FAIE2-FN front door: one OpenAI-compatible API, several engines behind it.

A backend is a plugin: a class with start() / chat() / completions(), listed under "backends" in the config file
(see serve/fn_backends.example.json). Types:
  faie2fn  the FAIE2-FN engine in this process (Qwen3.8-Flash-Next on two RTX 5090s)
  openai   any OpenAI-compatible server: llama.cpp's llama-server, Modular MAX (`max serve`), vLLM, or a cloud API

Routing: a request's "model" picks the backend that lists that id. Any other id goes to the default backend. When the
chosen backend is down (no supported GPU, upstream not running), the request goes to the first available backend
marked "fallback": true. Cloud backends ("cloud": true) are only reached by naming one of their model ids: they are
never the default and never a fallback, so the router never sends a request to a cloud API on its own.
"""

import json

from .base import Backend, BackendError

TYPES = {}


def register(kind):
    def deco(cls):
        TYPES[kind] = cls
        cls.kind = kind
        return cls
    return deco


from . import faie2fn as _faie2fn  # noqa: E402,F401  (registers "faie2fn")
from . import openai_compat as _openai_compat  # noqa: E402,F401  (registers "openai")

DEFAULT_CONFIG = {
    "default": "faie2fn",
    "backends": [{"name": "faie2fn", "type": "faie2fn", "enabled": True}],
}


def load_config(path):
    if not path:
        return json.loads(json.dumps(DEFAULT_CONFIG))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Registry:
    def __init__(self, cfg, overrides=None):
        self.backends = []
        for bc in cfg.get("backends", []):
            if not bc.get("enabled", True):
                continue
            kind = bc.get("type")
            if kind not in TYPES:
                raise ValueError(f"backend {bc.get('name')!r}: unknown type {kind!r} (known: {', '.join(sorted(TYPES))})")
            bc = dict(bc, **(overrides or {}).get(bc.get("name"), {}))
            self.backends.append(TYPES[kind](bc))
        names = [b.name for b in self.backends]
        if len(set(names)) != len(names):
            raise ValueError(f"backend names must be unique: {names}")
        self.default = cfg.get("default") or (names[0] if names else None)
        d = self.get(self.default)
        if d is not None and d.cloud:
            raise ValueError(f"backend {d.name!r} is a cloud API and cannot be the default (cloud is opt-in per request)")

    def get(self, name):
        return next((b for b in self.backends if b.name == name), None)

    def start(self, log=print):
        for b in self.backends:
            try:
                b.start()
            except Exception as e:  # a backend that cannot start is reported, the others still serve
                b.available, b.reason = False, f"{type(e).__name__}: {e}"
            log(f"backend {b.name:<16} {b.kind:<8} {'UP  ' if b.available else 'DOWN'} {b.reason or ', '.join(b.model_ids())}")
        return any(b.available for b in self.backends)

    def available(self):
        return [b for b in self.backends if b.available]

    def fallback(self, exclude=None):
        return next((b for b in self.backends if b.available and b.fallback and not b.cloud and b is not exclude), None)

    brains = ()   # serve/brains.json entries (set by fn_server --brains): every model on disk and its FAIE status

    def brain(self, model):
        return next((x for x in self.brains if x.get("id") == model), None) if model else None

    def _reprobe(self, b):
        """A local proxy backend that was down (its brain not loaded) is probed again, so a brain loaded after the
        front door started answers without a restart."""
        if b is not None and not b.available and not b.cloud and b.kind == "openai":
            try:
                b.start()
            except Exception as e:  # noqa: BLE001 (report, keep serving)
                b.available, b.reason = False, f"{type(e).__name__}: {e}"

    def route(self, model):
        """(backend, public model id) for a request's model field."""
        owner = next((b for b in self.backends if model in b.model_ids()), None)
        self._reprobe(owner)
        br = self.brain(model)
        if br is not None and (owner is None or not owner.available):   # a registered brain never falls through
            why = owner.reason if owner is not None else "no backend wired for it in this front door's config"
            raise BackendError(503, f"brain {model!r} is registered ({br.get('status')}, {br.get('arch')}) but not "
                                    f"loaded: {why}. Engine: {br.get('engine') or 'none for this architecture'}",
                               "brain_not_loaded")
        if owner is None:
            owner = self.get(self.default)
            model = None
        if owner is not None and owner.available:
            return owner, model or owner.model_ids()[0]
        if owner is not None and owner.cloud:
            raise BackendError(503, f"cloud backend {owner.name!r} is not available: {owner.reason}")
        fb = self.fallback(exclude=owner)
        if fb is not None:
            return fb, fb.model_ids()[0]
        why = f"{owner.name}: {owner.reason}" if owner is not None else "no backend configured"
        raise BackendError(503, f"no backend available ({why})")

    def models(self):
        """Loaded models first (OpenAI shape), then every other registered brain with loaded: false. Each carries a
        "faie" block from brains.json: status, arch, engine, port, budget, files."""
        for b in self.backends:
            if b.kind == "openai" and b.cfg.get("managed_selector"):
                b.start()  # refresh physical residency separately from gateway availability
            else:
                self._reprobe(b)
        out, seen = [], set()
        for b in self.available():
            for m in b.model_ids():
                out.append({"id": m, "object": "model", "owned_by": "faie", "backend": b.name, "loaded": True,
                            "faie": self._card(self.brain(m))})
                if b.cfg.get("managed_selector"):
                    native = getattr(b, "selector_models", {}).get(b.map.get(m, m), {})
                    loaded = native.get("loaded") is True
                    out[-1].update(loaded=loaded, availability="on-demand",
                                   readiness="ready" if loaded else "on-demand",
                                   context_length=native.get("context_length"),
                                   name=m + (" (loaded)" if loaded else " (load on request)"))
                seen.add(m)
        for br in self.brains:
            if br.get("id") not in seen:
                out.append({"id": br["id"], "object": "model", "owned_by": "faie", "backend": br.get("backend"),
                            "loaded": False, "faie": self._card(br)})
        return out

    @staticmethod
    def _card(br):
        if not br:
            return None
        keys = ("status", "arch", "name", "engine", "server", "port", "launch", "budget", "measured", "gb_on_disk",
                "layers", "experts", "experts_used", "files", "component_of", "note")
        return {k: br[k] for k in keys if br.get(k) is not None}

    def health(self):
        return {"status": "ok" if self.available() else "unavailable",
                "backends": {b.name: {"type": b.kind, "available": b.available, "reason": b.reason or None,
                                      "models": b.model_ids(), "cloud": b.cloud} for b in self.backends}}


__all__ = ["Backend", "BackendError", "Registry", "load_config", "register", "TYPES", "DEFAULT_CONFIG"]
