"""Backend interface. A backend serves chat (and optionally text) completions in the OpenAI wire format.

chat(req, model, sink) and completions(req, model, sink): with sink None, return the response dict; with a sink
(streaming), call sink.start() once, sink.chunk(obj) per event, sink.done() at the end, and return None.
"""


class BackendError(Exception):
    def __init__(self, status, message, kind="backend_error"):
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind


class Backend:
    kind = "base"

    def __init__(self, cfg):
        self.cfg = cfg
        self.name = cfg.get("name") or self.kind
        self.cloud = bool(cfg.get("cloud", False))
        self.fallback = bool(cfg.get("fallback", False)) and not self.cloud
        self.available = False
        self.reason = "not started"

    def start(self):
        raise NotImplementedError

    def model_ids(self):
        raise NotImplementedError

    def chat(self, req, model, sink=None):
        raise NotImplementedError

    def completions(self, req, model, sink=None):
        raise BackendError(404, f"backend {self.name!r} does not serve /v1/completions")

    def props(self):
        return {"backend": self.name, "type": self.kind}
