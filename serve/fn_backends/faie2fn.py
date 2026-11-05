"""The FAIE2-FN engine as a backend: Qwen3.8-Flash-Next on two RTX 5090s, in this process (ctypes, faie2fn.dll).

Decoding is greedy by default (one token per forward, argmax on the GPU); requests that ask for temperature > 0 are
served greedily and system_fingerprint says so. Started with "sampling": "honor", such requests are sampled on the
host from the returned logits (temperature, top_p, top_k, seed); that copies 1 MB of logits per token.

Prefix cache: attention K/V is positional and the engine can snapshot its recurrent state (DLLs with fn_snapshot_*),
so a request reuses the longest already-computed prefix: the live state when the new prompt extends it, else the best
snapshot. Snapshots are taken at the end of the system block and at the start of the generation prompt. Prompts are
read with fn_prefill (blocks pipelined across the two cards) when the DLL has it, else in 8-token forwards.

Greedy decoding runs on the cards (fn_decode: each token fed back on GPU0 itself) with lossless prompt-lookup
speculation on top (flashnext/spec_fn.py; output identical to plain greedy, faster when the answer repeats its input,
as in code edits).

Config keys: model (public id), model_path (shard 1; default FN_MODEL), dll (default FN_DLL), ctx (16384),
snapshots (4), sampling ("greedy" | "honor"), speculate (true), split (0 = by free VRAM), skip_gpucheck (false),
one_card (GPU index: run on that GPU alone, routed experts that do not fit read from pinned RAM; default FN_ONE_CARD),
expert_profile (one card: .npy routing counts [48, 512], most used experts to VRAM first), expert_reserve_gb (one card:
VRAM left free; default 1.5 + the snapshots).
"""

import os
import sys
import threading
import time
import uuid

import numpy as np

from . import register
from .base import Backend, BackendError
from .qwen_text import Stream, normalize_messages, parse_tool_calls, prefix_marks

SERVE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SERVE, "..", "flashnext"))
sys.path.insert(0, SERVE)

from episode_log import EpisodeLog

EFFORT = {"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}
JOURNAL = EpisodeLog(os.path.join(SERVE, "..", "learning", "episodes"))

try:
    from traj_log import record as _traj  # dormant unless FAIE2_TRAJ=1
except ImportError:  # recorder absent: serve naked, never fail a request
    def _traj(event):
        return False


PARK_SLOTS = 8
PARK_MIN = 1024          # tokens; shorter prompts re-read faster than they copy
PARK_HEADROOM = 1.25     # fn_park_save allocates this much over the session length


def common_prefix(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0
    diff = np.asarray(a[:n], dtype=np.int64) != np.asarray(b[:n], dtype=np.int64)
    i = int(diff.argmax())
    return i if diff[i] else n


def _traj_event(base_id, model, prompt_n, out_n, stats, finish, calls, steer=0.0):
    tools = []
    for c in calls or []:
        fn_ = c.get("function") or {} if isinstance(c, dict) else {}
        tools.append({"name": fn_.get("name", "?"), "ok": None,
                      "emitted": True})  # server emits calls; outcomes arrive via host mode
    return {"req_id": base_id, "model": model, "mode": stats.get("decode_mode"),
            "prompt_tokens": prompt_n, "completion_tokens": out_n,
            "tok_s": stats.get("predicted_per_second"), "ttft_ms": None,
            "finish": finish, "tools": tools, "outcome": finish, "joules": None,
            "backend": "faie2fn", "steer": steer}


class Engine:
    """The loaded engine plus the token history it holds and the snapshots it keeps."""

    def __init__(self, fn, ctx, nsnap, stop_ids, speculate=True, park_gb=0.0):
        self.fn, self.ctx, self.stop_ids = fn, ctx, set(stop_ids)
        self.park_limit = int(park_gb * 2 ** 30) if getattr(fn, "has_park", False) and fn.has_snapshots else 0
        self.parks = {}          # slot -> (tokens tuple, last_used)
        self.park_sys = set()    # slots holding a system block; conversations never grow into these
        self.live_sys = 0        # length of the live prompt's system block
        self.source = "fresh"
        if self.park_limit:
            fn.park_alloc(PARK_SLOTS)
        self.nsnap = nsnap if fn.has_snapshots else 0
        # lossless speculative decoding (spec_fn.py) needs fn_decode and one snapshot slot of its own, after the cache's
        self.spec = None
        if speculate and fn.has_snapshots and getattr(fn, "has_decode", False):
            from spec_fn import Speculator
            fn.snapshot_alloc(self.nsnap + 1)
            self.spec = Speculator(fn, self.nsnap, tuple(self.stop_ids))
        elif self.nsnap:
            fn.snapshot_alloc(self.nsnap)
        self.snaps = {}          # slot -> (tokens tuple, last_used)
        self.hist = []           # tokens committed in the engine, positions 0..n_past-1
        self.dirty = True        # engine state unknown (fresh load or an error mid-forward): reset before use
        self.split = None        # per-token time split of the last chained decode (stats["token_split_us"])
        self.lock = threading.Lock()

    def _save(self, toks):
        toks = tuple(toks)
        if not self.nsnap or any(v[0] == toks for v in self.snaps.values()):
            return
        free = [s for s in range(self.nsnap) if s not in self.snaps]
        slot = free[0] if free else min(self.snaps, key=lambda s: self.snaps[s][1])
        self.fn.snapshot_save(slot)
        self.snaps[slot] = (toks, time.time())

    def _park_cost(self, toks):
        return int(len(toks) * self.fn.park_pos_bytes() * PARK_HEADROOM)

    def _park_drop(self, slot):
        self.fn.park_free(slot)
        self.parks.pop(slot, None)
        self.park_sys.discard(slot)

    def _park_live(self, target):
        """target will overwrite K/V past the shared prefix: keep the longest session that would end."""
        if not self.park_limit:
            return
        shared = common_prefix(self.hist, target)
        doomed = [(len(t), s) for s, (t, _) in self.snaps.items() if len(t) > shared and len(t) >= PARK_MIN]
        if not doomed:
            return
        n, snap = max(doomed)
        toks = self.snaps[snap][0]
        for s, (t, _) in self.parks.items():          # a system block stays warm while conversations use it
            if s in self.park_sys and toks[:len(t)] == t:
                self.parks[s] = (t, time.time())
        system = next((s for m, s in doomed if m == self.live_sys and m != n), None)
        self._park_one(snap, False)
        if system is not None:                        # every new conversation on this system block starts here
            self._park_one(system, True)

    def _park_one(self, snap, system):
        toks = self.snaps[snap][0]
        n = len(toks)
        for s, (t, _) in self.parks.items():
            if t == toks:
                self.parks[s] = (t, time.time())
                return
        slot, start = None, 0
        if not system:
            for s, (t, _) in self.parks.items():      # the same conversation, grown: copy only its new tail
                if s not in self.park_sys and len(t) <= n and len(t) >= start and toks[:len(t)] == t:
                    slot, start = s, len(t)
        if slot is None:
            free = [s for s in range(PARK_SLOTS) if s not in self.parks]
            slot = free[0] if free else min(self.parks, key=lambda s: self.parks[s][1])
            if slot in self.parks:
                self._park_drop(slot)
        self.fn.park_save(slot, snap, start)
        self.parks[slot] = (toks, time.time())
        if system:
            self.park_sys.add(slot)
        while len(self.parks) > 1 and sum(self._park_cost(t) for t, _ in self.parks.values()) > self.park_limit:
            self._park_drop(min((s for s in self.parks if s != slot), key=lambda s: self.parks[s][1]))

    def prepare(self, prompt, marks):
        """Bring the engine to state prompt[:-1]; returns (anchor token, tokens reused, tokens prefilled)."""
        # Native snapshots restore recurrent state only. Positional attention memory is shared:
        # another prompt can overwrite it, so retain snapshots only along the current live token path.
        if self.dirty:
            self.snaps.clear()
        live = tuple(self.hist)
        self.snaps = {slot: entry for slot, entry in self.snaps.items()
                      if len(entry[0]) <= len(live) and live[:len(entry[0])] == entry[0]}
        target = prompt[:-1]
        best, src = -1, None
        if not self.dirty and len(self.hist) <= len(target) and target[:len(self.hist)] == self.hist:
            best, src = len(self.hist), "live"
        elif not self.dirty:
            self._park_live(target)
        for slot, (toks, _) in self.snaps.items():
            n = len(toks)
            if n > best and n <= len(target) and tuple(target[:n]) == toks:
                best, src = n, slot
        for slot, (toks, _) in self.parks.items():
            n = len(toks)
            if n > best and n <= len(target) and tuple(target[:n]) == toks:
                best, src = n, ("park", slot)
        valid = [] if self.dirty else self.hist  # positions the cards can still be trusted to hold
        self.dirty = True        # until the engine state matches self.hist again
        if src is None:
            self.fn.reset()
            self.hist = []
            self.source = "fresh"
        elif isinstance(src, tuple):
            toks = self.parks[src[1]][0]
            self.fn.park_load(src[1], common_prefix(valid, toks))
            self.hist = list(toks)
            self.parks[src[1]] = (toks, time.time())
            self.source = "park"
        elif src != "live":
            self.fn.snapshot_load(src)
            self.hist = list(self.snaps[src][0])
            self.snaps[src] = (self.snaps[src][0], time.time())
            self.source = "snapshot"
        else:
            self.source = "live"
        self.dirty = False
        self.live_sys = min(marks, default=0)
        reused = len(self.hist)
        pos = reused
        for b in sorted({m for m in marks if reused < m <= len(target)} | {len(target)}):
            if pos < b:
                self.dirty = True
                self.fn.prefill(target[pos:b])
                self.hist = list(target[:b])
                self.dirty = False
                pos = b
            if b > reused and b in marks:
                self._save(self.hist)
        return prompt[-1], reused, len(target) - reused

    def _decode_chained(self, tok, max_new, on_tokens):
        """Greedy decode with fn_decode (the cards feed each token back themselves). Returns (tokens, finish)."""
        out, asked = [], [False]

        def on_token(i, k):
            out.append(i)
            asked[0] = bool(on_tokens([i]))
            return asked[0]

        n = min(max_new, self.ctx - self.fn.n_past())
        self.dirty = True
        toks, consumed = self.fn.decode(tok, n, tuple(self.stop_ids), on_token=on_token)
        self.hist.extend(([tok] + toks)[:consumed])
        self.dirty = False
        self.split = self._split(consumed)
        hit = any(t in self.stop_ids for t in toks[:len(out) + 1])
        return out, "stop" if hit or asked[0] else "length"

    def _decode_spec(self, tok, max_new, on_tokens):
        """Greedy decode with prompt-lookup speculation (identical tokens to plain greedy, see spec_fn.py)."""
        asked = [False]

        def on_tok(ids):
            asked[0] = bool(on_tokens(ids))
            return asked[0]

        n = min(max_new, self.ctx - self.fn.n_past() - 8)   # a guessing forward reads up to 8 tokens
        self.dirty = True
        gen, cons, st = self.spec.generate(self.hist, tok, n, on_tok)
        self.hist.extend(cons)
        self.dirty = False
        self.split = {"speculation": {"forwards_with_guesses": st["guess_steps"], "guesses": st["guessed"],
                                      "guesses_kept": st["accepted"], "rollbacks": st["rollbacks"],
                                      "plain_decoded": st["decode_tokens"]}}
        hit = bool(gen) and gen[-1] in self.stop_ids
        return [t for t in gen if t not in self.stop_ids], "stop" if hit or asked[0] else "length"

    def _split(self, n):
        """Median per-token time split of the last n forwards (us) from the kernels' own %globaltimer stamps.
        GPU0 and GPU1 spans are each one card's clock; the two hand-offs together are the token period minus both,
        so no cross-card clock offset enters any number."""
        if n < 3 or not hasattr(self.fn, "stamps"):
            return None
        t = self.fn.stamps(min(n, 64))
        t = t[t[:, 1] > 0]
        if len(t) < 3:
            return None
        per = np.diff(t[:, 1])
        if self.fn.d.fn_split() >= 48:   # one card: no hand-off
            return {"token_us": round(float(np.median(per)) / 1e3, 1), "gpu0_us": round(float(np.median(t[:-1, 4] - t[:-1, 1])) / 1e3, 1)}
        g0, g1 = t[:-1, 2] - t[:-1, 1], t[:-1, 4] - t[:-1, 3]
        med = lambda x: round(float(np.median(x)) / 1e3, 1)  # noqa: E731
        return {"token_us": med(per), "gpu0_us": med(g0), "gpu1_us": med(g1), "handoffs_us": med(per - g0 - g1),
                "forwards": int(len(per))}

    def generate(self, prompt, max_new, marks, on_tokens, sampler=None, mode=None):
        """Decode. on_tokens(new_ids) -> True to stop. Returns (tokens, finish, stats).
        mode (greedy only): "spec" (default when available), "plain" (fn_decode on the cards), "host" (one forward per
        token from the host loop); the three give identical tokens."""
        t0 = time.perf_counter()
        tok, reused, prefilled = self.prepare(prompt, marks)
        t1 = time.perf_counter()
        out, finish = [], "length"
        self.split = None
        chained = sampler is None and getattr(self.fn, "has_decode", False) and mode != "host"
        used = "host" if sampler is None else "sampled"
        if chained and self.spec is not None and mode in (None, "spec") and max_new > 8 and self.ctx - self.fn.n_past() > 16:
            out, finish = self._decode_spec(tok, max_new, on_tokens)
            used = "spec"
        elif chained and max_new > 0:
            out, finish = self._decode_chained(tok, max_new, on_tokens)
            used = "plain"
        while not chained and len(out) < max_new and self.fn.n_past() + 1 <= self.ctx:
            self.dirty = True
            if sampler is None:
                nxt = int(self.fn.forward([tok])[0])
            else:
                _, lg = self.fn.forward([tok], logits=True)
                nxt = sampler(lg[0])
            self.hist.append(tok)
            self.dirty = False
            if nxt in self.stop_ids:
                finish = "stop"
                break
            out.append(nxt)
            tok = nxt
            if on_tokens([nxt]):
                finish = "stop"
                break
        t2 = time.perf_counter()
        stats = {"prompt_n": len(prompt), "cached_n": reused, "cache_source": self.source, "prompt_ms": round((t1 - t0) * 1e3, 1),
                 "prefilled_n": prefilled, "prompt_per_second": round(prefilled / max(t1 - t0, 1e-9), 1),
                 "predicted_n": len(out), "predicted_ms": round((t2 - t1) * 1e3, 1),
                 "predicted_per_second": round(len(out) / max(t2 - t1, 1e-9), 1), "decode_mode": used}
        if self.split:
            stats["token_split_us"] = self.split
        return out, finish, stats


def make_sampler(req):
    """Host-side sampler from a request's temperature / top_p / top_k / seed, or None for greedy."""
    t = float(req.get("temperature") or 0)
    if t <= 0:
        return None
    top_p = float(req.get("top_p") if req.get("top_p") is not None else 1.0)
    top_k = int(req.get("top_k") or 0)
    rng = np.random.default_rng(req.get("seed"))

    def sample(logits):
        x = logits.astype(np.float64) / t
        idx = np.argpartition(-x, top_k)[:top_k] if 0 < top_k < len(x) else np.arange(len(x))
        p = np.exp(x[idx] - x[idx].max())
        p /= p.sum()
        if top_p < 1.0:
            order = np.argsort(-p)
            keep = order[:int(np.searchsorted(np.cumsum(p[order]), top_p)) + 1]
            idx, p = idx[keep], p[keep] / p[keep].sum()
        return int(rng.choice(idx, p=p))
    return sample


def template_kwargs(req):
    kw = dict(req.get("chat_template_kwargs") or {})
    if "reasoning_effort" in req and "reasoning_effort" not in kw:
        kw["reasoning_effort"] = req["reasoning_effort"]
    if "reasoning_effort" in kw:
        # The template accepts only low/medium/xhigh and raises on anything else; agents send the wider OpenAI set.
        effort = str(kw.pop("reasoning_effort") or "").strip().lower()
        if effort in ("none", "off", "disabled"):
            kw["enable_thinking"] = False
        elif effort in EFFORT:
            kw["reasoning_effort"] = EFFORT[effort]
    return kw


def stop_list(req):
    stops = req.get("stop") or []
    return [stops] if isinstance(stops, str) else list(stops)


@register("faie2fn")
class FAIE2FN(Backend):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.model = cfg.get("model") or "qwen3.8-flash-next-faie2fn"
        self.ctx = int(cfg.get("ctx", 16384))
        self.nsnap = int(cfg.get("snapshots", 4))
        self.sampling = cfg.get("sampling", "greedy")
        if self.sampling not in ("greedy", "honor"):
            raise ValueError("sampling must be 'greedy' or 'honor'")
        self.eng = self.tok = None
        self.load_s = 0.0

    def model_ids(self):
        return [self.model]

    def fingerprint(self):
        return "faie2fn-" + ("sampled" if self.sampling == "honor" else "greedy")

    def start(self, fn_obj=None, tok=None):
        """Load the engine (fn_obj / tok injected by tests that have no GPU)."""
        if fn_obj is None:
            if self.cfg.get("one_card") not in (None, ""):
                os.environ["FN_ONE_CARD"] = str(self.cfg["one_card"])  # before fn.py is imported (it reads it)
            import fn as fnmod   # flashnext/fn.py
            from fn_gpucheck import check
            model_path = self.cfg.get("model_path") or fnmod.SH1
            dll = self.cfg.get("dll") or fnmod.DLL
            if not self.cfg.get("skip_gpucheck"):
                ok, _info, problems = check(model_path, dll, self.ctx, self.nsnap)
                if not ok:
                    self.available, self.reason = False, " | ".join(problems)
                    return
            from fn_tok import QwenTokenizer
            t0 = time.time()
            tok = QwenTokenizer(model_path)
            try:
                fn_obj = fnmod.FN(dll)
            except OSError as e:
                raise RuntimeError(f"cannot load {dll} ({e}); if the file exists, install the Microsoft Visual C++ "
                                   f"2015-2022 x64 redistributable and the current NVIDIA driver") from e
            if os.environ.get("FN_ONE_CARD"):
                if not fn_obj.has_one_card:
                    raise RuntimeError(f"{dll} has no one-card mode; rebuild it from engine/faie2fn.cu")
                prof = self.cfg.get("expert_profile")
                fn_obj.expert_config(np.load(prof) if prof else None,
                                     float(self.cfg.get("expert_reserve_gb", 1.5 + 0.121 * self.nsnap)))
            fn_obj.load(max_ctx=self.ctx, split=int(self.cfg.get("split", 0)), sh1=model_path)
            sdirs = os.environ.get("FN_STEER_DIRS")  # abliteration switch: .npz from refusal_probe.py
            if sdirs:
                if not fn_obj.has_steer:
                    raise RuntimeError(f"{dll} predates steering; rebuild it from engine/faie2fn.cu")
                fn_obj.steer_load(sdirs)
            self.load_s = time.time() - t0
        self.tok = tok
        self.eng = Engine(fn_obj, self.ctx, self.nsnap, {tok.eos, tok.im_end}, bool(self.cfg.get("speculate", True)),
                          float(self.cfg.get("park_gb", 10.0)))
        self.available, self.reason = True, ""

    def props(self):
        f = self.eng.fn if self.eng else None
        p = {"backend": self.name, "type": self.kind, "model": self.model, "n_ctx": self.ctx,
             "snapshots": self.eng.nsnap if self.eng else 0, "load_s": round(self.load_s, 1),
             "pipelined_prefill": bool(f and f.has_prefill), "sampling": self.sampling, "engine": "FAIE2-FN",
             "parked_sessions": sorted(len(t) for t, _ in list(self.eng.parks.values())) if self.eng else [],
             "decode": ("speculative (prompt lookup, lossless)" if self.eng and self.eng.spec else
                        "chained on the cards" if f is not None and getattr(f, "has_decode", False) else "host loop")}
        if f is not None and getattr(f, "has_one_card", False) and hasattr(f, "d"):
            try:
                p["experts"] = f.expert_info()
            except RuntimeError:
                pass
        return p

    # ---------------------------------------------------------------------------------------------

    def _prompt_room(self, prompt, req):
        if len(prompt) >= self.ctx - 1:
            raise BackendError(400, f"context_length_exceeded: prompt is {len(prompt)} tokens, over this model's "
                                    f"maximum context length of {self.ctx} tokens", "context_length_exceeded")
        m = req.get("max_completion_tokens") or req.get("max_tokens") or req.get("n_predict") or -1
        room = self.ctx - len(prompt) - 1
        return room if m is None or m < 0 else min(int(m), room)

    def _sampler(self, req):
        return make_sampler(req) if self.sampling == "honor" else None

    def _apply_steer(self, req):
        """Per-request abliteration switch. Sticky: the engine is touched only on change
        (each change drops + recaptures CUDA graphs). Single-request lock makes this safe."""
        want = req.get("abliterate", 0)
        try:
            s = 1.0 if want is True else float(want or 0.0)
        except (TypeError, ValueError):
            raise BackendError(400, "abliterate must be true/false or 0..2", "invalid_request_error")
        s = max(0.0, min(2.0, s))
        if s != getattr(self, "_steer_cur", 0.0):
            if s and not self.eng.fn.has_steer:
                raise BackendError(400, "abliterate needs the steering DLL (rebuild after 2026-10-30)",
                                   "invalid_request_error")
            self.eng.fn.steer_scale(s)
            self._steer_cur = s
        return s

    def _generate(self, prompt, req, on_tokens):
        max_new = self._prompt_room(prompt, req)
        mode = req.get("fn_decode")
        if mode not in (None, "spec", "plain", "host"):
            raise BackendError(400, "fn_decode must be 'spec', 'plain' or 'host'", "invalid_request_error")
        s = self._apply_steer(req)
        with self.eng.lock:
            out, finish, stats = self.eng.generate(prompt, max_new, prefix_marks(self.tok, prompt), on_tokens,
                                                   self._sampler(req), mode)
        stats["steer_scale"] = s
        return out, finish, stats

    def render(self, req):
        tools = req.get("tools") if req.get("tool_choice") != "none" else None
        kw = template_kwargs(req)
        text = self.tok.render(normalize_messages(req["messages"]), tools=tools, **kw)
        return text, tools, kw.get("enable_thinking", True) is not False

    def chat(self, req, model, sink=None):
        if not req.get("messages"):
            raise BackendError(400, "messages is required", "invalid_request_error")
        text, tools, thinking = self.render(req)
        prompt = self.tok.encode(text)
        st = Stream(self.tok, thinking, stop_list(req))
        base = {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "created": int(time.time()), "model": model,
                "system_fingerprint": self.fingerprint()}

        if sink is None:
            out, finish, stats = self._generate(prompt, req, lambda ids: (st.push(ids), st.stopped)[1])
            st.flush()
            msg = {"role": "assistant", "content": st.content.strip() or None}
            if thinking:
                msg["reasoning_content"] = st.reasoning.strip()
            calls = parse_tool_calls(st.tool_text, tools) if st.tool_text else []
            if calls:
                msg["tool_calls"] = calls
                finish = "tool_calls"
            JOURNAL.add(model, req["messages"], st.content, len(st.reasoning), [c["function"]["name"] for c in calls], finish, stats)
            try:
                _traj(_traj_event(base["id"], model, len(prompt), len(out), stats, finish, calls,
                                  stats.get("steer_scale", 0.0)))
            except Exception:
                pass  # telemetry must never fail a request
            return dict(base, object="chat.completion", choices=[{"index": 0, "message": msg, "finish_reason": finish}],
                        usage={"prompt_tokens": len(prompt), "completion_tokens": len(out),
                               "total_tokens": len(prompt) + len(out),
                               "prompt_tokens_details": {"cached_tokens": stats["cached_n"]}},
                        timings=stats)

        def send(delta, finish=None, extra=None):
            chunk = dict(base, object="chat.completion.chunk", choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
            if extra:
                chunk.update(extra)
            sink.chunk(chunk)

        sink.start()
        send({"role": "assistant", "content": ""})

        def on_tokens(ids):
            st.push(ids)
            d = st.deltas()
            if d:
                send(d)
            return st.stopped

        out, finish, stats = self._generate(prompt, req, on_tokens)
        st.flush()
        d = st.deltas(final=True)
        if d:
            send(d)
        calls = parse_tool_calls(st.tool_text, tools) if st.tool_text else []
        if calls:
            send({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]})
            finish = "tool_calls"
        usage = {"prompt_tokens": len(prompt), "completion_tokens": len(out), "total_tokens": len(prompt) + len(out)}
        send({}, finish, {"usage": usage, "timings": stats})
        JOURNAL.add(model, req["messages"], st.content, len(st.reasoning), [c["function"]["name"] for c in calls], finish, stats)
        try:
            _traj(_traj_event(base["id"], model, len(prompt), len(out), stats, finish, calls,
                              stats.get("steer_scale", 0.0)))
        except Exception:
            pass  # telemetry must never fail a request
        sink.done()
        return None

    def completions(self, req, model, sink=None):
        p = req.get("prompt", "")
        if isinstance(p, list) and p and isinstance(p[0], int):
            prompt = p
        else:
            prompt = self.tok.encode(p if isinstance(p, str) else (p[0] if p else ""))
        if not prompt:
            raise BackendError(400, "prompt is empty", "invalid_request_error")
        st = Stream(self.tok, False, stop_list(req))
        base = {"id": "cmpl-" + uuid.uuid4().hex[:24], "created": int(time.time()), "model": model,
                "system_fingerprint": self.fingerprint()}
        if sink is None:
            out, finish, stats = self._generate(prompt, req, lambda ids: (st.push(ids), st.stopped)[1])
            st.flush()
            res = dict(base, object="text_completion",
                       choices=[{"index": 0, "text": st.content + st.tool_text, "finish_reason": finish}],
                       usage={"prompt_tokens": len(prompt), "completion_tokens": len(out),
                              "total_tokens": len(prompt) + len(out)}, timings=stats)
            if req.get("return_tokens"):
                res["tokens"] = out
            return res
        sink.start()
        sent = [0]

        def on_tokens(ids):
            st.push(ids)
            text = st.content + st.tool_text
            hold = 0 if st.mode == "tools" else max(len(st.TOOL_START), max((len(s) for s in st.stops), default=0)) - 1
            new = text[sent[0]:max(sent[0], len(text) - hold)]
            if new:
                sink.chunk(dict(base, object="text_completion", choices=[{"index": 0, "text": new, "finish_reason": None}]))
                sent[0] += len(new)
            return st.stopped

        out, finish, stats = self._generate(prompt, req, on_tokens)
        st.flush()
        text = st.content + st.tool_text
        sink.chunk(dict(base, object="text_completion", choices=[{"index": 0, "text": text[sent[0]:], "finish_reason": finish}],
                        usage={"prompt_tokens": len(prompt), "completion_tokens": len(out),
                               "total_tokens": len(prompt) + len(out)}, timings=stats))
        sink.done()
        return None

    def tokenize(self, text):
        return self.tok.encode(text)

    def detokenize(self, ids):
        return self.tok.decode(ids)
