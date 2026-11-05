"""Offline tests of the FAIE2-FN front door: HTTP layer, FAIE2-FN backend logic (template, prefix cache, reasoning and
tool-call split, streaming), proxy backend, routing, fallback and the cloud rules. No GPU: the engine is FakeFN.

  python -m unittest discover -s serve/tests -v
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.dirname(HERE)
sys.path.insert(0, SERVE)
sys.path.insert(0, HERE)

import fn_server  # noqa: E402
from fakes import FakeFN, tiny_model_kv, tool_suite_replies, write_gguf  # noqa: E402
from fn_backends import BackendError, Registry  # noqa: E402
from fn_backends.qwen_text import parse_tool_calls  # noqa: E402
from fn_tok import QwenTokenizer, gguf_metadata  # noqa: E402

NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http(url, body=None, stream=False):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = NOPROXY.open(req, timeout=30)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), e.headers
    with r:
        raw = r.read().decode()
    if stream:
        events = [line[6:] for line in raw.split("\n") if line.startswith("data: ")]
        return r.status, events, r.headers
    return r.status, json.loads(raw), r.headers


class Server:
    """One fn_server Handler on an ephemeral loopback port with a given registry."""

    def __init__(self, reg):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), fn_server.Handler)
        self.srv.reg = reg
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = os.path.join(cls.tmp.name, "tiny-00001-of-00002.gguf")
        write_gguf(path, tiny_model_kv())
        cls.tok = QwenTokenizer(path, cache_dir=cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def make_local(self, **cfg):
        reg = Registry({"default": "faie2fn", "backends": [dict({"name": "faie2fn", "type": "faie2fn"}, **cfg)]})
        fake = FakeFN(self.tok, self.tok.n_vocab)
        reg.get("faie2fn").start(fn_obj=fake, tok=self.tok)
        return reg, fake


class TestTokenizer(Base):
    def test_metadata_reader_and_roundtrip(self):
        meta = gguf_metadata(os.path.join(self.tmp.name, "tiny-00001-of-00002.gguf"))
        self.assertEqual(meta["tokenizer.ggml.pre"], "qwen35")
        text = "Hello <|im_start|>user\nما هو 23 °C?<|im_end|>"
        ids = self.tok.encode(text)
        self.assertIn(self.tok.im_start, ids)
        self.assertEqual(self.tok.decode(ids), text)

    def test_reader_matches_gguf_py_writer(self):
        try:
            import gguf
        except ImportError:
            self.skipTest("gguf (pip) not installed")
        path = os.path.join(self.tmp.name, "w.gguf")
        w = gguf.GGUFWriter(path, "qwen4exp")
        w.add_string("tokenizer.ggml.pre", "qwen35")
        w.add_array("tokenizer.ggml.tokens", ["a", "b", "<|im_end|>"])
        w.add_array("tokenizer.ggml.token_type", [1, 1, 3])
        w.add_uint32("tokenizer.ggml.eos_token_id", 2)
        w.add_uint64("qwen4exp.context_length", 262144)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.close()
        meta = gguf_metadata(path)
        self.assertEqual(meta["tokenizer.ggml.tokens"], ["a", "b", "<|im_end|>"])
        self.assertEqual(meta["tokenizer.ggml.token_type"], [1, 1, 3])
        self.assertEqual(meta["tokenizer.ggml.eos_token_id"], 2)


class TestToolParsing(unittest.TestCase):
    TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"properties": {
        "s": {"type": "string"}, "n": {"type": "integer"}, "l": {"type": "array"}}}}}]

    def test_xml_format_types(self):
        calls = parse_tool_calls("<tool_call>\n<function=f>\n<parameter=s>\n42\n</parameter>\n<parameter=n>\n42\n"
                                 "</parameter>\n<parameter=l>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>",
                                 self.TOOLS)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"s": "42", "n": 42, "l": ["a", "b"]})

    def test_json_format_and_parallel(self):
        calls = parse_tool_calls('<tool_call>\n{"name": "f", "arguments": {"n": 1}}\n</tool_call>\n'
                                 '<tool_call>\n{"name": "g", "arguments": "{\\"x\\": 2}"}\n</tool_call>', self.TOOLS)
        self.assertEqual([c["function"]["name"] for c in calls], ["f", "g"])
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"x": 2})

    def test_truncated_call_still_parses(self):
        calls = parse_tool_calls("<tool_call>\n<function=f>\n<parameter=n>\n7\n</parameter>\n", self.TOOLS)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"n": 7})


class TestLocalBackend(Base):
    def setUp(self):
        self.reg, self.fake = self.make_local()
        self.s = Server(self.reg)

    def tearDown(self):
        self.s.close()

    def chat(self, messages, stream=False, **kw):
        return http(self.s.url + "/v1/chat/completions", dict({"model": "anything", "messages": messages, "stream": stream}, **kw),
                    stream=stream)

    def test_models_health_props(self):
        code, body, _ = http(self.s.url + "/v1/models")
        self.assertEqual(body["data"][0]["id"], "qwen3.8-flash-next-faie2fn")
        code, body, _ = http(self.s.url + "/health")
        self.assertEqual((code, body["status"]), (200, "ok"))
        code, body, _ = http(self.s.url + "/props")
        self.assertTrue(body["backends"][0]["pipelined_prefill"])

    def test_reasoning_and_content(self):
        self.fake.reply = self.tok.encode("Short thought.</think>\n\nHello there")
        code, body, hdr = self.chat([{"role": "user", "content": "hi"}])
        m = body["choices"][0]["message"]
        self.assertEqual((code, m["reasoning_content"], m["content"]), (200, "Short thought.", "Hello there"))
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(hdr["X-FN-Backend"], "faie2fn")
        self.assertEqual(body["system_fingerprint"], "faie2fn-greedy")

    def test_thinking_off(self):
        self.fake.reply = self.tok.encode("Plain answer")
        _, body, _ = self.chat([{"role": "user", "content": "hi"}], chat_template_kwargs={"enable_thinking": False})
        m = body["choices"][0]["message"]
        self.assertEqual(m["content"], "Plain answer")
        self.assertNotIn("reasoning_content", m)

    def test_stream_matches_nonstream(self):
        self.fake.reply = self.tok.encode("Think a bit.</think>\n\nStreamed <b>text</b> ✓")
        code, events, hdr = self.chat([{"role": "user", "content": "hi"}], stream=True)
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(e) for e in events[:-1]]
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        self.assertEqual((content, reasoning), ("Streamed <b>text</b> ✓", "Think a bit."))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertIn("usage", chunks[-1])
        self.assertEqual(hdr["Content-Type"], "text/event-stream")

    def test_tool_call_nonstream_and_stream(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        self.fake.reply = self.tok.encode("</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nAmman\n"
                                          "</parameter>\n</function>\n</tool_call>")
        _, body, _ = self.chat([{"role": "user", "content": "weather?"}], tools=tools)
        ch = body["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(ch["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Amman"})
        self.assertIsNone(ch["message"]["content"])
        _, events, _ = self.chat([{"role": "user", "content": "weather?"}], stream=True, tools=tools)
        chunks = [json.loads(e) for e in events[:-1]]
        tc = [c["choices"][0]["delta"]["tool_calls"] for c in chunks if "tool_calls" in c["choices"][0]["delta"]]
        self.assertEqual(tc[0][0]["function"]["name"], "get_weather")
        self.assertEqual(tc[0][0]["index"], 0)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_prefix_cache_live_and_snapshot(self):
        self.fake.reply = self.tok.encode("</think>\n\nFirst answer")
        sys_msg = {"role": "system", "content": "You are a careful agent. " * 20}
        turn1 = [sys_msg, {"role": "user", "content": "one"}]
        _, b1, _ = self.chat(turn1)
        self.assertEqual(b1["timings"]["cached_n"], 0)
        eng = self.reg.get("faie2fn").eng
        self.assertEqual(self.fake.hist, eng.hist)              # server bookkeeping == engine state
        # turn 2 re-renders turn 1's answer without its reasoning: the live state diverges, a snapshot serves the prefix
        turn2 = turn1 + [{"role": "assistant", "content": "First answer"}, {"role": "user", "content": "two"}]
        self.fake.reply = self.tok.encode("</think>\n\nSecond")
        _, b2, _ = self.chat(turn2)
        self.assertGreater(b2["timings"]["cached_n"], 0)
        self.assertEqual(b2["choices"][0]["message"]["content"], "Second")
        self.assertEqual(self.fake.hist, eng.hist)
        prompt2 = self.tok.encode(self.tok.render(turn2))
        self.assertEqual(eng.hist, (prompt2 + self.tok.encode("</think>\n\nSecond"))[:len(eng.hist)])
        # a different user turn after the same system block: served from the system-block snapshot
        _, b3, _ = self.chat([sys_msg, {"role": "user", "content": "other"}])
        sys_len = self.tok.encode(self.tok.render([sys_msg, {"role": "user", "content": "x"}])).index(self.tok.im_end) + 2
        self.assertEqual(b3["timings"]["cached_n"], sys_len)
        self.assertEqual(self.fake.hist, eng.hist)

    def test_stop_and_max_tokens(self):
        self.fake.reply = self.tok.encode("</think>\n\nalpha beta STOP gamma")
        _, body, _ = self.chat([{"role": "user", "content": "x"}], stop=["STOP"])
        self.assertEqual(body["choices"][0]["message"]["content"], "alpha beta")
        _, body, _ = self.chat([{"role": "user", "content": "x"}], max_tokens=3)
        self.assertEqual((body["usage"]["completion_tokens"], body["choices"][0]["finish_reason"]), (3, "length"))

    def test_context_exceeded(self):
        reg, _ = self.make_local(ctx=64)
        s = Server(reg)
        try:
            code, body, _ = http(s.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "x" * 200}]})
        finally:
            s.close()
        self.assertEqual((code, body["error"]["type"]), (400, "context_length_exceeded"))

    def test_sampling_honor_uses_logits(self):
        reg, fake = self.make_local(sampling="honor")
        fake.reply = self.tok.encode("</think>\n\nsampled")
        s = Server(reg)
        try:
            _, body, _ = http(s.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}],
                                                               "temperature": 0.7, "top_p": 0.9, "seed": 1})
        finally:
            s.close()
        self.assertEqual(body["choices"][0]["message"]["content"], "sampled")
        self.assertEqual(body["system_fingerprint"], "faie2fn-sampled")

    def test_completions_tokenize_template(self):
        self.fake.reply = []
        code, body, _ = http(self.s.url + "/tokenize", {"content": "abc"})
        self.assertEqual(self.tok.decode(body["tokens"]), "abc")
        code, body, _ = http(self.s.url + "/detokenize", {"tokens": self.tok.encode("xyz")})
        self.assertEqual(body["content"], "xyz")
        code, body, _ = http(self.s.url + "/apply-template", {"messages": [{"role": "user", "content": "q"}]})
        self.assertTrue(body["prompt"].endswith("<|im_start|>assistant\n"))
        code, body, _ = http(self.s.url + "/v1/completions", {"prompt": "hello", "max_tokens": 4})
        self.assertEqual((code, body["object"]), (200, "text_completion"))

    def test_bad_requests(self):
        code, body, _ = http(self.s.url + "/v1/chat/completions", {"model": "x"})
        self.assertEqual(code, 400)
        code, body, _ = http(self.s.url + "/nope", {})
        self.assertEqual(code, 404)

    def test_tool_suite_wire_format(self):
        """serve/test_tools.py against a scripted engine: checks the server's wire format, not the model."""
        import test_tools
        self.fake.replies = tool_suite_replies()
        cwd = os.getcwd()
        os.chdir(self.tmp.name)
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), mock.patch.object(sys, "argv", ["test_tools.py", "--url", self.s.url,
                                                                                    "--label", "fake"]), \
                    mock.patch.object(test_tools.urllib.request, "urlopen", NOPROXY.open):
                test_tools.main()
            with open("tools_fake.json", encoding="utf-8") as f:
                res = json.load(f)
        finally:
            os.chdir(cwd)
        self.assertEqual((res["passed"], res["total"]), (8, 8), out.getvalue())


class TestRouting(Base):
    def test_proxy_backend_stream_and_nonstream(self):
        up_reg, fake = self.make_local()
        fake.reply = self.tok.encode("</think>\n\nvia proxy")
        up = Server(up_reg)
        reg = Registry({"default": "llamacpp", "backends": [
            {"name": "llamacpp", "type": "openai", "base_url": up.url + "/v1", "models": {"local-llama": "whatever"}}]})
        reg.start(log=lambda *_: None)
        s = Server(reg)
        try:
            code, body, hdr = http(s.url + "/v1/chat/completions", {"model": "local-llama", "messages": [{"role": "user", "content": "q"}]})
            self.assertEqual((code, body["model"], body["choices"][0]["message"]["content"]), (200, "local-llama", "via proxy"))
            self.assertEqual(hdr["X-FN-Backend"], "llamacpp")
            code, events, _ = http(s.url + "/v1/chat/completions", {"model": "local-llama", "stream": True,
                                                                    "messages": [{"role": "user", "content": "q"}]}, stream=True)
            chunks = [json.loads(e) for e in events[:-1]]
            self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), "via proxy")
            self.assertTrue(all(c["model"] == "local-llama" for c in chunks))
            self.assertEqual(events[-1], "[DONE]")
        finally:
            s.close()
            up.close()

    def test_fallback_when_engine_down(self):
        up_reg, fake = self.make_local()
        fake.reply = self.tok.encode("</think>\n\nfrom fallback")
        up = Server(up_reg)
        reg = Registry({"default": "faie2fn", "backends": [
            {"name": "faie2fn", "type": "faie2fn"},
            {"name": "llamacpp", "type": "openai", "fallback": True, "base_url": up.url + "/v1", "models": {"llama": "x"}}]})
        reg.get("faie2fn").available, reg.get("faie2fn").reason = False, "no supported GPU"
        reg.get("llamacpp").start()
        s = Server(reg)
        try:
            code, body, hdr = http(s.url + "/v1/chat/completions", {"model": "qwen3.8-flash-next-faie2fn",
                                                                    "messages": [{"role": "user", "content": "q"}]})
            self.assertEqual((code, hdr["X-FN-Backend"], body["model"]), (200, "llamacpp", "llama"))
            code, h, _ = http(s.url + "/health")
            self.assertEqual(h["backends"]["faie2fn"]["reason"], "no supported GPU")
        finally:
            s.close()
            up.close()

    def test_no_backend_is_503(self):
        reg = Registry({"backends": [{"name": "faie2fn", "type": "faie2fn"}]})
        reg.get("faie2fn").reason = "no supported GPU"
        with self.assertRaises(BackendError) as cm:
            reg.route("x")
        self.assertEqual(cm.exception.status, 503)
        self.assertIn("no supported GPU", cm.exception.message)

    def test_cloud_rules(self):
        cloud = {"name": "or", "type": "openai", "cloud": True, "fallback": True, "base_url": "https://openrouter.ai/api/v1",
                 "api_key_env": "FN_TEST_KEY", "models": {"or-free": "vendor/model:free"}}
        with self.assertRaises(ValueError):          # never the default
            Registry({"default": "or", "backends": [cloud]})
        reg = Registry({"default": "faie2fn", "backends": [{"name": "faie2fn", "type": "faie2fn"}, cloud]})
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FN_TEST_KEY", None)
            reg.get("or").start()
        self.assertFalse(reg.get("or").available)
        self.assertIn("FN_TEST_KEY", reg.get("or").reason)
        with mock.patch.dict(os.environ, {"FN_TEST_KEY": "k"}):
            reg.get("or").start()
        self.assertTrue(reg.get("or").available)
        self.assertFalse(reg.get("or").fallback)     # a cloud backend is never a fallback
        with self.assertRaises(BackendError):         # local engine down: no silent route to the cloud
            reg.route("qwen3.8-flash-next-faie2fn")
        self.assertIs(reg.route("or-free")[0], reg.get("or"))   # only when named
        paid = dict(cloud, models={"or-paid": "vendor/model"})
        reg2 = Registry({"default": "faie2fn", "backends": [{"name": "faie2fn", "type": "faie2fn"}, paid]})
        with mock.patch.dict(os.environ, {"FN_TEST_KEY": "k"}):
            reg2.get("or").start()
        self.assertFalse(reg2.get("or").available)
        self.assertIn("free_only", reg2.get("or").reason)

    def test_loopback_only(self):
        with self.assertRaises(SystemExit):
            fn_server.main(["--host", "0.0.0.0"])


if __name__ == "__main__":
    unittest.main()
