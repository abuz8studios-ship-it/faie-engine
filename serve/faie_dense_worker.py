"""Serve a local dense checkpoint using the FAIE forward pass."""
import argparse
import json
import time
import uuid
from pathlib import Path
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from transformers import AutoTokenizer
from faie_qwen_dense import DenseQwen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--gguf", action="store_true",help="Read a GGUF, including a content-addressed local blob")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    gguf = args.gguf or Path(args.directory).suffix.lower() == ".gguf"
    if gguf:
        from faie2_tok import QwenTokenizer
        from faie_qwen35_gguf import HybridQwen
        token_cache = tempfile.TemporaryDirectory(prefix="faie-tokenizer-")
        tokenizer = QwenTokenizer(args.directory, cache_dir=token_cache.name)
        model = HybridQwen(args.directory,args.device)
        eos = tokenizer.eos
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.directory, local_files_only=True, trust_remote_code=False)
        model = DenseQwen(args.directory, args.device)
        eos = tokenizer.eos_token_id
    limit = model.config["max_position_embeddings"]

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, dict(status="ok", model=args.alias, max_context=limit, device=args.device))
            else:
                self.reply(404, dict(error="Unknown route"))

        def do_POST(self):
            chat = self.path == "/v1/chat/completions"
            if not chat and self.path != "/v1/completions":
                return self.reply(404, dict(error="Unknown route"))
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 64 * 1024**2:
                    raise ValueError("Invalid request size")
                req = json.loads(self.rfile.read(size))
                if req.get("tools") or req.get("stop") or req.get("n", 1) != 1:
                    raise ValueError("This worker supports one text generation per request without tools or stop strings")
                if chat:
                    if any(not isinstance(m["content"], str) for m in req["messages"]):
                        raise ValueError("This profile supports text")
                    kwargs = req.get("chat_template_kwargs", {})
                    if gguf:
                        ids = tokenizer.encode(tokenizer.render(req["messages"],**kwargs))
                    else:
                        ids = tokenizer.apply_chat_template(req["messages"], tokenize=True, add_generation_prompt=True,
                                                            return_dict=False, **kwargs)
                else:
                    ids = tokenizer.encode(req["prompt"]) if gguf else tokenizer.encode(req["prompt"], add_special_tokens=False)
                temperature = float(req.get("temperature", 0))
                top_p = float(req.get("top_p", 1))
                if not 0 <= temperature < float("inf") or not 0 < top_p <= 1:
                    raise ValueError("Invalid sampling parameters")
                maximum = int(req.get("max_completion_tokens", req.get("max_tokens", limit - len(ids))))
                if not ids or not 0 < maximum <= limit - len(ids):
                    raise ValueError("Prompt and output budget exceed context or are empty")
            except (TypeError, ValueError, KeyError) as exc:
                return self.reply(400, dict(error=str(exc)))
            cache, generated, position, step = {}, [], 0, ids
            finish = "length"
            for _ in range(maximum):
                logits = model.forward(step, cache, position)
                if temperature:
                    probs, choices = (logits / temperature).softmax(-1).sort(descending=True)
                    probs[(probs.cumsum(0) - probs) >= top_p] = 0
                    token = choices[torch.multinomial(probs, 1)].item()
                else:
                    token = int(logits.argmax())
                generated.append(token)
                if token in (eos, model.config["eos_token_id"]):
                    finish = "stop"
                    break
                position += len(step)
                step = [token]
            answer = tokenizer.decode(generated, skip_special=True) if gguf else tokenizer.decode(generated, skip_special_tokens=True)
            choice = dict(index=0, finish_reason=finish)
            choice.update(message=dict(role="assistant", content=answer)) if chat else choice.update(text=answer)
            result = dict(id="faie-"+uuid.uuid4().hex, created=int(time.time()), model=args.alias,
                          object="chat.completion" if chat else "text_completion", choices=[choice],
                          usage=dict(prompt_tokens=len(ids), completion_tokens=len(generated), total_tokens=len(ids)+len(generated)))
            if not req.get("stream"):
                return self.reply(200, result)
            if chat:
                choice["delta"] = choice.pop("message")
                result["object"] = "chat.completion.chunk"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(("data: "+json.dumps(result)+"\n\ndata: [DONE]\n\n").encode())

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
