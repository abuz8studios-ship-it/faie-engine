"""faie_detok: ids -> text via vocab.bin (GLM BPE pieces, display use)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()


def load_vocab():
    with open(os.path.join(HERE, "vocab.bin"), "rb") as f:
        return [ln.replace(b"<NL>", b"\n") for ln in f.read().split(b"\n")]


def detok(ids, vocab):
    out = b"".join(vocab[i] for i in ids)
    text = out.decode("utf-8", errors="replace")
    return text.replace("\u0120", " ").replace("\u010a", "\n")


if __name__ == "__main__":
    v = load_vocab()
    ids = [int(x) for x in sys.argv[1].split(",")]
    print(repr(detok(ids, v)))
    print(detok(ids, v))
