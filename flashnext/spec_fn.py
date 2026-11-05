"""Lossless speculative decoding for FAIE2-FN with prompt lookup (no draft model).

The guesses come from the text already in context: the most recent earlier occurrence of the last 4 (else 3, else 2)
tokens, and the tokens that followed it. One forward of up to 8 tokens (pending tokens + guesses) checks every guess
against the model's own greedy argmax; the agreeing prefix plus the model's next token are kept, so the output is the
greedy output token for token (the engine computes each token the same way whatever the block size).

The recurrent state (DeltaNet, n-gram history) cannot be rewound by position, so before a guessing forward the
committed state is saved (fn_snapshot_save) and, when a guess fails, loaded back; the tokens verified in that forward
are then fed again at the front of the next one instead of in a forward of their own. When the context offers no
guesses, decoding runs on the cards (fn_decode), whose callback stops it as soon as guesses appear again.

How many guesses: each guess is taken to hold with probability q given the ones before it held (estimated from the
guesses kept and the misses so far, older evidence decaying), so k guesses keep q(1 - q^k)/(1 - q) on average and
miss with probability 1 - q^k. With the measured forward costs below, every step takes the k (0 = no guessing) with
the most expected tokens per millisecond. While no k pays, one probe of K_MIN guesses after `wait` plain tokens
(doubling up to 64) keeps q current, so a context that turns repetitive wins guessing back.
"""

import time

MAXT = 8         # tokens per forward
K_MIN = 3        # fewest guesses in a guessing forward
# measured on this machine (probe_fn.py, 2026-10-28, exact-width GEMV kernels; two runs agreed within 0.2 ms)
FWD_MS = {1: 5.52, 2: 6.81, 3: 8.19, 4: 9.44, 5: 11.11, 6: 12.54, 7: 14.94, 8: 16.61}
PLAIN_MS = 5.41  # per token, fn_decode (bench_decode_fn.py)
SNAP_MS = 0.55   # fn_snapshot_save or fn_snapshot_load
Q_PRIOR = (4.0, 1.0)   # (guesses kept, misses) assumed for 3/4-gram matches before any evidence: q = 0.8
Q_PRIOR_2 = (1.0, 1.0)  # the same for 2-gram matches: q = 0.5 (below what pays; they earn guessing by holding)
Q_KEEP = 0.7     # weight of the old evidence per guessing forward


def expected(q, k):
    """(guesses kept on average, probability of a miss) for k guesses that each hold with probability q."""
    return (k if q >= 1 else q * (1 - q ** k) / (1 - q)), 1 - q ** k


def best_k(q, npend, avail, saved):
    """Guesses to put after npend pending tokens (avail on offer; 0 = no guessing) for the most tokens per ms."""
    best, bk = 1.0 / (PLAIN_MS if npend == 1 else FWD_MS[npend]), 0
    for k in range(K_MIN, min(avail, MAXT - npend) + 1):
        kept, miss = expected(q, k)
        rate = (1 + kept) / (FWD_MS[npend + k] + (0 if saved else SNAP_MS) + miss * SNAP_MS)
        if rate > best:
            best, bk = rate, k
    return bk


class Lookup:
    """n-gram index over a token history (end positions of every 2-, 3- and 4-gram)."""

    def __init__(self, toks=(), gmin=2, gmax=4):
        self.h = []
        self.idx = {g: {} for g in range(gmax, gmin - 1, -1)}
        self.extend(toks)

    def extend(self, toks):
        for t in toks:
            self.h.append(int(t))
            n = len(self.h)
            for g, d in self.idx.items():
                if n >= g:
                    d.setdefault(tuple(self.h[n - g:]), []).append(n)

    def propose(self, k, kmin=K_MIN):
        """(up to k tokens that followed the latest earlier occurrence of the history's suffix, the suffix length g),
        longest n-gram first; ([], 0) when there is none."""
        n = len(self.h)
        if k < kmin:
            return [], 0
        for g, d in self.idx.items():
            if n < g:
                continue
            for e in reversed(d.get(tuple(self.h[n - g:]), ())):
                if e < n and n - e >= kmin:   # an earlier occurrence with at least kmin tokens after it
                    return self.h[e:e + k], g
        return [], 0


class Speculator:
    def __init__(self, fn, slot, stops=(), kmin=K_MIN):
        self.fn, self.slot, self.stops, self.kmin = fn, slot, set(stops), kmin

    def generate(self, context, first, n, on_tokens=None):
        """Greedy-decode n tokens after `first`. The engine must hold `context` (every token before `first`).
        on_tokens(ids) -> True stops (called with the tokens that are not stop tokens, in order).
        Returns (tokens, consumed, stats): tokens after `first` (a stop token last, if one was hit);
        consumed = the tokens the engine read during the call, in order (first, ...)."""
        fn = self.fn
        look = Lookup(list(context) + [first])
        pend = [int(first)]          # known tokens the engine has not read yet
        saved = False                # snapshot slot holds the committed state
        gen, cons = [], []
        # decayed counts of guesses kept and misses, apart for 2-gram matches (short, often a common phrase) and
        # 3/4-gram matches: q = kept / (kept + misses)
        qc = {2: list(Q_PRIOR_2), 3: list(Q_PRIOR)}
        wait, quiet = 0, 0           # probe spacing while no k pays; quiet = plain tokens since the last guessing forward
        last_g = [0]

        def q_of(g):
            a, r = qc[min(g, 3)]
            return a / (a + r)

        def plan(npend, is_saved):
            """The guesses for the next forward ([] = none): best_k of what the history offers, or a probe (3/4-gram)."""
            offer, g = look.propose(MAXT - npend, self.kmin)
            if not offer:
                return []
            k = best_k(q_of(g), npend, len(offer), is_saved)
            if k == 0 and npend == 1 and quiet >= wait and g >= 3:
                k = self.kmin
            last_g[0] = g
            return offer[:k]
        st = {"steps": 0, "guess_steps": 0, "guessed": 0, "accepted": 0, "rollbacks": 0, "decode_tokens": 0,
              "t_guess": 0.0, "t_decode": 0.0, "t_snap": 0.0}
        done = [False]

        def emit(toks):
            for t in toks:
                if done[0] or len(gen) >= n:
                    done[0] = True
                    return
                gen.append(t)
                if t in self.stops or (on_tokens and on_tokens([t])):
                    done[0] = True
                    return

        while not done[0] and len(gen) < n:
            st["steps"] += 1
            guesses = plan(len(pend), saved)
            if guesses:
                t0 = time.perf_counter()
                if not saved:
                    fn.snapshot_save(self.slot)
                    saved = True
                t1 = time.perf_counter()
                inp = pend + guesses
                am = fn.forward(inp)
                j = len(pend) - 1
                a = 0
                while a < len(guesses) and guesses[a] == int(am[j + a]):
                    a += 1
                new = guesses[:a] + [int(am[j + a])]
                t2 = time.perf_counter()
                if a == len(guesses):     # every input read and right: commit
                    cons += inp
                    pend = [new[-1]]
                    saved = False
                else:                     # back to the committed state; the verified tokens lead the next forward
                    fn.snapshot_load(self.slot)
                    pend = pend + new
                    st["rollbacks"] += 1
                t3 = time.perf_counter()
                st["guess_steps"] += 1
                st["guessed"] += len(guesses)
                st["accepted"] += a
                c = qc[min(last_g[0], 3)]
                c[0], c[1] = Q_KEEP * c[0] + a, Q_KEEP * c[1] + (a < len(guesses))
                wait = 0 if best_k(q_of(3), 1, MAXT - 1, False) else min(max(2 * wait, 4), 64)
                quiet = 0
                st["t_guess"] += t2 - t1
                st["t_snap"] += (t1 - t0) + (t3 - t2)
                look.extend(new)
                emit(new)
            elif len(pend) > 1:           # verified tokens left over from a rollback, no guesses: read them, commit
                t0 = time.perf_counter()
                am = fn.forward(pend)
                cons += pend
                b = int(am[-1])
                pend = [b]
                saved = False
                st["t_guess"] += time.perf_counter() - t0
                look.extend([b])
                emit([b])
            else:                         # plain decoding on the cards until guesses show up
                t0 = time.perf_counter()
                seen = []

                def cb(i, k):
                    nonlocal quiet
                    seen.append(i)
                    look.extend([i])
                    emit([i])
                    quiet += 1
                    return done[0] or bool(plan(1, False))

                toks, c = fn.decode(pend[0], n - len(gen), tuple(self.stops), on_token=cb)
                cons += ([pend[0]] + toks)[:c]
                saved = False
                pend = [toks[-1]]
                if len(seen) < len(toks) and not done[0]:   # the queued forward's token (cb stop) or a stop token
                    t = toks[len(seen)]
                    look.extend([t])
                    emit([t])
                st["decode_tokens"] += len(toks)
                st["t_decode"] += time.perf_counter() - t0
        return gen, cons, st
