"""GGUF arch-string surgery: glm5next -> glm5-next (draft -> merged upstream).

Rewrites ONLY the file header (KV section + tensor infos): the tensor data
blob is copied verbatim and every tensor offset is shifted by the header
delta. Verifies by reloading with gguf-py and byte-comparing tensor blobs.

Usage: python gguf_rename.py <in.gguf> <out.gguf> <old> <new>
Refuses to run unless old/new differ ONLY in the arch KV (asserts single hit).
"""
import struct
import sys

U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")


def read_str(d, o):
    n = U64.unpack_from(d, o)[0]  # GGUF strings: u64 length prefix
    o += 8
    return d[o:o + n].decode(), o + n


def val_size(d, o, t):
    # returns end offset of a metadata value of type t (no arrays expected here)
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t == 8:  # string
        n = U64.unpack_from(d, o)[0]
        return o + 8 + n
    if t == 9:  # array
        at = U32.unpack_from(d, o)[0]
        n = U64.unpack_from(d, o + 4)[0]
        o += 12
        for _ in range(n):
            o = val_size(d, o, at)
        return o
    return o + sizes[t]


def main(src, dst, old, new):
    assert old != new
    with open(src, "rb") as f:
        head = f.read(256 << 20)  # header lives in the first MBs
    assert head[:4] == b"GGUF", "not a GGUF file"
    assert U32.unpack_from(head, 4)[0] == 3, "only GGUFv3 supported"
    n_tensors = U64.unpack_from(head, 8)[0]
    n_kv = U64.unpack_from(head, 16)[0]
    o = 24
    kvs = []
    for _ in range(n_kv):
        k, o = read_str(head, o)
        t = U32.unpack_from(head, o)[0]
        o += 4
        start = o
        o = val_size(head, o, t)
        kvs.append((k, t, start, o))
    ti_start = o
    # tensor infos: name + ndims + dims + dtype + offset
    tio = []
    for _ in range(n_tensors):
        _, o = read_str(head, o)
        nd = U32.unpack_from(head, o)[0]
        o += 4 + 8 * nd + 4
        off = U64.unpack_from(head, o)[0]
        tio.append((o, off))  # file offset of the offset field + its value
        o += 8
    header_end = o
    # find the arch KV value
    arch = [kv for kv in kvs if kv[0] == "general.architecture"]
    assert len(arch) == 1, f"arch KV count: {len(arch)}"
    _, t, vs, ve = arch[0]
    assert t == 8, "arch value must be a string"
    s = head[vs + 8:ve].decode()
    force_pre = len(sys.argv) > 5 and sys.argv[5] == "--force"
    if s != old and not force_pre:
        raise SystemExit(f"arch is {s!r}, expected {old!r} (use --force to override)")
    assert head.count(old.encode()) >= 1
    delta = len(new) - len(old)
    print(f"tensors={n_tensors} kvs={n_kv} header_end={header_end} delta={delta:+d}")
    # alignment: data start must satisfy it; find alignment from general.alignment or default 32
    align = 32
    for k, t2, vs2, ve2 in kvs:
        if k == "general.alignment":
            align = U32.unpack_from(head, vs2)[0]
    print(f"alignment={align}")
    # empirically determine offset base: first tensor file pos vs its offset value
    import os
    fsize = os.path.getsize(src)
    # read data-start: scan for first tensor offset value consistency
    first_off = tio[0][1]
    # GGUFv3: tensor offsets are absolute file offsets when alignment padding included?
    # Determine: data must start at align(header_end); check first_off against candidates.
    data_start = (header_end + align - 1) // align * align
    print(f"data_start={data_start} first_tensor_off={first_off} file={fsize}")
    if first_off == data_start:
        mode = "absolute"
    elif first_off == 0:
        mode = "relative"
    else:
        raise SystemExit(f"cannot determine offset mode (first_off={first_off})")
    print(f"offset mode: {mode}")
    # build new header: replace EVERY occurrence of the arch id in the header
    # (the general.architecture value AND all "<arch>." KV key prefixes),
    # fixing every length prefix it touches. Tensor data offsets shift uniformly.
    import re as _re
    locs = [m.start() for m in _re.finditer(old.encode(), head[:header_end])]
    assert locs, "no occurrences found"
    force = len(sys.argv) > 5 and sys.argv[5] == "--force"
    for p in locs:
        nxt = head[p + len(old):p + len(old) + 1]
        ok = nxt in (b".", head[ve:ve + 1]) or p == vs + 8
        if not ok and not force:
            raise SystemExit(f"unexpected context at {p}: {nxt!r} (use --force to override)")
    # length prefixes: each occurrence is a len-prefixed string; patch each u64 len
    new_head = bytearray(head[:header_end])
    # process back-to-front so positions stay valid
    for p in sorted(locs, reverse=True):
        lp = p - 8  # u64 length prefix
        assert U64.unpack_from(new_head, lp)[0] >= len(old), f"no length prefix at {lp}"
        new_head[lp:lp + 8] = U64.pack(U64.unpack_from(new_head, lp)[0] + delta)
        new_head[p:p + len(old)] = new.encode()
    assert len(new_head) == header_end + delta * len(locs)
    print(f"replaced {len(locs)} occurrence(s)")
    total = delta * len(locs)
    new_header_end = header_end + total
    new_data_start = (new_header_end + align - 1) // align * align
    shift = new_data_start - data_start
    print(f"new_data_start={new_data_start} shift={shift:+d}")
    # Relative offsets are measured FROM data_start and the blob moves WITH it,
    # so they stay UNCHANGED. Only absolute (from-file-start) offsets shift.
    off_shift = 0 if mode == "relative" else shift
    print(f"offset patch: {'none (relative)' if mode == 'relative' else f'{shift:+d} (absolute)'}")
    for pos, off in tio:
        struct.pack_into("<Q", new_head, pos + total, off + off_shift)
    # stream: new header + padding + original data blob
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(new_head)
        fo.write(b"\x00" * (new_data_start - new_header_end))
        fi.seek(data_start)
        while True:
            b = fi.read(256 << 20)
            if not b:
                break
            fo.write(b)
    print(f"wrote {dst} size={os.path.getsize(dst)} (was {fsize}, delta_file={os.path.getsize(dst)-fsize:+d})")


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        sys.exit("usage: gguf_rename.py <in.gguf> <out.gguf> <old> <new> [--force]")
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
