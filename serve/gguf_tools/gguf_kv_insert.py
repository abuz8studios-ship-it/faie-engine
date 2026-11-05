"""Insert one FLOAT32 KV into a GGUF header (appends to KV section, bumps n_kv).

Usage: gguf_kv_insert.py <in.gguf> <out.gguf> <key> <float-value>
Relative tensor offsets stay valid; data section is streamed verbatim.
"""
import os
import struct
import sys

U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")
F32 = struct.Struct("<f")


def read_str(buf, o):
    ln = U64.unpack_from(buf, o)[0]
    o += 8
    return buf[o:o + ln].decode(), o + ln


def skip_val(buf, o, t):
    if t in (0, 1, 7):
        return o + 1
    if t in (2, 3):
        return o + 2
    if t in (4, 5, 6):
        return o + 4
    if t == 10:
        return o + 8
    if t in (11, 12):
        return o + 8
    if t == 8:
        _, o2 = read_str(buf, o)
        return o2
    if t == 9:
        at = U32.unpack_from(buf, o)[0]
        n = U64.unpack_from(buf, o + 4)[0]
        o += 12
        for _ in range(n):
            o = skip_val(buf, o, at)
        return o
    raise SystemExit(f"unknown value type {t} at {o}")


def encode_kv(spec):
    # spec: "u32:key=value" | "i32:key=value" | "f32:key=value" | "str:key=value"
    typ, rest = spec.split(":", 1)
    key, val = rest.split("=", 1)
    kb = key.encode()
    if typ == "u32":
        return U64.pack(len(kb)) + kb + U32.pack(4) + U32.pack(int(val))
    if typ == "i32":
        return U64.pack(len(kb)) + kb + U32.pack(5) + struct.pack("<i", int(val))
    if typ == "f32":
        return U64.pack(len(kb)) + kb + U32.pack(6) + F32.pack(float(val))
    if typ == "str":
        vb = val.encode()
        return U64.pack(len(kb)) + kb + U32.pack(8) + U64.pack(len(vb)) + vb
    raise SystemExit(f"bad type in spec: {spec!r}")


def main(src, dst, specs):
    ins_list = [encode_kv(s) for s in specs]
    ins = b"".join(ins_list)
    print(f"inserting {len(ins)} bytes: {specs}")
    with open(src, "rb") as f:
        head = f.read(64 << 20)
    assert head[:4] == b"GGUF", "bad magic"
    assert U32.unpack_from(head, 4)[0] == 3, "need GGUF v3"
    n_tensors = U64.unpack_from(head, 8)[0]
    n_kv = U64.unpack_from(head, 16)[0]
    o = 24
    for _ in range(n_kv):
        _, o = read_str(head, o)
        t = U32.unpack_from(head, o)[0]
        o = skip_val(buf := head, o + 4, t)
    kv_end = o  # insertion point: right before tensor infos
    # walk tensor infos to find header end + alignment
    tio_start = o
    for _ in range(n_tensors):
        _, o = read_str(head, o)
        nd = U32.unpack_from(head, o)[0]
        o += 4 + 8 * nd + 4 + 8
    header_end = o
    # alignment
    align = 32
    o2 = 24
    for _ in range(n_kv):
        k, o2 = read_str(head, o2)
        t = U32.unpack_from(head, o2)[0]
        o2 += 4
        if k == "general.alignment" and t == 4:
            align = U32.unpack_from(head, o2)[0]
        o2 = skip_val(head, o2, t)
    data_start = (header_end + align - 1) // align * align
    print(f"tensors={n_tensors} kvs={n_kv} header_end={header_end} align={align} data_start={data_start}")

    print(f"insertion point: {kv_end}")

    new_head = bytearray()
    new_head += head[:8]
    new_head += U64.pack(n_tensors)
    new_head += U64.pack(n_kv + len(ins_list))
    new_head += head[24:kv_end]
    new_head += ins
    new_head += head[kv_end:header_end]
    new_header_end = header_end + len(ins)
    assert len(new_head) == new_header_end
    new_data_start = (new_header_end + align - 1) // align * align
    print(f"new_data_start={new_data_start} (shift={new_data_start - data_start:+d}), offsets untouched (relative)")

    fsize = os.path.getsize(src)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(new_head)
        fo.write(b"\x00" * (new_data_start - new_header_end))
        fi.seek(data_start)
        while True:
            b = fi.read(256 << 20)
            if not b:
                break
            fo.write(b)
    print(f"wrote {dst} size={os.path.getsize(dst)} (was {fsize}, delta={os.path.getsize(dst) - fsize:+d})")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit("usage: gguf_kv_insert.py <in.gguf> <out.gguf> <type:key=value> [more...]")
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
