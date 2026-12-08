#!/usr/bin/env python3
"""Re-quantize only the chosen tensors of a GGUF, copying all the others bit-identical.

Used to try types with faster kernels on Arc Xe-LPG without re-quantizing the rest
(llama-quantize would also re-quantize the IQ4_XS experts, losing quality).

Usage: scripts/retype.py [--imatrix file.gguf] in.gguf out.gguf 'regex=type' ['regex=type' ...]
       types: f16, f32, bf16, q8_0, q5_0, q5_1, q4_0, q4_1 (numpy) and q4_k, q5_k, q6_k, q2_k, q3_k
       (through ggml_quantize_chunk from libggml-base; --imatrix applies to these)
       e.g. scripts/retype.py in.gguf out.gguf '^output\\.weight$=q8_0' 'hc_.*_up=f16'
Multi-part (split) files stay split: split.no / split.count are copied.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor/llama.cpp/gguf-py"))

import numpy as np  # noqa: E402
import gguf  # noqa: E402
from gguf.quants import dequantize, quantize  # noqa: E402

T = gguf.GGMLQuantizationType
TYPES = {"f16": T.F16, "f32": T.F32, "bf16": T.BF16, "q8_0": T.Q8_0, "q5_0": T.Q5_0,
         "q5_1": T.Q5_1, "q4_0": T.Q4_0, "q4_1": T.Q4_1,
         "q2_k": T.Q2_K, "q3_k": T.Q3_K, "q4_k": T.Q4_K, "q5_k": T.Q5_K, "q6_k": T.Q6_K}
GGML_TYPES = {T.Q2_K, T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K}  # quantized by the C library


def load_imatrix(path):
    """imatrix GGUF (llama-imatrix): tensor name -> per-column importance, (n_expert, n_col) o (n_col,)."""
    r = gguf.GGUFReader(path)
    t = {x.name: np.asarray(x.data, dtype=np.float32) for x in r.tensors}
    out = {}
    for k, s2 in t.items():
        if not k.endswith(".in_sum2"):
            continue
        name = k[:-len(".in_sum2")]
        cnt = t[name + ".counts"].reshape(-1, 1) if s2.ndim == 2 else t[name + ".counts"].reshape(())
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = np.where(cnt > 0, s2 / cnt, np.nan)
    return out


def ggml_quantize(f, qtype, imat=None):
    """Quantize f (rows x columns, float32) with ggml_quantize_chunk; returns uint8 (rows, bytes/row).
    imat: per-column importance (n_col,) or per expert (n_expert, n_col) with f shaped (n_expert, rows, n_col)."""
    import ctypes
    lib = getattr(ggml_quantize, "lib", None)
    if lib is None:
        lib = ctypes.CDLL(str(ROOT / "vendor/llama.cpp/build/bin/libggml-base.so"))
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                            ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        ggml_quantize.lib = lib
    bs, ts = gguf.GGML_QUANT_SIZES[qtype]
    ncols = f.shape[-1]
    # one block per expert (each with its own imatrix), or everything at once
    groups = f.reshape(-1, *f.shape[-2:]) if f.ndim == 3 else f.reshape(1, -1, ncols)
    outs = []
    for e, g in enumerate(groups):
        g = np.ascontiguousarray(g, dtype=np.float32)
        im = None
        if imat is not None:
            row = imat[e] if imat.ndim == 2 else imat
            if np.all(np.isfinite(row)) and row.shape[-1] == ncols:
                im = np.ascontiguousarray(row, dtype=np.float32)
        o = np.empty((g.shape[0], ncols // bs * ts), dtype=np.uint8)
        n = lib.ggml_quantize_chunk(int(qtype), g.ctypes.data, o.ctypes.data, 0, g.shape[0], ncols,
                                    im.ctypes.data if im is not None else None)
        assert n == o.nbytes, (n, o.nbytes)
        outs.append(o)
    return np.concatenate(outs, axis=0)


def main():
    args = sys.argv[1:]
    imats = {}
    if args and args[0] == "--imatrix":
        imats = load_imatrix(args[1])
        args = args[2:]
        print(f"imatrix: {len(imats)} tensors", flush=True)
    src, dst, *rules = args
    rules = [(re.compile(r.rsplit("=", 1)[0]), TYPES[r.rsplit("=", 1)[1].lower()]) for r in rules]
    reader = gguf.GGUFReader(src)
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(dst, arch, endianess=reader.endianess)

    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vt, sub_type=st)

    # plan: (tensor, new type or None)
    plan = []
    for t in reader.tensors:
        new = next((ty for rx, ty in rules if rx.search(t.name)), None)
        # norms, biases and vectors stay F32: they feed elementwise ops, not matmuls
        if new == t.tensor_type or len(t.shape) < 2 or "norm" in t.name:
            new = None
        plan.append((t, new))

    shapes = {}
    for t, new in plan:
        if new is None:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
            continue
        ne = [int(x) for x in reversed(t.shape.tolist())]  # numpy order (rows, columns)
        if new in (T.F16, T.F32, T.BF16):
            dt = {T.F16: np.float16, T.F32: np.float32, T.BF16: np.uint8}[new]
            if new == T.BF16:
                shape = quantize(np.zeros((1, ne[-1]), np.float32), new).shape[1:]
                nbytes = int(np.prod(ne[:-1])) * shape[-1]
                writer.add_tensor_info(t.name, (*ne[:-1], shape[-1]), np.uint8, nbytes, new)
            else:
                nbytes = int(np.prod(ne)) * np.dtype(dt).itemsize
                writer.add_tensor_info(t.name, tuple(ne), dt, nbytes, new)
        else:
            bs, ts = gguf.GGML_QUANT_SIZES[new]
            assert ne[-1] % bs == 0, f"{t.name}: rows of {ne[-1]} not a multiple of {bs}"
            rowb = ne[-1] // bs * ts
            nbytes = int(np.prod(ne[:-1])) * rowb
            writer.add_tensor_info(t.name, (*ne[:-1], rowb), np.uint8, nbytes, new)
        shapes[t.name] = ne
        print(f"  {t.name}: {t.tensor_type.name} -> {new.name} {ne}", flush=True)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    for t, new in plan:
        if new is None:
            writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
            continue
        ne = shapes[t.name]
        f = dequantize(np.asarray(t.data), t.tensor_type).reshape(ne).astype(np.float32)
        if new == T.F32:
            out = f
        elif new == T.F16:
            out = f.astype(np.float16)
        elif new in GGML_TYPES:
            out = ggml_quantize(f, new, imats.get(t.name)).reshape(*ne[:-1], -1)
        else:
            out = quantize(f, new)
        writer.write_tensor_data(out, tensor_endianess=reader.endianess)
    writer.close()
    print("OK", dst)


if __name__ == "__main__":
    main()
