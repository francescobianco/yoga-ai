#!/usr/bin/env python3
"""Riconverte solo i tensori scelti di un GGUF, copiando bit-identici tutti gli altri.

Serve per provare tipi con kernel più veloci su Arc Xe-LPG senza riquantizzare il resto
(llama-quantize riquantizzerebbe anche gli expert IQ4_XS, perdendo qualità).

Uso: scripts/retype.py in.gguf out.gguf 'regex=tipo' ['regex=tipo' ...]
     tipi: f16, f32, bf16, q8_0, q5_0, q5_1, q4_0, q4_1 (numpy) e q4_k, q5_k, q6_k, q2_k, q3_k
     (via ggml_quantize_chunk di libggml-base, senza imatrix)
     es.  scripts/retype.py in.gguf out.gguf '^output\\.weight$=q8_0' 'hc_.*_up=f16'
I file multi-parte (split) restano tali: split.no / split.count vengono copiati.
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
GGML_TYPES = {T.Q2_K, T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K}  # quantizzati dalla libreria C


def ggml_quantize(f, qtype):
    """Quantizza f (righe x colonne, float32) con ggml_quantize_chunk; ritorna uint8 (righe, byte/riga)."""
    import ctypes
    lib = getattr(ggml_quantize, "lib", None)
    if lib is None:
        lib = ctypes.CDLL(str(ROOT / "vendor/llama.cpp/build/bin/libggml-base.so"))
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                            ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        ggml_quantize.lib = lib
    f = np.ascontiguousarray(f.reshape(-1, f.shape[-1]), dtype=np.float32)
    nrows, ncols = f.shape
    bs, ts = gguf.GGML_QUANT_SIZES[qtype]
    out = np.empty((nrows, ncols // bs * ts), dtype=np.uint8)
    n = lib.ggml_quantize_chunk(int(qtype), f.ctypes.data, out.ctypes.data, 0, nrows, ncols, None)
    assert n == out.nbytes, (n, out.nbytes)
    return out


def main():
    src, dst, *rules = sys.argv[1:]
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

    # piano: (tensore, nuovo tipo o None)
    plan = []
    for t in reader.tensors:
        new = next((ty for rx, ty in rules if rx.search(t.name)), None)
        # norme, bias e vettori restano F32: sono operandi di op elementwise, non di matmul
        if new == t.tensor_type or len(t.shape) < 2 or "norm" in t.name:
            new = None
        plan.append((t, new))

    shapes = {}
    for t, new in plan:
        if new is None:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
            continue
        ne = [int(x) for x in reversed(t.shape.tolist())]  # numpy order (righe, colonne)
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
            assert ne[-1] % bs == 0, f"{t.name}: righe di {ne[-1]} non multiple di {bs}"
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
            out = ggml_quantize(f, new).reshape(*ne[:-1], -1)
        else:
            out = quantize(f, new)
        writer.write_tensor_data(out, tensor_endianess=reader.endianess)
    writer.close()
    print("OK", dst)


if __name__ == "__main__":
    main()
