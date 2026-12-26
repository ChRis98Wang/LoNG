"""Fail closed on oversized, external or invalid ONNX models. Does not rewrite the input."""

import argparse
from pathlib import Path

import onnx

LIMIT = 15_000_000


def tensors(message):
    if isinstance(message, onnx.TensorProto):
        yield message
    else:
        for fd, value in message.ListFields():
            if fd.message_type is None:
                continue
            if fd.is_repeated:
                for v in value:
                    yield from tensors(v)
            else:
                yield from tensors(value)


def validate(path):
    path = Path(path)
    n = path.stat().st_size
    if n >= LIMIT:
        raise ValueError(f"{n:,} B >= {LIMIT:,} B")
    model = onnx.load(path, load_external_data=False)
    for t in tensors(model):
        if t.data_location == onnx.TensorProto.EXTERNAL or t.external_data:
            raise ValueError(f"External tensor not allowed: {t.name!r}")
    onnx.checker.check_model(model)
    print(f"PASS  {path.name}  {n:,} B  margin {LIMIT - n:,} B")
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", type=Path)
    for f in p.parse_args().models:
        validate(f)
