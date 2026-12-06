"""Screen CPU encoders on the W3 pilot with the existing retrieval metrics."""
import argparse
import itertools
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from compare_question_encoders import evaluate
import onnxruntime as ort
from tokenizers import Tokenizer


def benchmark(name, directory, rows):
    tokenizer = Tokenizer.from_file(str(directory/"tokenizer.json"))
    pad = "<|endoftext|>" if name == "qwen" else "<pad>" if name == "mpnet" else "[PAD]"
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad), pad_token=pad)
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = len(os.sched_getaffinity(0))
    session = ort.InferenceSession(str(directory/"onnx/model.onnx"), options, providers=["CPUExecutionProvider"])
    prefix = {"e5": "query: ", "qwen": "Instruct: Retrieve analytical questions that request the same SQL operations and filters.\nQuery:"}.get(name, "")
    questions = [prefix + r["question"] for r in rows]
    output = session.get_outputs()[0].name
    inputs_needed = [v.name for v in session.get_inputs()]

    def encode(texts):
        encoded = tokenizer.encode_batch(texts)
        mask = np.array([t.attention_mask for t in encoded], dtype=np.int64)
        inputs = {"attention_mask": mask, "input_ids": np.array([t.ids for t in encoded],dtype=np.int64),
                  "token_type_ids": np.array([t.type_ids for t in encoded],dtype=np.int64),
                  "position_ids": np.maximum(mask.cumsum(axis=1)-1,0)}
        if name == "qwen":
            # This decoder export takes an empty KV history for a fresh forward pass.
            empty = np.empty((len(texts),8,0,128),dtype=np.float32)
            inputs.update({k:empty for k in inputs_needed if k.startswith("past_key_values.")})
        hidden, = session.run([output], {k:inputs[k] for k in inputs_needed})
        assert hidden.ndim == 3, (name, output, hidden.shape)
        if name.startswith("bge"):
            pooled = hidden[:,0]
        elif name == "qwen":
            pooled = hidden[np.arange(len(texts)),mask.sum(axis=1)-1]
        else:
            pooled = (hidden * mask[:,:,None]).sum(axis=1) / mask.sum(axis=1,keepdims=True)
        return pooled / np.linalg.norm(pooled,axis=1,keepdims=True)

    encode(questions[:1])
    latency = []
    for i in np.random.default_rng(42).choice(len(rows),64,replace=False):
        start = perf_counter()
        encode([questions[i]])
        latency.append((perf_counter()-start)*1000)
    start = perf_counter()
    vectors = np.concatenate([encode(questions[i:i+16]) for i in range(0,len(rows),16)])
    seconds = perf_counter()-start
    return dict(model=name, distinct=len(questions), batch_seconds=seconds,
                onnx_bytes=(directory/"onnx/model.onnx").stat().st_size,
                singleton_median_ms=float(np.median(latency)),singleton_p95_ms=float(np.percentile(latency,95)),
                counts=evaluate(rows,vectors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stream",type=Path)
    parser.add_argument("name",choices=["minilm","bge-small","mpnet","e5","bge-base","qwen"])
    parser.add_argument("directory",type=Path)
    args = parser.parse_args()
    with args.stream.open() as f:
        rows=list(map(json.loads,itertools.islice(f,1000)))
    rows=list({(r["tenant"],r["question"],r["gold_sql"]):r for r in rows}.values())
    print(json.dumps(benchmark(args.name,args.directory,rows)),flush=True)
