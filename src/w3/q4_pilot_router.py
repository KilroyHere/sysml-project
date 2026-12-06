"""Qwen Q4 assignment with the original MiniLM SQL-catalog embedding."""
import argparse
import os
from pathlib import Path
import signal

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from encoder import BatchEncoder, MiniLM
from router import Router, make_server
from w3trace import Trace


class Q4:
    prompt = "Instruct: Retrieve analytical questions that request the same SQL operations and filters.\nQuery:"

    def __init__(self, path):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        pad = "<|endoftext|>"
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad), pad_token=pad)
        self.tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = len(os.sched_getaffinity(0))
        self.session = ort.InferenceSession(str(path / "onnx/model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.names = [i.name for i in self.session.get_inputs()]
        self.output = self.session.get_outputs()[0].name

    def batch(self, questions):
        tokens = self.tokenizer.encode_batch([self.prompt + q for q in questions])
        mask = np.array([t.attention_mask for t in tokens],dtype=np.int64)
        lengths = mask.sum(axis=1)
        fields = dict(input_ids=np.array([t.ids for t in tokens],dtype=np.int64),
                      attention_mask=mask,position_ids=np.maximum(mask.cumsum(axis=1)-1,0))
        empty = np.empty((len(tokens),8,0,128),dtype=np.float32)
        fields.update({name:empty for name in self.names if name.startswith("past_key_values.")})
        hidden, = self.session.run([self.output], {name:fields[name] for name in self.names})
        pooled = hidden[np.arange(len(tokens)), lengths-1]
        vectors = pooled / np.linalg.norm(pooled,axis=1,keepdims=True)
        inputs = [dict(token_ids=t.ids[:int(n)],token_count=int(n),truncated=bool(t.overflowing))
                  for t,n in zip(tokens,lengths)]
        return vectors,inputs


class PilotRouter(Router):
    def assign(self, task_id, question, include_embedding=False):
        # Finish the catalog encoding before reserving capacity, so an encoder error
        # cannot leave a worker with an unreleased reservation.
        catalog = self.catalog.encode_task(task_id,question) if include_embedding else None
        reply = super().assign(task_id,question,False)
        if catalog is not None:
            reply["question_embedding"] = catalog.tolist()
        return reply


def main():
    p = argparse.ArgumentParser()
    for name in ("model-dir","trace-dir","q4-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--embedding-batch",type=int,default=16)
    p.add_argument("--history-size",type=int,default=64)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--port",type=int,default=9100)
    args = p.parse_args()
    trace = Trace(args.trace_dir,"router")
    separate = os.environ.get("W3_ENCODER_SCOPE", "routing") == "routing"
    catalog_trace = Trace(args.trace_dir,"catalog-encoder") if separate else None
    routing = BatchEncoder(Q4(args.q4_dir),trace,args.embedding_batch)
    if separate:
        router = PilotRouter(routing,args.seed,args.history_size,32,trace)
        router.catalog = BatchEncoder(MiniLM(args.model_dir),catalog_trace,args.embedding_batch)
    else:
        router = Router(routing,args.seed,args.history_size,32,trace)
    trace.emit("router_config",model_dir=str(args.q4_dir),model_revision="36a6d64",
               model="Qwen3-Embedding-0.6B",precision="model_q4.onnx",encoder_input=Q4.prompt,
               max_tokens=256,max_batch=args.embedding_batch,seed=args.seed,history_size=args.history_size,
               warmup=32,capacity_fraction=.30,catalog_encoder="MiniLM" if separate else "Qwen-Q4",
               catalog_revision=(args.model_dir/"REVISION").read_text().strip() if separate else "36a6d64")
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        with make_server(router,args.port) as server:
            server.daemon_threads = False
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        routing.close()
        if separate:
            router.catalog.close()
        trace.close()
        if catalog_trace:
            catalog_trace.close()


if __name__ == "__main__":
    main()
