"""One CPU MiniLM session. Concurrent arrivals can share a forward pass."""

from concurrent.futures import Future
from pathlib import Path
import os
import queue
import threading
import time
import numpy as np


class MiniLM:
    def __init__(self, directory):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        options = ort.SessionOptions()
        if hasattr(os, "sched_getaffinity"):
            options.intra_op_num_threads = len(os.sched_getaffinity(0))
        self.model = ort.InferenceSession(
            str(Path(directory) / "onnx/model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.inputs = [item.name for item in self.model.get_inputs()]

    def batch(self, questions):
        # all-MiniLM-L6-v2 embeds raw English text; chat or instruction wrappers distort the input.
        enc = self.tokenizer.encode_batch(questions)
        keys = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        fields = {k: np.asarray([getattr(t, keys[k]) for t in enc], dtype=np.int64) for k in self.inputs}
        hidden = self.model.run(["last_hidden_state"], fields)[0]
        vectors = []
        for row, tokens in zip(hidden, enc):
            pooled = row[np.asarray(tokens.attention_mask, dtype=bool)].mean(axis=0)
            vectors.append(pooled / np.linalg.norm(pooled))
        inputs = []
        for tokens in enc:
            length = sum(tokens.attention_mask)
            inputs.append(
                dict(token_ids=tokens.ids[:length], token_count=length, truncated=bool(tokens.overflowing))
            )
        return vectors, inputs

    def __call__(self, question):
        return self.batch([question])[0][0]


class BatchEncoder:
    def __init__(self, model, trace, max_batch=16):
        if max_batch < 1:
            raise ValueError("batch size must be positive")
        self.model, self.trace, self.max_batch = model, trace, max_batch
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def encode_task(self, task_id, question):
        future = Future()
        self.queue.put((task_id, question, time.monotonic_ns(), future))
        return future.result()

    def _serve(self):
        while (first := self.queue.get()) is not None:
            batch = [first]
            closing = False
            while len(batch) < self.max_batch:
                try:
                    item = self.queue.get_nowait()
                    if item is None:
                        closing = True
                        break
                    batch.append(item)
                except queue.Empty:
                    break
            started = time.monotonic_ns()
            try:
                vectors, inputs = self.model.batch([row[1] for row in batch])
                self.trace.emit(
                    "embedding_batch",
                    task_ids=[r[0] for r in batch],
                    queued_ns=[r[2] for r in batch],
                    started_ns=started,
                    ended_ns=time.monotonic_ns(),
                    inputs=inputs,
                )
                for row, vector in zip(batch, vectors, strict=True):
                    row[3].set_result(vector)
            except Exception as exc:
                for row in batch:
                    if not row[3].done():
                        row[3].set_exception(exc)
            if closing:
                break

    def close(self):
        # Caller first joins all request handlers / driver tasks.
        self.queue.put(None)
        self.thread.join()
