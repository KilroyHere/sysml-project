"""CPU check of the pinned native suffix tree and vLLM accounting using controlled tokens."""

import argparse
from pathlib import Path
import os
from types import SimpleNamespace

import numpy as np


def verify(directory):
    os.environ.update(W3_TRACE_DIR=str(directory), W3_WORKER="0")
    from w3trace import engine
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer

    engine.register()
    req = SimpleNamespace(request_id="chatcmpl-native-check", external_req_id=None)
    InputProcessor.assign_request_id(req)
    spec = SimpleNamespace(
        num_speculative_tokens=24,
        suffix_decoding_max_tree_depth=64,
        suffix_decoding_max_spec_factor=1.0,
        suffix_decoding_min_token_prob=0.1,
        suffix_decoding_max_cached_requests=256,
    )
    proposer = SuffixDecodingProposer(
        SimpleNamespace(speculative_config=spec, model_config=SimpleNamespace(max_model_len=1024))
    )
    tokens = [21, 22, 23, 24, 25, 26] * 10 + [21, 22, 23]
    ids = {req.request_id: 0}
    batch = SimpleNamespace(
        req_ids=[req.request_id],
        req_id_to_index=ids,
        num_tokens_no_spec=[len(tokens)],
        num_prompt_tokens=[len(tokens) - 1],
        token_ids_cpu=np.array([tokens], dtype=np.int32),
    )
    draft = proposer.propose(24, batch, [[tokens[-1]]])[0]
    assert draft and draft[0] == 24
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.log_stats, scheduler.num_spec_tokens = True, 24
    scheduled = SimpleNamespace(scheduled_spec_decode_tokens={req.request_id: draft})
    output = SimpleNamespace(req_id_to_index=ids, sampled_token_ids=[[draft[0], 99]])
    token = engine._step.set((1, scheduled, output))
    try:
        stats = scheduler.make_spec_decoding_stats(None, len(draft), 1, None, req.request_id)
        assert stats.num_accepted_tokens == 1
    finally:
        engine._step.reset(token)
        engine._writer.close()
    from analyze_trace import events

    rows = list(events(engine._writer.path))
    proposal = next(e["requests"][0] for e in rows if e["event"] == "suffix_proposal")
    assert proposal["match"]["length"] > 0 and proposal["draft"] == draft
    print(f"Native draft length {len(draft)}; controlled verification accepted one. {engine._writer.path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    verify(parser.parse_args().trace_dir)
