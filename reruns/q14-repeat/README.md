# Qwen3-14B expanded-repeat reruns (4x and 8x)

Aryan's rerun of the two missing cells of the repeat-factor table (`artifacts/w3-december-repeat`).
Shourya's 14B 4x run (62736056) failed with 1,501 exceptions and the 8x allocation (62756636) was cancelled after 52 s.

## Why 62736056 failed
- GPU use was a median 0% (about 90 W) for the whole run; the 14B 2x run (62733724) used 93-94%.
- Worker 0 had 231 engine pauses longer than 5 s (74 of 79 minutes); the 2x run had 2.
- Every pause followed a suffix-decoding trace event. The trace writer has a bounded queue (512) and the engine blocks when it is full. Record size grows with the number of running requests (1 KB to 100 KB), so the stall fed itself: more waiting requests, larger records, longer stalls.
- Replies were short (median 682 tokens vs 956 in the 2x run), so the workload did not cause it.
- After 30 min, requests passed the client's 1,800 s socket read timeout: 2,998 timeout errors, 1,501 failed tasks.

## Changes against Shourya's frozen launcher (`apply.py`)
1. Runtime: a copy of `dbkv-env` (vllm 0.33.0, torch 2.14.0, transformers 5.20.2, flashinfer 0.7.2.post1, triton 3.8.0, arctic-inference 0.1.1, duckdb 2.0.0, as in his runtime) plus `w3-agent-trace` from `src/w3`, in place of his private overlay. Databases: copies of the team snapshots, verified with `SHA256SUMS`.
2. Pre-flight: `check_rerun.py` checks the stream, databases, model, MiniLM revision, frozen agent, bank and plan by content, in place of his path and mtime check.
3. Traces: written to node-local `/tmp` and copied to `$SCRATCH/w3-router/traces` on exit.

Model: Qwen/Qwen3-14B revision `40c069824f4251a91eefaf281ebe4c544efd3e18` (the same snapshot). Settings are otherwise unchanged: thinking on, 8,192 reply tokens, 3-shot canonical with substitution, 90 s agent SQL timeout, 60 tasks/min, 3,000 tasks, four TP=1 workers with suffix decoding.

## Run
```bash
bash reruns/q14-repeat/setup.sh
bash reruns/q14-repeat/launch.sh 4   # in one tmux window
bash reruns/q14-repeat/launch.sh 8   # in another
```
