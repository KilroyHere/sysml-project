# W3 historical reproduction guide

For a new evaluation, follow the [common setup and profile commands](../../README.md#run-an-evaluation). The commands below document the original deployments.

For historical runs, restore the corresponding [published runtime and per-arm settings](../../artifacts/w3-repeat-and-fewshot/published/README.md) before submission. This matters for the original plain-SELECT cache, the five-shot drain deadline, and the later admission and timeout arms. See [all eleven results](../../agent_summary.md).

Each arm uses the same 1,000 W3 mixed-stream questions at 60 Poisson arrivals/minute. Each GPU job needs one Perlmutter node with four A100 40 GB GPUs. Random and semantic both use private SQL caches, live catalog retrieval, prefix caching and suffix decoding. Gold seed and CPU preformat each change the semantic arm separately.

| Launcher variant | Published job | Change | Report |
|---|---:|---|---|
| `baseline` | 62253158 | Uniform random assignment | [Baseline PDF](../../artifacts/w3-router-20261129-1k60/baseline.pdf) |
| `routing` | 62253159 | CPU semantic routing with load balancing | [Full routing study and 17 figures](../../artifacts/w3-router-20261129-1k60/W3%20semantic%20routing%20report.pdf) |
| `gold100` | 62262467 | Gold SQL and results published for the first 100 arrivals | [Gold-seeding PDF](../../artifacts/gold-62262467/report.pdf) |
| `cpuformat` | 62262862 | Serialize individual cache entries on CPU at insertion or update | [CPU-preformatting PDF](../../artifacts/preformat-62262862/report.pdf) |

The [complete report](../../artifacts/w3-consolidated/W3%20SQL%20agent%20experiments.pdf) includes the common-cohort comparison and the original detailed studies. The stopped VRAM-staging pilot is discussed there. Use `cpuformat` for the completed comparison.

## Install on a Perlmutter login node

The W3 driver defaults to 90 seconds for model-issued `execute_sql` calls. Set
`W3_AGENT_SQL_TIMEOUT_S=60` to reproduce the earlier 60-second agent budget.
Grading keeps the frozen agent's 60-second budget. The experiment header records
both budgets, and each SQL lookup records its applicable timeout.

From the root of this checkout, deploy the code to your own scratch. The upstream frozen agent is fetched by Git revision. The setup needs network access for GitHub, Python packages and Hugging Face model files; compute jobs use the staged files offline.

```bash
export W3_CODE="$SCRATCH/w3-router/cpu-router"
export CPU_ACCOUNT=m4999 GPU_ACCOUNT=m4999_g  # replace with your NERSC allocations
mkdir -p "$W3_CODE"
rsync -a --exclude='__pycache__' src/w3/ "$W3_CODE/"
cd "$W3_CODE"
bash setup.sh
bash setup_agents.sh --model
env/bin/python test_router.py --model-dir model
W3_AGENT_DIR="$SCRATCH/w3-router/agent" "$SCRATCH/envs/dbkv-env/bin/python" test_agent_trace.py
```

The model download saves its resolved Qwen3-8B snapshot path in `$SCRATCH/w3-router/agent-model.path`. Reuse that checkpoint for all arms. To select a specific snapshot, set `W3_MODEL_REVISION` before running setup, or export `W3_MODEL_PATH` to an existing snapshot. MiniLM and the two frozen agent files have revision pins in the setup scripts.

## Prepare the workload and databases once on CPU

For exact team-stream replay, use the original seed-0 stream and both schema briefs:

```bash
export W3_DATA=/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3
export W3_STREAM="$W3_DATA/streams/w3_mix_s0.jsonl"
export W3_DB_ROOT=/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k
sha256sum "$W3_STREAM"
```

The published whole-stream SHA-256 is `88898f95cd68dc5506b979056e0a88d23bd8ab61f014375b8a5f08fb08f75490`. The driver reads its first 1,000 positions and resolves database paths under `W3_DB_ROOT` using benchmark and tenant. Leave the stream bytes intact. Provide `tpch/tpch_sf10.duckdb`, `tpch/tpch_sf100.duckdb` and `tpcds/tpcds_sf10.duckdb` under that root. Reuse the same immutable files for all four runs.

If these databases are missing, the upstream CPU generation jobs build them. In a new checkout, use the following from a login node, replacing the allocation names with your NERSC accounts:

```bash
export CPU_ACCOUNT=m4999 GPU_ACCOUNT=m4999_g
cd "$SCRATCH/w3-router/dbkv"
git checkout --detach b66e34a024f0e0a383273d7f6b3f92f054c08974
for job in tpch_gen tpch_sf100 tpcds_gen; do
    sbatch -A "$CPU_ACCOUNT" "slurm/$job.sbatch"
done
```

Wait for all CPU jobs to finish successfully before starting the GPU experiments. If team CFS is unavailable, follow the [pinned upstream W3 build and brief-generation instructions](https://github.com/KilroyHere/dbkv/blob/b66e34a024f0e0a383273d7f6b3f92f054c08974/docs/REPRODUCE.md#2-data). Point `W3_DATA` and `W3_STREAM` to those files. Record their checksum. Rebuilding produces a fresh workload artifact; compare it with the archived checksum before claiming an exact input replication.

## Submit the four arms

Use the same exported data paths in this shell. Submit from the deployed directory so Slurm can resolve paths consistently. Each submission gets a fresh process and private caches. Gold preparation is a CPU job that verifies the reference rows on your database instances.

```bash
cd "$W3_CODE"
W3_VARIANT=baseline bash run_node.sbatch --check-only
W3_VARIANT=routing bash run_node.sbatch --check-only
gold_prep=$(sbatch --parsable -A "$CPU_ACCOUNT" prepare_gold.sbatch)
random_job=$(W3_VARIANT=baseline sbatch --parsable -A "$GPU_ACCOUNT" run_node.sbatch)
semantic_job=$(W3_VARIANT=routing sbatch --parsable -A "$GPU_ACCOUNT" run_node.sbatch)
export W3_COMPARISON_JOB="${semantic_job%%;*}"
gold_job=$(W3_VARIANT=gold100 sbatch --parsable -A "$GPU_ACCOUNT" \
    --dependency="afterok:$W3_COMPARISON_JOB:${gold_prep%%;*}" --kill-on-invalid-dep=yes run_node.sbatch)
format_job=$(W3_VARIANT=cpuformat sbatch --parsable -A "$GPU_ACCOUNT" \
    --dependency="afterok:$W3_COMPARISON_JOB" --kill-on-invalid-dep=yes run_node.sbatch)
printf '%s\n' "random=$random_job semantic=$semantic_job gold=$gold_job preformat=$format_job"
```

Follow-ups check the reference stream, database stamps, model path, agent files, router, encoder and briefs before starting model servers. Keep the semantic trace and inputs available. For a manual preflight after its dependencies finish, run `W3_VARIANT=gold100 bash run_node.sbatch --check-only` or use `cpuformat`. Jobs write to `$SCRATCH/w3-router/traces/JOB_ID`. Verify `sacct -X -j JOB_ID` shows completion, all 1,000 tasks ended, and the eight engine shards each have a matching `.flushed` marker. Ending these batch jobs releases their nodes.

## Reduce new traces and regenerate plots

Use Python 3.11+ on Linux for reductions. A separate CPU analysis environment can use `python -m pip install numpy pandas matplotlib reportlab`. Run from `$W3_CODE`; replace shell variables with actual job IDs if starting in another shell.

```bash
t="$SCRATCH/w3-router/traces"
out="$SCRATCH/w3-router/analysis/$W3_COMPARISON_JOB"
mkdir -p "$out"
python compare_pilot.py "$t/${random_job%%;*}" "$t/$W3_COMPARISON_JOB" "$out/routing"
python plot_pilot.py "$out/routing"
python compare_followup.py "$t/$W3_COMPARISON_JOB" "$t/${gold_job%%;*}" > "$out/gold-paired.json"
python compare_followup.py "$t/$W3_COMPARISON_JOB" "$t/${format_job%%;*}" > "$out/preformat-paired.json"
python reduce_gold.py "$t" "$out/gold" --reference-job "$W3_COMPARISON_JOB" --gold-job "${gold_job%%;*}"
python analyze_gold.py "$out/gold"
python reduce_preformat.py "$t" "$out/preformat" --reference-job "$W3_COMPARISON_JOB" --preformat-job "${format_job%%;*}"
python analyze_preformat.py "$out/preformat"
```

For interpretation use the generated tables and charts for the new IDs. The checked-in narrative reports describe the published runs. Input order and arrival seed are reproducible; concurrent tool completion, routing decisions and cache history can vary. Use matched question IDs for latency, all measured arrivals for accuracy and deadline success, and positions 101–1,000 for the primary gold-seeding comparison.

To rebuild the **published reports** from the repository's bundled evidence, install `pandas numpy pillow python-docx lxml cairosvg` with a working Cairo runtime. Run `python src/w3/report_appendices.py` then `python src/w3/report_combined.py`. The Word documents can be exported as PDFs with Word or LibreOffice. The original routing figures, per-call and per-question tables, and archived reports remain in their respective artifact directories. Multi-gigabyte raw traces, generated databases and model weights are external inputs.

## December campaign replay guides

Use the [December model archive guide](../../artifacts/w3-december-models/README.md) for Qwen and Granite thinking, model-size and load experiments. The [expanded-workload guide](../../artifacts/w3-december-repeat/README.md) covers 2×, 4× and 8× streams and the split-serving experiments. The [all-Q4 guide](../../artifacts/w3-all-q4/README.md) gives the launch command and embedding hashes for the final replay. The [cross-run data dictionary](../../artifacts/w3-task-outcomes/README.md) describes the common outcome export.
