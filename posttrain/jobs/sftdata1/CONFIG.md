# sftdata1: build Alder's SFT data v1 in full (prepared 26 Nov 2026, NOT APPROVED, NOT LAUNCHED)

Prepared by the SFT data helper at $0. The coordinator approves and launches (contract section 4).
Labels: [MEASURED] our runs; [ESTIMATE] projections; [EXTERNAL] vendor pages.

## Objective and success test

- **Objective:** the full SFT data v1 (`posttrain/data/MIX.md`): about 150M rendered training tokens plus a 1.5%
  validation split, contract section 2 rows, saved to private R2 and private HF at
  `launchkit/runs/sftdata1/save/a<N>/out/` with `manifest.json`.
- **Success test (the job checks it; a failure still saves, then exits non-zero):** every written row re-read and
  valid under the shared renderer and the row schema, at most 2,048 tokens, ids unique; train tokens at least 90% of
  the target; declines at least 5% of rows; tool calls at least 20% of tokens; think 25-55% of tokens; both saves
  verified by the kit (sha256 re-read from R2, HF checksum).
- **Not tested by this job:** whether the data teaches the model (that is the SFT run's job and its evals).

## Config

- One Shadeform machine, GPU unused: massedcompute RTX A6000 first ($0.51-0.57/h, read-only pool list 26 Nov 18:06
  IST [MEASURED]), else L40 / L40S / RTX6000Ada up to $1.20/h. Env pack `posttrain-v1` (Python 3.12, tiktoken,
  pyarrow, numpy; no zstd module: the kit's own zstd binary writes the shards).
- Workers = `KIT_CPUS - 1`. Downloads are anonymous HTTPS (`code/hfio.py`), never with the machine's HF token.
- `max_min` 150, preflight 45 minutes. Watchdog: `kit beat` every minute while units finish.
- Staged inputs (`sh stage.sh`, pinned in `INPUTS.sha256`, checked again on the machine): the builder, the shared
  renderer `chat_format.py`, GPT-2 BPE files, tapes/ (v1-v2 suite code), practice/ with the accepted pools, the v3
  items and examples, the 12 panel parquets, the lab's `decontam.py` and two benchmark indexes.

## Expected time and cost [ESTIMATE from the 26 Nov sample timings on the Mac]

- Downloads about 12-15 GB (about 4 Nemotron maths files, 10-15 OpenCodeReasoning files, 1-3 stem files, about
  1 GB of the Agentic JSONL, 12-18 Toucan files); CPU about 75 core-minutes for collection; assembly and re-check
  about 10 minutes single-threaded. Wall time about 30-50 minutes on 6-14 usable CPUs.
- Run: about $0.30-0.50 at $0.57/h; preflight (3M tokens, one unit per source, full-size downloads) about 10-15
  minutes, about $0.15. Ceilings: run 150 min x $1.20/h + 10 min = $3.20; preflight $1.10. Inside the $1,000
  (standing rule: under $5 with config, objective and success test written here).

## Commands (coordinator)

```
cd ~/HQ/udgam/lab/training
sh reasoning-core/jobs/sftdata1/stage.sh                                  # verifies the pinned inputs
python3 ops/launchkit/lint/lint_job.py reasoning-core/jobs/sftdata1         # 0 FAIL, 1 WARN (26 Nov)
ops/launchkit/.venv/bin/python ops/launchkit/launch.py reasoning-core/jobs/sftdata1 --pools   # read-only
ops/launchkit/.venv/bin/python ops/launchkit/approve.py reasoning-core/jobs/sftdata1 --modes preflight,run \
    --max-usd 5 --go "<the go quote>"
ops/launchkit/.venv/bin/python ops/launchkit/preflight.py reasoning-core/jobs/sftdata1           # ~15 min
ops/launchkit/.venv/bin/python ops/launchkit/launch.py reasoning-core/jobs/sftdata1              # ~30-50 min
```

Then point `jobs/sft1/job.json` env `SFT_DATA_PREFIX` at `launchkit/runs/sftdata1/save/a<N>/out` (the attempt
number the run prints) and read the manifest's `gates`, `length_rule`, `mixture.spills` and `decontamination`.

Lint warning accepted: one provider only (Shadeform; the job needs no GPU, any cheap card works). Staged inputs:
137 files, 70 MB, pinned in `INPUTS.sha256` against code commit 3758dcdc (`code/COMMIT`).

## Tests run before handing over (26 Nov) [MEASURED]

- `posttrain/data/tests/test_sample.py`: 9 tests, including the end-to-end sample build (462 rows, 305,511 train
  tokens, max 2,035 tokens, 0 problems; a planted v3 tape item is caught).
- The staged copy alone (`code/`, `rc/`, `lab/`, run with `python -I`) reproduces the sample exactly (462 rows,
  305,511 tokens).
- The full-size reader (whole-file download, read, delete) on the 3 MB oasst2 validation file: 6,599 records, nothing
  left on disk.
- Not tested: a whole run at full scale (needs the rented machine); the preflight is that test.
