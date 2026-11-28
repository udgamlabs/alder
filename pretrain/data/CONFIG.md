# Full data build · prepared 20 November 2026

## Unique collection and quota-only failures · 21 Nov 2026

[MEASURED] The collector uses one continuous reader for a matching source census. It claims the first normalized URL owner and hashes the whole rendered piece before adding its trainer-token count to a stage. The page or question digest still groups related pieces for validation. A crossing record starts no new stage. Evidence in `sources.py`, `assemble.py` and `test_full.py`.

[MEASURED] After a quota-only miss the job completes the independent recounts and all loader probes, writes the rejected manifest, verifies every final object by read-back and saves the receipt. Both carry `check.ok=false` and `check.quota_violations` with source, stage, target, actual and ratio. The process reports the misses and exits nonzero before DONE. Any additional check failure, including a rank below 103%, takes the existing diagnostic-only path before corpus upload. Run-local lane checkpoints may already exist. A transfer failure still enters HOLD. Evidence in `assemble.py`, `run_full.py` and `test_full.py`.

[EXPLORATION] The coordinator may accept a quota-only miss only by written waiver naming the verified manifest hash and exact violations. Consuming it would require a separately reviewed change to `main-trunk/planning.py:check_manifest` that recognizes that specific waiver, checks the receipt and permits only its named misses while enforcing every remaining trainer check. The current trainer rejects every false verdict.

### Pinned supply and stage quotas

| [MEASURED] Source | Pinned files / units | Physical bytes | Raw rows | Losses (rows) | Eligible before dedup | Unique trainer tokens |
|---|---:|---:|---:|---|---:|---:|
| Cosmopedia | 18 / 18 | 4,200,701,443 | 1,349,670 | 1,891 short documents, 3,017 eval/panel 13-gram hits, 3 reserved literals | 1,236,187,318 | 1,236,187,318 |

[MEASURED] All 18 files passed the pinned SHA-256 check. The PC CPU read every pinned unit with the production reader, maker, filters, tape exclusions and both tokenizer roles. The census applied first-owner URL and exact-piece dedup across units in production order. The per-unit counts and loss breakdown are in `measured_supply.json → sources.cosmopedia.usable_by_unit`. The offline reproduction is `replay_supply.py`.

[ESTIMATE] Cosmopedia's buffered S1/S2/S3 needs are 594,000,000 / 456,192,000 / 171,072,000. [MEASURED] The replay drew 594,000,449 and 456,192,721 unique tokens in the first two stages (`replay_44b.json`). [ESTIMATE] Applying floor(0.95 × remaining unique supply) before each stage gives 1,174,377,952 / 610,077,525 / 176,694,440. S3 clears the cap by 5,622,440 tokens. The four earlier censuses already used unique tokens. Cosmopedia and its siblings keep their quotas. The full-size replay found a whole-piece rounding adjustment for OpenCodeReasoning, below. Evidence in `measured_supply.json` and `test_full.py`.

[MEASURED] At the S2 target of 129,946,353 whole tokens, the collector kept 129,946,765 unique OpenCodeReasoning tokens. Evidence in `measured_supply.json → sources.opencodereasoning.measured_draws`. [ESTIMATE] The measured remainder is 532,893,466 − 129,946,765 = 402,946,701. Its 95% floor is 382,799,365. The S3 OpenCodeReasoning quota falls by 392 buffered tokens from 382,799,757 (−0.000000891% of 44B). S3 Stack Python rises by the same 392 from 892,465,090 to 892,465,482 (+0.000000891% of 44B, rounded to whole tokens). Other stage quotas retain their 21 Nov values. The planner uses a measured whole-piece draw only at a matching target and starting supply. Evidence in `sources.py` and `test_full.py`.

[EXPLORATION] The frozen `inputs/plan_v2/mixes.py:apply_caps` specifies only a human-code overflow. For a future Cosmopedia shortage, use FinePhrase FAQ in the same stage. It is in the same textbook group and has the larger estimated screened supply of the two FinePhrase siblings (148.1B vs 147.4B in the a1 supply table). This route takes zero tokens at the measured 44B quotas.

[ESTIMATE] At the a1 early rate of 27.8B ÷ 205 minutes ÷ 14 workers ≈ 9.7M tokens per lane-minute, Cosmopedia remains the longest scarce lane at 1,221,264,000 ÷ 9.7M = 125.9 minutes. OpenCodeReasoning needs about 512.75M ÷ (532.89M / 596.25M) ÷ 9.7M = 59.1 minutes at its whole-source duplicate rate. Simulating the production task order on 14 workers at that common rate gives 354.85 minutes for the previous topology and 351.54 minutes for the revised one, including census-source duplicate work in the latter. Each task starts on the earliest free worker, with duration equal to its buffered target divided by the rate and its measured unique fraction. Both totals fit under the existing 47.52 × 9.1 = 432.4-minute collection allowance. Estimated addition to the planned critical path is zero. Actual source speeds and bandwidth on a rented host remain unmeasured for this freeze. Evidence in `sources.task_list`, `measured_supply.json` and the a1 timing section below.

### Offline full-size acceptance replay

[MEASURED] The PC ran the production one-lane collector on private local copies of all 132 pinned public files (26.980 GB). The production refill and joint assembly paths consumed the five resulting parts. All ten active source/stage pairs passed after global exact dedup and grouped validation. Assembly removed zero further duplicates within or across these five sources. It assigned 1,914,242,312 tokens to training and 3,629,454 to validation. The table reports ordinary training tokens after holdout. Margins count whole tokens above the 90% lower bound and below the 110% upper bound plus 16,384. Targets are rounded for display only. Evidence in `replay_44b.json` and `replay_supply.py`.

| Source | Stage | Buffered target | Collected unique | Actual training | Above lower | Below upper |
|---|---|---:|---:|---:|---:|---:|
| cosmopedia | S1 | 594,000,000 | 594,000,449 | 592,752,718 | 58,152,718 | 60,663,666 |
| cosmopedia | S2 | 456,192,000 | 456,192,721 | 455,280,242 | 44,707,442 | 46,547,342 |
| cosmopedia | S3 | 171,072,000 | 171,072,334 | 170,746,014 | 16,781,214 | 17,449,570 |
| opencodereasoning | S2 | 129,946,353 | 129,946,765 | 129,771,950 | 12,820,232 | 13,185,422 |
| opencodereasoning | S3 | 382,799,365 | 382,799,886 | 382,228,001 | 37,708,572 | 38,867,684 |
| code_contests | S2 | 18,823,529 | 18,823,639 | 18,764,423 | 1,823,246 | 1,957,843 |
| code_contests | S3 | 21,176,471 | 21,176,616 | 21,151,078 | 2,092,254 | 2,159,423 |
| apps | S2 | 3,294,118 | 3,294,136 | 3,288,585 | 323,879 | 351,328 |
| apps | S3 | 3,705,882 | 3,706,990 | 3,703,863 | 368,568 | 388,991 |
| toucan_qwen3 | S3 | 136,857,600 | 136,858,230 | 136,555,438 | 13,383,598 | 14,004,306 |

[MEASURED] Final CPU verification passed 33 tests, including all 30 earlier cases, the starvation drill, paired old/new duplicate accounting, the census and lane topology, the stored full-size replay, and both final-upload outcomes. Evidence in `test_full.py` and `replay_44b.json`. Job lint reported 13 OK, 3 warnings and 0 failures. The preflight dry-run returned exit 1 for a stale approval and reported NO_MACHINE. The job deadline remains 1,350 minutes. Evidence from `ops/launchkit/lint/lint_job.py`, `ops/launchkit/launch.py --mode preflight --dry-run` and `job.json`.

### What the one-percent rehearsal cannot settle at full depth

| Full-run check | Likelihood at 44B and earlier detection |
|---|---|
| Final rank totals after cross-source dedup, grouped validation and eight-way row-group placement | [EXPLORATION] Low to moderate. The original 8% buffer leaves five percentage points above the 103% floor before losses. Track post-dedup stage totals in the index and write rank counters as each shard closes. Only the final layout certifies every rank. Evidence in `assemble.py`. |
| Missing stage holdout, missing mask coverage, malformed spans, literal markers or a panel match on a deep row | [EXPLORATION] Missing coverage looks unlikely with more rows. A rare invalid row is plausible across this many previously unseen records. Apply the final row-screen checks to candidate batches and count held groups and masks per stage during indexing. Evidence in `assemble.py` and `inputs/build_v2.py:check`. |
| Per-file independent recount, shard order, row-group layout and epoch-one loader probes at the actual full-size stage boundaries | [EXPLORATION] Low given the shared tokenizer and passing rehearsal. Recount and validate layout per closed file, then run each loader start as soon as its required files exist. A scaled rehearsal cannot read the actual final shards. Evidence in `assemble.py` and `run_full.py`. |
| Full-volume object read-back and final receipt save | [EXPLORATION] Moderate operational exposure over a multi-hour run. Monitor free bytes, bytes hashed, sustained transfer rate and deadline headroom per closed shard. Only a verified final receipt establishes completion. Evidence in `run_full.py:upload`, `lane_cache.py` and `job.json`. |

[EXPLORATION] The residual risk for the quota check itself is cross-source overlap with the omitted web sources. Count loss by source and stage as each part enters the global index. Scratch exhaustion and the hard deadline can interrupt earlier phases as well. Evidence in `assemble.py:add`, `run_full.py` and `job.json`.

## Preflight 4 (21 Nov): the probe found OpenCodeReasoning short on a prefix sample

[MEASURED] The 1% rehearsal started at 06:01 IST and stopped at the supply check after about two minutes ($0.05, coordinator run record). The R2 log `launchkit/runs/databuild-full-pf/a4/logs/job.log` records zero reader records from the first 6.5 MB sampled in OpenCodeReasoning lane 1 (1.35 GB assigned). Each of the other five lanes yielded 512 records. Lanes 0, 2 and 3 returned about 72,000–81,000 usable tokens per sampled MB.

[ESTIMATE] Dividing each logged projection by its buffered need gave OpenCodeReasoning 526.46M / 532.74M = 0.988× and Cosmopedia 1,224.59M / 1,221.26M = 1.003×. The same division gave Toucan 1.31×, Code Contests 1.41×, APPS 2.20×, Stack Python 2.45× and Agentic 2.55×. Other finite subsets exceeded 4.9×. Practice is generated. [MEASURED] Cosmopedia already delivered 1,221,265,504 tokens in a1 (R2 `launchkit/runs/databuild-full/a1/logs/job.log`), so this audit uses its observed collection floor.

[MEASURED] The PC census in `measured_supply.json` uses the full-size lane and unit order, the frozen makers, both tokenizer roles, panel/eval/tape exclusions and within-source URL-owner and rendered-text dedup. Usable tokens include material eligible for validation. Maker and later loss counts refer to candidate rows. One problem can produce several answers. Counts omit zero losses. Targets below include the 8% collection buffer and are rounded to whole tokens for display.

| Source | Files | Physical bytes | Raw rows | Losses (rows) | Usable tokens by lane, from 0 | Total usable | Original S1 / S2 / S3 need | Total need | Usable / need [ESTIMATE] |
|---|---:|---:|---:|---|---|---:|---|---:|---:|
| APPS | 1 | 107,101,272 | 5,000 | 268 eval/panel, 52 over 4,096 | 11,971,401 | 11,971,401 | 0 / 3,294,118 / 3,705,882 | 7,000,000 | 1.710× |
| Code Contests | 39 | 7,509,753,086 | 13,328 | 2,234 without Python 3/C++, 600 eval/panel, 886 over 4,096, 469 exact duplicates | 50,724,954 | 50,724,954 | 0 / 18,823,529 / 21,176,471 | 40,000,000 | 1.268× |
| Toucan Qwen3 | 44 | 6,837,495,729 | 551,613 | 1,536 in 2 panel groups, 378,112 eval/panel, 62,424 over 4,096, 20 reserved literals, 5 empty user turns | 97,227,160 / 92,731,313 | 189,958,473 | 0 / 0 / 136,857,600 | 136,857,600 | 1.388× |
| OpenCodeReasoning | 30 | 8,325,018,575 | 567,850 | 38,191 licence, 6,256 eval/panel, 3,238 over 4,096, 74,663 exact duplicates | 101,897,078 / 70,097,114 / 90,499,748 / 95,671,369 / 86,073,634 / 88,654,523 | 532,893,466 | 0 / 129,946,353 / 402,797,647 | 532,744,000 | 1.00028× |

[MEASURED] A direct read of the 30 pinned OpenCodeReasoning licence columns found 38,191 dash values, zero empty values and zero nulls. All 38,191 were Codeforces rows concentrated in three files. Those files also contain eligible rows. All 512 raw rows in lane 1's original probe window failed this filter. The complete lane delivered 70,097,114 unique usable tokens. All 114 downloaded files across the four sources matched their content hashes at the pinned revisions. Source totals and lane order are in `measured_supply.json`; the offline reproduction is `count_supply.py`.

[MEASURED] `supply.py` now divides the 512-row budget across up to three files spread across each lane. For a single parquet file it samples the beginning, middle and end of the eligible row slice, before licence filtering. For a lane owning a whole JSONL file, including all four APPS residues, it seeks to three byte ranges. Partial JSONL residues and gzip preserve stream order and sample separated record windows within a 16 MiB read limit per unit. Practice still samples its generator.

[MEASURED] A matching census overrides either a high or a low sample. For other sources the probe uses the sample and applicable a1 floor. A lane reader error, zero usable tokens across a subset or a projected shortfall still stops the run. The 1% starvation drill acts on collection after the full-size probe. All 30 offline CPU tests passed, including the original 23, the donor drill and full/preflight quota checks. Evidence: `run_full.py`, `supply.py`, `test_full.py`.

[MEASURED] Replaying the revised probe on the same pinned files recovered 342 reader records and 436,262 usable tokens in OpenCodeReasoning lane 1. [ESTIMATE] Summing the six new lane projections gives 569,698,943 tokens. The probe uses the lower exact count of 532,893,466 (`measured_supply.json`).

[ESTIMATE] At 44B, S2 needs 129,946,353 whole OpenCodeReasoning tokens. That leaves 532,893,466 − 129,946,353 = 402,947,113 for S3. Its ceiling is floor(0.95 × 402,947,113) = 382,799,757. The table shows the complete change in buffered quotas, rounded to whole tokens. Evidence: `sources.quotas`, `sources.task_list` and `test_full.py`.

| S3 quota | Before | After | Change | Change / 44B |
|---|---:|---:|---:|---:|
| OpenCodeReasoning | 402,797,647 | 382,799,757 | −19,997,890 | −0.04545% |
| Stack-Edu Python | 872,467,200 | 892,465,090 | +19,997,890 | +0.04545% |

[ESTIMATE] **About 0.0421% of the intended training mix moves from worked code answers to plain Python files in S3** (19,997,890 ÷ 1.08 ÷ 44B). The buffered OpenCodeReasoning total becomes 512,746,110. The Stack total, including other languages, increases from 1,454,112,000 to 1,474,109,890 in S3. This is the same Python transfer counted at the parent source. APPS, Code Contests, Toucan, Stack's other languages and all S1/S2 quotas keep their prior amounts.

[MEASURED] Within-source text dedup removed 63,354,181 of 596,247,647 eligible OpenCodeReasoning tokens (10.63%) and 607,847 of 51,332,801 Code Contests tokens (1.18%). APPS and Toucan lost zero tokens at dedup. [EXPLORATION] The job collects to pre-dedup quotas. OpenCodeReasoning could still miss the 90% per-stage acceptance floor after dedup and validation. These censuses cover whole sources. They do not establish the loss at a stage cutoff, overlap across sources, rank margins or the full supplies of other sources. Evidence: `measured_supply.json`, `collect.py`, `assemble.py`.

[MEASURED] The final PC replay of `supply.probe_lane` and `projection` passed on all four pinned sources at the revised full-size targets. The OpenCodeReasoning lane record counts were 512, 342, 512, 512, 341 and 512. The other four lanes (APPS, Code Contests and two Toucan lanes) returned 512 records each. The tests in `test_full.py` passed with CUDA hidden. Kit lint returned 13 OK, three warnings and zero failures. The preflight dry-run refused the previous approval because the freeze changed. Preparation cost $0. The PC scratch, including 114 downloads totaling 22,779,368,662 bytes, was removed.

## Run a1, 21 Nov: failure and fix

**[MEASURED] Preparation only.** The a1 job log ends with Stack-Edu Python lane 8 at 97,762,808 of 136,857,600 stage-two tokens. It had already collected 166,321,711 in stage one. Eleven other Python lanes completed all three stages. Each lane owned one gzip file, and the old collector assigned equal targets to all twelve. The coordinator's run record dates the stop to 04:49 IST, 267 minutes and $3.88 after launch. The machine was deleted and its local parts were lost. Evidence: private `launchkit/runs/databuild-full/a1/logs/job.log` and the coordinator's incident report.

[MEASURED] The log confirms all 14 lanes each of DCLM, FineMath-4, FinePDFs English, FineWeb-Edu and Stack other, plus the single Cosmopedia and Agentic lanes. Two SYNTH lanes completed all three stages, totaling 247.1M of the 1.730B requested across 14 lanes. The remaining SYNTH lanes and sources without completed stages in the table below have no a1 full-size proof. In the retained preflight logs, a1 missed its time projection, a2 stopped on FineWiki, and a3 passed at 44B. None exercised natural full-depth starvation.

### Collection and rehearsal

[MEASURED] The job now follows `full-topology probes → weighted primary lanes → verified lane checkpoints → same-subset fill → existing assembly and gates`. File assignments and seed stay fixed. Each lane receives a fraction of each stage and its boundary allowance equal to its fraction of listed bytes. Parquet and interleaved JSON units count file size divided by slice count. The pinned parquet listings are in `inputs/_cache/files_*.json`. The JSON readers use file sizes from their dataset revision's listing. Missing sizes use the median known unit size within the subset, or one weight per unit if none are known. Practice retains equal shares and distinct seeds. The allocation can deliberately change the final record in a lane and thus the first record of its next stage. Evidence: `sources.py`, `inputs/build_v2.py`.

[MEASURED] The plan changes source weights by stage. Within each active source/subset, the same reader, maker, licence rules, exclusions, tokenizer and loss-span rules apply to every stage. No active source requests difficulty- or time-ordered units. The pinned plan's ordered ClimbMix source is outside both supported arms. A source can still have a biased file prefix. Evidence: `inputs/build_v2.py` (SOURCES, list_units and arm_plan), `sources.py` and the stage mix in the full plan.

[MEASURED] On EOF the lane returns its counts and cursor. For each subset and stage, sum the primary counts first. If there is a deficit, continue available donors in ascending lane order, then reader order, starting after the donor's last **yielded** record. Only that last unit needs reopening. Each donor fills stages in order. This on-demand reserve can extend to EOF and costs zero extra donor records on balanced sources. Unused pieces of a crossing record stay marked with stage −1 in the primary checkpoint. Tight sources can use them and move whole pieces out of an already overfilled stage. All other surplus stays outside the shards. The manifest adds `lane_fill` with primary target, collected, deficit, donor fill and any released tokens per lane/stage. A definitive shortfall reports subset, stage, collected supply and need. Whole rows must fit the existing upper bounds. A scalar token total alone cannot guarantee a feasible partition, dedup result, held-out set or eight rank floors. Evidence: `collect.py`, `sources.py`, `assemble.py`, `test_full.py`.

[MEASURED] Before normal collection, even the 1% rehearsal samples the **full 44B lane topology** using its own workers. Each lane probes the first unit through its real reader, maker, filters and trainer counter. Parquet limits the sample to 512 raw rows before filtering. It estimates sample-equivalent file bytes as file size × raw rows / footer rows. JSON and gzip stop after 512 yielded records or about 4 MiB of reader input. Interleaved JSON divides the input bytes by the number of residues. For each lane the forecast is listed lane bytes × sampled usable tokens / sample-equivalent bytes. The subset forecast sums the lanes. Rehearsal-induced exhaustion applies only to collection. A matching input inventory and default options allow the a1 observed counts to raise a pessimistic prefix estimate to an already demonstrated lower bound. The log and manifest retain both. Practice is generated and has no finite-byte estimate. A missing byte denominator is reported as unknown. Evidence: `supply.py`, `run_full.py`.

[MEASURED] A source with no usable sample, a reader error, a timeout, or a projected shortfall stops before primary collection with the table. Each probe has up to three minutes within a common 40-minute budget from job entry. Queued probes that miss it report timeout. [ESTIMATE] This targets a decision within 30–45 minutes of startup. Provider boot, metadata latency, and uninterruptible I/O can extend wall time. Samples cannot certify deep supply. A nonrepresentative prefix can also stop a viable source. Only reading all units could remove that uncertainty, which conflicts with the requested early stop. Evidence: `supply.py`, `run_full.py`.

[MEASURED] A completed primary part is uploaded through the kit to a new object under the run's private save prefix and read back through SHA-256. The worker then publishes a create-only index with its hash, object location, counters and cursor. A later attempt checks the index checksum and verifies the downloaded payload hash before skipping the lane. The identity covers kit bundle and dependency-pack hashes, full task including weighted units/quotas, render/mask options and drill. The kit's bundle covers code, job settings, seed and all frozen inputs. Changed identities miss the old index. A failed upload can leave an unreferenced object. A retry rebuilds an interrupted primary or the downstream fill/assembly from completed primaries. Evidence: `lane_cache.py`, `ops/launchkit/lk/jobs.py`, `test_full.py`.

[MEASURED] The kit exposes `KIT_PREFLIGHT` and does not merge a preflight-only env dictionary. The job sets `DB_PREFLIGHT_STARVE=stackv2_edu:python/1` in shared env and reads it **only in preflight mode**. Unset or empty disables it. The rehearsal gives that subset at least two lanes, stops the named lane after its first input record, and requires both a recorded deficit and a nonzero donor fill before assembly. The unscaled job never applies the drill. The existing screen, exact dedup, held-out splits, per-file recount, 90–110% plus 16,384 bounds, eight 103% floors and all 32 exact-loader probes still gate the run. Evidence: `job.json`, `run_full.py`, `assemble.py`, `ops/launchkit/launch.py`.

### Supply at 44B

[MEASURED] Physical sizes and unit counts below come from the pinned file listings used by `task_list(quotas("B_moderate", 44e9), 14)`, read on the PC on 21 November. Decimal MB and GB. Files can contribute slices to several lanes. “Min files” counts distinct physical files within the smallest lane. The a1 column gives observed billions of collected tokens and approximate tokens per input record from lanes with an S3 report. The last periodic record count precedes EOF or quota crossing, so the quotient can be high. A dash means no completed-lane yield in the log.

[ESTIMATE] The a1 log has no matched byte counter for a partial file. For the byte estimate, pair the a3 1% job log's collected tokens with its verified manifest's `source_filters.bytes_read`. Multiply that tokens/byte estimate by listed GB. For APPS, one residue owns a quarter of the physical bytes scanned. Read-ahead and column selection make these ratios approximate. The planning supply uses the smaller of this extrapolation and the plan's earlier source-specific supply, floored at the a1 observed draw. Two rows use better a1 information. Cosmopedia uses 1.35M rows × ~919 tokens/row. Python uses 0.264085B measured on lane 8 plus (11.716960 − 0.987435) GB × 0.980467 tokens/byte for the others. A uniform extrapolation of lane 8 alone would be only 3.13B, already below the 4.399B actually observed. Supply and ratio are estimates throughout. The ratio divides supply by the buffered need. Flags cover ratio below 1.5 and fewer than three physical files in any finite lane. Evidence: full-plan supply table, a1 full-run log, a3 preflight log and manifest.

| Subset | Files / units | Lanes / min files | Small–large MB | Total GB | Need B | a1 draw B / tokens per record | a3 tokens/byte | Supply B | Ratio | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| apps | 1 / 4 | 1 / 1 | 107.1–107.1 | .107 | 0.0070 | — / - | 0.3034 | 0.008 | 1.14× | tight, files |
| code_contests | 39 / 39 | 1 / 39 | 151.4–231.4 | 7.510 | 0.0400 | — / - | 0.0074 | 0.045 | 1.13× | tight |
| cosmopedia | 18 / 18 | 1 / 18 | 49.1–254.8 | 4.201 | 1.2213 | 1.2213 / 919 | 0.2872 | 1.241 | 1.02× | tight |
| dclm | 27938 / 27938 | 14 / 1995 | 89.0–489.6 | 7419.668 | 12.0131 | 12.0131 / 1315 | 0.4886 | 3625.317 | 301.78× | — |
| finemath3 | 128 / 128 | 14 / 9 | 499.8–516.0 | 65.039 | 1.6442 | — / - | 0.3426 | 22.284 | 13.55× | — |
| finemath4 | 64 / 64 | 14 / 4 | 284.2–290.2 | 18.365 | 1.7487 | 1.7488 / 1471 | 0.5057 | 9.287 | 5.31× | — |
| finepdfs_edu_en | 100 / 739 | 14 / 39 | 2771.0–3213.4 | 298.670 | 8.3825 | 8.3826 / 6023 | 0.4429 | 132.293 | 15.78× | — |
| finephrase_faq | 6791 / 6791 | 7 / 970 | 102.9–274.2 | 1370.433 | 0.6106 | — / - | 0.3340 | 148.100 | 242.54× | — |
| finephrase_tutorial | 6754 / 6754 | 7 / 964 | 105.0–274.4 | 1378.062 | 0.6106 | — / - | 0.3246 | 147.400 | 241.39× | — |
| fineweb_edu | 472 / 2328 | 14 / 137 | 57.5–2154.0 | 998.102 | 8.0594 | 8.0594 / 1032 | 0.3457 | 345.012 | 42.81× | — |
| finewiki_en | 15 / 91 | 10 / 5 | 2417.5–2650.5 | 37.722 | 0.9504 | — / - | 0.8355 | 8.200 | 8.63× | — |
| nemo_agentic | 1 / 1 | 1 / 1 | 5338.3–5338.3 | 5.338 | 0.1369 | 0.1369 / 1194 | 0.0689 | 0.368 | 2.69× | files |
| nemo_math | 159 / 159 | 3 / 53 | 176.7–289.1 | 36.434 | 0.2395 | — / - | 0.0366 | 1.000 | 4.18× | — |
| nemo_stem | 660 / 660 | 10 / 66 | 133.6–423.6 | 126.973 | 0.9694 | — / - | 0.0709 | 8.997 | 9.28× | — |
| nemo_tool | 13 / 13 | 1 / 13 | 209.0–212.3 | 2.745 | 0.0684 | — / - | 0.0765 | 0.200 | 2.92× | — |
| opencodereasoning | 30 / 30 | 6 / 5 | 239.5–393.5 | 8.325 | 0.5327 | — / - | 0.0563 | 0.469 | 0.88× | tight |
| openmathreasoning | 144 / 144 | 6 / 24 | 218.6–223.7 | 31.855 | 0.5588 | — / - | 0.0811 | 2.200 | 3.94× | — |
| stackv2_edu:other | 83 / 83 | 14 / 5 | 474.5–992.7 | 71.321 | 3.0071 | 3.0071 / 1050 | 0.9764 | 55.800 | 18.56× | — |
| stackv2_edu:python | 12 / 12 | 12 / 1 | 970.2–987.4 | 11.717 | 4.5106 | 4.3988 / 1566 | 0.9805 | 10.784 | 2.39× | files |
| synth_pleias | 500 / 500 | 14 / 35 | 469.6–475.7 | 236.335 | 1.7297 | 0.2471 / 326 | 0.2017 | 47.678 | 27.56× | — |
| toucan_qwen3 | 44 / 44 | 2 / 22 | 79.8–264.5 | 6.837 | 0.1369 | — / - | 0.0659 | 0.228 | 1.67× | — |
| practice | 0 / generated | 4 / n.a. | — | — | 0.3421 | — | — | generated | n.a. | no files |

### Time, cost and evidence for the next decision

[MEASURED] The a3 receipt projected 770.66 minutes and 252.36 GB. Assembly and checks took 118.0 seconds, and verified corpus transfer took 75.9 seconds for 0.754816 GB including the timed extra GET. The first 205 minutes of a1 delivered about 27.8B tokens according to the incident record. That interval excludes the later long tail. Evidence: a3 preflight receipt and manifest, a1 job log.

[ESTIMATE] At 27.8 / 205 = 0.1356B tokens/minute, collecting 47.52B would take about 350 minutes at the early a1 rate. Retain the slower preflight planning floor of 47.52 × 9.1 = 432.4 minutes. The old baseline is 15 + 432.4 + (118.0 + 75.9) × 100 / 60 ≈ 771 minutes. Allow 30 minutes for probes and 20 for donor replay/fill. A fixed reserve adds zero. Budget 100 GB of checkpoint parts (1.325 × the projected 75.48 GB of final output, allowing for intermediate columns) at the a3 verified transfer rate: 100 × 75.9 / 0.754816 / 60 ≈ 168 minutes. These are planning allowances, not full-run measurements. **Total ≈ 989 minutes (16h29), about $14.50.** Sequential refill on a very scarce source, network contention or remote stalls can exceed it.

[ESTIMATE] 989 exceeds 75% of 1,260 (945). The proposal changes `max_min` to **1,350**. Its rehearsal gate is 1,012.5 minutes and 380 GB. At $0.88/hour the requested running-time ceiling is **$19.95** = 0.88 × (1,350 + 10) / 60, or **$20.45** including the kit's separate $0.50 failed-start allowance. The 90-minute rehearsal has a separate $1.47 running-time ceiling, $1.97 including that allowance. Retaining 100 GB of additional primary checkpoints would add roughly $1.50/month at the full plan's quoted R2 rate before free allowances and requests. No retention deletion is proposed.

[MEASURED] The revised rehearsal projection times the unscaled probe, budgets at least 20 minutes for repair, and prices checkpoint transfer at the larger of scaled worker time and scaled primary bytes at the measured shared corpus-transfer rate. Corpus verification, disk and deadline headroom still gate the receipt. Evidence: `run_full.py`.

[MEASURED] Offline PC evidence (`test_full.py`): 23 tests pass, including the previous 17. A three-lane real-parquet fixture used 3,000 / 9,000 / 9,000 records. The natural shortage met quota and rank floors and produced byte-identical shards, sidecars and untimed fixture manifest on two runs. A forced one-record lane required fill in all three stages and passed the screen, recounts and 32 loader probes. The short-supply probe stopped after 96 of 21,000 records. Equal quotas without shortage matched an independent first-crossing reference. Other fixtures cover proportional sizing, parquet/JSON/gzip probes, boundary leftovers, moving stage excess, a measured supply floor, checkpoint restore, changed freeze and payload corruption. The production manifest also contains elapsed times, so its bytes vary across runs.

[MEASURED] Preparation gates on the shared checkout: all 141 existing staged files match `INPUTS.sha256` and every panel matches its manifest. `python3 stage.py` refused to recopy because the upstream `nanochat/dataloader.py` has changed since this inventory. No inventory or staged input was revised. Use this verified staged directory for the coordinator's freeze. Job lint reported 12 OK, three warnings and one failure: the new $19.95 machine ceiling exceeds the historical $19.22 approval. The dry-run returned exit 1, `NO_MACHINE`, specifically for a changed freeze hash. The historical approval remains intact. For the new go the coordinator must add spend already recorded for both the run and its preflight name to the requested incremental machine budget. The kit checks the sum before provisioning. Evidence: `stage.py`, `INPUTS.sha256`, the kit lint and dry-run commands.

[EXPLORATION] Re-freeze and rehearse before seeking a full-build go. The paid rehearsal still needs to establish probe latency and per-source yields, private R2 checkpoint creation and read-back with the real scoped credentials, actual scratch use, and the revised cost projection. A same-freeze later-attempt restore is proven on local fixtures. Deep source exhaustion, dedup/holdout at 44B and a provider's sustained transfer rate remain full-build questions.


## Historical preparation and rehearsals


**[EXPLORATION] Objective.** Supply one ordered, private corpus for the $550 Shape X trunk and $135 branch A. Can a single rented CPU host deliver the chosen mix with enough distinct, clean, text with verified optional loss spans for all eight ranks and all stages, within the quoted ceiling?

[MEASURED] NY-354 answer A selected B_moderate with stored spans and all targets trained. The two approvals covered earlier 1% freezes. The revised 44B collector requires fresh preflight approval.

## Lessons applied before drafting the run

| Earlier result [MEASURED] | Change in this job [EXPLORATION] |
|---|---|
| databuild0 collected repeated pieces of long FineMath pages and overstated usable output. | Reuse unique chunking, deduplicate on disk, then independently recount actual parquet. |
| databuild0 exhausted Stack Python units before S3. databuild0-b2 continued from earlier positions. | Assign disjoint file lists to workers. Each reader keeps its iterator across stage quotas. The job fails when a lane exhausts its supply. |
| Human code with tests yielded about 53M tokens. APPS contributed about 8M. | Reserve 7M APPS and 40M Code Contests across S2 and S3. Move the excess to stripped OpenCodeReasoning within each stage. |
| databuild1's small B2 preflight failed the row-group check twice. | Exercise eight ranks at 1% too. Balance each file into a multiple of eight groups. Require 64 groups in every train file and eight in validation. |
| B_moderate and B2 entered epoch two for six steps. | Collect 8% extra. Fail below 3% extra for a single rank in any stage after holdout and dedup. |
| The screened B used plain text and trained on all targets. | Preserve its rendering and row eligibility on common inputs. Store optional context spans and keep the OpenCodeReasoning licence filter. |

## How this build differs from the screened arm

[MEASURED] For B, the default `DB_RENDER=screened` uses the screened practice conversion. `DB_RENDER=role_aware` selects the newer practice parser. `DB_LOSS_MASK=store` writes spans or empty lists in every B shard. `DB_LOSS_MASK=off` omits the column. Neither storage setting changes row selection. The receipt and manifest configuration record `render=plain`, `practice_render`, `loss_mask` and `train_loss_mask=off`. The trainer defaults to auto, so the consuming command must pass the documented flag explicitly. The source-level comparison covers rendering, licence replacement, fresh practice, quotas, exclusions, holdout and order. [Differences table and token estimate](../../docs/DATA_BUILD_FULL_PLAN.md#how-this-build-differs-from-the-screened-arm)

[EXPLORATION] From the cc-or-later trainer directory, set `NANOCHAT_DATA_DIR` to the verified shards. The commands below take the separately frozen shape, schedule and checkpoint arguments in the shell array `TRAIN_ARGS`.

```bash
# B_moderate screen objective: train on every target, including prompts and results.
torchrun --standalone --nproc-per-node=8 -m scripts.base_train "${TRAIN_ARGS[@]}" --tokenizer gpt2-ctl16 --exact-loader --keep-crop-tail --loss-mask off

# B2 masking policy on this corpus: ignore stored context spans during training and validation.
torchrun --standalone --nproc-per-node=8 -m scripts.base_train "${TRAIN_ARGS[@]}" --tokenizer gpt2-ctl16 --exact-loader --keep-crop-tail --loss-mask auto
```

## Configuration to freeze

[EXPLORATION] The proposed freeze targets 44B consumption, collecting 47.52B before losses. Use one 14-vCPU massedcompute L40, one attempt, 1,260 minutes, 380 GB scratch ceiling and a new 1% rehearsal. The historical approval file belongs to the earlier freeze. Training must switch stages by its actual step budgets and use `--loss-mask off`.

[MEASURED] `python3 stage.py` stages the dependencies on this checkout and checks the 141-file SHA-256 inventory, including the pinned trainer tokenizer and exact loader, GPT-2 vocabulary cache, screen sources and indexes, practice pools and scored v3 tape items. Byte-identical panel files must match their panel manifest. The checked-in staging recipe and inventory refer to local research inputs. The staged copies under `inputs/` are bundled by the kit. On another checkout restore the matching private inputs before staging.

[ESTIMATE] The 44B run projects to 15h22 and $13.52. The 21h deadline plus ten minutes of shutdown grace and a $0.50 failed-start allowance caps the estimate at $19.13. The separate 1% rehearsal should take 17–30 minutes including startup ($0.25–0.44), capped at $1.97 (90+10 minutes and $0.50). Provisioning variability and a fresh speed measurement matter. Combined compute ceiling $21.10.

## Paid preflight pass marks · written before execution

[EXPLORATION] The original marks below apply to Preflight 1 at 40B (400M consumed, 432M buffered). For the proposed 44B freeze apply the same marks at 440M / 475.2M. In mark 6 use 75% of 1,260 minutes = 945 minutes. Keep the disk ceiling and every quality threshold.

1. [EXPLORATION] Verify all input checksums. Both the base and extra eval indexes and the panel must be present. Rebuild scored v2 conversations from their frozen seed and verify v3 item identity. Use the lab’s generator filters and licensed-code filter. Practice comes from accepted pools with fresh row indices. Any missing source or exhausted lane fails.
2. [EXPLORATION] A deliberate same-page/different-text fixture and a same-text/different-source fixture must both be rejected, while a second chunk of the winning page survives. Run the same two indexes over real rows. Record actual lost tokens by source and cause. A random 1% draw can legitimately contain few cross-source hits.
3. [EXPLORATION] In each stage every source supplies at least 90% of its buffered quota and at most 110% plus 16,384 tokens for the last multi-solution record. Shard counts must match an independent gpt2-ctl16 recount. Every rank must have at least 103% of its share of consumption after validation. Exclude BOS from this check.
4. [EXPLORATION] Run the screen checker on every row. Require zero exact panel hits, ordered, in-bounds spans when stored, a column on each B file in store mode and some nonempty spans per expected source, at least one validation document from every stage and ordered training ranges. Run one 2,048-token CPU batch through the real exact loader for every rank, starting at each stage and on validation. Require epoch one.
5. [EXPLORATION] Upload all shards, source sidecars and the manifest under a fresh private R2 prefix. Hash the downloaded bytes of every object. Time a second download of the largest shard. Save the receipt, containing every key and SHA-256, through the kit to private HF and R2. A transfer failure puts the machine on HOLD for inspection within its hard deadline.
6. [EXPLORATION] Report all phase times, output bytes, filtered source counts, the measured R2 read rate, projected scratch use and build time. Require at most 380 GB projected on disk and at least 25% time headroom against 870 minutes. The estimate uses the larger of measured worker CPU, occupied reader time and the screen rate, plus scaled assembly, checks and transfer. The 1% sample cannot establish full-supply uniqueness or bandwidth on another provider. A failed projection saves the diagnostic receipt and withholds DONE.

[EXPLORATION] After the run the coordinator checks the kit’s verdict, the receipt in both stores, actual provider bill and shutdown, measured removal versus plan, and per-rank floors. Check the source and stage tables against the frozen selection. A consumer accepts only a verified receipt. Supply a read-only path from the eight-card machine, rehearse the stage transitions and M2 continuation, and verify all file hashes before training. Record actuals in the existing spend ledger after the paid run.

## Preflight 1 (20 Nov)

[MEASURED] Attempt 1, freeze `5f42f47e4df7`, massedcompute L40 at $0.88/h, 14 usable CPUs. Ready after 4.1 minutes. Job ran 20:59–21:11 IST (729 s including kit shutdown detection). Spend ledger records $0.20. Private evidence is under `launchkit/runs/databuild-full-pf/`, with `a1/logs/job.log` and the manifest and receipt in `save/corpus/f13c1626199141b2a3a3394450117b11/`. Kit outcome FAILED after the receipt save.

1. **[MEASURED] Pass.** The frozen entry point verifies all 141 checksums before processing. Manifest inventory SHA-256 `7080e0395f4b3824265d70c61a24377d02f4c0bdc99672d2d3baa89ce5d4c7ef`. Base, extra and panel indexes loaded. V2 rebuilt at seed 9001, n=500, and v3 item hash verified. Tape index SHA-256 `f07fb4ec98c9f974038f3e7bffc76a7ffbe3f6c61f640d5ced7bb1c2b7accd64`. All 21 logical sources supplied their active stages, including 3,110,827 fresh practice tokens before losses. The frozen readers applied generator and licence filters. Manifest counters include 1,631 generator rejects, 339 nonpermissive Stack records, zero OpenCodeReasoning licence prefilter rejects in this draw, 16,359 prefiltered rows across sources and 5,570 decontamination hit counts (a row can hit several indexes).
2. **[MEASURED] Pass.** The startup fixture accepted both chunks of the first owner and rejected the other URL owner and cross-source identical text. The same two indexes dropped 204,633 tokens on real records (0.0473% of 432,167,024 candidate tokens). The counts below are tokens, not documents. All unlisted source/cause pairs were zero.
3. **[MEASURED] Quotas and all rank floors passed. Individual shard agreement is unproven.** All 48 active stage/source targets met 90% to 110% plus 16,384. The six train shards were independently tokenized and compared in aggregate per stage. Validation was screened but never independently retokenized. Equal and opposite per-file discrepancies could cancel. The revised checker saves the independent count for every file and rejects any mismatch.
4. **[MEASURED] Pass for the written loader/format mark.** Screen checked 400,111 rows in seven files, zero exact panel hits and no problems. Ordered, in-bounds spans were checked on every row and the span column on every file. Nonempty rows by source were practice 9,376, Agentic 756, Toucan 636 and Nemotron tool 400. Held-out rows from S1/S2/S3 were 376/253/139, with 691,370 validation tokens. Ordered train ranges were 0–2, 3–4 and 5, followed by validation 6. Train files had 256–304 row groups, validation eight. Reaching upload proves all 32 required CPU loader assertions returned (eight ranks × three starts plus validation, 1 × 2,048, epoch one). The old probe used the environment default and saved no batch records. It does not establish mask-off parity. The new probe explicitly sets off, rejects any ignored target and records each result.
5. **[MEASURED] Pass.** The receipt lists 15 SHA-256 hashes covering 686,330,393 bytes (seven parquet, seven sidecars and manifest). Each final save streamed the remote bytes through SHA-256. The timed second GET of shard 00001 (119,470,406 bytes) also matched, taking 3.17 s at 37.702 MB/s. The receipt itself passed the HF blob and R2 read-back checks in 3.0 s. On this review all 16 objects were present, all listed sizes matched and the remote manifest still matched the receipt hash.
6. **[MEASURED] Fail.** The receipt recorded 229.565 GB projected work against 380 GB and 839.130 projected minutes against the written 652.5-minute maximum. The old code used `minutes × 1.25 <= 870`, which allowed 696 minutes. Both rules failed. The proposed freeze reserves a full quarter of its deadline.

| [MEASURED] Dedup source | Text within | Text cross | URL within | URL cross |
|---|---:|---:|---:|---:|
| dclm | 1,522 | 0 | 6,108 | 442 |
| finemath4 | 0 | 1,618 | 1,484 | 526 |
| finepdfs_edu_en | 0 | 0 | 176 | 0 |
| fineweb_edu | 0 | 0 | 607 | 190 |
| nemo_agentic | 3,223 | 0 | 0 | 0 |
| nemo_stem | 181,824 | 0 | 0 | 0 |
| opencodereasoning | 6,913 | 0 | 0 | 0 |
| **Total** | **193,482** | **1,618** | **8,375** | **1,158** |

| [MEASURED] Stage | Active sources | Min–max quota filled | Recounted train tokens | Weakest rank / required minimum | Weakest as % of consumption |
|---|---:|---|---:|---|---:|
| S1 | 11 | 99.77–99.96% | 215,632,027 | 26,777,232 / 25,750,000 | 107.11% |
| S2 | 17 | 98.72–111.68% | 138,016,209 | 16,917,539 / 16,480,000 | 105.73% |
| S3 | 20 | 96.79–103.81% | 77,622,785 | 9,442,470 / 9,270,000 | 104.92% |

[MEASURED] S2 APPS supplied 36,788 against 32,941 requested. The rounding allowance takes its upper bound to 52,619. Each stage's eight rank totals and each source's target and actual are in the manifest (`planned` and `stages`). BOS excluded.

| [MEASURED] Source | S1 actual / target tokens | S2 actual / target tokens | S3 actual / target tokens |
|---|---:|---:|---:|
| apps | — | 36,788 / 32,941 | 38,419 / 37,059 |
| code_contests | — | 188,434 / 188,235 | 213,167 / 211,765 |
| cosmopedia | 5,389,530 / 5,400,000 | 4,140,311 / 4,147,200 | 1,548,485 / 1,555,200 |
| dclm | 64,671,372 / 64,800,000 | 30,365,308 / 30,412,800 | 13,983,919 / 13,996,800 |
| finemath3 | 10,788,033 / 10,800,000 | 4,146,228 / 4,147,200 | — |
| finemath4 | 4,317,980 / 4,320,000 | 6,906,846 / 6,912,000 | 4,663,384 / 4,665,600 |
| finepdfs_edu_en | 38,857,049 / 38,880,000 | 24,867,991 / 24,883,200 | 12,456,349 / 12,441,600 |
| finephrase_faq | 2,696,252 / 2,700,000 | 2,068,081 / 2,073,600 | 776,943 / 777,600 |
| finephrase_tutorial | 2,695,631 / 2,700,000 | 2,069,343 / 2,073,600 | 776,079 / 777,600 |
| fineweb_edu | 43,105,422 / 43,200,000 | 20,704,036 / 20,736,000 | 9,320,198 / 9,331,200 |
| finewiki_en | 4,318,195 / 4,320,000 | 2,775,369 / 2,764,800 | 1,614,406 / 1,555,200 |
| nemo_agentic | — | — | 1,241,137 / 1,244,160 |
| nemo_math | — | 1,242,544 / 1,244,160 | 929,379 / 933,120 |
| nemo_stem | — | 4,094,244 / 4,147,200 | 4,515,692 / 4,665,600 |
| nemo_tool | — | — | 623,031 / 622,080 |
| opencodereasoning | — | 1,159,295 / 1,161,224 | 3,634,823 / 3,639,176 |
| openmathreasoning | — | 2,899,350 / 2,903,040 | 2,172,853 / 2,177,280 |
| practice | — | — | 3,104,729 / 3,110,400 |
| stackv2_edu | 30,171,458 / 30,240,000 | 24,839,376 / 24,883,200 | 13,213,542 / 13,219,200 |
| synth_pleias | 8,621,105 / 8,640,000 | 5,512,665 / 5,529,600 | 1,551,848 / 1,555,200 |
| toucan_qwen3 | — | — | 1,244,402 / 1,244,160 |

[MEASURED] Targets shown to the nearest token. Bounds were evaluated against the unrounded targets.

### Why the estimate changed

[MEASURED] Source collection took 449.64 s wall. The 23 lane timers sum to 2,307.44 CPU seconds and 2,328.01 occupied seconds from first record. Assembly, screen, independent train recount and loader together took 177.71 s. Transfer plus read-back including the second download took 80.89 s. Separate assembly/check wall times cannot be recovered from the untimestamped log. The revised manifest records assembly, screen, recount/quota and loader durations, and the receipt records second-GET seconds.

[ESTIMATE] At 40B the projection is 15 minutes fixed + max(315.90 CPU, 318.72 reader, **393.12 screen floor**) + 296.19 assembly/check + 134.82 transfer = **839.13 min (13h59)**. Lane seconds are multiplied by 100 and 1.15 and divided by 14 CPUs and 60. The screen floor is 40 × 1.08 × 9.1. The last two terms scale their entire measured 1% wall times by 100. Using 100 times the end-to-end collection wall would overcharge startup and the 1% run's sparse worker utilization.

[ESTIMATE] The old 14-core estimate allowed 55 fixed minutes plus 393 screen minutes and 140 minutes for extra work. Full read-back and the disk assembly/check path alone now contribute 431 minutes. The projection leans conservative on the second GET (one shard measured at 1%, no extra GET on full), fixed setup per phase and a six-file train recount with limited concurrency. It could still understate a larger SQLite index, I/O contention, provider stalls, uneven lanes or source exhaustion. Disk extrapolates the files left at the end, not transient peak space. Neither 14 hours nor 229.6 GB was measured at full size.

## Preflight 2 (20 Nov)

[MEASURED] The 44B rehearsal at freeze `0bbe47602727` (code `ea2c9656`) wrote seven shards, screened 440,361 rows and recounted five files before verification stopped at S2 FineWiki. Its single lane collected 4,766,868 / 3,523,846 / 1,766,619 tokens across the stages. At 40B the same lane collected 4,322,397 / 2,775,850 / 1,614,406. The 44B S2 target was 3,041,280. Collection was already 482,566 over target. Training retained 3,523,365, a further reduction of 481. FineWiki S2 was the sole pre-assembly upper-bound violation across the 48 active stage/source pairs. The old verifier stopped before the S3 and validation recounts. Private evidence is in `launchkit/runs/databuild-full-pf/{a1,a2}/logs/job.log`.

[MEASURED] In the frozen code a positive target fetches another record only while below quota. The wiki maker emits one page per record. The inner loop appended every eligible chunk, so the final page alone must have contributed more than the entire overshoot. The logs do not identify its title or exact length. The 44B sizing moved the stopping point. The independent recount reads already-written shards.

[MEASURED] The revised reader ends a stage at the first complete piece that reaches its target and starts the next stage on the next record. If an unusually large piece would itself breach the upper limit, it counts the rejection and continues looking for supply. Each subsource and lane receives its proportional share of the 16,384-token allowance. A real chunking fixture with a 5,000-token target yielded 239,998 tokens on the old reader and 7,686 on the revision. A separate fixture forced failures in all three stages and a validation recount mismatch, exercised all 32 loader probes and verified the failure-receipt save call. On a kit machine the failure manifest goes through verified private save under `diagnostics/data-<run id>/verification-failed.json` before the process fails. Check-level violations accumulate across files, stages, sources, ranks and loader starts. The pinned row-screen summary retains up to 20 example messages.

[MEASURED] All 17 offline tests passed on the PC processor with CUDA hidden. Ruff passed on the four edited Python files. Kit lint reported 13 OK, three warnings and zero failures. The warnings cover the existing run name and spend history, the single provider and host CPU counting in a pinned input. Both read-only launch modes refused the changed freeze and returned `NO_MACHINE`.

### Scale audit

| Check | Scale effect and disposition |
|---|---|
| Source caps and rounding | [MEASURED] The plan allocates human-code caps at full size before scaling, uses fractional lane targets and checks integer ordinary-token counts after losses. Whole-piece rounding matters most for small APPS quotas. Stop at the crossing piece and share its allowance across lanes. Keep the 90% lower bound and the existing upper bound. |
| Unit count and supply | [MEASURED] Lanes are capped by available units, Cosmopedia uses one continuous lane, and a missing unit list or a lane that exhausts its assigned units fails when supply is needed. [ESTIMATE] Full size draws deeper and partitions large sources into more lanes. Unequal unit yields, generator/licence filters, tape exclusions and finite human-code or Cosmopedia supply can exhaust one lane while others still have data. Preserve the failure and record its stage, lane and deficit. |
| Dedup, validation and masks | [ESTIMATE] Grouped holdout can remove a large share of a tiny quota. A sparse stage can lack held-out groups or surviving masked rows. At full size, deeper overlap, repeated questions or concentrated URL ownership can depress one source below 90%. Keep exact dedup, per-stage holdout and mask coverage checks, and the every-row screen. Rare format, mask or panel faults can first appear beyond the sample. |
| Shards, recounts, rank and loader | [MEASURED] Assembly needs at least 64 rows per train shard and eight in validation to give each required group a row. Few groups increase rank variance, and each rank needs enough usable rows/tokens for the 2,048-token epoch-one probe. Keep the layout, per-file recount and 103% rank floors at both sizes. An unwritable layout fails during assembly with the stage, file and row counts. [ESTIMATE] A larger draw has more files and opportunities for skew, encoding discrepancies or a bad shard. One batch at each start does not exercise full traversal or training resume. |
| Scratch, deadline and transfer | [ESTIMATE] Multiplying small-run setup, sparse recount and the extra timed GET by 100 can overestimate full time. Uneven reader lanes, SQLite growth, transient disk peaks, stalls, network changes and hashing many more objects can make full size exceed the 380 GB or 945-minute projection or fail read-back. Keep the projection gates, phase/deadline limits and full object verification. The small run measures neither full-size supply nor sustained throughput. |
| Fixed gates | [MEASURED] Input hashes, index completeness, config range, accepted pools, destination privacy and the startup dedup fixture use the same inputs and criteria at both sizes. |

[ESTIMATE] At full size the old reader had the same unbounded final-record behavior per lane. A single excess of 482,566 is about 0.16% of the 304,128,000-token full S2 target, versus 15.9% in the rehearsal. The actual boundary record and number of lanes change. No full-size outcome has been measured.

## Historical local evidence · before Preflight 1

[MEASURED] Existing practice self-test passed before and after. The existing trainer mask tests passed before and after: 180,280 expected and observed masked tokens, both crop settings resumed identically, and default/exact loader targets matched for 20 batches. Shared source files were unchanged.

[MEASURED] Ten job tests passed before this change and fourteen passed afterward. The parity test compared retained row bytes for all 21 sources. The shard fixture checked the cc loader with both objectives, empty spans and text-only shards. Fixtures for both arms used real parquet, the trainer’s control-token tokenizer, masks, three stage ranges and all eight rank positions. It exercised cap arithmetic, reader continuation and fresh practice generation, the one-rank shortfall, both types of duplicate, tape hits, and both a verified receipt and refusal after a failed read-back. Before this revision a separate offline run rebuilt the scored tape index and collected 10,071 / 7,449 / 4,008 fresh practice tokens across three stages with all frozen exclusion indexes active.

[MEASURED] Kit lint ended with `result: 0 FAIL, 2 WARN, 14 OK`. Warnings cover the single provider and host CPU counting in the copied standalone build_mix entry point. The full job sizes its actual worker pool from KIT_CPUS.

[MEASURED] Both launch dry-runs returned exit 1. Their last lines were `NO_MACHINE exit 1` and `REFUSE: no APPROVED.json in ./jobs/databuild-full (the founder's go for this exact job is required)`. The kit checks approval before the rest of its launch path. Those dry runs preceded the paid rehearsal.
