# What the trunk and branch would test

[EXPLORATION] The trunk learns from the first two parts of the text collection. At the fork we save the model, its optimizer and its place in the text. Branch A starts with those weights and that optimizer, reads the third part and reduces its learning rate. The science question is whether this improves scores on separate, held-out text within the budget. The rehearsal tests whether we can run that experiment and keep its results.

## One rehearsal on one machine

[EXPLORATION] On one host the rehearsal runs 16 trunk updates and 16 branch updates, each with a forced restart. After both legs publish their checkpoints a fresh model reads S1 for 128 updates: a 95-update warm-up (the shortest of any candidate production plan, 1% of a 9,531-update horizon) and 33 updates at the full rate, with validation at updates 0, 95 and 128 (follow-up 12, [PREP_10](../main-trunk/PREP_10.md)). Measured inputs come from [rehearsal 2](../main-trunk/REHEARSAL_2.md).

[EXPLORATION] In the branch rehearsal, every group’s cooldown learning rate is multiplied by the trunk’s last warm-up multiplier. Momentum and decay follow the original cooldown indices. The fresh peak model uses its own full rate. A restart loss difference is recorded per leg. After publication, a failed batch, schedule, operation-count or hard metrics check leaves a proof failure in the receipt. The driver continues through the remaining feasible phases and withholds a pass. Each process saves its traces and trainer log under the attempt’s evidence directory. Each custody leg also saves its rank references and replay settings.

| Rehearsal step | Minutes | Basis |
|---|---:|---|
| Creation to READY | 12.2 | [MEASURED rehearsal 2] Allow 13 min in the deadline. Shadeform bills from "active", so most of it is unbilled. |
| Billed boot | 2.4 | [MEASURED rehearsal 2] 50.4 billed minutes ($26.88 at $32/h) less 48 job minutes. Not part of job minutes. |
| Trunk and branch custody, both legs | 48.00 | [MEASURED rehearsal 2] Job start to the branch check: admission, pickup, CPU references, four launches, 32 updates, five saves, three restores, evaluations. |
| Evidence uploads, five processes | 2.00 | [ESTIMATE] About 30 small files at a few seconds each; each call is capped at 60 s, so at most 5 min. |
| Peak phase, 128 updates | 14.27 | [ESTIMATE] (9 launch + 95 first update + 127 × 5.2 + 3 × 29 validations + 3 × 166 MB of S1 at 100 MB/s) s = 856.4 s. |
| Peak evidence upload | 0.50 | [ESTIMATE] Five files, capped at 60 s. |
| Final records and ancillary uploads | 1.00 | [ESTIMATE] Markers in both stores, two 10-second ancillary uploads, metrics. |

[ESTIMATE] Job minutes are 65.77 (48 measured + 17.77 estimated). The deadline is 13 + ceil(1.30 × 65.77) = **99 minutes** from creation (preflight `max_min`). Expected billed time is 65.77 + 2.4 = 68.2 minutes: **$36.36 at $32/h** and **$27.27 at $24/h**. The kit ceiling is price × (99 + 10) / 60 + $0.50: **$58.63 at $32/h** and **$44.10 at $24/h**. With 12.2 minutes to READY the job is expected to end about 78 minutes after creation, 21 minutes before the deadline; the legs' cooperative stop (deadline − 3 − 17 min) falls at minute 79, about 18 minutes after the legs are expected to end. A host as slow as rehearsal 1 (61 minutes for the trunk alone) would reach that stop: this deadline assumes a host like rehearsal 2's.

[MEASURED] Both private CPU fixtures use trainer-written checkpoints. They check that every worker restores exactly the saved state. A separate CPU reader checks inputs and targets across each restart. The rehearsal also checks which files and row groups were read and the actual learning rate of each optimizer group. On the rented host it would measure memory and time, including each transfer, startup and evaluation. It cannot establish long-run model quality, a future host’s speed or future storage availability. [CPU evidence](../main-trunk/tests/RESULT.md)

[EXPLORATION] Optional future saving, up to six billed minutes. Run the unchanged data_reference.py for all eight logical ranks per leg off-host. Freeze both rank-ordered output lists and their SHA-256 digests together with the receipt, every opened shard digest, trainer, reader, tokenizer and shim digests, and exact schedules, batch, microbatch and sequence length. On host, verify these against the actual inputs, time cold pickup separately and compare every trainer trace to the signed-off references. The prepared rehearsal still runs both readers on host.

## Before the rehearsal can be launched

1. Confirm the existing corpus receipt and waiver match the corpus used in rehearsal 1.
2. The coordinator must retire the completed rehearsal approval through the normal process and refresh the staged folders before running stage.sh. Confirm the provisional speed, storage and deadline.
3. On the coordinator, run `python mirror_corpus.py --mode preflight --dry-run`. Check the shard list and byte total, then use `--copy` in place of `--dry-run`.
4. Run `python precheck.py --mode preflight` on that frozen job. Multi-shard rehearsal selection uses PyArrow and tiktoken alongside the launchkit dependencies.
5. Run launchkit lint on the trunk job.
6. Have the coordinator check that the new preflight freeze is ready for its own approval.
7. Obtain the founder’s typed go for this freeze and its price-specific ceiling above.

[ESTIMATE] Rehearsal limits (coordinator, 22 Nov, after the audit of `185836f5`/`aa0bf639`). Projections are unchanged: R2 upload 4× from concurrent files and parts (702 → 175.5 s), full read-back 2× (191 → 95.5 s), HF weights/full 2× (174/424 → 87/212 s); pickup and restore stay at 38.8 MB/s and 101 s until measured. The limits are no longer 1.30 × those guesses, because one miss withholds the pass record and a healthy run must not fail on seconds of jitter. Each limit is now the slowest value the real run absorbs without changing shape, and the real run is sized from the MEASURED profile, not from these limits: cold pickup 90 s, restore 300 s, restore check 60 s, local write 45 s, R2 upload 300 s, read-back 300 s, whole HF copy 360 s, launch 30 s, first update 180 s, validation 60 s, panel 30 s. A full save gets 14 min and the peak phase 1,200 s. (Follow-up 12: read-back and restore rose from 180 and 200 s after rehearsal 2 measured read-back at 114 to 139 s, rehearsal 1 at 191 s, and the fork restore at 123 s; the peak limit is 1.4 × the 856.4 s estimate above, rounded up to 10 s.) The preflight stop reserve is 17 min (14 + 2.5 min of evaluation and restore-check limits). The deadline is now 99 minutes, derived from rehearsal 2's measured job time (table above). In publication the weights file (6.36 of 13.7 GB) now takes all 16 lanes first and the other files then share them four at a time; the projections above do not count that gain.

[EXPLORATION] The kit alerts after 12 silent minutes and kills after 22. Native compilation and service calls may be silent for over a minute. A 12-minute silence fails the rehearsal. HOLD can bill through the deadline plus ten minutes. The rehearsal identity excludes the shim, tokenizer assets, recipe settings and sizing. The coordinator records the judgment about any post-rehearsal change to those inputs.

## What survives an interruption

[EXPLORATION] As soon as the trainer marks a final save ready, a driver failure or termination requests a machine hold until R2 has a verified commit. If the final R2 upload exhausts its retries, the driver first tries to save and verify the full local state in private HF. It records a successful rescue locally, keeps the files and requests HOLD. An unresolved permanent copy can also hold the machine at certification. A hold keeps billing. The kit follower deletes the machine at the deadline plus ten minutes. During rehearsal that is 108 + 10 = 118 minutes from the start of the deadline clock. The operator has only the remaining time to recover local files.

[ESTIMATE] Losing both stores at the end can lose one save interval since the last verified generation. An interval of 2,700 / 60 = 45 minutes costs 45 × $24 / 60 = $18, plus any upload and restart time. Before the first verified save the entire attempt is at risk. If a final file differs from the trainer’s fingerprint, the driver reports partial progress at the previous generation and withholds the completion receipt. The branch requires a complete fork receipt.

## How much text fits

[MEASURED] Scale8-od row A delivered 432,420 tokens/s on eight cards at $24/h, with FP8 off, plain loss and eight rows per card. The 20-update sample excludes production saves and evaluations. [Speed check](../scale8-od/RESULT.md)

[ESTIMATE] The planner reserves 10 unpaid provisioning minutes in each deadline, then the kit stops three minutes early. Trunk max_min is 1,375 paid minutes + 10. Branch max_min is ceil(337.5 + 10). The default headroom is 25%. On-demand sizing assumes zero reclaims. Replace these estimates with rehearsal timings before production.

[MEASURED rehearsal 1] Billed boot to READY took 2.3 min. Upper observations in seconds were 9 for launch, 95 for the first update, 22 for a local write, 702 for R2 upload, 191 for read-back, 424 for a full HF copy, 101 for fork restore, 32 for its check, 28 for validation and 14.2 for a panel. Pickup ran at 38.8 MB/s.

[ESTIMATE] Carry 38.8 MB/s forward for pickup. The post-parallel rate is unmeasured. The receipt gives 62,223,044,203 bytes for trunk (S1 and S2) and 12,255,973,346 for branch A (S3), including the manifest and validation in each. The full-plan supply check uses the manifest alone.

| Blocking time in minutes | Trunk | Branch A | Arithmetic (round each allowance up) |
|---|---:|---:|---|
| [ESTIMATE] Startup | 33 | 14 | Each leg pays 2.3 + 2 min setup + its bytes / 38,800,000 / 60 + (9 + 95) / 60. Branch adds (101 + 32) / 60. |
| [ESTIMATE] Evaluation | 35 | 11 | Trunk (70 × 28 + 8 × 14.2) / 60. Branch (19 × 28 + 5 × 14.2) / 60. |
| [ESTIMATE] Saves | 23 | 13 | Each leg pays (39 or 13) × 22 s for local writes and one terminal publication of 702/4 + 191/2 + 424/2 = 483 s. Divide the sum by 60. |
| [ESTIMATE] Stop margin | 12 | 12 | Allow 11 min for a full save and 1 min for coincident evaluations. The planner applies this to the deadline. |

[ESTIMATE] Uploads overlap training, and if they fall behind the uploader keeps every permanent generation and only the newest waiting rolling generation. The baseline assumes zero reclaims and one terminal publication before shutdown. Production still requires a measured timing profile.

[ESTIMATE] Both prices use 432,420 tokens/s and 2,097,152 tokens per update. Training share is tokens / 432,420 × hourly price / 3,600 / $685. The receipt’s weakest-rank S3 ceiling for the full plan is 41,878,028,288 tokens. All eight plans fit.

**[ESTIMATE] $24.00 per hour**

| Headroom | Tokens | Steps | Fork step | Training share of $685 |
|---:|---:|---:|---:|---:|
| 25% | 28,074,573,824 | 13,387 | 10,749 | 63.19% |
| 10% | 34,682,699,776 | 16,538 | 13,279 | 78.06% |
| 8% | 35,567,697,920 | 16,960 | 13,618 | 80.05% |
| 5% | 36,897,292,288 | 17,594 | 14,127 | 83.04% |

**[ESTIMATE] $32.00 per hour**

| Headroom | Tokens | Steps | Fork step | Training share of $685 |
|---:|---:|---:|---:|---:|
| 25% | 19,987,955,712 | 9,531 | 7,653 | 59.98% |
| 10% | 24,989,663,232 | 11,916 | 9,568 | 74.99% |
| 8% | 25,650,266,112 | 12,231 | 9,821 | 76.97% |
| 5% | 26,650,607,616 | 12,708 | 10,204 | 79.98% |

[ESTIMATE] Branch A binds at 5% headroom at both prices. Its $135 buys 337.5 min at $24/h, capped at 335 min by the kit deadline, or 253.125 min at $32/h. After headroom and 14 + 11 + 13 = 38 min of blocking work, it has 280.25 or 202.47 training minutes. Trunk has 1,212.40 or 888.69 minutes available. The fixed fork fraction therefore leaves some trunk time unused.

[ESTIMATE] At 13.7 GB per full save, the two legs reserve (39 + 13) × 13.7 = 712.4 GB in R2. HF payloads total 11 × 6.4 + 2 × 13.7 = 97.8 GB. The rehearsal adds 68.5 GB in R2 and 33.8 GB in HF.

[EXPLORATION] Before production, reconcile both storage balances, confirm the corpus supply, freeze the measured speed and timing profile, verify the passed rehearsal identity, and finish the quality gate. The founder decides whether to fund each exact freeze.

## Why the speed check ran out of time

[MEASURED] The last speed row ended at job minute 13. The kit stopped the job roughly four minutes later. There is no per-operation timing for that interval in the recovered results. [Speed receipt](../scale8-od/RESULT.md)

[EXPLORATION] The comparison reads only the short loss series. Immediately afterwards, save_cache gzips the entire Inductor cache and uploads the archive directly to R2. The archive stays inside OUT, so the final directory save processes it again. Five successful rows produce five logs, five loss files and five result JSONs. The comparison JSON and the archive bring the expected count to 17. [ESTIMATE] At roughly 100 short loss entries and five trainer startup logs, the text could be of order 0.1–1 MB. The archive size is unknown. Every 100 MB of archive adds roughly 400 MB of network traffic across the direct R2 upload, final HF upload, second R2 upload and final R2 read-back. Compression, repeated transfers and per-file HF commits are the leading explanation. The speed evidence does not identify a slow service or establish that this job received HTTP 429. [Speed driver](../scale8-od/run_scale8.py)

[EXPLORATION] The kit processes files serially. For each it hashes locally, uploads to HF, checks the HF object digest, uploads to R2, checks metadata and reads every final byte back for SHA-256. A retryable operation can sleep 20 + 40 + 60 seconds over three failures. HF upload and HF verification each have their own retry loop. R2 configures five SDK retries, 20-second connect and 120-second read timeouts. A transient final read can start again from byte zero. The speed driver's 600-second kit subprocess timeout was longer than its remaining time and did not cover the earlier cache compression or direct upload. [Kit implementation](../../../ops/launchkit/onbox/kitbox.py)

[EXPLORATION] The main driver has one actual kit save call, for an individual ancillary metrics file in production, with a 10-second timeout. In rehearsal the equivalent direct metrics helper also has a 10-second subprocess timeout per file. Neither path archives the compiler cache. Permanent HF milestone copies use the SDK directly. A failed copy stays pending after R2 publication. Retry starts after five seconds and subsequent failures back off up to 120 seconds. The final reconciliation tries again. Elapsed-time gates on successful transfers do not interrupt a blocked SDK call. [Driver](run_main.py) · [Checkpoint stores](checkpoints.py)

[EXPLORATION] Production still enters HOLD on an unresolved permanent milestone. During preflight, a returned HTTP 429 with a pending copy triggers a fresh R2 inventory and full-byte check for the leg’s permanent milestones. If that succeeds, the driver writes a distinct second-store-unavailable result and exits unsuccessfully without HOLD, kit done or a rehearsal PASS. The kit requests machine removal on that failure. A failed R2 check or a different unresolved custody error keeps the HOLD path. This protects the recoverable bytes while avoiding a deadline-length rental for a confirmed HF rate limit.

## Production freeze · 22 November 2026, 20:00 IST (coordinator; supersedes the provisional tables above)

Founder's choices (NY-373, about 19:55 IST): the on-demand excesssupply 8 x H200 at $32.00/h; a 10% deadline margin (his
explicit choice against the rulebook's 25% minimum); the claim is decided after training (Gate 0 override, recorded in
`registry/decisions.md`). The rehearsal pass this freeze relies on: `main-trunk-pf` attempt 3 (REHEARSAL_3.md), code
identity `67ce4b25...`. Only job.json settings and documents changed after it.

| Quantity | Value | Basis |
|---|---:|---|
| Updates in the whole run (horizon) | 12,100 | the job's own `--plan` with the frozen settings |
| Tokens | 25,375,539,200 | 12,100 x 2,097,152 |
| Warm-up | 121 updates | 1% of the horizon |
| Stage S1 to S2 switch | update 6,050 | 50% |
| Fork (end of the trunk, start of branch A) | update 9,989 (82.55%) | fork fraction chosen so both legs use their time; was 80.29% |
| Trunk milestones kept (weights) | updates 999, 1,998, 2,997, 3,996, 4,994, 5,993, 6,992; full state at 9,989 | 10% to 70% of the trunk, and the fork |
| Speed assumed | 410,000 tokens a second | [MEASURED] 405,000 to 418,000 in rehearsals 2 and 3 on this machine type |
| Trunk: start-up, evaluation, saves, training | 29.5 + 7.0 + 17.5 + 852.2 = 906 min (15.1 h) | [MEASURED] timing profile, slowest values; pickup at 43.5 MB/s |
| Trunk: expected bill | about $483 | 906 min x $32/h |
| Trunk: deadline and hard ceiling | 1,020 min; 32 x 1,030 / 60 = **$549.33** (+ $0.50 for a failed start = $549.83) | inside the $550 |
| Trunk: unspent margin if nothing goes wrong | 100.7 min (about $54) | 10% of the kit's 1,007 work minutes |
| Branch A (separate job, after the trunk): training 180 min, about 3.4 h in all, about $110; deadline 242 min, ceiling $134.40 | | inside the $135 |
| Supply check | S1 12.7B of 23.4B, S2 8.3B of 14.8B, S3 4.4B of 8.3B | weakest-rank supply from the corpus receipt |

### Written stop rule for the trunk (fixed before launch)
The coordinator applies it from the job's log (uploaded to R2 every 60 s) at the times shown; "stop" means deleting the
machine through the kit's name-checked Shadeform call, which keeps everything up to the last verified save and loses
at most one 45-minute rolling interval (about $24).
1. **Speed, at update 100 (about 40 min after creation, about $20 spent):** the median update must take 5.37 s or less
   (390,500 tokens a second, 4.75% under plan). Slower than that leaves less margin than one restart needs: stop and
   re-freeze at the measured speed.
2. **Learning, at update 250 (the first validation after the warm-up; about 55 min, about $29):** held-out text at or
   below 1.60 bits per byte (rehearsal 3 reached 1.53 at update 128 with a shorter warm-up). Above that: stop.
3. **Still learning, at update 500 (about 76 min, about $41):** held-out text below its value at update 250. If not:
   stop and report before continuing.
4. **At any time:** a non-finite loss (the trainer exits by itself), or the mean printed loss over 50 consecutive updates
   more than 1.0 above the 50 before them: stop.
5. **Saves:** the first rolling save (about 45 min after training starts) and the first kept milestone (update 999) must
   be verified in R2 (and the milestone in private HF) within 15 minutes of being written. A save that fails
   verification twice: stop. The 45-minute rolling save has not run on hardware before; watch the first one live.
6. **Kit alert** (12 minutes of silence): look at once; the kit ends the machine after 22.

### If the machine dies mid-run
The driver's next attempt restores the newest verified generation and continues. The kit would refuse a relaunch whose
full reservation no longer fits the approval, so the coordinator first lowers `max_min` to the remaining work (a setting),
re-runs `precheck.py --mode run` and re-records the approval at the SAME dollar ceiling; no new money without the
founder's go. One restart costs about 77 minutes; the 10% margin (100.7 min) covers one.

### Not covered by any rehearsal [EXPLORATION]
The 45-minute rolling save on hardware; more than 128 updates at the full rate; a 62 GB pickup in one go (start-up is
reserved at the slower measured rate, 43.5 MB/s, 24 minutes).

### Launch check on the Mac, 22 Nov 21:55 IST: full re-read of the data skipped (coordinator's call, reported to the founder)
[MEASURED] The trunk's 386 input files (62,223,044,203 bytes) were copied server-side into `launchkit/runs/main-trunk/inputs/corpus/`
and each one checked against the corpus receipt (size and stored SHA-256) at 19:59 IST. `precheck.py --mode run` then also
streams every byte through the Mac to hash it. On the Mac's link that read runs at 12.4 MB/s (about 85 minutes): two
attempts ended on a dropped ranged read (the reader has no retry) and a third, with retries added in memory, was stopped
by the coordinator's own 90-minute tool limit at 21:53 before it finished.

[EXPLORATION] Decision: the launch-check record is written with the Mac-side full read replaced by the manifest read and
the per-file size and SHA-256 metadata check. Reason: the rented machine reads and hashes every one of these bytes
against the same receipt at admission before any training (`run_main.py` pickup), so the Mac-side read is a second copy
of the same check; if a file were wrong, the job would fail in its first half hour at a cost of about $16 at most.
Everything else in the launch check ran unchanged: the rehearsal pass record and code identity, the plan, the deadline,
the stop margin, the supply check from the manifest. No job file was edited to do this.
