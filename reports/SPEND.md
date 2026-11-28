# Spend: reasoning core

Budget lines: Step 0 and rung 1 about $40 (founder go, 13 Nov 2026). Nothing spent before that date.

| Date (UTC) | Run | Machine | Pool | Rate | Minutes | Cost (est) | Outcome | Waste $ |
|---|---|---|---|---|---|---|---|---|
| 2026-11-13 07:47 | pools pilot (`make_pools --spec pushback`) | DeepSeek API, `deepseek-flash` | - | $0.28 / $0.42 per M tokens in / out [ESTIMATE of the price] | 5 | ~$0.04 (12.7K in, 86.2K out) | done: 520 templates, 2 rejected, sample read and good | 0 |

| 2026-11-17 ~05:40 | rivals S0.8 smoke 1 (SmolLM2, 20 items) | Colab L4 | Google AI Pro units | $0.10/unit [ESTIMATE: 200 units ≈ $20 at pay-as-you-go] | ~10 | 0.14 units ≈ $0.014, $0 cash | lost: driver poll hung, VM stopped without outputs | 0.014 |
| 2026-11-17 05:51 | rivals S0.8 smoke 2 (SmolLM2, 20 items) | Colab L4 | Google AI Pro units | $0.10/unit | 6 | 0.09 units ≈ $0.009, $0 cash | done | 0 |
| 2026-11-17 05:59 | rivals full SmolLM2, start 1 | Colab L4 | Google AI Pro units | $0.10/unit | 23 | 0.65 units ≈ $0.065, $0 cash | lost: start exec hung, job never ran | 0.065 |
| 2026-11-17 06:22 | rivals smollm2_random, start 1 | Colab L4 | Google AI Pro units | $0.10/unit | 23 | 0.71 units ≈ $0.071, $0 cash | lost: start exec hung, job never ran | 0.071 |
| 2026-11-17 06:46 | rivals full SmolLM2, run 2 | Colab L4 | Google AI Pro units | $0.10/unit | 132 | 0.59 units ≈ $0.059, $0 cash (1.33 balance drop − 0.74 logged by other threads) | lost: VM reclaimed at 08:46 UTC behind an idle kernel, mid 3-shot | 0.059 |
| 2026-11-17 08:58 | rivals full SmolLM2, run 3 | Colab L4 | Google AI Pro units | $0.10/unit | 10 | 0.18 units ≈ $0.018, $0 cash | lost: start exec got no reply, no run log in 3 min, VM stopped | 0.018 |
| 2026-11-17 09:14 | rivals resume test (SmolLM2, 60 items, VM stopped on purpose, resumed on a second VM) | Colab L4 ×2 | Google AI Pro units | $0.10/unit | 13 | 0.26 units ≈ $0.026, $0 cash | done: resume verified | 0 |
| 2026-11-17 09:27 | rivals full SmolLM2-360M (500 items, 0+3-shot, full bpb) | Colab L4 | Google AI Pro units | $0.10/unit | 67 | 2.09 units ≈ $0.21, $0 cash (balance drop; other threads' use in the window not yet subtracted) | done: one VM, no resume | 0 |
| 2026-11-17 10:34 | rivals smollm2_random baseline (100 items, 0+3-shot) | Colab L4 | Google AI Pro units | $0.10/unit | 23 | 0.84 units ≈ $0.08, $0 cash | done | 0 |
| 2026-11-17 10:57 | rivals full nanochat d32 (500 items, 0+3-shot, bpb 2 MB a set by the d32 rule) | Colab L4 | Google AI Pro units | $0.10/unit | 147 | 4.79 units ≈ $0.48, $0 cash (balance drop) | done: one VM, ended at 19.06 above the 18.4 floor | 0 |

Colab rows (17 Nov 2026 14:41 IST, thread 12): units are rivals-only, the balance difference over each run minus
other threads' logged use in the same window. Colab bills in lumps, so the split between rows is approximate. The day's
total is firm: 2.62 units ≈ $0.26 at $0.10 a unit, $0 cash, of which 2.27 units ≈ $0.23 bought nothing usable (resume test added 14:57). Full runs added 18:56 IST: SmolLM2 2.09, random 0.84, d32 4.79 units. S0.8 Colab use, all of 17 Nov: balance 30.14 -> 19.06 = 11.08 units (≈ $1.11, $0 cash), including other threads' ~0.74; inside the 12-unit cap. The
rival plan caps S0.8 at 12 units; the hard stop is a balance of 18.4.

## Launch kit runs (written by ops/launchkit)

Every machine the launch kit created; costs are [ESTIMATE] (rate x minutes) until billing reconciles them. Waste $ per ops/launchkit/lk/spend.py.

| Date (UTC) | Run | Machine | Pool | Rate | Minutes | Cost (est) | Outcome | Waste $ |
|---|---|---|---|---|---|---|---|---|
| 2026-11-13 08:12 | rc-data0-pf a1 | udgam-reasoning-core-rc-data0-pf-a1 | runpod/secure/A40 | $0.59/h | 5 | ~$0.05 | job_failed | 0.05 |
| 2026-11-13 08:12 | rc-pools0-pf a1 | udgam-reasoning-core-rc-pools0-pf-a1 | runpod/secure/A40 | $0.59/h | 7 | ~$0.07 | job_failed | 0.07 |
| 2026-11-13 08:21 | rc-pools0-pf a2 | udgam-reasoning-core-rc-pools0-pf-a2 | runpod/secure/A40 | $0.59/h | 8 | ~$0.08 | job_failed | 0.08 |
| 2026-11-13 08:30 | rc-pools0-pf a3 | udgam-reasoning-core-rc-pools0-pf-a3 | shadeform/massedcompute/RTX A6000 | $0.57/h | 0 | ~$0.00 | provider_error | 0.00 |
| 2026-11-13 08:30 | rc-pools0-pf a4 | udgam-reasoning-core-rc-pools0-pf-a4 | runpod/secure/A40 | $0.59/h | 8 | ~$0.07 | done | 0.00 |
| 2026-11-13 08:38 | rc-pools0 a1 | udgam-reasoning-core-rc-pools0-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 0 | ~$0.00 | provider_error | 0.00 |
| 2026-11-13 08:50 | rc-data0-pf a2 | udgam-reasoning-core-rc-data0-pf-a2 | runpod/secure/A40 | $0.59/h | 6 | ~$0.06 | done | 0.00 |
| 2026-11-13 08:44 | rc-pools0 a2 | udgam-reasoning-core-rc-pools0-a2 | shadeform/massedcompute/L40 | $0.88/h | 47 | ~$0.65 | job_failed | 0.65 |
| 2026-11-13 09:36 | rc-data0 a1 | udgam-reasoning-core-rc-data0-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 28 | ~$0.24 | done | 0.00 |
| 2026-11-13 10:06 | rc-tok0-pf a1 | udgam-reasoning-core-rc-tok0-pf-a1 | runpod/secure/A40 | $0.59/h | 6 | ~$0.06 | done | 0.00 |
| 2026-11-13 10:03 | rc-pools0-pf a5 | udgam-reasoning-core-rc-pools0-pf-a5 | runpod/secure/A40 | $0.59/h | 9 | ~$0.09 | done | 0.00 |
| 2026-11-13 10:12 | rc-tok0 a1 | udgam-reasoning-core-rc-tok0-a1 | runpod/secure/A40 | $0.59/h | 24 | ~$0.23 | done | 0.01 |
| 2026-11-13 14:12 | rc-b1-set1-pf a1 | udgam-reasoning-core-rc-b1-set1-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 17 | ~$0.11 | job_failed | 0.11 |
| 2026-11-13 13:45 | rc-pools0 a3 | udgam-reasoning-core-rc-pools0-a3 | runpod/secure/A40 | $0.59/h | 52 | ~$0.51 | job_failed | 0.51 |
| 2026-11-13 14:45 | rc-pools0-pf a6 | udgam-reasoning-core-rc-pools0-pf-a6 | shadeform/massedcompute/RTX A6000 | $0.57/h | 18 | ~$0.13 | done | 0.00 |

## Notes on kit rows (written by thread 12; the kit's "Waste $" follows its own rule)
- **rc-pools0 a3** (booked `job_failed`, waste $0.51): the job failed its own success test (19 lists short), but its output
  is used: `reasoning-core/practice/pools/` at training-repo commit 03d12eee (12,019 strings; 183 lists kept as they are by
  the top-up). The last pool file used was saved at the end of the run, so real waste is minutes after the last save
  used x rate = about 0 min x $0.59/h = about $0.00.
- **rc-pools0 a2** (booked `job_failed`, waste $0.65): output rejected on quality and not used
  (`practice/pools_rejected_qwen3_14b/`). Real waste $0.65. What it bought: the finding that form checks alone pass
  templates with the wrong meaning, which led to the judge pass.
- **rc-pools0-pf a1, a2** and **rc-data0-pf a1** (booked `job_failed`): preflights that caught bugs as designed.
- **rc-pools0 a5, a6, a7** (13 Nov evening): thread 12's retry loop treated `launch.py`'s normal return after handing
  over to the follower as "no machine yet" and launched again every nine minutes. a5 ran and failed its checks (1 of
  5,000 tool_choice rows had the "missing" value readable in the request; guard since restored); a6 then ran the same
  round and passed, and its output is the one in use; a7 was a third copy with no follower and no kit record (the
  job-file race, launchkit PR #13). The CTO flagged it; thread 12 terminated it at 16:52 UTC after about 5 minutes,
  before it wrote anything (its log has one line; the last upload to `inputs/pools/` is a6's, 16:47 UTC). The a7 row
  above was added by hand: rate x minutes, not a provider bill. Real waste: a7 $0.05; a5's $0.13 bought the bug find.
  Lesson: `launch.py` returns once the follower has the run; only `preflight.py` waits for the result. Retry a launch
  only when its output says no machine was created.
- **rc-b1-set1-pf a1** (booked `job_failed`, waste $0.11): gave one measurement (71K tokens a second for one arm at device
  batch 2) and exposed the start-up crash of the 65K-vocabulary arms.
| 2026-11-13 14:37 | rc-b1-set1-pf a2 | udgam-reasoning-core-rc-b1-set1-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 38 | ~$0.32 | job_failed | 0.32 |
| 2026-11-13 15:03 | rc-pools0 a4 | udgam-reasoning-core-rc-pools0-a4 | shadeform/massedcompute/L40 | $0.88/h | 18 | ~$0.18 | done | 0.01 |
| 2026-11-13 15:49 | rc-pools0-pf a7 | udgam-reasoning-core-rc-pools0-pf-a7 | runpod/secure/A40 | $0.59/h | 12 | ~$0.12 | job_failed | 0.12 |
| 2026-11-13 16:01 | rc-pools0-pf a8 | udgam-reasoning-core-rc-pools0-pf-a8 | shadeform/massedcompute/L40 | $0.88/h | 0 | ~$0.00 | provider_error | 0.00 |
| 2026-11-13 16:01 | rc-pools0-pf a9 | udgam-reasoning-core-rc-pools0-pf-a9 | shadeform/massedcompute/RTX A6000 | $0.57/h | 20 | ~$0.14 | done | 0.01 |
| 2026-11-13 15:54 | rc-b1-set1-pf a3 | udgam-reasoning-core-rc-b1-set1-pf-a3 | shadeform/massedcompute/RTX A6000 | $0.57/h | 38 | ~$0.32 | job_failed | 0.32 |
| 2026-11-13 16:21 | rc-pools0 a5 | udgam-reasoning-core-rc-pools0-a5 | runpod/secure/A40 | $0.59/h | 14 | ~$0.13 | job_failed | 0.13 |
| 2026-11-13 16:33 | rc-pools0 a6 | udgam-reasoning-core-rc-pools0-a6 | shadeform/massedcompute/L40 | $0.88/h | 15 | ~$0.17 | done | 0.01 |
| 2026-11-13 16:47 | rc-pools0 a7 | udgam-reasoning-core-rc-pools0-a7 | runpod/secure/A40 | $0.59/h | 5 | ~$0.05 | duplicate, terminated by hand | 0.05 |
| 2026-11-13 17:12 | rc-pools0-pf a10 | udgam-reasoning-core-rc-pools0-pf-a10 | shadeform/massedcompute/L40 | $0.88/h | 15 | ~$0.17 | job_failed | 0.17 |
| 2026-11-13 17:28 | rc-pools0-pf a11 | udgam-reasoning-core-rc-pools0-pf-a11 | shadeform/massedcompute/L40 | $0.88/h | 16 | ~$0.18 | done | 0.01 |
| 2026-11-13 17:44 | rc-pools0 a8 | udgam-reasoning-core-rc-pools0-a8 | shadeform/massedcompute/RTX A6000 | $0.57/h | 62 | ~$0.55 | done | 0.00 |
| 2026-11-14 05:09 | rc-b1-set1-pf a4 | udgam-reasoning-core-rc-b1-set1-pf-a4 | shadeform/massedcompute/RTX A6000 | $0.57/h | 37 | ~$0.32 | job_failed | 0.32 |
| 2026-11-14 06:02 | rc-b1-t0s1-pf a1 | udgam-reasoning-core-rc-b1-t0s1-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 25 | ~$0.20 | done | 0.00 |
| 2026-11-14 06:30 | rc-b1-t0s1-pf a2 | udgam-reasoning-core-rc-b1-t0s1-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 26 | ~$0.21 | done | 0.00 |
| 2026-11-14 06:56 | rc-b1-t0s1 a1 | udgam-reasoning-core-rc-b1-t0s1-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 289 | ~$2.70 | done | 0.00 |
| 2026-11-14 11:52 | rc-b1-t0s2-pf a1 | udgam-reasoning-core-rc-b1-t0s2-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 28 | ~$0.22 | done | 0.01 |
| 2026-11-14 12:20 | rc-b1-t0s2 a1 | udgam-reasoning-core-rc-b1-t0s2-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 294 | ~$2.76 | done | 0.01 |
| 2026-11-14 17:19 | rc-b1-t1-pf a1 | udgam-reasoning-core-rc-b1-t1-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 23 | ~$0.18 | done | 0.01 |
| 2026-11-14 17:44 | rc-b1-t1 a1 | udgam-reasoning-core-rc-b1-t1-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 283 | ~$2.65 | done | 0.01 |
| 2026-11-14 22:31 | rc-b1-t2-pf a1 | udgam-reasoning-core-rc-b1-t2-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 16 | ~$0.15 | pack_fail | 0.15 |
| 2026-11-14 22:48 | rc-b1-t2-pf a2 | udgam-reasoning-core-rc-b1-t2-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 22 | ~$0.17 | done | 0.01 |
| 2026-11-14 23:11 | rc-b1-t2 a1 | udgam-reasoning-core-rc-b1-t2-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 284 | ~$2.66 | done | 0.01 |
| 2026-11-15 04:02 | rc-b1-t0s3-pf a1 | udgam-reasoning-core-rc-b1-t0s3-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 28 | ~$0.23 | done | 0.01 |
| 2026-11-15 04:30 | rc-b1-t0s3 a1 | udgam-reasoning-core-rc-b1-t0s3-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 294 | ~$2.76 | done | 0.00 |
| 2026-11-15 09:35 | rc-h-hc1-pf a1 | udgam-reasoning-core-rc-h-hc1-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 20 | ~$0.19 | pack_fail | 0.19 |
| 2026-11-15 09:56 | rc-h-hc1-pf a2 | udgam-reasoning-core-rc-h-hc1-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 7 | ~$0.03 | job_failed | 0.03 |
| 2026-11-15 10:04 | rc-h-hc1-pf a3 | udgam-reasoning-core-rc-h-hc1-pf-a3 | shadeform/massedcompute/RTX A6000 | $0.57/h | 29 | ~$0.24 | done | 0.00 |
| 2026-11-15 10:34 | rc-h-hc1 a1 | udgam-reasoning-core-rc-h-hc1-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 160 | ~$1.48 | done | 0.01 |
| 2026-11-15 13:18 | rc-h-hc2-pf a1 | udgam-reasoning-core-rc-h-hc2-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 30 | ~$0.24 | done | 0.00 |
| 2026-11-15 13:49 | rc-h-hc2 a1 | udgam-reasoning-core-rc-h-hc2-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 161 | ~$1.49 | done | 0.01 |
| 2026-11-15 16:33 | rc-h-hc3-pf a1 | udgam-reasoning-core-rc-h-hc3-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 29 | ~$0.24 | done | 0.00 |
| 2026-11-15 17:03 | rc-h-hc3 a1 | udgam-reasoning-core-rc-h-hc3-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 156 | ~$1.45 | done | 0.01 |
| 2026-11-15 19:43 | rc-score0 a1 | udgam-reasoning-core-rc-score0-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 32 | ~$0.27 | done | 0.00 |
| 2026-11-15 20:26 | rc-bcheck a1 | udgam-reasoning-core-rc-bcheck-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 17 | ~$0.13 | done | 0.00 |
| 2026-11-15 20:47 | rc-h-h4-pf a1 | udgam-reasoning-core-rc-h-h4-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 32 | ~$0.25 | job_failed | 0.25 |
| 2026-11-15 21:23 | rc-h-h4-pf a2 | udgam-reasoning-core-rc-h-h4-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 29 | ~$0.24 | done | 0.00 |
| 2026-11-15 21:53 | rc-h-h4 a1 | udgam-reasoning-core-rc-h-h4-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 157 | ~$1.46 | done | 0.00 |
| 2026-11-16 04:36 | rc-h-h6-pf a1 | udgam-reasoning-core-rc-h-h6-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 20 | ~$0.19 | no_start | 0.19 |
| 2026-11-16 04:36 | rc-h-h5-pf a1 | udgam-reasoning-core-rc-h-h5-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 29 | ~$0.24 | done | 0.00 |
| 2026-11-16 04:57 | rc-h-h6-pf a2 | udgam-reasoning-core-rc-h-h6-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 27 | ~$0.22 | done | 0.00 |
| 2026-11-16 05:08 | rc-h-h5 a1 | udgam-reasoning-core-rc-h-h5-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 161 | ~$1.49 | done | 0.00 |
| 2026-11-16 05:26 | rc-h-h6 a1 | udgam-reasoning-core-rc-h-h6-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 159 | ~$1.48 | done | 0.01 |
| 2026-11-16 07:51 | rc-h-h8-pf a1 | udgam-reasoning-core-rc-h-h8-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 32 | ~$0.27 | done | 0.01 |
| 2026-11-16 08:12 | rc-h-h7-pf a1 | udgam-reasoning-core-rc-h-h7-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 33 | ~$0.28 | done | 0.01 |
| 2026-11-16 08:30 | rc-h-h8 a1 | udgam-reasoning-core-rc-h-h8-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 200 | ~$1.90 | done (swept: follower died) | 0.39 |
| 2026-11-16 08:50 | rc-h-h7 a1 | udgam-reasoning-core-rc-h-h7-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 222 | ~$2.11 | done (swept: follower died) | 0.41 |

Note (16 Nov 2026 18:03 IST, thread 12): the two rows above were written by hand from the ledger (bill_from to the
sweeper's delete). Their follow.py processes died, so the kit wrote no row. The ledger marks them "swept_idle_done",
and the kit's waste rule then counts the whole cost as waste. The runs finished their work (DONE 16:40 and 17:18,
files verified in HF and R2). The real waste is the idle time from DONE to the sweeper's delete: 40.7 min (~$0.39) and
43.3 min (~$0.41).
| 2026-11-16 12:48 | rc-data1-pf a1 | udgam-reasoning-core-rc-data1-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 8 | ~$0.05 | job_failed | 0.05 |
| 2026-11-16 12:58 | rc-data1-pf a2 | udgam-reasoning-core-rc-data1-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 9 | ~$0.05 | job_failed | 0.05 |
| 2026-11-16 13:08 | rc-data1-pf a3 | udgam-reasoning-core-rc-data1-pf-a3 | shadeform/massedcompute/RTX A6000 | $0.57/h | 9 | ~$0.05 | done | 0.00 |
| 2026-11-16 13:18 | rc-data1 a1 | udgam-reasoning-core-rc-data1-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 74 | ~$0.66 | done | 0.00 |
| 2026-11-16 14:39 | rc-h-dv1-pf a1 | udgam-reasoning-core-rc-h-dv1-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 16 | ~$0.15 | no_network | 0.15 |
| 2026-11-16 14:55 | rc-h-dv1-pf a2 | udgam-reasoning-core-rc-h-dv1-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 30 | ~$0.24 | done | 0.01 |
| 2026-11-16 15:26 | rc-h-dv1 a1 | udgam-reasoning-core-rc-h-dv1-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 160 | ~$1.48 | done | 0.01 |
| 2026-11-17 11:00 | rc-rival-hrm a1 | udgam-reasoning-core-rc-rival-hrm-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 31 | ~$0.26 | lost | 0.26 |
| 2026-11-17 11:33 | rc-rival-hrm a2 | udgam-reasoning-core-rc-rival-hrm-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 20 | ~$0.19 | no_start | 0.19 |

Note (17 Nov 2026 17:24 IST, thread 12): rc-rival-hrm is the S0.8 rival scoring of HRM-Text-1B, the plan's Shadeform fallback (<= $3). a1 was stopped by hand at 17:01 IST: it measured ~42 s per batch of 8 in 0-shot (~7 h a setting), so it could not finish. a2 never left Shadeform's "pending" state (never provisioned); Shadeform bills from "active", so its real bill is likely $0, and the kit's ~$0.19 is its own count (reconcile with billing). Both instances were confirmed "deleted" through the Shadeform API. Per the lead researcher's condition (no more retries), HRM is dropped this round; the remaining fallback money is not spent.

18 Nov 2026 · prefix-parity/pilot.py · one Colab L4, included units, $0 incremental cash. Session terminated normally. Account displayed 17.61 units, zero active assignments both before and immediately after; exact billed units pending (usage can lag). Budget 1 unit. Parity passed; K=8/P=2048 median timing 2.02×. See learnings/research/2026-11-18-reasoning-compute.md.

18 Nov 2026 · prefix-parity follow-up, three sequential ephemeral Colab L4s (ordinary_head, prefix_update, packed_projections). All released. Initial balance 17.61 units, final display 17.55 and zero assignments. Shared-account movement 0.06 units, not a final itemised bill; $0 additional cash. See prefix-parity/FOLLOWUP.md and per-run JSON.
| 2026-11-18 09:24 | rc-hw0 a1 | udgam-reasoning-core-rc-hw0-a1 | shadeform/latitude/H100 | $1.99/h | 38 | ~$1.20 | job_failed | 1.20 |
Note (18 Nov 2026, rc-hw0 sub-thread): rc-hw0 a1 is NY-321 config 1 ("go H100 test", $5 cap). It was stopped by hand at 15:31 IST when the parent relayed that NY-321 had been repointed to an 8 x 4090 node; `job_failed` is the kit's label for that (rc -9), not a fault. Before the stop, every result was saved and verified in HF and R2 (10 files, `kit done`): baseline tok/s at 297M and 603M plus FA3 at both. Real waste ~$0.10 (the minutes after the last result). Instance deleted, confirmed on the Shadeform list. Results: jobs/rc-hw0/RESULT.md. NY-321 total so far $1.20 of $10.
| 2026-11-18 10:18 | rc-hw0-4090 a1 | udgam-reasoning-core-rc-hw0-4090-a1 | shadeform/excesssupply/8x RTX 4090 | $3.20/h | 12 | ~$0.66 | provider_error | 0.66 |
| 2026-11-18 10:32 | rc-hw0-4090 a2 | udgam-reasoning-core-rc-hw0-4090-a2 | shadeform/excesssupply/8x RTX 4090 | $3.20/h | 14 | ~$0.74 | provider_error | 0.74 |
Note (18 Nov 2026, rc-hw0 sub-thread): rc-hw0-4090 a1 and a2 are NY-321 config 2 ("go 4090 test", excesssupply 8 x RTX 4090, $3.20/h, $5 cap). Both sat in Shadeform "pending_provider" (12.2 and 13.8 min), then went to status "error"; the kit deleted each (`provider_error`) and both are gone from the Shadeform list. Neither reached "active", so neither has a billing start (Shadeform bills from "active"): real bill $0 each; the kit's ~$0.66 and ~$0.74 are its own rate x minutes counts (reconcile against Shadeform billing). No training ran. Stopped after two provider failures, as planned. NY-321 total: $1.20 real (H100); $2.60 by the kit's counts.

18 Nov 2026 · jobs/ecm (effective-compute-multiplier instrument, research sub-thread) · one Colab L4 session 14:36-17:59 IST (3.38 h, measured rate 1.94 units/h), included units, $0 cash. Balance 17.55 before, 11.13 after: 6.42 units moved (rate implies ~6.56; display may lag), under the task cap of 7. 15 training runs (25.1 U of training, 7,848 s) plus data prep, bench and eval. Waste: ~10 min idle after a failed phase-2 start (~0.3 units). Session stopped explicitly, 0 active assignments verified. See jobs/ecm/READING.md.
| 2026-11-18 15:31 | match0-h100 a1 | udgam-reasoning-core-match0-h100-a1 | shadeform/massedcompute/H100 | $2.73/h | 68 | ~$2.95 | done | 0.01 |
| 2026-11-18 18:03 | databuild0-pf a1 | udgam-reasoning-core-databuild0-pf-a1 | shadeform/massedcompute/L40 | $0.88/h | 10 | ~$0.11 | job_failed | 0.11 |
| 2026-11-18 18:24 | databuild0-pf a2 | udgam-reasoning-core-databuild0-pf-a2 | shadeform/massedcompute/L40 | $0.88/h | 14 | ~$0.10 | done | 0.01 |
| 2026-11-18 18:38 | databuild0 a1 | udgam-reasoning-core-databuild0-a1 | shadeform/massedcompute/L40 | $0.88/h | 120 | ~$1.72 | done | 0.01 |
| 2026-11-18 20:55 | databuild0-b2-pf a1 | udgam-reasoning-core-databuild0-b2-pf-a1 | shadeform/massedcompute/L40 | $0.88/h | 8 | ~$0.05 | done | 0.01 |
| 2026-11-18 21:03 | databuild0-b2 a1 | udgam-reasoning-core-databuild0-b2-a1 | shadeform/massedcompute/L40 | $0.88/h | 49 | ~$0.68 | done | 0.00 |

19 Nov 2026 · tapes v3 rival generation (tapes builder sub-thread of the $1,000 model thread) · Colab L4, included AI Ultra units, $0 cash. **Cap: 30 units for the whole task, at most 6 units per session** (house rule: Colab first, cap 40 a run). Generation only (`rivals/drive_v3.py`); no model code runs on Colab; scoring runs in the PC sandbox. Units used are added below when each session ends, and in registry/money/2026-11.md the same day.
- 19 Nov 08:04-08:09 UTC: smoke (Qwen3-0.6B-Base, 4 items a tape, 3-shot), one L4 session: 0.00 units shown (1014.55 before and after), done.
- 19 Nov 08:10-08:24 UTC: first full attempts (Qwen3-1.7B-Base and SmolLM3-3B-Base, 0-shot, two parallel L4 sessions) stopped by hand: batches too small for the L4 (about 2 h a run); 1014.55 -> 1013.93 = 0.62 units, nothing kept (waste 0.62 units, $0 cash). Restarted with larger batches and a driver that mirrors partial outputs every ~4.5 min. 0 active assignments verified at 08:26 UTC.
- 19 Nov ~09:10 UTC: founder update relayed by the coordinator: at most two Colab sessions held by this task at any time (three across the project). A third session (nanochat d32, 0-shot) was stopped at once (partial outputs kept for resume); from now on two chains of one session each. The 30-unit task cap and the 6-unit per-session cap stand for every session started below.
- 19 Nov ~10:15 UTC: the two Mac driver processes were ended by the agent tool's 2-hour limit while their sessions ran (Qwen3-0.6B-Base 0-shot, SmolLM3-3B-Base 3-shot). The sessions were never unattended past their own 1.5 h in-VM backstop; detached harvesters (`rivals/harvest_v3.py`) now mirror and stop them, and the remaining runs go through two detached queues of one session each. Same caps.

19 Nov 2026 · lmtrain1 (trainer audit fixes, Part 1 proofs; trainer-builder helper of the $1,000 model thread) · one Colab session (this helper's one slot of three), H100 if offered, else A100, else L4; included AI Ultra units, $0 cash. **Cap: 20 units for this session**; balance before 1,005.34 units with 2 other active assignments (tapes helper). Stochastic-rounding sticking test, fused-loss parity and speed, short fp32 / bf16+SR / bf16 runs. Units used added when the session ends; 0 active assignments of this helper verified at the end.
| 2026-11-19 09:22 | levers0-h100 a1 | udgam-reasoning-core-levers0-h100-a1 | shadeform/massedcompute/H100 | $2.73/h | 88 | ~$3.82 | done | 0.05 |

19 Nov 2026 · data-builder helper ($1,000 model thread): fresh 65K superword tokenizer on a B2 sample (rc-tok0 recipe), URL overlap of the B2 web sources, OpenCodeReasoning source count · one Colab **CPU high-RAM** session (no GPU), taken only when fewer than three project sessions are active; included AI Ultra units, $0 cash. **Cap: 5 units for the whole task** (expected under 1 unit: CPU ~0.1-0.2 units/h x 3-4 h). Stop rule: stop at 4 units or 4 h, whichever first; units logged in registry/money/2026-11.md the same day; 0 active assignments of this helper verified at the end. No Hugging Face token on the VM (public data only; private practice rows left out of the sample).
Colab lmtrain1 session (G4) used ~9.6 units of its 20 cap (account 1,005.34 -> 991.43 incl. ~4.3 by the tapes helper), 15:58-17:03 IST; stopped, this helper's assignment gone (2 active, both the tapes helper's).
- 19 Nov 18:35 IST: done. One CPU High-RAM session 17:07-18:35 IST (1.47 h) at its own 0.26 units/h -> ~0.38 units [ESTIMATE; the account balance is shared] of the 5-unit cap; $0 cash. Stopped; 0 active assignments of this helper verified. Results: T2b2 tokenizer (data/TOKENIZERS.md), URL overlap (data/plan_v2/OVERLAP_B2.md), OpenCodeReasoning source count (data/plan_v2/ocr_sources.json).

19 Nov 2026 · screens1 (b) tokenizer and (c) expert-mixture screens (screens1 builder helper of the $1,000 model thread; moved from the PC to Colab by the coordinator at ~19:10 IST) · Colab G4 if offered (else L4), one session per screen, taken only when fewer than three project sessions are active; included AI Ultra units, $0 cash. **Cap: 150 units in total for (b) and (c); at most 70 units for the (b) session and 80 for the (c) session.** Stop rule: a session stops at its cap or when its queue ends; units logged in registry/money/2026-11.md the same day; 0 active assignments of this helper verified at the end of each session. No Hugging Face token on the VM: the private A_match shards and tokenizers are uploaded from the Mac. Balance before: 984.30 units, 1 active assignment (tapes helper's L4), 19 Nov ~13:45 UTC. **Not used: the founder paused the project (19 Nov evening) before any session was taken; 0 units, no assignment.**
- 19 Nov ~14:00 UTC, end (founder's pause): all v3 sessions released, 0 active assignments verified. Own use [ESTIMATE, session hours x 2.0 units/h, after resumes and reclaims]: about 26 units of the 30-unit cap, $0 cash. Account balance 1014.55 -> 983.10 (31.45) over the same hours includes other threads' sessions (trainer G4, toxscore, db-tok).

19 Nov 2026 (resumed, Stage 2) · screens1 (b) tokenizer screen (GPT-2 / T2 / T2b2, own same-card baseline curve and seed pair) · one Colab G4 session (L4 if G4 is refused), taken only when fewer than three project sessions are active; included AI Ultra units, $0 cash. **Cap: 70 units for this session** (inside the 150-unit total for (b) and (c)). Stop rule: stop at the cap or when the queue ends; units in registry/money/2026-11.md the same day; 0 active assignments of this helper verified at the end. No Hugging Face token on the VM (data uploaded from the Mac). Balance before: 983.10 units, 0 active assignments, 19 Nov ~18:10 UTC.
19 Nov 2026 (Stage 2) · screens1 (c) three-way screen (relu²-core / udgam-v1 core / expert mixture, trainer pin 322508b0, own baseline curve and seed pair) · a second Colab G4 session (s1c), taken with 1 project session active; included AI Ultra units, $0 cash. **Cap: 80 units for this session** (the (b) session's cap is 70; 150 in total). Same stop rule, logging and 0-assignment check. Balance at start ~980 units, 19 Nov ~18:58 UTC.

20 Nov 2026 (19 Nov 19:00 UTC) · Stage 1.1b FP8 NaN diagnosis (trainer-builder helper, $1,000 model thread; the PC GPU is locked by the screens helper) · one Colab **L4** (Ada sm89, the same family as the PC's RTX 4070 SUPER) via `colab run` (fresh VM, released when the script ends), this helper's one slot of three (2 active, both the screens helper's); included AI Ultra units, $0 cash. **Cap: 3 units for this task** (expected < 0.5: L4 ~1.9 units/h, a few minutes per run). Kernel-level repro of rowwise FP8 with zero / dead weights and a compiled training-like loop. Units used added below when done; 0 active assignments of this helper verified at the end.

20 Nov 2026 · Test A, mini knowledge pack (tapes/pack helper of the $1,000 model thread) · one Colab L4 session in the third project slot (pack build on its CPUs, Qwen3-1.7B readers on its GPU), included AI Ultra units, $0 cash. **Cap: 25 units** (driver stops at own session hours x 2.0 units/h >= 25; in-VM backstop 7 h). No token goes to the VM. Units added below when the session ends, and in registry/money/2026-11.md the same day.
FP8 NaN Colab L4 (above): ~25 min, own use ~0.8 units [ESTIMATE] of the 3-unit cap (account 971.35 -> 969.58 incl. the screens helper's two G4s); session `fp8dbg` stopped, 0 active assignments of this helper. Torch there is 2.14.1, not the PC's 2.9.1, so the decisive tests ran on the PC once its lock freed.
- 19 Nov ~19:20 UTC: the (c) session s1c was lost (VM gone during its first baseline run, no state saved; most likely reclaimed behind an idle kernel, since only ssh was used on it). An ssh call auto-created a CPU runtime under the same name, stopped within minutes. (c) restarts from scratch in a new G4 session s1c2 under the same 80-unit cap; kernels now get a keep-alive exec every 4 min.
- 20 Nov 00:39-01:21 IST: Test A on Colab (L4, session `testa-pack`, third project slot): attempt 1 failed at a 2 GB download after 0.15 h (fixed: anonymous huggingface_hub download); attempt 2 built the pack and ran the evaluation in 0.54 h. Own use about 1.4 units [ESTIMATE, 0.69 h x 2.0], cap 25, $0 cash. 0 active assignments of this task verified at 01:22 IST (the two listed sessions are the screens helper's).

20 Nov 2026 (~01:30 IST) · Stage 1.2 leftovers (trainer-builder helper, $1,000 model thread): head-wise attention gate GPU check with stochastic rounding (three 60-step runs) and the branch / late-average / merge test (`jobs/lmtrain2/pc/colab_p10_p8.sh`, = proof10 + proof8) · one Colab session in the third project slot (freed by the knowledge-pack test; the screens helper holds two), G4 if offered else L4; included AI Ultra units, $0 cash. **Cap: 6 units for this session** (expected ~2-3: ~40 min). Public data only (FineWeb-Edu, FineMath), no Hugging Face token on the VM. Released as soon as the queue ends; units logged below and in registry/money/2026-11.md the same day; 0 active assignments of this helper verified at the end.
Stage 1.2 Colab G4 (above): session `p10p8` ~19:56-20:10 UTC (~14 min), own use ~2.3 units [ESTIMATE: ~10 units/h for a G4], cap 6; account 952.40 -> 947.52 incl. the screens helper's two G4s. Released; 0 active assignments of this helper.
- 20 Nov: Test A follow-up (paraphrase retrieval, dense and hybrid) on Colab, one L4 session in the free third project slot. **Cap: 5 units** (own session hours x 2.0). $0 cash. Units added below when it ends.
| 2026-11-19 20:24 | databuild1-pf a1 | udgam-reasoning-core-databuild1-pf-a1 | shadeform/massedcompute/L40 | $0.88/h | 7 | ~$0.07 | job_failed | 0.07 |
- 20 Nov 01:56-02:09 IST: Test A follow-up done in one L4 session (`testa-followup`), 0.32 h, about 0.65 units [ESTIMATE, hours x 2.0], cap 5, $0 cash; 0 active assignments of this task verified at 02:09 IST.
| 2026-11-19 20:33 | databuild1-pf a2 | udgam-reasoning-core-databuild1-pf-a2 | shadeform/massedcompute/L40 | $0.88/h | 7 | ~$0.07 | job_failed | 0.07 |
| 2026-11-19 20:41 | databuild1-pf a3 | udgam-reasoning-core-databuild1-pf-a3 | shadeform/massedcompute/L40 | $0.88/h | 9 | ~$0.10 | done | 0.01 |
20 Nov 2026 (IST ~03:00) · screens1 (d) token masking (session s1d) and (e) lookahead heads (session s1e), each a Colab G4 with its own baseline curve and seed pair; included AI Ultra units, $0 cash. **Caps: (d) 60 units, (e) 30 units; (f) 30 units when it starts in (e)'s slot.** Never more than three project sessions; keep-alive on each; units in registry/money/2026-11.md the same day; 0 assignments of this helper at the end.
| 2026-11-19 20:52 | databuild1 a1 | udgam-reasoning-core-databuild1-a1 | shadeform/massedcompute/L40 | $0.88/h | 61 | ~$0.86 | done | 0.01 |
20 Nov 2026 (IST ~03:40) · screens1 (c2) one-switch ladder · one Colab G4 session (s1c3), third project slot; **cap 40 units**; same logging and 0-assignment rule.
20 Nov 2026 (IST ~04:55) · screens1 (f) pack pre-training · one Colab G4 session (s1f) in the slot (e) freed; **cap 30 units**; the pack is rebuilt on the VM from its recipe (public data, no token on the VM) before training; same logging and 0-assignment rule.
| 2026-11-19 20:58 | levers1-h100 a1 | udgam-reasoning-core-levers1-h100-a1 | shadeform/massedcompute/H100 | $2.73/h | 145 | ~$6.46 | done | 0.04 |
| 2026-11-19 23:01 | datascreen0-climbmix-pf a1 | udgam-reasoning-core-datascreen0-climbmix-pf-a1 | shadeform/massedcompute/H100 | $2.73/h | 27 | ~$1.12 | done | 0.04 |

20 Nov 2026 (IST ~06:30) · branch-B feasibility check (trainer-builder helper; docs/BRANCH_B_DESIGN.md section 5): own d12 trunk + two cooldowns + evals · one Colab session in the free project slot, G4 if offered else L4; included AI Ultra units, $0 cash. **Cap: 20 units** (expected ~6: ~40 min on a G4). Public data on the VM (OpenMathReasoning, OpenCodeReasoning, Nemotron post-training math) plus 4 private A_match files uploaded from the Mac; no Hugging Face token on the VM. Released when the queue ends; units logged below and in registry/money/2026-11.md the same day; 0 active assignments of this helper verified at the end.
- 20 Nov ~01:00 UTC: the screens1 (f) session s1f was lost mid-run (base-1u-s1 done, pack-1u running, nothing uploaded yet) despite keep-alive execs. (f) restarts in a new G4 session s1f2 under the same 30-unit cap (s1f used ~17 units); every finished run's weights are now uploaded at once.
Branch-B check Colab G4 (above): session `bbcheck` ~05:40-06:39 IST (~60 min incl. a lost first upload), own use ~10 units [ESTIMATE: ~10 units/h for a G4], cap 20; account 854.46 -> 824.32 incl. the screens helper's G4s. Stopped; 0 active assignments of this helper.
- 20 Nov 07:13 IST (01:43 UTC): screens1 (c2) session `s1c3` stopped after its weights upload and the BOS-per-window rescore (15 models + 4 extra). ~22:10-01:43 UTC = ~3.55 h, **~36 units** [ESTIMATE, hours x 10.05] of its 40 cap; $0 cash. Account 819.29 units and 0 active assignments right after the stop. The lost (f) sessions: `s1f` ~17 units (above); `s1f2` (started ~06:30 IST, stopped by the coordinator before 06:40 IST) ~1-2 units [ESTIMATE, ~10 min]; nothing kept from either.
- 20 Nov ~07:17 IST: screens1 (f) third session `s1f3` (Colab G4, else L4), **cap 30 units**, anchor baseline (DESIGN.md amendment e0b9f7df); keep-alive; weights uploaded per run (token on stdin only); units logged here and in registry/money/2026-11.md when it stops; /bin/zsh cash.
- 20 Nov 08:12 IST: `s1f3` stopped after both (f) runs, tapes and uploads: 07:17-08:12 IST (0.92 h), balance 818.46 -> 809.77 = **8.69 units** [MEASURED, account delta, no other session active], cap 30; 0 active assignments verified; /bin/zsh cash.
| 2026-11-19 23:29 | datascreen0-climbmix a1 | udgam-reasoning-core-datascreen0-climbmix-a1 | shadeform/massedcompute/H100 | $2.73/h | 249 | ~$11.18 | done | 0.04 |
| 2026-11-20 05:33 | rc-posttrain-v2-build a1 | udgam-reasoning-core-rc-posttrain-v2-build-a1 | shadeform/massedcompute/H100 | $2.73/h | 11 | ~$0.36 | done | 0.04 |
| 2026-11-20 03:42 | datascreen0-climbmix a2 | udgam-reasoning-core-datascreen0-climbmix-a2 | shadeform/massedcompute/H100 | $2.73/h | 125 | ~$5.58 | hold | 0.22 |
| 2026-11-20 06:02 | datascreen0-amatch-pf a1 | udgam-reasoning-core-datascreen0-amatch-pf-a1 | shadeform/massedcompute/H100 | $2.73/h | 25 | ~$1.04 | done | 0.04 |
| 2026-11-20 06:03 | datascreen0-bmod-pf a1 | udgam-reasoning-core-datascreen0-bmod-pf-a1 | shadeform/massedcompute/H100 | $2.73/h | 25 | ~$1.04 | done | 0.03 |
| 2026-11-20 06:04 | datascreen0-b2-pf a1 | udgam-reasoning-core-datascreen0-b2-pf-a1 | shadeform/massedcompute/H100 | $2.73/h | 26 | ~$1.05 | done | 0.03 |
| 2026-11-20 07:54 | spot-smoke0 a1 | udgam-reasoning-core-spot-smoke0-a1 | shadeform/nebius/H200 [spot] | $2.80/h | 6 | ~$0.13 | job_failed | 0.13 |
| 2026-11-20 08:03 | spot-smoke0 a2 | udgam-reasoning-core-spot-smoke0-a2 | shadeform/nebius/H200 [spot] | $2.80/h | 0 | ~$0.00 | no_start | 0.00 |
| 2026-11-20 08:05 | spot-smoke0 a3 | udgam-reasoning-core-spot-smoke0-a3 | shadeform/nebius/H200 [spot] | $2.80/h | 0 | ~$0.00 | no_start | 0.00 |
| 2026-11-20 08:22 | spot-smoke0 a4 | udgam-reasoning-core-spot-smoke0-a4 | shadeform/nebius/H200 [spot] | $2.80/h | 0 | ~$0.00 | no_start | 0.00 |
| 2026-11-20 08:53 | spot-smoke0 a5 | udgam-reasoning-core-spot-smoke0-a5 | shadeform/nebius/H200 [spot] | $2.80/h | 0 | ~$0.00 | evicted | 0.00 |
| 2026-11-20 06:29 | datascreen0-amatch a1 | udgam-reasoning-core-datascreen0-amatch-a1 | shadeform/massedcompute/H100 | $2.73/h | 206 | ~$9.26 | done | 0.04 |
| 2026-11-20 06:30 | datascreen0-bmod a1 | udgam-reasoning-core-datascreen0-bmod-a1 | shadeform/massedcompute/H100 | $2.73/h | 206 | ~$9.26 | done | 0.04 |
| 2026-11-20 06:31 | datascreen0-b2 a1 | udgam-reasoning-core-datascreen0-b2-a1 | shadeform/massedcompute/H100 | $2.73/h | 206 | ~$9.26 | done | 0.03 |
| 2026-11-20 11:45 | spot-smoke0 a6 | udgam-reasoning-core-spot-smoke0-a6 | shadeform/nebius/H200 [spot] | $2.80/h | 0 | ~$0.00 | no_start | 0.00 |
| 2026-11-20 12:06 | spot-smoke0 a7 | udgam-reasoning-core-spot-smoke0-a7 | shadeform/nebius/H200 [spot] | $2.80/h | 0 | ~$0.00 | no_start | 0.00 |
| 2026-11-20 13:56 | spot-smoke0 a8 | udgam-reasoning-core-spot-smoke0-a8 | shadeform/nebius/H200 [spot] | $2.80/h | 6 | ~$0.11 | done | 0.02 |
| 2026-11-20 14:14 | scale8-sxm a1 | udgam-reasoning-core-scale8-sxm-a1 | shadeform/nebius/8x H200 [spot] | $22.40/h | 0 | ~$0.00 | no_start | 0.00 |
| 2026-11-20 14:31 | scale8-sxm a2 | udgam-reasoning-core-scale8-sxm-a2 | shadeform/nebius/8x H200 [spot] | $22.40/h | 14 | ~$3.00 | lost | 3.00 |
| 2026-11-20 15:25 | databuild-full-pf a1 | udgam-reasoning-core-databuild-full-pf-a1 | shadeform/massedcompute/L40 | $0.88/h | 16 | ~$0.20 | job_failed | 0.20 |
| 2026-11-20 15:53 | databuild-full-pf a2 | udgam-reasoning-core-databuild-full-pf-a2 | shadeform/massedcompute/L40 | $0.88/h | 15 | ~$0.19 | job_failed | 0.19 |
| 2026-11-20 16:15 | databuild-full-pf a3 | udgam-reasoning-core-databuild-full-pf-a3 | shadeform/massedcompute/L40 | $0.88/h | 16 | ~$0.20 | done | 0.01 |
| 2026-11-20 20:11 | scale8-sxm a3 | udgam-reasoning-core-scale8-sxm-a3 | shadeform/nebius/8x H200 [spot] | $22.40/h | 6 | ~$2.22 | provider_error | 2.22 |
| 2026-11-20 20:21 | os24-smoke0 a1 | udgam-reasoning-core-os24-smoke0-a1 | shadeform/scaleway/H100 | $3.30/h | 5 | ~$0.13 | done | 0.02 |
| 2026-11-20 18:51 | databuild-full a1 | udgam-reasoning-core-databuild-full-a1 | shadeform/massedcompute/L40 | $0.88/h | 267 | ~$3.88 | job_failed | 3.88 |
| 2026-11-21 00:27 | databuild-full-pf a4 | udgam-reasoning-core-databuild-full-pf-a4 | shadeform/massedcompute/L40 | $0.88/h | 6 | ~$0.05 | job_failed | 0.05 |
| 2026-11-21 02:24 | databuild-full-pf a5 | udgam-reasoning-core-databuild-full-pf-a5 | shadeform/massedcompute/L40 | $0.88/h | 7 | ~$0.06 | job_failed | 0.06 |
| 2026-11-21 02:35 | databuild-full-pf a6 | udgam-reasoning-core-databuild-full-pf-a6 | shadeform/massedcompute/L40 | $0.88/h | 18 | ~$0.23 | done | 0.01 |
| 2026-11-21 03:34 | scale8-od a1 | udgam-reasoning-core-scale8-od-a1 | shadeform/excesssupply/8x H100 | $24.00/h | 27 | ~$7.81 | deadline | 7.81 |
| 2026-11-21 03:34 | databuild-full a2 | udgam-reasoning-core-databuild-full-a2 | shadeform/massedcompute/L40 | $0.88/h | 813 | ~$11.88 | job_failed | 11.88 |
| 2026-11-22 04:17 | main-trunk-pf a1 | udgam-reasoning-core-main-trunk-pf-a1 | shadeform/excesssupply/8x H200 | $32.00/h | 73 | ~$34.57 | job_failed | 34.57 |
| 2026-11-22 06:42 | main-trunk-pf a2 | udgam-reasoning-core-main-trunk-pf-a2 | shadeform/excesssupply/8x H200 | $32.00/h | 60 | ~$26.88 | job_failed | 26.88 |
| 2026-11-22 09:24 | lrprobe1-pf a1 | udgam-reasoning-core-lrprobe1-pf-a1 | shadeform/scaleway/H100 | $3.30/h | 9 | ~$0.35 | done | 0.06 |
| 2026-11-22 09:34 | lrprobe1 a1 | udgam-reasoning-core-lrprobe1-a1 | shadeform/scaleway/H100 | $3.30/h | 139 | ~$7.51 | done | 0.04 |
| 2026-11-22 12:57 | main-trunk-pf a3 | udgam-reasoning-core-main-trunk-pf-a3 | shadeform/excesssupply/8x H200 | $32.00/h | 77 | ~$36.14 | done | 0.07 |
| 2026-11-22 19:30 | cooldownprobe1 a1 | udgam-reasoning-core-cooldownprobe1-a1 | shadeform/scaleway/H100 | $3.30/h | 81 | ~$4.32 | done | 0.05 |
| 2026-11-22 19:54 | ratecompare1 a1 | udgam-reasoning-core-ratecompare1-a1 | shadeform/scaleway/H100 | $3.30/h | 79 | ~$4.20 | done | 0.02 |
| 2026-11-22 19:54 | ratecompare1-half a1 | udgam-reasoning-core-ratecompare1-half-a1 | shadeform/scaleway/H100 | $3.30/h | 82 | ~$4.36 | done | 0.03 |
| 2026-11-22 16:39 | main-trunk a1 | udgam-reasoning-core-main-trunk-a1 | shadeform/excesssupply/8x H200 | $32.00/h | 842 | ~$444.23 | done | 0.35 |
| 2026-11-23 06:51 | cooldownprobe2 a1 | udgam-reasoning-core-cooldownprobe2-a1 | shadeform/scaleway/H100 | $3.30/h | 81 | ~$4.27 | done | 0.02 |
| 2026-11-23 09:58 | main-branch-a a1 | udgam-reasoning-core-main-branch-a-a1 | shadeform/excesssupply/8x H200 | $32.00/h | 214 | ~$105.63 | done | 0.15 |
| 2026-11-23 17:11 | aldereval1-pf a1 | udgam-reasoning-core-aldereval1-pf-a1 | shadeform/massedcompute/H100 | $2.73/h | 17 | ~$0.64 | done | 0.03 |
| 2026-11-23 17:28 | aldereval1 a1 | udgam-reasoning-core-aldereval1-a1 | shadeform/massedcompute/H100 | $2.73/h | 134 | ~$5.96 | done | 0.01 |
| 2026-11-26 12:49 | sftdata1-pf a1 | udgam-reasoning-core-sftdata1-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.51/h | 11 | ~$0.07 | done | 0.00 |
| 2026-11-26 13:01 | sftdata1 a1 | udgam-reasoning-core-sftdata1-a1 | shadeform/massedcompute/RTX A6000 | $0.51/h | 15 | ~$0.10 | lost | 0.10 |
| 2026-11-26 13:25 | sftdata1-pf a2 | udgam-reasoning-core-sftdata1-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 5 | ~$0.02 | lost | 0.02 |
| 2026-11-26 15:24 | sftdata1-pf a3 | udgam-reasoning-core-sftdata1-pf-a3 | shadeform/massedcompute/RTX A6000 | $0.57/h | 8 | ~$0.05 | done | 0.01 |
| 2026-11-26 15:33 | sftdata1 a2 | udgam-reasoning-core-sftdata1-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 22 | ~$0.18 | job_failed | 0.18 |
| 2026-11-26 17:09 | sftdata1-pf a4 | udgam-reasoning-core-sftdata1-pf-a4 | shadeform/massedcompute/RTX A6000 | $0.57/h | 8 | ~$0.05 | done | 0.01 |
| 2026-11-26 17:17 | sftdata1 a3 | udgam-reasoning-core-sftdata1-a3 | shadeform/massedcompute/RTX A6000 | $0.57/h | 25 | ~$0.21 | done | 0.00 |
| 2026-11-26 18:15 | sft1-pf a1 | udgam-reasoning-core-sft1-pf-a1 | shadeform/scaleway/H100 | $3.30/h | 25 | ~$1.25 | done | 0.06 |
| 2026-11-26 18:41 | sft1 a1 | udgam-reasoning-core-sft1-a1 | shadeform/scaleway/H100 | $3.30/h | 83 | ~$4.44 | done | 0.04 |
| 2026-11-27 04:49 | lcdata1-pf a1 | udgam-reasoning-core-lcdata1-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 5 | ~$0.03 | job_failed | 0.03 |
| 2026-11-27 04:55 | lcdata1-pf a2 | udgam-reasoning-core-lcdata1-pf-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 6 | ~$0.03 | done | 0.00 |
| 2026-11-27 05:11 | sftdata2-pf a1 | udgam-reasoning-core-sftdata2-pf-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 5 | ~$0.02 | done | 0.00 |
| 2026-11-27 05:09 | lc1-pf a1 | udgam-reasoning-core-lc1-pf-a1 | shadeform/excesssupply/8x H100 | $24.00/h | 3 | ~$0.00 | no_start | 0.00 |
| 2026-11-27 05:20 | sftdata2 a1 | udgam-reasoning-core-sftdata2-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 6 | ~$0.03 | done | 0.00 |
| 2026-11-27 05:21 | lc1-pf a2 | udgam-reasoning-core-lc1-pf-a2 | shadeform/excesssupply/8x H100 | $24.00/h | 27 | ~$7.69 | done | 0.27 |
| 2026-11-27 05:02 | lcdata1 a1 | udgam-reasoning-core-lcdata1-a1 | shadeform/massedcompute/RTX A6000 | $0.57/h | 108 | ~$1.00 | lost | 1.00 |
| 2026-11-27 06:51 | lcdata1-pf a3 | udgam-reasoning-core-lcdata1-pf-a3 | shadeform/massedcompute/RTX A6000 | $0.57/h | 7 | ~$0.04 | done | 0.00 |
| 2026-11-27 06:58 | lcdata1 a2 | udgam-reasoning-core-lcdata1-a2 | shadeform/massedcompute/RTX A6000 | $0.57/h | 50 | ~$0.45 | done | 0.01 |
| 2026-11-27 08:01 | lc1 a1 | udgam-reasoning-core-lc1-a1 | shadeform/excesssupply/8x H100 | $24.00/h | 14 | ~$2.14 | job_failed | 2.14 |
| 2026-11-27 08:44 | lc1 a2 | udgam-reasoning-core-lc1-a2 | shadeform/excesssupply/8x H200 | $34.80/h | 36 | ~$14.67 | job_failed | 14.67 |
| 2026-11-27 09:36 | lc1 a3 | udgam-reasoning-core-lc1-a3 | shadeform/excesssupply/8x H200 | $34.80/h | 101 | ~$52.99 | done | 0.56 |
| 2026-11-27 11:29 | sft2-pf a1 | udgam-reasoning-core-sft2-pf-a1 | shadeform/excesssupply/8x H200 | $34.80/h | 18 | ~$5.71 | done | 0.61 |
| 2026-11-27 11:50 | sft2 a1 | udgam-reasoning-core-sft2-a1 | shadeform/excesssupply/8x H200 | $34.80/h | 61 | ~$29.42 | deadline | 29.42 |
| 2026-11-27 13:02 | rl1-pf a1 | udgam-reasoning-core-rl1-pf-a1 | shadeform/massedcompute/H100 | $3.13/h | 13 | ~$0.51 | done | 0.05 |
| 2026-11-27 13:15 | rl1 a1 | udgam-reasoning-core-rl1-a1 | shadeform/massedcompute/H100 | $3.13/h | 483 | ~$25.04 | done | 0.05 |
| 2026-11-28 05:41 | dpo1-pf a1 | udgam-reasoning-core-dpo1-pf-a1 | shadeform/massedcompute/H100 | $3.13/h | 15 | ~$0.66 | done | 0.00 |
| 2026-11-28 05:58 | dpo1-pf a2 | udgam-reasoning-core-dpo1-pf-a2 | shadeform/massedcompute/H100 | $3.13/h | 12 | ~$0.47 | done | 0.05 |
| 2026-11-28 06:10 | dpo1 a1 | udgam-reasoning-core-dpo1-a1 | shadeform/massedcompute/H100 | $3.13/h | 39 | ~$1.88 | done | 0.02 |
| 2026-11-28 07:07 | dpo2-pf a1 | udgam-reasoning-core-dpo2-pf-a1 | shadeform/massedcompute/H100 | $3.13/h | 18 | ~$0.81 | done | 0.03 |
| 2026-11-28 07:25 | dpo2 a1 | udgam-reasoning-core-dpo2-a1 | shadeform/massedcompute/H100 | $3.13/h | 33 | ~$1.57 | done | 0.03 |
| 2026-11-28 08:24 | aldereval3-pf a1 | udgam-reasoning-core-aldereval3-pf-a1 | shadeform/massedcompute/H100 | $3.13/h | 12 | ~$0.49 | done | 0.02 |
| 2026-11-28 08:37 | aldereval3 a1 | udgam-reasoning-core-aldereval3-a1 | shadeform/massedcompute/H100 | $3.13/h | 23 | ~$1.08 | done | 0.00 |
