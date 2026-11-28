# The ladder (thread 12; plan agreed with the founder in Lessons 20-21, 13 Nov 2026)

Every choice in the $1,000 run is tried small first. Cheapest first, a pass mark written before each run.
Costs below are [ESTIMATE] from work = 6 x parameters x tokens at about $2.60 a card-hour.

## Rungs
| Stage | Size | Unit cost | Count | Total | Approval |
|---|---|---|---|---|---|
| Step 0, preparation | none | mostly $0; about $12 rented | - | ~$12 | founder go 13 Nov |
| Rung 1, mechanics | about 65M (G1 proxy shape: Gemma-4 layout, 16 layers x 512) on about 1.5B tokens | ~$1-1.5 planned; **$2.70-3.87 measured 14 Nov** (`jobs/rc-b1/CONFIG.md`, fourth measurement) | ~25 | ~$30 planned; **~$70-100 at the measured cost, under review** | founder go 13 Nov; each run under the $5 standing limit |
| Rung 2, behaviour | about 300M on about 3B tokens | ~$9 | ~14 | ~$125 | each batch needs the founder's go |
| Rung 3, dress rehearsal | about 1B, a short stretch of the real pipeline | ~$40 | 1-2 | ~$40-80 | founder's go |
| Main run | to be frozen | $1,000 | 1 | $1,000 | founder's typed go on the exact setup (Gate 0 first) |

**Cost correction, 13 Nov:** the $1-1.5 per rung-1 run above assumed the 44% of a card's peak that we measured on
large runs. A 65M model uses about a fifth of a card, so one arm alone on an A40 is about 5 hours and about $3.3
[ESTIMATE by the B1 helper from G1's measured rates]. Rung-1 arms will therefore share a card (several at once); the
B1 preflight measures the real cost per arm.

**Measured, 13 Nov evening (rc-b1 preflight, RTX A6000 48 GB at $0.57/h) [MEASURED]:** one 65M control arm alone
trains at 93K / 108K / 112K tokens a second at device batch 8 / 16 / 32; a 65K-vocabulary arm alone at 96K (batch 32);
two arms sharing the card at batch 16 run at 107K and 87K together (gain 1.95). Cost per arm: full budget (1.5B tokens)
about $2.1 alone, about $1.2 in a pair; half budget (0.75B) about $1.1 alone, about $0.6 in a pair; a preflight adds
about $0.4 per launch. Three to five arms on one card: not yet measured. Plan put to the CEO thread: rung 1 at half
budget (about 11.6 tokens per parameter), arms sharing a card, so rung 1 stays inside the approved $40.

**Corrected and decided, 14 Nov:** the pair gain above was a timing error (the two arms never overlapped); sharing a card gives no gain, so every arm runs alone. Measured full-budget arm (T0-s1): 289 machine minutes, about $2.70, plus about $0.21 per preflight [MEASURED]. CEO decision 14 Nov (option A, registry/decisions.md; founder can undo): B1 runs at full budget as frozen (about $20-21 in all); the rest of rung 1 runs at half budget on a list of about 10 tests, written down with the lead researcher's check before B1 is read; everything inside the ~$40; a promising half-budget test can be re-run at full budget later with its own small ask.

## Step 0 checklist
| # | Item | Needs | State |
|---|---|---|---|
| S0.1 | Project folder, plan, pass-mark file, data ledger, spend log | - | done 13 Nov |
| S0.2 | Data ledger filled: every source checked for who wrote it and its licence | web checks | first pass done 13 Nov; a few CHECK rows left (SYNTH, MiniCPM4, tasksource, FLAN) |
| S0.3 | Measuring tapes v0: program-written probes with scripts that mark them, negative marking, plus neutral held-out text for bits per byte | code | probes done 13 Nov (`tapes/`, 10 probes, self-check passes); held-out text waits for S0.5; no multi-step tool or ask items yet |
| S0.4 | Practice-data programs v0 (reasoning, reading with quotes, unanswerable, made-up tools, state over turns) | code; open generators reasoning-gym (Apache-2.0) and Reasoning Core (MIT) | programs done (9 families, 450K rows pass the gold check); wording pools: first run rejected on meaning, second pipeline (meaning fields, judge at 95.3% on 149 known cases) preflight PASS, full run pending a machine |
| S0.5 | Diet v0 sample, about 2B tokens, built on a rented machine by the lab's pool builder (`udgam/build_mix.py`) under this project's data rule | S0.2 | built 13 Nov: 1.82B tokens, `udgamlabs/rc-diet-v0` (`data/DIET_V0.md`); our practice rows still to add |
| S0.6 | Tokenizer candidates: the lab's 32K one (control), our own 65K with separate digits, our own 65K superword | S0.5 sample | done 13 Nov (`tok/results/RC-TOK0.md`): superword packs 19% more web text per piece than ordinary 65K, 27% more worked-answer text; all three load in the trainer |
| S0.7 | Trainer: the lab's nanochat fork. Already has bags, loops, Muon and the Hyperball variant, averaging, a data switch, 8-bit, and a long-text test. To add: marking on the answer only, a growing window, bags that shrink, extra links, the look-ahead step | code | not started |
| S0.8 | Rivals on our tapes: nanochat d32 and HRM-Text 1B, with speed and memory | cheap GPU, ~$1-2 each | not started |
| S0.9 | Machine dry runs: H100 and RTX PRO 6000, 16-bit and 8-bit, real model shape; a 4-bit arm on a Blackwell card if the trainer can do it (HQ note 13 Nov: Inkling 2 Small was trained end to end in 4-bit; its own card puts the 8-bit checkpoint 1-2 points ahead of the 4-bit one [EXTERNAL, card fetched 13 Nov], and B200 rental was $5.43-9.50 a card-hour on 13 Nov; lead researcher 14 Nov, from Thinking Machines' 4-bit training post [EXTERNAL, not checked by 12]: not for B1 and no proxy now; if a later rung rents B200/GB300 and uses MoE, (a) keep trainer numerics matched to the sampler from the start if RL rollouts are sampled in FP8/FP4, or correct for the off-policy gap, (b) use stochastic rounding when re-quantizing in the backward pass so gradients stay unbiased, (c) keep the last ~1/6 of layers at higher precision; lead researcher 14 Nov, later note: before main-run hardware is chosen, a speed-only proxy of at most $5 on one B200 or B300 running the frozen main-run shape in BF16, MXFP8 and NVFP4 (TE recipe: stochastic rounding, last ~1/6 of layers in higher precision); PASS = NVFP4 tokens per dollar >= 1.4x measured H100 BF16 at the same shape; quality cost stays [EXTERNAL] until a rung-size check; $0 prep = TE in the env pack, a Muon smoke test, B-card prices from `--pools`; skip if the main shape stays under ~1B; B1 comes first) | ~$1-3 each | not started |
| S0.10 | Knowledge pack v0 built and weighed (trimmed Wikipedia first) | disk: the Mac is under its 60 GB floor, so a rented processor machine | not started |

## Order (forced by what cannot be changed later)
tapes -> tokenizer -> stride and schedule -> diet (rung 2) -> shape: links, loops, tables -> bags, window, doses, stretch.

## Rules for every run
1. Question, arms, measure and pass mark are in `PREREG.md` before the run. Amendments are dated and never follow a result.
2. The baseline runs three times first. A change counts only if it wins by more than twice the spread of those three.
3. Equal compute: every arm gets the same operations (the trainer's own count), and real seconds are reported too.
4. Decided on abilities with negative marking. Bits per byte is recorded and breaks ties only.
5. A gain must show at rung 1 and hold at rung 2. Winners are tested together before they are trusted together.
6. When a change wins by little and costs tool support or speed, the simpler design is kept.
7. At most about three parts that are new to us go into the main run.
8. Every run is logged with setup, cost and result, failures included. Weights of gate models are kept (paid-run rule 11).
9. Launch through `ops/launchkit` (Shadeform first, Runpod fallback), preflight first, nothing heavy on the Mac.

## What the ladder cannot say
Effects that appear only at full size or late in a long run. The main run therefore has its own check a quarter of
the way in, against the rehearsal's forecast.
