# Tokenizers for the data arms (T0, T1, T2, GPT-2; and the planned B2 tokenizer)

Written 19 Nov 2026 by the data-builder helper for the tokenizer screen (65K superword against GPT-2 at equal
GPU-seconds on a ~150M model). Facts read today from the private dataset `udgamlabs/rc-diet-v0` (revision
21aaa191...), the rc-tok0 job (`jobs/rc-tok0/`, `tok/results/RC-TOK0.md`) and the trainer's loader
(`trainer/nanochat/tokenizer.py`, `udgam_tokenizer.py`; read only).

## Where each one lives
| Name | Vocabulary | File (in `udgamlabs/rc-diet-v0`, private) | sha256 | Trained on |
|---|---|---|---|---|
| GPT-2 | 50,257 | `openai-community/gpt2@607a30d7` `tokenizer.json` (cached by build_v2 in `data/_cache/gpt2-607a30d7/`); the trainer uses tiktoken `gpt2` | ids identical to tiktoken on 2,808/2,808 panel docs [MEASURED 18 Nov] | OpenAI WebText (2019) |
| T0 (the lab's 32K) | 32,768 | `tokenizers/T0-tokenizer_v1/trainer/tokenizer.json`; source `artifacts/tokenizer_v1/tokenizer.json` (sha256 d4fc5d5f9ea8b0c6...) | trainer copy fcae4de1450a5074078f3bdb623987d00a76d5d8d45c45198ddc94afcda21f29 | the lab's Udgam-3 mix: 9 buckets x 60M characters (web_hq, finephrase, math, code, specialized, synth, task_chat, task_tool, wiki) = 540M characters (`artifacts/tokenizer_v1/training_corpus_summary.json`) |
| T1 (ours, ordinary BPE) | 65,536 | `tokenizers/T1-bpe-65536/tokenizer.json`; trainer copy in `.../trainer/` | e412216298106401bd4c16e310abdad5b2d4d4999ffe6a6e570e5199ca3dcca6; trainer ee3bcb2adb276a6c060dc72e9151a46a1fbfe7aac6766e7d409b496ebe3dfdd1 | rc-tok0 (13 Nov, 18.2 min on the rented box): a 2.99 GB, 1.50M-document sample of diet v0 (seed 20261113) |
| **T2 (ours, superword, t=56K)** | 65,536 | `tokenizers/T2-superword-65536-t56k/tokenizer.json`; trainer copy in `.../trainer/` | 8ad71e916a9138ba108e493df634a7d836c6fda34e5641910a7e555924f9532e; trainer 2707803c2a78ba6e7138d6f1652a59dfa81fe65d0555ffe5491e461ce6918309 | the same 2.99 GB sample (stage 1, ordinary BPE to 56,000 pieces), then superword merges on a 1.2 GB part of it (our `tok/superword.py`, SuperBPE stage 2, <= 4 words per piece, digits always single) |
Also in the repo: T2 at t=52K and t=60K (`tokenizers/T2-superword-65536-t52k/`, `-t60k/`; no trainer copies),
`tokenizers/summary.json` (rc-tok0 success: true, 0 reasons) and `measures.*`.

**T2's known weakness: what it was fitted on.** The diet v0 sample's sources by bytes: worked answers 26.1%
(OpenMathReasoning 8.1, OpenThoughts3 7.6, OpenScience 6.3, SYNTHETIC-2 2.4, OpenR1 1.2, APPS 0.5), Reasoning Core
procedural rows 15.4%, FinePhrase 14.1%, web 34.3% (DCLM-Edu 15.0, FineWeb-Edu 15.1, FinePDFs-Edu 3.9), FineWiki 3.6%,
Stack-Edu 6.9% [`sample_meta.json`]. B2 is ~62% web + PDFs, so T2's merges favour question/answer and worked-maths
text more than B2's distribution would. It still packs 24% more FineWeb-Edu text per token than GPT-2 (5.99 vs 4.82
characters per token on the panel), 57% more on worked maths, 28% more on code (`plan_v2/tok_panel_chars_per_token.json`).

## How the trainer loads each (read in `trainer/nanochat/tokenizer.py` `get_tokenizer()`)
- `NANOCHAT_TOKENIZER=gpt2` (set by `base_train --tokenizer gpt2`): tiktoken GPT-2, BOS = `<|endoftext|>` (50256).
- `NANOCHAT_TOKENIZER_DIR=<dir>` with a `tokenizer.json`: `UdgamTokenizer` (HF `tokenizers`). BOS = `<bos>`, else
  `<|bos|>`; EOS = `<eos>`, else `<|end|>`. The `trainer/` copies rename `<|bos|>` -> `<bos>` (id 0) and `<|r15|>`
  -> `<eos>` (id 25) and carry `token_bytes.npy/.pt` for bits per byte (rc-tok0: without them bits per byte is
  mis-measured by ~22% for byte-level vocabularies). Point the trainer at the `trainer/` folder.

## Building the arms with another tokenizer (one flag)
`build_v2.py build --tokenizer PATH/tokenizer.json` (default `gpt2`). With a non-GPT-2 tokenizer the render switches
to `format_v0` (FORMAT v0 markers, single ids in T1/T2) unless `--render plain` is given; quotas are then counted in
that tokenizer's tokens. Checked today: T2's `tokenizer.json` resolves through the flag, vocabulary 65,536,
`<|user|>` = id 2, 5.987 characters per token on the panel's web_fineweb_edu (400 docs), equal to the recorded value.
For an equal-tokens screen the arm sizes must be stated per tokenizer (2B T2 tokens hold ~24% more web text than
2B GPT-2 tokens).

## T2b2: a fresh 65K superword tokenizer trained on a B2 sample (19 Nov 2026) [MEASURED]
- **Where:** private dataset `udgamlabs/rc-screen-v2`, folder `tokenizers/B2-2026-11-19/` (upload commit ddaca42a;
  37 files verified by size): `T2-superword-65536-t56k/` (**T2b2**, the one to screen), its `trainer/` copy (renamed
  `<bos>`/`<eos>`, `token_bytes.npy/.pt`), `T1-bpe-65536/` (T1b2, ordinary BPE on the same sample), T2b2 at t=52K and
  t=60K, `summary.json` (rc-tok0 checks: success, 0 reasons), `measures.*`, `panel_chars_per_token.json`.
- **sha256:** T2b2 `tokenizer.json` f737745b22d1cbffb94d4524c5368bee9ec28476bcf2d21ba322f552c9480df0; trainer copy
  312fbc691e12a0b8ee150d1056c56e895a6f4c800ccb17592243567b8982b70d. T1b2 2c0ec187d6f827b24a9bb9cda195f4d41596afc24a74e9c6105f815ccf3cb8b5
  (trainer e56642e3356b3bc865946800ac746abf6d99afcca1767d6b1a71f6f9cd391633). t52k bca35ce895e4cfb1...,
  t60k 3581ee57431b205e....
- **How:** rc-tok0's recipe and code unchanged (`jobs/rc-tok0/run_tok.py --corpus-local`, seed 20261113, 65,536 pieces,
  stage 1 on the 3 GB sample, superword stage 2 at t=56,000 on 1.2 GB, <= 4 words per piece, digits single, the 26
  FORMAT pieces reserved), on one Colab CPU high-RAM VM (8 CPUs, 50 GB): 41.9 min for the tokenizers.
- **Sample:** a B2 build of 792.66M GPT-2 tokens (`build_v2.py --arm B2 --tokens 8e8 --render format_v0`, all panel
  and eval exclusions; stages 50.4 / 32.2 / 17.4%), drawn to 2.99 GB, 680,560 documents. Every B2 source except our
  private practice rows (0.7% of B2; left out so no Hugging Face token went to the VM). Built with the bundle's code
  of 19 Nov 17:00 IST, before the OpenCodeReasoning licence filter (that filter removes ~0.005% of the text).
- **Held-out text for its checks:** the panel (web = FineWeb-Edu + DCLM panel files, code = Stack-Edu, worked =
  OpenMathReasoning).
- **Characters per token on the panel** (first 400 documents per file, the method of
  `plan_v2/tok_panel_chars_per_token.json`; GPT-2, T1 and T2 reproduce that file's values exactly):

| Panel file | GPT-2 | T1 (diet v0) | T2 (diet v0) | T1b2 | **T2b2** | T2b2 vs T2 | T2b2 vs GPT-2 |
|---|---|---|---|---|---|---|---|
| books_gutenberg | 3.763 | 4.035 | 4.665 | 4.061 | **4.839** | +3.7% | +28.6% |
| code_stackv2_edu | 3.207 | 3.778 | 4.102 | 3.774 | **4.145** | +1.0% | +29.2% |
| dialogue_oasst2 | 4.281 | 4.667 | 5.617 | 4.674 | **5.813** | +3.5% | +35.8% |
| math_finemath4 | 3.318 | 3.394 | 3.861 | 3.421 | **3.93** | +1.8% | +18.4% |
| math_worked_omr | 2.381 | 2.795 | 3.744 | 2.774 | **3.411** | -8.9% | +43.3% |
| pdf_finepdfs_edu | 4.309 | 4.409 | 5.048 | 4.425 | **5.209** | +3.2% | +20.9% |
| science_arxiv | 3.112 | 3.436 | 3.807 | 3.413 | **3.783** | -0.6% | +21.6% |
| science_libretexts | 4.159 | 4.239 | 4.923 | 4.231 | **5.022** | +2.0% | +20.8% |
| tool_glaive | 2.447 | 4.143 | 4.675 | 4.164 | **5.061** | +8.3% | +106.8% |
| tool_toucan_qwen3 | 3.164 | 3.562 | 3.882 | 3.597 | **4.096** | +5.5% | +29.5% |
| web_dclm | 4.36 | 4.564 | 5.43 | 4.582 | **5.636** | +3.8% | +29.3% |
| web_fineweb_edu | 4.822 | 4.999 | 5.987 | 4.993 | **6.145** | +2.6% | +27.4% |

Reading: T2b2 packs more than T2 on everything B2 holds a lot of (web +2.6 to +3.8%, PDFs +3.2%, tools +5.5 to
+8.3%, dialogue +3.5%) and less on worked maths (-8.9%): B2 has far fewer worked answers than diet v0 (T2's sample
was 26% worked answers). Against GPT-2: +27% on FineWeb-Edu, +29% on DCLM, +43% on worked maths, +29% on code.

## Where the B2 tokenizer could run (kept for the record; the Colab route was used)
| Route | Fits? | Status |
|---|---|---|
| Mac through `tools/local_job.py` | The cap is half the free memory at start (~5 GB at 41% free of 24 GB). rc-tok0 sized stage 1 on 3 GB at ~10-15 GB and stage 2 on 1.2 GB at ~20 GB [ESTIMATE in its CONFIG]. A reduced run (~0.6 GB sample, 0.3 GB stage 2) might fit but trains on 5x less text than T2, a poor match for the screen | Blocked today: another thread's local job holds the one-job lock (an asset collection, `--max_items 99999`), and the Mac guard refused compute at 34% free memory |
| Colab (CPU high-RAM) | Yes (51 GB high-RAM CPU) | Blocked: `colab usage` asks for a Google sign-in (OAuth link), a founder-only step; no session started, no units used |
| Rented box through the kit (as rc-tok0) | Yes (rc-tok0: 18.2 min of work, ~$0.23) | Paid: on hold with all paid work |
