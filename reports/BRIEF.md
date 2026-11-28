# The $1,000 reasoning core: product brief (thread 12, started 13 Nov 2026)

> **Founder update (2026-11-28):** This brief records Alder v1.0. For future R&D and Alder v2+, artificial data/generator
> bans are lifted, and decline/abstention tuning must stay calibrated so the model never over-refuses ordinary helpful
> or creative prompts.

This file is the definition of what we are building. It changes only when the founder says so. Facts and research
are in `DOSSIER.md` and `RESEARCH-v2.md`; lessons are on the private page https://claude.ai/artifact/X7nW9itt3BL4F7ujDfG3y1.

## Goal (founder, 13 Nov 2026)
The most powerful and most useful model that $1,000 of compute can train from scratch, using every worthwhile
compute multiplier. Not benchmark wins. "I do not even care if we win the benchmarks or not."

## Shape (founder, 13 Nov 2026)
A reasoning core. It reasons, reads what it is given, follows instructions, calls tools, writes and runs basic
code, and gets its facts from the document, a search or a lookup store. World knowledge from memory will be low,
and that is accepted.

## Character and reliability (founder, 13 Nov 2026)
"We can try to solve some of the biggest problems that we see with big models like hallucinations, or confidently
saying the wrong things... Having a good personality, understanding maybe user intent, or having some quality that
even the frontier models lack sometimes."

Commitments, confirmed by the founder on 13 Nov 2026 after Lesson 18 ("Yes, next lesson" to "Do the six
commitments stand as the model's character?"). How each is trained and measured is still [EXPLORATION]:
| # | Commitment | How it is trained | How it is measured |
|---|---|---|---|
| 1 | Works from evidence: answers from the document or tool result and points to where | reading tasks whose supporting sentence is known; the model quotes it | a script checks every quote exists in the source |
| 2 | Says "I cannot tell" or "I am not sure" instead of guessing | questions made unanswerable by a program (supporting sentence deleted, a needed number removed); scoring that punishes a wrong answer more than no answer | share of unanswerable questions refused; rate of confident wrong answers |
| 3 | Checks its own work before answering | runs its code; a checker trained on its own past attempts | accuracy with and without the check |
| 4 | Asks when the request is unclear | requests with a needed detail removed by a program; the target is a clarifying question | share of unclear requests that get a question back |
| 5 | Holds its ground when the user is wrong, changes its mind when shown evidence | problems where the user pushes a wrong answer, and ones where the user supplies a real correction | how often it flips under wrong pushback, and under right correction |
| 6 | Plain, brief, kind voice | a small set of written conversations in one voice | blind side-by-side trials |

Notes:
- Most of this data can be made by programs with answers checked by scripts, so it costs little compute and no
  teacher. Any written conversations must come from DeepSeek, Qwen or people, never from Claude, OpenAI or Gemma
  models (data rule).
- Our own evidence that this matters: Lilavati answered every question with a number, scored 0% on unanswerable
  ones and 15-21% on problems with distracting numbers [MEASURED, models/09].
- Honest limit: understanding intent and a rich personality depend on general language ability, which grows with
  size. Expect solid results on 1 to 3 and 5, partial on 4 and 6.

## Search and tools (founder, 13 Nov 2026)
"Can we make the model in such a way that it can use like Google search or a search tool and find the thing that
user is asking and answer them. I think having a good reasoning core and access to tools like this can make it a
very valuable model."

Design [EXPLORATION]:
- The model does not contain a search engine. It writes a search request in a fixed format, the app runs it, the
  results are placed in the model's window, and it reads them and answers with the source.
- Five skills to train: deciding when to search; writing the query; reading messy results with irrelevant ones
  mixed in; searching again when the first try fails; saying "not found".
- Results are quoted material, never instructions. Train with pages that contain planted instructions, where the
  right behaviour is to ignore them.
- Window: search results need room. Plan for 4,096 to 8,192 tokens.
- Tools are described in the prompt in one general format, and training uses thousands of made-up tools, so a new
  tool needs no retraining. Our own evidence: on Udgam-384M, 5,500 rows with 5,465 distinct tool sets took the
  tool-call score from 53 to 60 and correct refusals from 49 to 70 [MEASURED, 2026-10-08 fix round].
- For a demo without paid search: Wikipedia's free search, or an offline Wikipedia index on the device.

## The knowledge pack (founder, 13 Nov 2026)
"Can we make the model more intelligent by having an external knowledge base for the model that it can look up ...
while training itself we integrate it such that the model is small and ... it is shipped with a 12 or 20 GB file
that has a lot more details ... and for even more rarer stuff it can go to the internet."

Design [EXPLORATION]:
- Three tiers of knowledge: what the model holds itself (little), a knowledge pack on the device (first stop), the
  internet (last stop, for recent or rare things).
- The pack is readable text plus a search index: open-licence sources such as Wikipedia, open textbooks, a
  dictionary, programming documentation. Size check, 13 Nov 2026: English Wikipedia is 5.29 billion words; all
  articles compressed with markup are 26.80 GB without media [EXTERNAL, Wikipedia:Size of Wikipedia, fetched];
  the offline file with pictures is 119 GB and without pictures 43-49 GB [EXTERNAL, search snippets]. Plain text
  compressed plus a keyword index was my estimate at 11-14 GB; a real build by the open project commonplace is
  19.2 GB for 6.77M articles including about 3 GB of dense search codes, and 3.54 GB for its trimmed version
  (openings of the 2M most-viewed articles, full text of the top 200K) [EXTERNAL, its DATASETS.md, fetched 13 Nov].
  So full Wikipedia fills a 20 GB pack by itself. Full Wikipedia is about 7B tokens.
- Search inside the pack is plain keyword search to start with: no second model, milliseconds on a laptop.
- "Integrated in training" means three things: (1) the pack exists before training and training episodes are
  built from it, so the model knows its style and how to query it; (2) open-book training: a large share of
  questions arrive with passages from the pack, some of them irrelevant, and the answer must quote its source;
  (3) the same question without passages has "look it up" as the right first move. The model is taught to consult,
  not to memorise.
- Outside evidence that this works: DeepMind's RETRO matched GPT-3 on a text benchmark with 25 times fewer
  parameters by retrieving from a 2-trillion-token store [EXTERNAL, arXiv 2112.04426 abstract, checked 13 Nov].
  Reading several retrieved passages set records on two trivia benchmarks in 2020 and improved as more passages
  were given [EXTERNAL, arXiv 2007.01282 abstract].
- Why it matters most for us: broad knowledge was the one thing $1,000 cannot buy (about 2 bits per dial). The
  pack turns it into a file. It also gives sources to quote, and a clean reason to say "I cannot find it".
- Tiers for devices: model alone (uses the internet), a small pack of 1 to 2 GB for phones, the full pack for
  laptops.
- Risks: a wrong passage misleads a small model (train with irrelevant passages and refusals); the pack goes out
  of date (internet tier); results are a system score, so report the model alone and the model with the pack.
- Cost: building the pack and its index is processor work, not GPU work, so it sits outside the $1,000.

Prior work, checked 13 Nov 2026 from paper abstracts [EXTERNAL]:
| Work | What it did | Gap for us |
|---|---|---|
| RAG as commonly used | paste retrieved passages into a normally trained model at answer time | the model was never taught to rely on them |
| RAFT (2024, arXiv 2403.10131) | fine-tune with passages, some irrelevant; answer by quoting the right one | a late stage on a big pretrained model |
| Self-RAG (2023, arXiv 2310.11511) | one model learns when to retrieve and to judge what it retrieved, with special tokens; 7B and 13B | large models, fine-tuned |
| Pleias-RAG (2025, arXiv 2504.18225) | 350M and 1.2B models trained to answer from sources with literal quotes; competitive with 7-8B models on two retrieval benchmarks | closest product; not built as a strong reasoner, no shipped pack |
| Atlas (2022, arXiv 2208.03299) | retrieval built into pre-training; beat a 540B model on a fact benchmark with 50x fewer parameters | 2022 design, not a general assistant |
| RETRO (2021, arXiv 2112.04426) | from scratch with retrieval from 2 trillion tokens; matched GPT-3 on a text benchmark with 25x fewer parameters | very large store, lab scale |
| LMLM (2025, arXiv 2505.15962) | facts moved to an external database during pre-training; fact tokens are left out of the marking, so the model learns to look up instead of memorise | closest to the founder's idea; its database was built with an OpenAI model per a later paper |
| LaCy (2026, arXiv 2602.12005) | which tokens a small model should learn and which it should hand off with a call token; loss alone is not enough, grammar signals help | small-model study |
| KARLA (2026, arXiv 2606.26807) | special tokens trigger a knowledge-base query during writing; facts change by editing the base | method paper |
Not found: a from-scratch reasoning model with the lookup habit trained in from the first step, shipped with an
offline pack, with an internet tier and tools, at this budget.
Closest product found 13 Nov: commonplace (github.com/0xPD33/commonplace), an Android assistant that answers from
offline packs with citations. It uses an off-the-shelf Gemma 4, not a model trained to rely on the pack.

Pack contents (founder, 13 Nov 2026: "will Wikipedia be useful ... for scientific reasoning or coding?
Biochemistry ... I want the model to be quite good there also") [EXPLORATION; sizes EXTERNAL from commonplace's
finished packs, dense codes included; helper notes in research4/P1-science-pack.md and P2-code-pack.md]:
| Shelf | Size | Licence note |
|---|---|---|
| Wikipedia, trimmed (full text optional as a second file, 19.2 GB) | 3.5 GB | CC BY-SA 4.0 |
| Open textbooks: 2,633 Pressbooks and LibreTexts books with open licences (via Common Pile) | 0.5 GB | per book, NC ones excluded |
| OpenStax, 53 books, 2024-01-29 snapshot | 8 MB | CC BY 4.0 at that snapshot; most current editions moved to CC BY-NC-SA in Mar-Apr 2026 |
| Wikibooks, Wikiversity | 0.6 GB | CC BY-SA |
| Wikidata facts (items with an English Wikipedia page, 230 properties; 42.5M facts) | 3.2 GB | CC0 |
| arXiv titles and abstracts, 3.18M | 3.3 GB | CC0 metadata; full text is out |
| Stack Exchange, 51 sites, filtered | 2.5 GB | CC BY-SA per post; official dump terms forbid LLM training: keep out of training, settle pack use before release |
| Programming documentation, 20 DevDocs sets | 49 MB | per set (PSF, MIT, Apache, BSD, CC BY, CC BY-SA, GPL for Git) |
| Wiktionary lemmas | 0.2 GB | CC BY-SA |
| Biochemistry: UniProt reviewed (576,073 entries), ChEBI, Rhea, Reactome, Gene Ontology, PDB annotations | not measured, guess 1-2 GB | CC BY 4.0 / CC0 [several from search snippets only] |
Leave out: KEGG (paid), DrugBank (NC), StatPearls (NC-ND), DLMF (no redistribution), Pro Git (NC), Oracle Java API
docs, arXiv and PubMed Central full text, PubMed abstracts and MedlinePlus (rights unclear or mixed).
Evidence [EXTERNAL, helper-read]: MIRAGE (arXiv 2402.13178) GPT-3.5 average 60.69 to 71.57 with retrieval;
textbooks the best corpus on MMLU-Med. DocPrompting (arXiv 2207.05987) CodeT5 +2.85 pass@1, 52% relative.
CloudAPIBench (arXiv 2407.09726) rare-API valid calls 38.58% to 47.94% with doc retrieval, common APIs hurt by
weak retrieval, gated retrieval +8.20%. No small-model science result from 2025-26 was found.
The pack gives reference, not skill: science and coding ability must come from the training diet.

Design additions from this [EXPLORATION]:
- Use the LMLM idea in the web-text part of training: where the next words are a fact (a name, a date, a number),
  the target is a lookup call, and the fact itself is not marked.
- Rule of thumb for what stays inside: common knowledge the model meets hundreds of times stays in the head; the
  long tail goes to the pack. This matches the finding that facts need many exposures to be stored.
- The pack holds two things: structured facts (Wikidata is CC0) for exact lookups, and text passages (Wikipedia,
  textbooks, programming documentation) for explanations.
- Built by programs from open sources, never with barred models.

## Long work: window and many turns (founder, 13 Nov 2026)
"Another way to make this model valuable would be to stretch the context window, and make it a good conversational
agent along with a reasoning agent ... multi-turn work, so that it can do longer work ... maybe we can stretch the
context window to 32K or 64K."

Design [EXPLORATION]:
- Train at 4,096 to 8,192 tokens, then stretch near the end of training, and test recall at every length before
  claiming one. Our own record: Gargi's 32K stretch cost about $8 and recalled a planted fact 100 / 100 / 97 / 30 /
  0% of the time at 8K / 16K / 20K / 24K / 32K, while four rivals held 100% to 32K [MEASURED, models/04]. So a
  stretch can be bought cheaply but the usable length has to be measured.
- Honest target: usable to 16K, aim for 32K. 64K is unlikely for a 1 to 2 billion-dial model on this budget.
- Cost on the device: the memory a model keeps per token of conversation grows with the window. For a 1.5B model
  at 32K it is several GB unless it is compressed, which conflicts with running in a browser [ESTIMATE].
- Two conflicts to settle in the lessons: loops multiply that memory and the time per token; and HRM-Text's
  "read the prompt both ways" trick needs special handling in multi-turn chat (its own card says so).
- A cheaper kind of long memory: the model keeps notes and searches its own earlier conversation with the same
  search tool it uses for the web. The window holds the current work; the notes hold the past.
- Training and measuring many turns: program-written tasks that carry state across turns (for example tracking a
  ledger over 20 turns) can be checked exactly, plus tool-use episodes of several steps.

## Easy to build on (founder, 13 Nov 2026)
"...will make the model very malleable so that it can be post trained or fine tuned easily."

Design [EXPLORATION]:
- Small enough to fine-tune on one consumer GPU or a laptop.
- Loads in the standard tools people already use (Transformers, LoRA adapters, llama.cpp, Ollama, MLX, the
  browser). Every unusual part of the design is weighed against this. HRM-Text's own card shows the cost: special
  prompt handling and new library versions.
- Released in stages: the base, the reasoning core, the chat-and-tools version, with the training code and the
  programs that write the behaviour data, so others can redo the last stage for their own tools and domain.
  **Superseded on timing (founder rule 16 Nov 2026, udgam/CLAUDE.md; decisions.md):** one grand launch per model
  family. The base, core and chat-and-tools versions and the code ship together at one launch at the end, not stage
  by stage. The rung 2 proposal records this.
- Licence-clean training data, so the weights can be Apache-2.0 and companies can fine-tune them. This settles the
  ClimbMix question (non-commercial licence) in favour of clean data, unless the founder says otherwise.
- Outside sign that a reasoning core adapts fast: Sapient reports that third parties took HRM-Text's coding
  scores from low single digits to 40-50 with about 1B tokens of code fine-tuning [EXTERNAL, its model card].

## Abilities and measures
See Lesson 4 on the page: steps, reading, instructions, tools, limits, speed on a laptop or in a browser, and
blind side-by-side trials against HRM-Text and nanochat d32.

## Rivals
HRM-Text 1B (Sapient, May 2026, about $1,472): strong reasoning, not usable as shipped, always answers.
nanochat d32 (Karpathy, about $800): usable chat, weak reasoning.

## Rules that bind
From scratch (no borrowed weights, no teacher logits). $1,000 for the final run, with the receipt; development
cost reported separately. No training choice made to move a test. Nothing public without the founder's yes. The
$1,000 run needs his go on the exact setup.
