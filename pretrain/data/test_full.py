"""Offline acceptance fixtures. No external credentials or source reads."""

import hashlib
import json
import time
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import tape_index
from assemble import assemble, check_dedup, margin_check, open_index, verify
from run_full import RustBPETokenizer, fits_deadline, loader_probe, upload, verify_build
from sources import (
    DOC_SCHEMA,
    BuildOptions,
    candidates,
    digest,
    practice_rows,
    quotas,
    read_lane,
    task_list,
    v,
)


class FullTests(TestCase):
    def test_dedup(self):
        db = open_index(":memory:")
        check_dedup(db)
        db.close()

    def test_collection_counts_unique_pieces_across_stages(self):
        from assemble import add, quota_violation

        source = "opencodereasoning"
        args = (source, source, 0, [], 16384, [30, 10])
        records = [
            ("www.example.test/a", ["one", "two"]),
            ("EXAMPLE.TEST/a#", ["blocked"]),
            ("", ["one", "three"]),
            ("", ["two", "four"]),
        ]

        def reader(task, path, indexes, options):
            rows = ({"url": url, "pieces": pieces} for url, pieces in records)

            def render(rec):
                for text in rec["pieces"]:
                    yield {
                        "text": text,
                        "n": 10,
                        "mask": [],
                        "question": 1,
                        "doc": digest(text),
                    }

            return rows, render, {"drops": Counter()}, path / "part.parquet"

        with TemporaryDirectory() as td, mock.patch("sources.lane_reader", reader):

            def collect(census):
                with mock.patch("sources.measured_supply", return_value=census):
                    file, _, stats = read_lane(args, Path(td), [], keep_spill=True)
                rows = pq.read_table(file).to_pylist()
                totals = Counter()
                db = open_index(":memory:")
                for row in rows:
                    if (
                        row["stage"] > 0
                        and add(db, row, str(row["record"]), 0) == "train"
                    ):
                        totals[row["stage"]] += row["n"]
                db.close()
                return rows, stats["collected"], totals

            old = collect({})
            self.assertIsNotNone(quota_violation(source, 1, 30, old[2][1]))
            new = collect({source: 40})
            self.assertEqual(new, collect({source: 40}))
            self.assertEqual(new[1], [30, 10])
            self.assertEqual(list(new[2].values()), new[1])
            self.assertEqual(
                [r["text"] for r in new[0]], ["one", "two", "three", "four"]
            )
            self.assertIsNone(quota_violation(source, 1, 30, new[2][1]))

    def test_caps_and_scale(self):
        for size in (27e9, 31e9, 40e9, 44e9):
            plan = quotas("B_moderate", size)
            pf = quotas("B_moderate", size, 0.01)
            self.assertEqual([f for f, _ in plan], [0.5, 0.32, 0.18])
            for i, (f, q) in enumerate(plan):
                self.assertAlmostEqual(sum(q.values()) / size, f * 1.08)
                self.assertEqual(pf[i][1], {s: n * 0.01 for s, n in q.items()})
            for src, n in (("apps", 7e6), ("code_contests", 40e6)):
                self.assertAlmostEqual(sum(q.get(src, 0) for _, q in plan), n)
            self.assertLess(sum(q.get("stackv2_edu", 0) * 0.6 for _, q in plan), 12e9)
            self.assertEqual(len(quotas("A_match", size)), 1)

    def test_census_cap_only_moves_the_stage_three_excess_to_python(self):
        from math import ceil

        from sources import measured_supply

        base = quotas("B_moderate", 44e9, census={})
        plan = quotas("B_moderate", 44e9)
        self.assertEqual(plan[:2], base[:2])
        original = base[2][1]
        revised = plan[2][1]
        src = "opencodereasoning"
        supply = measured_supply()
        whole = ceil(base[1][1][src])
        self.assertEqual(supply.draws[src, supply[src], whole], 129_946_765)
        remaining = supply[src] - supply.draws[src, supply[src], whole]
        self.assertEqual(revised[src], remaining * 95 // 100)
        changed = {s for s in original if original[s] != revised[s]}
        self.assertEqual(changed, {src, "stackv2_edu"})
        extra = original[src] - revised[src]

        def fixture_units(name, spec, seed):
            return [{"sub": sub} for sub in (spec.get("subs") or {name: 1})]

        with mock.patch.object(v, "list_units", side_effect=fixture_units):
            for scale in (1, 0.01):
                tasks = task_list(quotas("B_moderate", 44e9, scale), 14)
                target = {sub: stage_need for _, sub, _, _, _, stage_need in tasks}
                for sub, fraction in v.SOURCES["stackv2_edu"]["subs"].items():
                    for i, (_, q) in enumerate(base):
                        added = extra if i == 2 and sub == "stackv2_edu:python" else 0
                        self.assertAlmostEqual(
                            target[sub][i] / scale,
                            q["stackv2_edu"] * fraction + added,
                            places=5,
                        )
        self.assertEqual(
            quotas("B_moderate", 40e9), quotas("B_moderate", 40e9, census={})
        )

    def test_short_human_code_flows_through_worked_answers_before_python(self):
        base = quotas("B_moderate", 44e9, census={})
        cap = {"apps": 1000, "code_contests": 1000, "opencodereasoning": 1000}
        revised = quotas("B_moderate", 44e9, census=cap)
        for i, limit in ((1, 950), (2, 47)):
            old, new = base[i][1], revised[i][1]
            for src in cap:
                self.assertEqual(new[src], limit)
            transfer = sum(old[src] - limit for src in cap)
            self.assertAlmostEqual(new.python_transfer, transfer)
            self.assertAlmostEqual(
                new["stackv2_edu"] - old["stackv2_edu"], transfer, places=5
            )

    def test_rounding_allowance_shared_across_units_and_subsets(self):
        units = [{"sub": "stackv2_edu:other"}] + [{"sub": "stackv2_edu:python"}] * 3
        plan = [(1, {"stackv2_edu": 1e9})]
        with mock.patch.object(v, "list_units", return_value=units):
            tasks = task_list(plan, 24)
        self.assertEqual(len(tasks), 4)
        self.assertEqual(sum(len(task[3]) for task in tasks), 4)
        self.assertAlmostEqual(sum(task[4] for task in tasks), 16384)
        self.assertAlmostEqual(sum(task[-1][0] for task in tasks), 1e9)

    def test_deadline_reserve(self):
        self.assertTrue(fits_deadline(945, 1260))
        self.assertFalse(fits_deadline(946, 1260))
        self.assertFalse(fits_deadline(680, 870))

    def test_margin(self):
        margin_check([103] * 8, 800, 1)
        with self.assertRaises(ValueError):
            margin_check([104] * 7 + [102], 800, 1)

    def test_practice_and_trace(self):
        v.configure("plain", v.PANEL_DIR)
        practice = next(practice_rows(0))
        for src, rec in [
            ("practice", practice),
            (
                "nemo_tool",
                {
                    "messages": [
                        {"role": "user", "content": "Show π."},
                        {"role": "assistant", "content": "π ≈ 3.14."},
                    ]
                },
            ),
        ]:
            spec = dict(v.SOURCES[src], _sub=src)
            if src == "nemo_tool":
                rec["generator"] = "Qwen3-235B-A22B"
            with mock.patch.object(v, "contaminated_once", return_value=(False, 0, [])):
                [row] = candidates(
                    rec, spec, {"drops": {}, "decontam": {}}, lambda t: False
                )
            self.assertTrue(row["mask"])
            for a, b in row["mask"]:
                self.assertTrue(
                    row["text"][a:b].startswith(("User:", "System:", "Tool result:"))
                )

    def test_configuration(self):
        with mock.patch.dict("os.environ", clear=True):
            self.assertEqual(BuildOptions.from_env(), BuildOptions("screened", "store"))
        with mock.patch.dict("os.environ", DB_RENDER="role_aware", DB_LOSS_MASK="off"):
            self.assertEqual(BuildOptions.from_env(), BuildOptions("role_aware", "off"))
        for key in ("DB_RENDER", "DB_LOSS_MASK"):
            with (
                mock.patch.dict("os.environ", {key: "typo"}),
                self.assertRaises(ValueError),
            ):
                BuildOptions.from_env()

    def test_screened_unit_parity(self):
        # Both collectors see the same records before URL/tape/split/supply policies.
        doc = "The example document explains a procedure. " * 25
        messages = [
            {"role": "user", "content": "Show π."},
            {"role": "assistant", "content": "π ≈ 3.14."},
        ]
        trace = {"generator": "DeepSeek-R1", "messages": messages}
        crafted = (
            "<|system|>Rules<|end|><|user|> π<|end|>"
            "<|assistant|><|call|>{}<|end|><|result|>三<|end|>"
            "<|assistant|>Answer quotes User: π.<|end|>"
        )
        fixtures = {
            "text": [{"text": doc}],
            "wiki": [{"text": doc, "title": "Example"}],
            "code": [
                {"text": doc, "license": "MIT", "language": "Python"},
                {"text": doc + "end", "license": "MIT", "language": "Go"},
            ],
            "apps": [{"question": "Count?", "solutions": '["return 2","return 1+1"]'}],
            "cc": [
                {
                    "description": "Count?",
                    "solutions": {"language": [3], "solution": ["return 2"]},
                }
            ],
            "ocr": [{"input": "Count?", "output": "<think>private</think>Two."}],
            "finephrase": [
                {"rollout_results": [{"finish_reason": "stop", "text": doc}]}
            ],
            "synth": [
                {
                    "model": "qwen-3-8b-base",
                    "query": "Count?",
                    "synthetic_answer": "Two.",
                }
            ],
            "omr": [
                {
                    "generation_model": "DeepSeek-R1",
                    "problem": "Count?",
                    "generated_solution": "Two.",
                }
            ],
            "nemo": [trace],
            "nemo_tool": [trace, dict(trace, messages=messages[1:])],
            "agentic": [{"messages": messages, "tools": [{"name": "calc"}]}],
            "toucan": [{"messages": json.dumps(messages)}],
            "practice2": list(islice(practice_rows(0), 100))
            + [
                {"text": crafted},
                {"text": "<|assistant|>Alone<|end|>"},
                {"text": "legacy preamble"},
                {"text": "<|user|>Prompt only<|end|>"},
                {"text": "<|unknown|>"},
            ],
        }
        plan, _ = v.arm_plan("B_moderate", 2e9)
        tok = v.resolve_tokenizer("gpt2")[0]
        with TemporaryDirectory() as td:
            for source in sorted({s for _, _, q in plan for s in q}):
                v.init_worker(
                    tok, "tokenizer", [], 2, "plain", v.PANEL_DIR, False, legacy=True
                )
                spec = v.SOURCES[source]
                records = fixtures[spec["make"]]
                budgets = dict.fromkeys(spec.get("subs") or [source], 1_000_000)
                path = str(Path(td) / (source + ".parquet"))
                task = {
                    "source": source,
                    "uid": 1,
                    "unit": {},
                    "budgets": budgets,
                    "out": path,
                    "max_doc_tokens": 4096,
                    "max_qa_tokens": 4096,
                }
                with mock.patch.dict(
                    v.bd.READERS,
                    {spec["reader"]: lambda *args, records=records: iter(records)},
                ):
                    v.bd.run_unit(task)
                screen = pq.read_table(path).to_pylist()
                v.configure("plain", v.PANEL_DIR)
                for sub in budgets:
                    expected = [r["text"].encode() for r in screen if r["sub"] == sub]
                    self.assertTrue(expected, sub)
                    for storage in ("store", "off"):
                        stats = {"drops": Counter(), "decontam": Counter()}
                        rows = [
                            row
                            for rec in records
                            for row in candidates(
                                rec,
                                dict(spec, _sub=sub),
                                stats,
                                lambda _: False,
                                BuildOptions(loss_mask=storage),
                            )
                        ]
                        self.assertEqual(
                            [r["text"].encode() for r in rows], expected, sub
                        )
                        if storage == "off":
                            self.assertFalse(any(r["mask"] for r in rows))
                        elif source == "practice":
                            self.assertEqual([r["mask"] for r in rows[-3:-1]], [[], []])
                            row = rows[-4]
                            self.assertEqual(
                                [row["text"][a:b] for a, b in row["mask"]],
                                ["System: Rules", "User:  π", "Tool result: 三"],
                            )
                        elif source == "nemo_tool":
                            self.assertEqual(rows[-1]["mask"], [])

    def test_optional_practice_render(self):
        v.configure("plain", v.PANEL_DIR)
        spec = dict(v.SOURCES["practice"], _sub="practice")
        rec = {"text": "<|user|>π<|end|><|assistant|><|call|>{}<|end|>"}
        for storage in ("store", "off"):
            [row] = candidates(
                rec, spec, {}, lambda _: False, BuildOptions("role_aware", storage)
            )
            self.assertEqual(row["text"], "User: π\n\nAssistant: Tool call: {}")
            self.assertEqual(row["mask"], [[0, 7]] if storage == "store" else [])

    def test_ocr_prefilter(self):
        v.configure("plain", v.PANEL_DIR)
        spec = v.SOURCES["opencodereasoning"]
        records = pa.record_batch({"license": ["-", "", None, "cc-by-4.0"]})
        self.assertEqual(
            v.bd.PREFILTERS[spec["prefilter"]](records, None).to_pylist(),
            [{"license": "cc-by-4.0"}],
        )

    def test_tape_exclusion(self):
        text = " ".join("word" + str(i) for i in range(13))
        with TemporaryDirectory() as td:
            p = Path(td) / "t.npz"
            keys, _ = v.decontam.ngram_hashes(text)
            np.savez(p, keys=keys, src=[0], names=["tapes"])
            ix = v.decontam.Index(p)
            self.assertTrue(tape_index.matches(text, ix, set()))
            self.assertTrue(
                tape_index.matches("User: Tiny prompt", ix, {"tiny prompt"})
            )
            self.assertFalse(tape_index.matches("different words", ix, {"tiny prompt"}))

    def test_reader_keeps_position_and_real_practice_masks(self):
        with TemporaryDirectory() as td:
            work = Path(td)
            np.savez(
                work / "tapes.npz", keys=np.array([], dtype=np.uint64), src=[], names=[]
            )
            (work / "short.json").write_text("[]")
            args = ("practice", "practice", 0, [], 16384, [1000, 1500, 2000])
            part, _, _ = read_lane(args, work, [])
            rows = pq.read_table(part).to_pylist()
            self.assertEqual(sorted({r["stage"] for r in rows}), [1, 2, 3])
            self.assertEqual(len({r["record"] for r in rows}), len(rows))
            self.assertTrue(all(r["mask"] for r in rows))
            for i, target in enumerate(args[-1], 1):
                self.assertGreaterEqual(
                    sum(r["n"] for r in rows if r["stage"] == i), target
                )

    def test_generated_practice_lane_probes_without_units(self):
        # 21 Nov, preflight 5: the probe raised TypeError on the practice lane (no unit file) and stopped the build.
        from supply import probe_lane, projection

        with TemporaryDirectory() as td:
            work = Path(td)
            np.savez(
                work / "tapes.npz", keys=np.array([], dtype=np.uint64), src=[], names=[]
            )
            (work / "short.json").write_text("[]")
            task = ("practice", "practice", 0, [], 16384, [1000, 1500, 2000])
            row = probe_lane(task, work, [], BuildOptions(), sample=32)
            self.assertNotIn("error", row)
            self.assertGreater(row["sampled_tokens"], 0)
            self.assertIsNone(row["projected"])
            timed = probe_lane(
                task, work, [], BuildOptions(), sample=32, deadline=time.monotonic() + 120
            )
            self.assertNotIn("error", timed)
            table = projection([row])
            self.assertIsNone(table["practice"]["projected"])

    def test_long_final_wiki_record_stops_at_first_crossing_piece(self):
        # Two real records. An old reader wrote every chunk of the first page to S1.
        long_page = " ".join(f"Paragraph {i} gives an example." for i in range(30000))
        with (
            TemporaryDirectory() as td,
            mock.patch(
                "sources.records",
                return_value=iter(
                    [{"text": long_page}, {"text": "Second page. " * 200}]
                ),
            ),
        ):
            work = Path(td)
            np.savez(
                work / "tapes.npz", keys=np.array([], dtype=np.uint64), src=[], names=[]
            )
            (work / "short.json").write_text("[]")
            part, _, _ = read_lane(
                ("finewiki_en", "finewiki_en", 0, [], 16384, [5000, 10]), work, []
            )
            rows = pq.read_table(part).to_pylist()
            first = [r["n"] for r in rows if r["stage"] == 1]
            self.assertLess(sum(first[:-1]), 5000)
            self.assertLessEqual(5000, sum(first))
            self.assertLessEqual(sum(first), 1.10 * 5000 + 16384)
            self.assertEqual(
                {(r["stage"], r["record"]) for r in rows}, {(1, 1), (2, 2)}
            )

    def test_disk_to_exact_loader(self):
        tok = RustBPETokenizer.from_pretrained("gpt2-ctl16")
        with TemporaryDirectory() as td:
            work = Path(td)
            out = work / "out"
            out.mkdir()
            rows = []
            for i in range(3600):
                text = f"User: Example {i}\n\nAssistant: " + ("some words " * 150)
                doc = digest(str(i))
                rows.append(
                    {
                        "text": text,
                        "record": i,
                        "stage": 1 + i % 3,
                        "doc": doc,
                        "question": 0,
                        "url": None,
                        "mask": [[0, text.index("\n")]] if i % 2 else [],
                        "n": len(tok.enc.encode_ordinary(text)),
                    }
                )
            # Explicitly exercise validation on every rank with enough text for a 2048-token batch.
            val_doc = next(
                digest(str(i))
                for i in range(10000)
                if int.from_bytes(
                    hashlib.blake2b(digest(str(i)), digest_size=8).digest(), "little"
                )
                % 500
                == 0
            )
            for row in rows[:240]:
                row["doc"] = val_doc
            part = work / "lane.parquet"
            pq.write_table(pa.Table.from_pylist(rows, schema=DOC_SCHEMA), part)
            plan = [
                (1 / 3, {"practice": sum(r["n"] for r in rows if r["stage"] == s)})
                for s in (1, 2, 3)
            ]
            db = open_index(work / "index.db")
            m = assemble([(part, "practice", {})], plan, out, db, "B_moderate")
            db.close()
            (out / "manifest.json").write_text(json.dumps(m))
            need = sum(r["n"] for r in rows) * 0.80
            self.assertTrue(verify(out, m, plan, need, tok.enc)["ok"])
            self.assertEqual(m["config"]["practice_render"], "screened")
            self.assertEqual(m["config"]["train_loss_mask"], "off")
            self.assertEqual(m["config"]["loss_mask"], "store")
            self.assertEqual(m["loss_mask"]["column"], "loss_mask")
            from nanochat.dataloader import _read_docs

            pf = pq.ParquetFile(out / m["shard_order"][0])
            with mock.patch.dict("os.environ", NANOCHAT_LOSS_MASK="off"):
                self.assertEqual(
                    _read_docs(pf, 0), pf.read_row_group(0)["text"].to_pylist()
                )
            with mock.patch.dict("os.environ", NANOCHAT_LOSS_MASK="auto"):
                docs = _read_docs(pf, 0)
                self.assertTrue(any(isinstance(row, tuple) for row in docs))
                self.assertTrue(any(isinstance(row, str) for row in docs))
                self.assertIn([], pf.read_row_group(0)["loss_mask"].to_pylist())
            probes = loader_probe(out, tok)
            self.assertEqual(len(probes), 32)
            self.assertTrue(all(p["loss_mask"] == "off" for p in probes))
            val = m["shards"][-1]
            self.assertEqual(val["tokens"], val["recounted_tokens"])
            import types
            from time import monotonic

            from run_full import finish_build

            saved = {}

            def save(path, key, h, final):
                data = Path(path).read_bytes()
                saved[key.split("/", 2)[2]] = data
                return final and hashlib.sha256(data).hexdigest() == h, "", 1

            bad_plan = [(f, {"practice": q["practice"] * 2}) for f, q in plan]
            with (
                mock.patch.dict(
                    "sys.modules",
                    kitbox=types.SimpleNamespace(SAVE_PFX="fixture", save_r2=save),
                ),
                mock.patch.dict("os.environ", KIT_PREFLIGHT="0"),
                mock.patch("run_full.kit") as kit,
            ):
                m["phase_seconds"] = {"assemble": 0}
                with self.assertRaisesRegex(ValueError, "saved with quota violations"):
                    finish_build(out, work, m, bad_plan, need, tok, False, monotonic())
                receipt = json.loads((work / "receipt.json").read_text())
                check = json.loads(saved["manifest.json"])["check"]
                self.assertFalse(check["ok"])
                self.assertEqual(check, receipt["check"])
                self.assertEqual(len(check["quota_violations"]), 3)
                for idx, entry in enumerate(check["quota_violations"]):
                    target = bad_plan[idx][1]["practice"]
                    actual = m["stages"][idx]["train_tokens_by_source"]["practice"]
                    self.assertEqual(
                        entry,
                        {
                            "source": "practice",
                            "stage": idx + 1,
                            "target": target,
                            "actual": actual,
                            "ratio": actual / target,
                        },
                    )
                self.assertEqual(
                    set(saved),
                    {
                        p.relative_to(out).as_posix()
                        for p in out.rglob("*")
                        if p.is_file()
                    },
                )
                self.assertEqual(set(saved), set(receipt["files"]))
                self.assertTrue(
                    any(
                        c.args[:2] == ("save", str(work / "receipt.json"))
                        for c in kit.call_args_list
                    )
                )
                self.assertNotIn(mock.call("done"), kit.call_args_list)
            val["tokens"] += 1
            # One run must report the validation mismatch, every stage floor
            # and every quota failure, then save a failure-only receipt.
            bad_plan = [(f, {"practice": q["practice"] * 2}) for f, q in plan]
            with (
                mock.patch("run_full.kit") as kit,
                mock.patch("run_full.upload") as corpus_upload,
                self.assertRaisesRegex(ValueError, "rank shortfall"),
            ):
                finish_build(out, work, m, bad_plan, 2 * need, tok, False, monotonic())
            corpus_upload.assert_not_called()
            diag = json.loads((work / "verification-failed.json").read_text())
            problems = diag["check"]["problems"]
            self.assertFalse(diag["check"]["ok"])
            for stage in (1, 2, 3):
                self.assertTrue(any(f"S{stage}: rank shortfall" in p for p in problems))
                self.assertTrue(any(f"S{stage} practice" in p for p in problems))
            self.assertTrue(any("independent token recount" in p for p in problems))
            self.assertEqual(len(diag["loader_probes"]), 32)
            kit.assert_called_once_with(
                "save",
                str(work / "verification-failed.json"),
                "--final",
                "--as",
                f"diagnostics/{work.name}/verification-failed.json",
            )
            val["tokens"] -= 1
            plain = work / "off"
            plain.mkdir()
            other_db = open_index(":memory:")
            plain_m = assemble(
                [(part, "practice", {})],
                plan,
                plain,
                other_db,
                "B_moderate",
                BuildOptions(loss_mask="off"),
            )
            other_db.close()
            self.assertEqual(plain_m["config"]["loss_mask"], "off")
            self.assertIsNone(plain_m["loss_mask"]["column"])
            (plain / "manifest.json").write_text(json.dumps(plain_m))
            self.assertTrue(verify(plain, plain_m, plan, need, tok.enc)["ok"])
            for name in m["shard_order"]:
                shard = pq.read_table(plain / name)
                self.assertEqual(shard.column_names, ["text"])
                self.assertEqual(shard["text"], pq.read_table(out / name)["text"])

    def test_a_match_layout(self):
        tok = RustBPETokenizer.from_pretrained("gpt2-ctl16")
        with TemporaryDirectory() as td:
            work = Path(td)
            out = work / "out"
            out.mkdir()
            rows = []
            for i in range(1600):
                text = f"Document {i}. " + "One paragraph. " * 200
                # Uniform held-out questions, with enough rows to exercise a tiny fixture.
                question = 1 if i % 10 else 2
                rows.append(
                    {
                        "text": text,
                        "record": i,
                        "stage": 1,
                        "doc": digest(str(i)),
                        "question": question,
                        "url": None,
                        "mask": [],
                        "n": len(tok.enc.encode_ordinary(text)),
                    }
                )
            val_q = next(
                q
                for q in range(3, 10000)
                if int.from_bytes(
                    hashlib.blake2b(q.to_bytes(8, "little"), digest_size=8).digest(),
                    "little",
                )
                % 500
                == 0
            )
            for row in rows:
                if row["question"] == 2:
                    row["question"] = val_q
            part = work / "web.parquet"
            pq.write_table(pa.Table.from_pylist(rows, schema=DOC_SCHEMA), part)
            plan = [(1, {"dclm": sum(r["n"] for r in rows) * 0.92})]
            db = open_index(work / "index.db")
            m = assemble([(part, "dclm", {})], plan, out, db, "A_match")
            db.close()
            (out / "manifest.json").write_text(json.dumps(m))
            self.assertIsNone(m["loss_mask"]["column"])
            self.assertTrue(
                verify(out, m, plan, plan[0][1]["dclm"] * 0.85, tok.enc)["ok"]
            )
            loader_probe(out, tok)

    def test_verified_receipt(self):
        import types

        def save(path, key, sha, final):
            return (
                final and hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha,
                "",
                1,
            )

        fake = types.SimpleNamespace(SAVE_PFX="private/run", save_r2=save)
        with (
            TemporaryDirectory() as td,
            mock.patch.dict("sys.modules", kitbox=fake),
            mock.patch.dict("os.environ", KIT_HOME=td, KIT_PREFLIGHT="0"),
            mock.patch("run_full.kit") as kit,
        ):
            work = Path(td)
            out = work / "out"
            out.mkdir()
            (out / "manifest.json").write_text("{}")
            self.assertTrue(
                upload(out, work, {"config": {}, "stages": [], "check": {"ok": True}})
            )
            receipt = json.loads((work / "receipt.json").read_text())
            self.assertEqual(receipt["files"]["manifest.json"]["bytes"], 2)
            kit.assert_called_once()

    def test_receipt_waits_for_verification(self):
        import types

        fake = types.SimpleNamespace(
            SAVE_PFX="private/run", save_r2=lambda *a, **kw: (False, "mismatch", 1)
        )
        with (
            TemporaryDirectory() as td,
            mock.patch.dict("sys.modules", kitbox=fake),
            mock.patch.dict("os.environ", KIT_HOME=td),
            mock.patch("run_full.kit") as kit,
        ):
            path = Path(td)
            (path / "shard").write_text("example")
            with self.assertRaisesRegex(RuntimeError, "read-back"):
                upload(path, path, {})
            kit.assert_not_called()

    def test_weighted_partitions(self):
        sizes = [10, 60, 30, 100]
        units = [{"file": str(i), "K": 1} for i in range(4)]
        with (
            mock.patch.object(v, "list_units", return_value=units),
            mock.patch.object(
                v,
                "list_files_cached",
                return_value=[(str(i), n) for i, n in enumerate(sizes)],
            ),
        ):
            tasks = sorted(task_list([(1, {"dclm": 1e9})], 2), key=lambda t: t[2])
        self.assertEqual([t[-1] for t in tasks], [[2e8], [8e8]])

    def test_uneven_collection_and_probe(self):
        from collect import fill_shortfalls
        from supply import probe_lane, projection

        # Real frozen parquet reader, text maker, tokenizer, exclusions, assembler and checks.
        with TemporaryDirectory() as td:
            work = Path(td)
            np.savez(
                work / "tapes.npz", keys=np.array([], dtype=np.uint64), src=[], names=[]
            )
            (work / "short.json").write_text("[]")

            class LocalFiles:
                def open(self, path, **kw):
                    return (work / Path(path).name).open("rb")

            tasks = []
            plan = [(1 / 3, {"dclm": 540000})] * 3
            for lane, count in enumerate([3000, 9000, 9000]):
                name = f"unit{lane}.parquet"
                docs = [
                    f"Document {lane} number {i}. " + "Many words here. " * 23
                    for i in range(count)
                ]
                # Give the small fixture enough validation tokens for all eight
                # loader probes while retaining the real document-hash split.
                for i in range(0, count, 45):
                    for salt in range(10000):
                        candidate = docs[i] + str(salt)
                        h = hashlib.blake2b(digest(candidate), digest_size=8).digest()
                        if int.from_bytes(h, "little") % 500 == 0:
                            docs[i] = candidate
                            break
                pq.write_table(
                    pa.table(
                        {
                            "text": docs,
                            "id": [f"{lane}-{i}" for i in range(count)],
                            "url": [""] * count,
                        }
                    ),
                    work / name,
                    row_group_size=1024,
                )
                units = [
                    {
                        "file": name,
                        "K": 1,
                        "k": 0,
                        "unit_bytes": (work / name).stat().st_size,
                    }
                ]
                tasks.append(("dclm", "dclm", lane, units, 16384 / 3, [180000] * 3))
            with mock.patch.object(v.bd, "hffs", return_value=LocalFiles()):
                probes = [
                    probe_lane(t, work, [], BuildOptions(), sample=32) for t in tasks
                ]
                self.assertEqual([p["records"] for p in probes], [32] * 3)
                self.assertGreater(projection(probes)["dclm"]["projected"], 1620000)
                short_tasks = [(*task[:-1], [2000000]) for task in tasks]
                early = [
                    probe_lane(t, work, [], BuildOptions(), sample=32)
                    for t in short_tasks
                ]
                with self.assertRaisesRegex(ValueError, "supply table.*dclm"):
                    projection(early)
                self.assertEqual(sum(p["records"] for p in early), 96)
                self.assertFalse(list(work.glob("dclm-*.parquet")))
                shards = None
                for attempt in range(2):
                    parts = [read_lane(t, work, []) for t in tasks]
                    self.assertTrue(parts[0][2]["exhausted"])
                    parts, audit = fill_shortfalls(
                        tasks, parts, work, [], BuildOptions()
                    )
                    self.assertTrue(any(audit["dclm"][0]["deficit"]))
                    self.assertGreater(sum(sum(r["fill"]) for r in audit["dclm"]), 0)
                    out = work / f"out{attempt}"
                    out.mkdir()
                    db = open_index(":memory:")
                    m = assemble(parts, plan, out, db, "B_moderate")
                    db.close()
                    m["lane_fill"] = audit
                    (out / "manifest.json").write_text(json.dumps(m))
                    tok = RustBPETokenizer.from_pretrained("gpt2-ctl16")
                    check = verify(out, m, plan, 1620000 / 1.08, tok.enc)
                    self.assertTrue(check["ok"], check["problems"])
                    files = {
                        p.relative_to(out): p.read_bytes()
                        for p in out.rglob("*")
                        if p.is_file()
                    }
                    if shards is not None:
                        self.assertEqual(files, shards)
                    shards = files
                drill = "dclm/0"
                parts = [
                    read_lane(t, work, [], drill=drill, keep_spill=True) for t in tasks
                ]
                self.assertEqual(parts[0][2]["records"], 1)
                parts, audit = fill_shortfalls(tasks, parts, work, [], BuildOptions())
                self.assertTrue(all(audit["dclm"][0]["deficit"]))
                self.assertTrue(
                    all(sum(r["fill"][i] for r in audit["dclm"]) for i in range(3))
                )
                out = work / "drill"
                out.mkdir()
                db = open_index(":memory:")
                m = assemble(parts, plan, out, db, "B_moderate")
                db.close()
                m["lane_fill"] = audit
                (out / "manifest.json").write_text(json.dumps(m))
                verify_build(out, work, m, plan, 1620000 / 1.08, tok)
                self.assertEqual(len(m["loader_probes"]), 32)
                # No deficit: do not open any donors or alter any primary part.
                donor_tasks = tasks[1:]
                complete = [read_lane(t, work, []) for t in donor_tasks]
                with mock.patch("collect.read_lane", side_effect=AssertionError):
                    same, audit = fill_shortfalls(
                        donor_tasks, complete, work, [], BuildOptions()
                    )
                self.assertEqual(complete, same)
                for task, (path, _, _) in zip(donor_tasks, same):
                    # Independent pre-fix reference for one-piece docs: first crossing,
                    # next record, same fixed lane and quotas.
                    enc = tok.enc
                    expected = []
                    docs = iter(
                        pq.read_table(work / task[3][0]["file"])["text"].to_pylist()
                    )
                    for stage, target in enumerate(task[-1], 1):
                        total = 0
                        while total < target:
                            text = next(docs).strip()
                            expected.append((stage, text))
                            total += len(enc.encode_ordinary(text))
                    self.assertEqual(
                        expected,
                        [
                            (r["stage"], r["text"])
                            for r in pq.read_table(path).to_pylist()
                        ],
                    )

    def test_stage_rounding_surplus_and_boundary_tail(self):
        from collect import fill_shortfalls

        with TemporaryDirectory() as td:
            work = Path(td)
            for tail in (True, False):
                path = work / "tiny.parquet"
                # Either the crossing record had an unused piece, or two lanes'
                # rounding left an entire movable piece in stage one.
                stages = [1, 1, -1 if tail else 1, 2, 3, 3]
                rows = [
                    {
                        "text": str(i),
                        "stage": s,
                        "n": 10,
                        "mask": [],
                        "doc": digest(str(i)),
                        "record": i,
                        "url": None,
                        "question": 0,
                    }
                    for i, s in enumerate(stages)
                ]
                pq.write_table(pa.Table.from_pylist(rows, schema=DOC_SCHEMA), path)
                stats = {
                    "collected": [20 if tail else 30, 10, 20],
                    "exhausted": True,
                    "spill_tokens": 10 if tail else 0,
                }
                task = ("dclm", "dclm", 0, [], 100, [20] * 3)
                parts, audit = fill_shortfalls(
                    [task], [(path, "dclm", stats)], work, [], BuildOptions()
                )
                total = Counter()
                for file, _, _ in parts:
                    for row in pq.read_table(file).to_pylist():
                        total[row["stage"]] += row["n"]
                self.assertEqual([total[i] for i in (1, 2, 3)], [20] * 3)
                self.assertEqual(audit["dclm"][0]["fill"], [0, 10, 0])

    def test_measured_floor_and_probe_errors(self):
        from supply import projection

        row = {"subset": "tiny", "sampled_tokens": 10, "projected": 99, "need": 100}
        self.assertEqual(projection([row], {"tiny": 101})["tiny"]["projected"], 101)
        with self.assertRaisesRegex(ValueError, "supply table"):
            projection([dict(row, error="TimeoutError")], {"tiny": 101})

    def test_cosmopedia_census_and_single_lane_topology(self):
        from sources import HERE, measured_supply

        sources = measured_supply()
        c = json.loads((HERE / "measured_supply.json").read_text())["sources"][
            "cosmopedia"
        ]
        self.assertEqual(len(c["usable_by_unit"]), c["files"])
        self.assertEqual(
            sum(u["usable_tokens"] for u in c["usable_by_unit"]), sources["cosmopedia"]
        )
        self.assertEqual(
            sum(u["reader_rows"] for u in c["usable_by_unit"]), c["raw_rows"]
        )
        self.assertEqual(sources["cosmopedia"], 1_236_187_318)
        original = quotas("B_moderate", 44e9)
        self.assertEqual(
            [q["cosmopedia"] for _, q in original],
            [594_000_000, 456_192_000, 171_072_000],
        )
        with mock.patch.object(v, "list_units", return_value=[{} for _ in range(21)]):
            tasks = task_list([(1, dict.fromkeys(sources, 1e9))], 14)
        self.assertCountEqual([task[0] for task in tasks], sources)
        self.assertTrue(all(len(t[3]) == 21 and t[2] == 0 for t in tasks))
        scarce = quotas("B_moderate", 44e9, census=dict(sources, cosmopedia=1000))
        for (_, q), (_, old) in zip(scarce, original):
            self.assertAlmostEqual(
                q["finephrase_faq"] - old["finephrase_faq"],
                old["cosmopedia"] - q["cosmopedia"],
                places=5,
            )

    def test_pinned_full_size_replay_matches_current_quotas(self):
        from assemble import quota_violation
        from sources import HERE, measured_supply

        evidence = json.loads((HERE / "replay_44b.json").read_text())
        remaining = dict(measured_supply())
        plan = quotas("B_moderate", evidence["need"])
        expected = {
            (stage, src): target
            for stage, (_, q) in enumerate(plan, 1)
            for src, target in q.items()
            if src in remaining
        }
        self.assertFalse(evidence["quota_violations"])
        self.assertFalse(
            any(k.endswith("_within") for k in evidence["duplicate_tokens_by_source"])
        )
        self.assertEqual(
            evidence["inputs_sha256"],
            hashlib.sha256((HERE / "INPUTS.sha256").read_bytes()).hexdigest(),
        )
        for row in evidence["rows"]:
            src, stage, actual = row["source"], row["stage"], row["actual"]
            target = expected.pop((stage, src))
            self.assertEqual(target, row["target"])
            self.assertEqual(row["supply_cap"], remaining[src] * 95 // 100)
            self.assertLessEqual(target, row["supply_cap"])
            self.assertIsNone(quota_violation(src, stage, target, actual))
            remaining[src] -= row["collected"]
        self.assertFalse(expected)

    def test_census_pins_inputs_and_rendering(self):
        from sources import HERE, measured_supply

        source = "apps"
        self.assertGreater(measured_supply()[source], 0)
        self.assertEqual(measured_supply(BuildOptions(render="role_aware")), {})
        with TemporaryDirectory() as td, mock.patch("sources.HERE", Path(td)):
            for name in ("INPUTS.sha256", "measured_supply.json"):
                (Path(td) / name).write_bytes((HERE / name).read_bytes())
            path = Path(td) / "measured_supply.json"
            saved = json.loads(path.read_text())
            saved["sources"][source]["revision"] = "changed"
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "remeasure supply for apps"):
                measured_supply()
            (Path(td) / "INPUTS.sha256").write_text("changed")
            with self.assertRaisesRegex(ValueError, "input inventory"):
                measured_supply()

    def test_census_overrides_samples_but_requires_live_rows(self):
        from supply import projection

        row = {"subset": "tiny", "sampled_tokens": 2, "projected": 500, "need": 100}
        for estimate in (1, 500):
            table = projection([dict(row, projected=estimate)], exact={"tiny": 120})
            self.assertEqual(table["tiny"]["projected"], 120)
        with self.assertRaisesRegex(ValueError, "probe short"):
            projection([row], {"tiny": 400}, exact={"tiny": 99})
        with self.assertRaisesRegex(ValueError, "no usable sample"):
            projection([dict(row, sampled_tokens=0)], exact={"tiny": 150})
        with self.assertRaisesRegex(ValueError, "supply table"):
            projection([dict(row, error="TimeoutError")], exact={"tiny": 150})

    def test_probe_spreads_raw_rows_across_units_and_inside_one_file(self):
        from supply import probe_lane

        with TemporaryDirectory() as td:
            work = Path(td)
            np.savez(
                work / "tapes.npz", keys=np.array([], dtype=np.uint64), src=[], names=[]
            )
            (work / "short.json").write_text("[]")

            class LocalFiles:
                def open(self, path, **kw):
                    return (work / Path(path).name).open("rb")

            units = []
            for i in range(5):
                name = f"unit-{i}.parquet"
                licences = ["-"] * 90 if i < 2 else ["-"] * 30 + ["MIT"] * 60
                pq.write_table(
                    pa.table(
                        {
                            "license": licences,
                            "input": ["Identify a colour."] * 90,
                            "output": ["Green."] * 90,
                            "solution": ["green"] * 90,
                        }
                    ),
                    work / name,
                    row_group_size=15,
                )
                units.append(
                    {
                        "file": name,
                        "K": 1,
                        "k": 0,
                        "unit_bytes": (work / name).stat().st_size,
                    }
                )
            with mock.patch.object(v.bd, "hffs", return_value=LocalFiles()):
                for group, expected in ((units, 0), (units[2:], 0), ([units[-1]], 6)):
                    task = (
                        "opencodereasoning",
                        "opencodereasoning",
                        0,
                        group,
                        100,
                        [10],
                    )
                    row = probe_lane(task, work, [], BuildOptions(), sample=9)
                    self.assertEqual(row["records"], expected)
                # The first pinned unit has no eligible prefix but the middle unit does.
                good = dict(
                    units[-1],
                    rows=True,
                    k=2,
                    K=3,
                    unit_bytes=units[-1]["unit_bytes"] / 3,
                )
                task = (*task[:3], [units[0], good, units[1]], *task[4:])
                self.assertEqual(
                    probe_lane(task, work, [], BuildOptions(), sample=9)["records"], 3
                )

    def test_json_stream_probes(self):
        import gzip

        from supply import probe_lane

        with TemporaryDirectory() as td:
            work = Path(td)
            np.savez(
                work / "tapes.npz", keys=np.array([], dtype=np.uint64), src=[], names=[]
            )
            (work / "short.json").write_text("[]")
            for name, sub, record, residues in (
                (
                    "apps",
                    "apps",
                    {"question": "Count?", "solutions": '["return 2"]'},
                    4,
                ),
                (
                    "stackv2_edu",
                    "stackv2_edu:python",
                    {
                        "language": "Python",
                        "license": "MIT",
                        "text": "some source line " * 20,
                    },
                    1,
                ),
            ):
                data = ((json.dumps(record) + "\n") * 4096).encode()
                path = work / name
                path.write_bytes(gzip.compress(data) if residues == 1 else data)
                unit = {
                    "file": name,
                    "k": 0,
                    "K": residues,
                    "unit_bytes": path.stat().st_size / residues,
                }
                task = (name, sub, 0, [unit], 16384, [100])

                class LocalFiles:
                    def open(self, _, local=path, **kw):
                        return local.open("rb")

                with mock.patch.object(v.bd, "hffs", return_value=LocalFiles()):
                    row = probe_lane(task, work, [], BuildOptions(), sample=32)
                self.assertEqual(row["records"], 32)
                self.assertGreater(row["projected"], 0)

    def test_large_unsliced_json_probes_later_byte_ranges(self):
        from supply import probe_lane

        with TemporaryDirectory() as td:
            work = Path(td)
            np.savez(
                work / "tapes.npz", keys=np.array([], dtype=np.uint64), src=[], names=[]
            )
            (work / "short.json").write_text("[]")
            path = work / "qa.jsonl"
            with path.open("w") as f:
                for i in range(900):
                    row = {
                        "question": "" if i < 200 else "Which value?",
                        "solutions": '["return 3"]',
                    }
                    f.write(json.dumps(row) + "\n")
            unit = {
                "file": path.name,
                "K": 1,
                "k": 0,
                "unit_bytes": path.stat().st_size,
            }
            fs = mock.Mock()
            fs.open.side_effect = lambda *args, **kwargs: path.open("rb")
            for residues in (1, 4):
                fs.reset_mock()
                units = [
                    dict(
                        unit, k=k, K=residues, unit_bytes=unit["unit_bytes"] / residues
                    )
                    for k in range(residues)
                ]
                with mock.patch.object(v.bd, "hffs", return_value=fs):
                    sample = probe_lane(
                        ("apps", "apps", 0, units, 100, [10]),
                        work,
                        [],
                        BuildOptions(),
                        sample=9,
                    )
                self.assertEqual(fs.open.call_count, 3)
                self.assertEqual(sample["records"], 9)
                self.assertGreater(sample["sampled_tokens"], 0)

    def test_single_gzip_probes_past_a_filtered_prefix(self):
        import gzip

        from supply import probe_lane

        with TemporaryDirectory() as td:
            work = Path(td)
            np.savez(
                work / "tapes.npz", keys=np.array([], dtype=np.uint64), src=[], names=[]
            )
            (work / "short.json").write_text("[]")
            path = work / "sample.gz"
            with gzip.open(path, "wt") as f:
                for i in range(100):
                    row = {
                        "language": "Python",
                        "license": "MIT",
                        "text": "a" if i < 20 else "some source line " * 20,
                    }
                    f.write(json.dumps(row) + "\n")
            unit = {
                "file": path.name,
                "K": 1,
                "k": 0,
                "unit_bytes": path.stat().st_size,
            }
            task = ("stackv2_edu", "stackv2_edu:python", 0, [unit], 100, [10])
            fs = mock.Mock()
            fs.open.side_effect = lambda *args, **kwargs: path.open("rb")
            with mock.patch.object(v.bd, "hffs", return_value=fs):
                self.assertGreater(
                    probe_lane(task, work, [], BuildOptions(), sample=15)[
                        "sampled_tokens"
                    ],
                    0,
                )

    def test_checkpoint_restore_and_scope(self):
        import io
        import types

        from lane_cache import checkpoint_lane

        class Missing(Exception):
            response = {"Error": {"Code": "NoSuchKey"}}  # noqa: RUF012 - SDK error test double

        class Store:
            exceptions = types.SimpleNamespace(ClientError=Missing)

            def __init__(self):
                self.files = {}

            def get_object(self, Bucket, Key):
                if Key not in self.files:
                    raise Missing()
                data, metadata = self.files[Key]
                return {"Body": io.BytesIO(data), "Metadata": metadata}

            def put_object(self, Bucket, Key, Body, Metadata, IfNoneMatch):
                assert IfNoneMatch == "*" and Key not in self.files
                self.files[Key] = (Body, Metadata)

            def download_file(self, bucket, key, path):
                Path(path).write_bytes(self.files[key][0])

        store = Store()

        def save(path, key, sha, final):
            data = Path(path).read_bytes()
            store.files["run/" + key] = (data, {})
            return final and hashlib.sha256(data).hexdigest() == sha, "", 1

        box = types.SimpleNamespace(s3=lambda: store, save_r2=save, SAVE_PFX="run")
        with (
            TemporaryDirectory() as td,
            mock.patch.dict(
                "os.environ",
                KIT_R2_BUCKET="local",
                KIT_BUNDLE_SHA="first",
                KIT_PACK_SHA="pack",
            ),
        ):
            work = Path(td)
            path = work / "practice-000.parquet"
            path.write_bytes(b"finished")
            task = ("practice", "practice", 0, [], 16384, [30])
            with mock.patch(
                "lane_cache.read_lane", return_value=(path, "practice", {})
            ) as reader:
                checkpoint_lane(task, work, [], BuildOptions(), None, box)
                path.unlink()
                checkpoint_lane(task, work, [], BuildOptions(), None, box)
                self.assertEqual(reader.call_count, 1)
                self.assertEqual(path.read_bytes(), b"finished")
                with mock.patch.dict("os.environ", KIT_BUNDLE_SHA="changed"):
                    checkpoint_lane(task, work, [], BuildOptions(), None, box)
                self.assertEqual(reader.call_count, 2)
                before = set(store.files)
                with (
                    mock.patch.dict("os.environ", KIT_BUNDLE_SHA="interrupted"),
                    mock.patch.object(
                        box, "save_r2", return_value=(False, "incomplete", 1)
                    ),
                    self.assertRaisesRegex(ValueError, "read-back failed"),
                ):
                    checkpoint_lane(task, work, [], BuildOptions(), None, box)
                self.assertEqual(before, set(store.files))
            for k in store.files:
                if k.endswith(".parquet"):
                    store.files[k] = (b"damaged", {})
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                checkpoint_lane(task, work, [], BuildOptions(), None, box)


if __name__ == "__main__":
    main()
