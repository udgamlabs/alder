"""Check one downloaded generation before allowing it into a trainer work directory."""
import json
import math


def check_losses(rows, start, end):
    if [r["step"] for r in rows] != list(range(start, end)) or any(not math.isfinite(r["loss"]) for r in rows):
        raise ValueError("missing or non-finite per-step loss")


def loader_summary(folder, step, world):
    import torch
    rows = []
    for rank in range(world):
        saved = torch.load(folder/f"loader_{step:06d}_rank{rank}.pt", map_location="cpu", weights_only=False)
        snap = saved["loader"]
        rows.append(dict(stage=snap["index"], cursor=snap["loader"]["pos"]))
    return rows


def verify_terminal(ck, step, world):
    import torch
    from nanochat.fingerprint import checksum
    def fingerprint(name):
        return checksum(torch.load(ck/name, map_location="cpu", weights_only=False, mmap=True))
    model = fingerprint(f"model_{step:06d}.pt")
    records = [dict(model=model, optim=fingerprint(f"optim_{step:06d}_rank{r}.pt"),
                    loader=fingerprint(f"loader_{step:06d}_rank{r}.pt")) for r in range(world)]
    if records != json.loads((ck/f"state_fp_{step:06d}.json").read_bytes()):
        raise ValueError("terminal fingerprint mismatch")

def validate_resume(rec, folder, origin, end, schedule, batch, seq, data, pickup):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from nanochat.gpt import GPT, GPTConfig
    step, world = rec["step"], rec["world"]
    if not origin <= step <= end:
        raise ValueError("step outside leg")
    check_losses(rec["losses"], origin, step)
    meta = json.loads((folder/f"meta_{step:06d}.json").read_bytes())
    config = GPTConfig(**meta["model_config"])
    if meta["step"] != step or config.sequence_len != seq or meta["device_batch_size"] != batch:
        raise ValueError("incompatible trainer metadata")
    expected_shape = (2,48,3,1) if seq == 16 else (24,2304,18,6)
    if (config.n_layer,config.n_embd,config.n_head,config.n_kv_head) != expected_shape or config.vocab_size != 50273:
        raise ValueError("model differs from frozen option-a shape")
    with torch.device("meta"):
        model = GPT(config)
        optim = model.setup_optimizer()
    model.load_state_dict(torch.load(folder/f"model_{step:06d}.pt", map_location="meta"), strict=True, assign=True)
    stage = max(i for i, st in enumerate(schedule) if st["start"] <= min(step, end-1))
    if rec["loader"] != loader_summary(folder, step, world):
        raise ValueError("loader summary differs")
    for rank in range(world):
        state = torch.load(folder/f"optim_{step:06d}_rank{rank}.pt", map_location="meta")
        expected_ids = optim.state_dict()["param_groups"]
        for group, ref, ids in zip(state["param_groups"], optim.param_groups, expected_ids, strict=True):
            if not ref.keys() <= group.keys() or group["kind"] != ref["kind"] or group["params"] != ids["params"]:
                raise ValueError("optimizer group layout differs")
            if step == 0 and not state["state"]:
                continue
            params = ref["params"]
            if group["kind"] == "adamw":
                for k, p in zip(group["params"], params):
                    shape = tuple(p.shape) if p.numel() < 1024 else (p.shape[0]//world, *p.shape[1:])
                    slot = state["state"][k]
                    if slot["step"] != step or any(tuple(slot[n].shape) != shape for n in ("exp_avg", "exp_avg_sq")):
                        raise ValueError("AdamW shard layout differs")
            else:
                n = math.ceil(len(params)/world)
                a,b = params[0].shape
                slot = state["state"][group["params"][0]]
                if (tuple(slot["momentum_buffer"].shape) != (n,a,b) or
                        tuple(slot["second_momentum_buffer"].shape) != ((n,a,1) if a >= b else (n,1,b))):
                    raise ValueError("Muon shard layout differs")
        payload = torch.load(folder/f"loader_{step:06d}_rank{rank}.pt", map_location="cpu", weights_only=False)
        snap = payload["loader"]
        loader = snap["loader"]
        pos = loader["pos"]
        files = schedule[stage]["files"]
        idx, rg, off = (pos[k] for k in ("pq_idx","rg_idx","off"))
        if (any(type(v) != int for v in (idx,rg,off,snap["index"])) or
                snap["schedule"] != schedule or snap["index"] != stage or
                (loader["rank"],loader["world"],loader["B"],loader["T"]) != (rank,world,batch,seq)
                or pos["epoch"] != 1 or not 0 <= idx <= len(files) or rg < rank or rg % world != rank or off < 0):
            raise ValueError("invalid loader cursor")
        if idx == len(files):
            if off or rg != rank:
                raise ValueError("invalid exhausted cursor")
        else:
            pickup(files[idx])
            md = pq.ParquetFile(data/files[idx]).metadata
            if rg >= md.num_row_groups or off % 128 or off > math.ceil(md.row_group(rg).num_rows / 128) * 128:
                raise ValueError("cursor outside shard")
        for doc in map(np.asarray, loader["buffer"]):
            if doc.ndim != 1 or not doc.size or doc.dtype.kind not in "iu" or doc.min()<0 or doc.max()>=config.vocab_size:
                raise ValueError("invalid loader buffer")
        if bool(payload.get("stage_end")) != (step == end):
            raise ValueError("wrong stage-end marker")
        if step < end:
            for key in ("x","y"):
                ids = payload[key]
                if ids.dtype != torch.long or tuple(ids.shape)!=(batch,seq) or ids.min()<(-1 if key == "y" else 0) or ids.max()>=config.vocab_size:
                    raise ValueError("invalid prefetched tokens")
            left, right = payload["y"][:, :-1], payload["x"][:, 1:]
            mask = (left != -1) & (right != -1)
            if not torch.equal(left[mask], right[mask]):
                raise ValueError("prefetched targets differ from shifted inputs")
