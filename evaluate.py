import torch

from data import FIELDS
from prompt import build_prompt
from score import score


@torch.no_grad()
def evaluate(model, tok, docs, batch, max_new, autocast):
    """Greedy answers for every doc. Returns averages and one row per doc."""
    model.eval()
    rows = []
    for i in range(0, len(docs), batch):
        chunk = docs[i:i + batch]
        enc = tok([build_prompt(tok, d) for d in chunk], return_tensors="pt", padding=True).to(model.device)
        with autocast:
            out = model.generate(**enc, do_sample=False, max_new_tokens=max_new, use_cache=True, repetition_penalty=1.0,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for d, t in zip(chunk, texts):
            s = score(t, d["truth"])
            rows.append({"id": d["id"], "layout": d["layout"], "format": s["format"], "skill": s["skill"],
                         "strict": s["format"] * s["strict_fields"],
                         "fields": {k: int(v) for k, v in s["fields"].items()}, "output": t})
    n = len(rows)
    summary = {k: sum(r[k] for r in rows) / n for k in ["format", "skill", "strict"]}
    summary["per_field"] = {k: sum(r["fields"][k] for r in rows) / n for k in FIELDS}
    summary["n"] = n
    return summary, rows
