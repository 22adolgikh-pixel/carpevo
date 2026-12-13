"""T-117 (H13): VLM (Gemini Flash/Pro) falsification benchmark on T2 closed-set motif naming & frame triage.

    GEMINI_API_KEY=... python3 -m cps.tools.eval_t117_vlm \
        --model gemini-2.5-flash --gold cps/tools/bench/gold.json \
        --img-dir cps/data/rug_img --out-pred cps/tools/bench/preds/t117_vlm_t2.jsonl
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence


def build_t2_prompt(closed_names: Sequence[str]) -> str:
    """Construct strict closed-set JSON prompt for T2 motif naming."""
    names_str = ", ".join(closed_names)
    return (
        "You are an Azerbaijani carpet motif expert. Identify the central motif in this carpet crop.\n"
        f"Choose strictly from this closed list of {len(closed_names)} motif names: [{names_str}].\n"
        'Return ONLY valid JSON: {"top3": ["name1", "name2", "name3"], "composition_note": "brief description"}'
    )


def parse_vlm_top3(raw_text: str, closed_names: Sequence[str]) -> List[str]:
    """Parse VLM JSON response and normalize predictions onto the closed motif vocabulary."""
    allowed = {n.strip().lower(): n.strip().lower() for n in closed_names}
    txt = (raw_text or "").strip()
    if "```" in txt:
        parts = txt.split("```")
        txt = parts[1] if len(parts) > 1 else txt
        if txt.startswith("json"):
            txt = txt[4:].strip()
    try:
        obj = json.loads(txt)
        cands = obj.get("top3") if isinstance(obj, dict) else []
    except Exception:
        cands = []
    out: List[str] = []
    for c in cands or []:
        k = str(c).strip().lower()
        if k in allowed and k not in out:
            out.append(allowed[k])
        if len(out) == 3:
            break
    return out


def call_gemini_vision(
    img_bytes: bytes,
    prompt: str,
    *,
    model_id: str,
    api_key: str,
    timeout: int = 60,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img_bytes).decode("ascii")}},
            ]
        }],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["candidates"][0]["content"]["parts"][0]["text"]


def evaluate_t2_vlm(
    t2_items: Sequence[Dict[str, Any]],
    closed_names: Sequence[str],
    infer_fn: Callable[[Dict[str, Any], str], str],
    *,
    model_id: str,
) -> Dict[str, Any]:
    """Run closed-set T2 evaluation using injected `infer_fn(item, prompt) -> raw_text`."""
    prompt = build_t2_prompt(closed_names)
    top1 = top3 = 0
    rows: List[Dict[str, Any]] = []
    for item in t2_items:
        raw = infer_fn(item, prompt)
        preds = parse_vlm_top3(raw, closed_names)
        gt = str(item.get("motif") or "").strip().lower()
        if preds[:1] == [gt]:
            top1 += 1
        if gt in preds:
            top3 += 1
        rows.append({"task": "T2", "rid": item["rid"], "group": item.get("group"), "top3": preds})

    n = max(1, len(t2_items))
    t1_acc = round(top1 / n, 4)
    t3_acc = round(top3 / n, 4)
    # Falsification rule from T-117: if top-1 < 30%, VLM is NOT used for motif naming (only frame + composition)
    use_for_naming = t1_acc >= 0.30
    return {
        "date": dt.date.today().isoformat(),
        "model_id": model_id,
        "n": len(t2_items),
        "n_closed_names": len(closed_names),
        "top1": t1_acc,
        "top3": t3_acc,
        "verdict": "teacher_for_naming" if use_for_naming else "frame_and_composition_only",
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--img-dir", default="cps/data/rug_img")
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-pred", default="cps/tools/bench/preds/t117_vlm_t2.jsonl")
    ap.add_argument("--out-report", default="eval_out/t117_vlm_eval.md")
    a = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    assert api_key, "Set GEMINI_API_KEY"
    gold = json.load(open(a.gold, encoding="utf-8"))
    t2 = [g for g in gold.get("T2", []) if g.get("split") == "test"]
    closed_names = sorted({str(g.get("motif") or "").strip().lower() for g in t2 if g.get("motif")})
    if a.limit > 0:
        t2 = t2[: a.limit]

    def _infer(item: Dict[str, Any], prompt: str) -> str:
        p = os.path.join(a.img_dir, f"{item['rid']}.jpg")
        if not os.path.exists(p):
            return "{}"
        return call_gemini_vision(open(p, "rb").read(), prompt, model_id=a.model, api_key=api_key)

    res = evaluate_t2_vlm(t2, closed_names, _infer, model_id=a.model)
    os.makedirs(os.path.dirname(a.out_pred), exist_ok=True)
    with open(a.out_pred, "w", encoding="utf-8") as w:
        for r in res["rows"]:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.makedirs(os.path.dirname(a.out_report), exist_ok=True)
    with open(a.out_report, "w", encoding="utf-8") as w:
        w.write(
            f"# T-117 VLM Falsification Report ({res['date']})\n\n"
            f"- Model: `{res['model_id']}` · Closed vocab: `{res['n_closed_names']}` · Test items: `{res['n']}`\n"
            f"- T2 top-1: `{res['top1']:.3f}` · top-3: `{res['top3']:.3f}`\n"
            f"- Verdict: `{res['verdict']}`\n"
        )
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
