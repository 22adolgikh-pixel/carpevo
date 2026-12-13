"""T-117 (H13): VLM (Gemini Flash/Pro) falsification benchmark on T2 closed-set motif naming & frame triage.

    GEMINI_API_KEY=... python3 -m cps.tools.eval_t117_vlm \
        --model gemini-2.5-flash --gold cps/tools/bench/gold.json \
        --img-dir cps/data/rug_img --out-pred cps/tools/bench/preds/t117_vlm_t2.jsonl
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import io
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

from cps.tools.bench import score as bench_score


def _load_env_key(var_name: str = "GEMINI_API_KEY") -> str:
    val = os.environ.get(var_name, "").strip()
    if val:
        return val
    env_path = os.path.join(os.getcwd(), ".env")
    if os.path.exists(env_path):
        for line in open(env_path, encoding="utf-8"):
            s = line.strip()
            if s.startswith(f"{var_name}="):
                return s.split("=", 1)[1].strip().strip("\"'")
    return ""


def _ssl_context() -> Optional[ssl.SSLContext]:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


def crop_motif_jpeg(img_path: str, box: Optional[Sequence[float]], *, margin: float = 0.15, min_side: int = 160) -> bytes:
    """Crop normalized [x, y, w, h] motif box with context margin as JPEG bytes."""
    if not box or len(box) != 4:
        return open(img_path, "rb").read()
    from PIL import Image

    with Image.open(img_path) as im_raw:
        im = im_raw.convert("RGB")
        W, H = im.size
        x, y, w, h = [float(v) for v in box]
        x0 = max(0, int(round((x - margin * w) * W)))
        y0 = max(0, int(round((y - margin * h) * H)))
        x1 = min(W, max(x0 + 2, int(round((x + w * (1.0 + margin)) * W))))
        y1 = min(H, max(y0 + 2, int(round((y + h * (1.0 + margin)) * H))))
        crop = im.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        if max(cw, ch) < min_side:
            scale = min_side / max(1, max(cw, ch))
            crop = crop.resize((max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))), Image.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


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
    retries: int = 3,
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
    raw_body = json.dumps(payload).encode("utf-8")
    ctx = _ssl_context()
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=raw_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
            for pt in parts:
                if not pt.get("thought") and isinstance(pt.get("text"), str):
                    return pt["text"]
            return parts[0].get("text", "{}") if parts else "{}"
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    if last_err:
        raise last_err
    return "{}"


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
    raw_rows: List[Dict[str, Any]] = []
    for item in t2_items:
        raw = infer_fn(item, prompt)
        preds = parse_vlm_top3(raw, closed_names)
        gt = str(item.get("motif") or item.get("name") or "").strip().lower()
        if preds[:1] == [gt]:
            top1 += 1
        if gt in preds:
            top3 += 1
        rows.append({"task": "T2", "rid": item["rid"], "group": item.get("group"), "top3": preds})
        raw_rows.append({"rid": item["rid"], "group": item.get("group"), "gt": gt, "top3": preds, "raw": raw})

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
        "raw_rows": raw_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--img-dir", default="cps/data/rug_img")
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--note", default="")
    ap.add_argument("--out-pred", default="cps/tools/bench/preds/t117_vlm_t2.jsonl")
    ap.add_argument("--out-raw", default="cps/tools/bench/preds/t117_vlm_raw.jsonl")
    ap.add_argument("--out-report", default="eval_out/t117_vlm_eval.md")
    a = ap.parse_args()

    api_key = _load_env_key("GEMINI_API_KEY")
    assert api_key, "Set GEMINI_API_KEY"
    gold = json.load(open(a.gold, encoding="utf-8"))
    t2 = [g for g in gold.get("T2", []) if g.get("split") == "test"]
    closed_names = sorted({
        str(g.get("motif") or g.get("name") or "").strip().lower()
        for g in t2
        if (g.get("motif") or g.get("name"))
    })
    if a.limit > 0:
        t2 = t2[: a.limit]

    cached_raw: Dict[tuple, str] = {}
    if a.out_raw and os.path.exists(a.out_raw):
        for line in open(a.out_raw, encoding="utf-8"):
            s = line.strip()
            if s:
                obj = json.loads(s)
                if obj.get("raw") and obj.get("raw") != "{}":
                    cached_raw[(obj.get("rid"), obj.get("group"))] = obj["raw"]

    prompt = build_t2_prompt(closed_names)
    lock = threading.Lock()
    errors = 0

    def _fetch_one(item: Dict[str, Any]) -> None:
        nonlocal errors
        key = (item.get("rid"), item.get("group"))
        if key in cached_raw:
            return
        p = os.path.join(a.img_dir, f"{item['rid']}.jpg")
        if not os.path.exists(p):
            with lock:
                errors += 1
            return
        try:
            img_bytes = crop_motif_jpeg(p, item.get("box"))
            raw = call_gemini_vision(img_bytes, prompt, model_id=a.model, api_key=api_key)
            with lock:
                cached_raw[key] = raw
                if a.out_raw:
                    os.makedirs(os.path.dirname(a.out_raw), exist_ok=True)
                    with open(a.out_raw, "a", encoding="utf-8") as rw:
                        rw.write(json.dumps({"rid": item["rid"], "group": item.get("group"), "raw": raw}, ensure_ascii=False) + "\n")
                if len(cached_raw) % 20 == 0:
                    print(f"[T-117] progress: {len(cached_raw)}/{len(t2)}", flush=True)
        except Exception as exc:
            with lock:
                errors += 1
            print(f"[T-117] error on {item['rid']} {item.get('group')}: {exc}", flush=True)

    pending = [it for it in t2 if (it.get("rid"), it.get("group")) not in cached_raw]
    if pending:
        if a.workers > 1:
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                list(ex.map(_fetch_one, pending))
        else:
            for it in pending:
                _fetch_one(it)

    def _infer(item: Dict[str, Any], _prompt: str) -> str:
        return cached_raw.get((item.get("rid"), item.get("group")), "{}")

    res = evaluate_t2_vlm(t2, closed_names, _infer, model_id=a.model)
    os.makedirs(os.path.dirname(a.out_pred), exist_ok=True)
    with open(a.out_pred, "w", encoding="utf-8") as w:
        for r in res["rows"]:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.out_raw:
        os.makedirs(os.path.dirname(a.out_raw), exist_ok=True)
        with open(a.out_raw, "w", encoding="utf-8") as rw:
            for r in res["raw_rows"]:
                rw.write(json.dumps(r, ensure_ascii=False) + "\n")

    scored = bench_score.score(gold, {"T2": res["rows"]}, "test", tasks=("T2",)).get("T2") if a.limit == 0 else None
    ci_str = ""
    if scored and scored.get("ci95"):
        c1 = scored["ci95"].get("top1", (res["top1"], res["top1"]))
        c3 = scored["ci95"].get("top3", (res["top3"], res["top3"]))
        ci_str = f"- Bootstrap 95% CI (by carpet): top-1 `[{c1[0]:.3f}–{c1[1]:.3f}]` · top-3 `[{c3[0]:.3f}–{c3[1]:.3f}]`\n"
    note_str = f"- Note: {a.note}\n" if a.note else ""

    os.makedirs(os.path.dirname(a.out_report), exist_ok=True)
    with open(a.out_report, "w", encoding="utf-8") as w:
        w.write(
            f"# T-117 VLM Falsification Report ({res['date']})\n\n"
            f"- Model: `{res['model_id']}` · Closed vocab: `{res['n_closed_names']}` · Test items: `{res['n']}` · Errors/missing: `{errors}`\n"
            f"{note_str}"
            f"- T2 top-1: `{res['top1']:.3f}` · top-3: `{res['top3']:.3f}`\n"
            f"{ci_str}"
            f"- Verdict: `{res['verdict']}` (threshold top-1 >= 0.300 for motif naming)\n"
        )
    summary = {k: v for k, v in res.items() if k not in ("rows", "raw_rows")}
    summary["errors"] = errors
    if scored:
        summary["ci95"] = scored["ci95"]
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
