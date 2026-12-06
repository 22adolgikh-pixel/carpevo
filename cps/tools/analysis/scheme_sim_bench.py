# scheme_sim_bench.py — «≈ Похожие схемы»: силуэты (scheme_shape.neighbors, как на сервере) против DINOv3.
# Эталон: схемы Керимова с одинаковым названием (meta.name_az) — «правильные соседи». Пул — все схемы (как в студии).
# Запуск: WORK=<папка data/work> CPS=<папка cps с scheme_shape.py> [DINO=1] python scheme_sim_bench.py
import os, sys, json, time, collections
import numpy as np, cv2

WORK = os.environ.get("WORK", "data/work")
CPS = os.environ.get("CPS", "cps")
OUT = os.environ.get("OUT", ".")
sys.path.insert(0, CPS)
import scheme_shape as SSH

# ---------- схемы и эталон ----------
S = []
for f in sorted(os.listdir(WORK)):
    if not f.endswith(".json"): continue
    try: w = json.load(open(os.path.join(WORK, f), encoding="utf-8"))
    except Exception: continue
    m = w.get("matrix") or {}
    if w.get("kind") in ("photo", "junk") or not m.get("rows"): continue
    S.append({"id": w["id"], "rows": list(m["rows"]), "pal": w.get("palette") or [],
              "name": ((w.get("meta") or {}).get("name_az") or "").strip().lower()})
ids = [s["id"] for s in S]
cnt = collections.Counter(s["name"] for s in S if s["name"])
shape = {s["id"]: SSH.shape_of(s["rows"]) for s in S}
Q = [i for i, s in enumerate(S) if s["name"] and cnt[s["name"]] >= 2 and SSH.descriptor(s["rows"]) is not None]
print(f"схем {len(S)}, запросов {len(Q)} ({len(set(S[i]['name'] for i in Q))} названий)")
NAME = np.array([s["name"] for s in S])


def metrics(score, qs=Q):
    """score: (n, n) — чем больше, тем похожее; диагональ игнорируется"""
    r = collections.defaultdict(list)
    for q in qs:
        sc = score[q].copy(); sc[q] = -1e9
        order = np.argsort(-sc)
        rel = (NAME[order] == NAME[q]) & (order != q)
        npos = int(rel.sum())
        if not npos: continue
        hits = np.nonzero(rel)[0]
        r["top1"].append(float(rel[0])); r["hit5"].append(float(rel[:5].any())); r["hit10"].append(float(rel[:10].any()))
        r["rec10"].append(float(rel[:10].sum()) / npos)
        r["mAP"].append(float(np.mean((np.arange(len(hits)) + 1) / (hits + 1))))
        r["rank1"].append(float(hits[0] + 1))
    o = {k: round(float(np.mean(v)), 3) for k, v in r.items() if k != "rank1"}
    o["med_rank"] = float(np.median(r["rank1"])); o["n"] = len(r["top1"])
    return o


def split(score):
    geo = [q for q in Q if shape[ids[q]] != "other"]; oth = [q for q in Q if shape[ids[q]] == "other"]
    return {"все": metrics(score), "геометрия": metrics(score, geo), "другое (звери, птицы, люди)": metrics(score, oth)}


# ---------- силуэт, как на сервере (без бонуса за смысловой класс) ----------
def sil_score():
    D, wh, ok = [], [], []
    for s in S:
        d = SSH.descriptor(s["rows"])
        ok.append(d is not None)
        D.append(d if d is not None else np.zeros((8, 2 * SSH.N * SSH.N), np.float32))
        wh.append((max(len(r) for r in s["rows"]), len(s["rows"])))
    D = np.stack(D); n = len(S)
    sim = (D[:, 0, :] @ D.reshape(n * 8, -1).T).reshape(n, n, 8).max(2)
    wh = np.array(wh, np.float32)
    asp = np.log(wh[:, 0] / wh[:, 1]); asp = np.minimum(np.abs(asp[:, None] - asp[None, :]), np.abs(asp[:, None] + asp[None, :]))
    g = np.log(np.sqrt(wh[:, 0] * wh[:, 1])); size = np.abs(g[:, None] - g[None, :])
    sc = sim - 0.15 * np.clip(asp, 0, 2) - 0.08 * np.clip(size, 0, 2)
    sc[:, ~np.array(ok)] = -9
    return sc


def chance():
    rng = np.random.default_rng(0); return rng.random((len(S), len(S)))


R = {}
t = time.time(); SIL = sil_score(); R["силуэт (сервер)"] = split(SIL); print("силуэт", f"{time.time() - t:.1f} c")
R["наугад"] = split(chance())


# ---------- картинки схем для DINOv3 ----------
def _rgb(h):
    h = (h or "#000000").lstrip("#")
    try: return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except Exception: return (0, 0, 0)


def render(s, size=224, mode="color"):
    """mode: color — краски палитры; sil — силуэт с залитыми дырами (чёрный на белом)"""
    rows = s["rows"]; h = len(rows); w = max(len(r) for r in rows)
    if mode == "sil":
        m = SSH.silhouette(rows)
        if m is None: m = (SSH._grid(rows) > 0).astype(np.uint8)
        img = np.where(m[:, :, None] > 0, 0, 255).astype(np.uint8).repeat(3, 2)
    else:
        pal = [_rgb(c) for c in s["pal"]] or [(255, 255, 255), (26, 26, 26), (184, 184, 184)]
        img = np.full((h, w, 3), 255, np.uint8)
        for y, r in enumerate(rows):
            for x, ch in enumerate(r):
                if ch == ".": continue
                k = int(ch, 36)
                img[y, x] = pal[k] if 0 < k < len(pal) else (90, 90, 90)
    pad = int(round(max(h, w) * 0.08)); side = max(h, w) + 2 * pad
    can = np.full((side, side, 3), 255, np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2; can[y0:y0 + h, x0:x0 + w] = img
    return cv2.resize(can, (size, size), interpolation=cv2.INTER_NEAREST if side <= size else cv2.INTER_AREA)


if os.environ.get("DINO"):
    import torch, timm
    dev = "cuda" if torch.cuda.is_available() else "cpu"; print("устройство", dev)
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    NETS = {"S": "vit_small_patch16_dinov3.lvd1689m", "B": "vit_base_patch16_dinov3.lvd1689m"}
    E = {}
    for nk, name in NETS.items():
        net = timm.create_model(name, pretrained=True, num_classes=0).to(dev).eval()
        if dev == "cuda": net = net.half()
        for mode in ("color", "sil"):
            imgs = np.stack([render(s, 224, mode) for s in S])
            for pool in ("cls", "mean"):
                E[(nk, mode, pool)] = []
            t = time.time()
            for v in range(8):                                    # 8 поворотов/отражений, как у силуэта
                k, fl = v // 2, v % 2
                a = np.rot90(imgs, k, axes=(1, 2)); a = a[:, :, ::-1] if fl else a
                a = np.ascontiguousarray(a)
                cls_l, mean_l = [], []
                for b in range(0, len(a), 64):
                    x = torch.from_numpy(a[b:b + 64]).to(dev).permute(0, 3, 1, 2).float() / 255
                    x = ((x - MEAN) / STD).to(next(net.parameters()).dtype)
                    with torch.no_grad():
                        tok = net.forward_features(x)
                    npre = getattr(net, "num_prefix_tokens", 1)
                    cls_l.append(tok[:, 0].float().cpu().numpy()); mean_l.append(tok[:, npre:].mean(1).float().cpu().numpy())
                E[(nk, mode, "cls")].append(np.concatenate(cls_l)); E[(nk, mode, "mean")].append(np.concatenate(mean_l))
            print(nk, mode, f"{time.time() - t:.0f} c")
        del net
        if dev == "cuda": torch.cuda.empty_cache()

    def l2(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)

    def dscore(key, tta=True):
        V = l2(np.stack(E[key], 1))                               # (n, 8, F)
        n = len(V)
        if not tta: return V[:, 0] @ V[:, 0].T
        return (V[:, 0] @ V.reshape(n * 8, -1).T).reshape(n, n, 8).max(2)

    def z(sc):
        m = sc.copy(); np.fill_diagonal(m, np.nan)
        mu = np.nanmean(m, 1, keepdims=True); sd = np.nanstd(m, 1, keepdims=True) + 1e-9
        return (sc - mu) / sd

    best = None
    for key in E:
        for tta in (False, True):
            sc = dscore(key, tta); lab = f"DINOv3-{key[0]} {'краски' if key[1] == 'color' else 'силуэт'} {key[2]}{' +8 пов.' if tta else ''}"
            R[lab] = split(sc)
            if best is None or R[lab]["все"]["mAP"] > R[best[0]]["все"]["mAP"]: best = (lab, sc)
    for wgt in (0.3, 0.5, 0.7):
        R[f"силуэт + {best[0]} (вес DINO {wgt})"] = split((1 - wgt) * z(SIL) + wgt * z(best[1]))
    np.savez_compressed(os.path.join(OUT, "scheme_dino_emb.npz"), ids=np.array(ids),
                        **{"_".join(k): np.stack(v, 1).astype(np.float16) for k, v in E.items()})

# ---------- итог ----------
cols = ["top1", "hit5", "hit10", "rec10", "mAP", "med_rank"]
for part in ("все", "геометрия", "другое (звери, птицы, люди)"):
    n = next(iter(R.values()))[part]["n"]
    print(f"\n== {part} (запросов {n}) ==")
    print(f"{'метод':62s} " + " ".join(f"{c:>8s}" for c in cols))
    for lab, v in sorted(R.items(), key=lambda kv: -kv[1][part]["mAP"]):
        print(f"{lab[:62]:62s} " + " ".join(f"{v[part][c]:8.3f}" if c != "med_rank" else f"{v[part][c]:8.0f}" for c in cols))
json.dump(R, open(os.path.join(OUT, "scheme_sim_bench.json"), "w"), ensure_ascii=False, indent=1)
