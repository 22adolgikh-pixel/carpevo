# field_net.py — локальная нейросеть определения границы центрального поля ковра и наличия каймы (has_border / nofield).
#
# Обучена по гибридной схеме Teacher -> Student (cps/tools/colab/field_net_train_colab.py):
#   - 329 ручных разметок поля из студии (вес 2.0) + 500 псевдо-эталонов Волны 1 от gemini-3.7-flash (вес 1.0)
#   - Архитектура: ResNet34 + 1D-профили вдоль X/Y (384x384), 4-way TTA, экспорт в CPU TorchScript (field_net_v1.pt).
#   - Инференс: ~0.25 с на CPU (4-way TTA ~0.9 с), без зависимости от timm — нужны только torch, numpy, cv2 (уже есть в студии).
#
# Поиск весов: DATA/field_net_v{N}.pt или cps/models/field_net_v{N}.pt (в стиле corner_refine.py).
# Нет torch или весов — available() == False, студия работает по-прежнему на эвристике rug_mesh.
import os
import threading
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CPS_DATA") or os.path.join(HERE, "data")
DRIVES = {
    2: {"pt": "1BmRvVhePcVwWJnf5PK04zD4W7LjvboSS"},
    1: {"pt": "14_Xc_UCjeY_UX-b1E19njRLCL84VaWkS"},
}
IMG_SIZE = 384
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

_lock = threading.Lock()
_S = {"net": None, "tried": False, "path": None, "err": ""}


def _find_weights():
    for v in (3, 2, 1):
        for p in (
            os.path.join(DATA, f"field_net_v{v}.pt"),
            os.path.join(HERE, "models", f"field_net_v{v}.pt"),
        ):
            if os.path.exists(p):
                return p
    return None


def fetch(force=False):
    """Скачать веса field_net_v2.pt (или v1) с Google Drive в DATA (нужен доступ «по ссылке»)."""
    try:
        from rugs import drive_fetch
        for v in (2, 1):
            dst = os.path.join(DATA, f"field_net_v{v}.pt")
            if os.path.exists(dst) and not force:
                return True
            try:
                drive_fetch(DRIVES[v]["pt"], dst + ".part")
                os.replace(dst + ".part", dst)
                _S["tried"] = False
                _S["net"] = None
                _S["err"] = ""
                return True
            except Exception as e:
                _S["err"] = f"v{v}: " + str(e)[:180]
    except Exception as e:
        _S["err"] = str(e)[:200]
    return False


def _load():
    if _S["tried"]:
        return _S["net"]
    with _lock:
        if _S["tried"]:
            return _S["net"]
        _S["tried"] = True
        try:
            import torch
            p = _find_weights()
            if (p is None or "_v2" not in p) and fetch():
                p = _find_weights()
            if p:
                net = torch.jit.load(p, map_location="cpu")
                net.eval()
                _S["net"] = net
                _S["path"] = p
        except Exception as e:
            _S["err"] = str(e)[:200]
    return _S["net"]


def available():
    """True, если torch и веса field_net_v*.pt доступны локально."""
    return _load() is not None


def status():
    _load()
    return {"available": _S["net"] is not None, "path": _S["path"], "err": _S["err"]}


def _prep_rgb(img_rgb):
    import cv2
    arr = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    t = arr.astype(np.float32).transpose(2, 0, 1) / 255.0
    return (t - MEAN) / STD


def predict(img_bgr, tta=True, n_pts=24, thr=0.5):
    """Предсказать границу поля по выпрямленному фото ковра (BGR numpy array, как cv2.imread).

    Возвращает dict:
      - has_border: bool (True если есть кайма, False если nofield)
      - prob: float (вероятность наличия каймы 0..1)
      - box: [x0, y0, x1, y1] в долях 0..1 (или None если not has_border)
      - smax_pct: float (макс. разброс TTA по 4 сторонам в % — метрика уверенности как в corner_tta)
      - curves: dict {'left', 'right', 'top', 'bot'} в пикселях исходного img_bgr (формат layout.field.curves в cps/rugs.py)
      - w, h: размеры исходного img_bgr
    """
    net = _load()
    if net is None:
        return None
    import torch
    h, w = img_bgr.shape[:2]
    rgb = img_bgr[:, :, ::-1].copy()

    if tta:
        variants = [
            (rgb, False, False),
            (rgb[:, ::-1, :].copy(), True, False),
            (rgb[::-1, :, :].copy(), False, True),
            (rgb[::-1, ::-1, :].copy(), True, True),
        ]
    else:
        variants = [(rgb, False, False)]

    batch = torch.from_numpy(np.stack([_prep_rgb(im) for im, _, _ in variants], axis=0))
    with torch.no_grad():
        logits, boxes = net(batch)
        probs = torch.sigmoid(logits).cpu().numpy()
        boxes = boxes.cpu().numpy()

    unflipped = []
    for (_, hf, vf), b in zip(variants, boxes):
        x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if hf:
            x0, x1 = 1.0 - x1, 1.0 - x0
        if vf:
            y0, y1 = 1.0 - y1, 1.0 - y0
        unflipped.append([x0, y0, x1, y1])

    unflipped = np.array(unflipped, dtype=np.float32)
    box = np.clip(unflipped.mean(axis=0), 0.0, 1.0).tolist()
    smax_pct = float(unflipped.std(axis=0).max() * 100.0) if tta else 0.0
    prob = float(probs.mean())
    has_border = prob >= float(thr)

    curves = None
    if has_border:
        x0, y0, x1, y1 = box
        curves = {
            "left": [round(x0 * w, 1)] * n_pts,
            "right": [round((1.0 - x1) * w, 1)] * n_pts,
            "top": [round(y0 * h, 1)] * n_pts,
            "bot": [round((1.0 - y1) * h, 1)] * n_pts,
        }

    return {
        "has_border": has_border,
        "prob": round(prob, 4),
        "box": [round(v, 5) for v in box] if has_border else None,
        "smax_pct": round(smax_pct, 2),
        "curves": curves,
        "w": int(w),
        "h": int(h),
        "src": "field_net_v2" if (_S.get("path") and "_v2" in _S["path"]) else "field_net_v1",
    }
