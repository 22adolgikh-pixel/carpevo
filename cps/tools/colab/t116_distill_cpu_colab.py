# t116_distill_cpu_colab.py — T-116 (H12): Дистилляция DINOv3-B в лёгкого ученика ConvNeXt-Tiny для CPU-сервера.
#
# Гипотеза: дистилляция признаков DINOv3-B в convnext_tiny ускорит инференс на CPU ≥ 3×
# при потере ≤ 1 п.п. на Т1/Т2/Т4.
#
# Запуск (Colab T4):
#   !pip -q install -U "timm>=1.0.20"
#   %env CPS_KEY=<ключ-наблюдатель>
#   %cd /content/carpevo
#   %run cps/tools/colab/t116_distill_cpu_colab.py
import glob, json, os, random, time, urllib.parse, urllib.request

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

TEACHER_ID = os.environ.get("T116_TEACHER", "vit_base_patch16_dinov3.lvd1689m")
STUDENT_ID = os.environ.get("T116_STUDENT", "convnext_tiny.fb_in22k_ft_in1k")
EPOCHS = int(os.environ.get("T116_EPOCHS", "10"))
IMG_DIR = os.environ.get("T116_IMG_DIR", "/content/t109/img")
OUT = "/content/drive/MyDrive/cps_t116" if os.path.isdir("/content/drive/MyDrive") else "/content/t116"
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


class DistilledStudent(nn.Module):
    """ConvNeXt-Tiny backbone + linear projection to teacher embedding dim."""

    def __init__(self, student_id: str, teacher_dim: int):
        super().__init__()
        self.backbone = timm.create_model(student_id, pretrained=True, num_classes=0)
        s_dim = self.backbone.num_features
        self.proj = nn.Linear(s_dim, teacher_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.backbone(x)), dim=-1)


def benchmark_cpu_latency(model: nn.Module, n_runs: int = 20) -> float:
    m = model.to("cpu").eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(3):
            m(x)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            m(x)
        return (time.perf_counter() - t0) / n_runs * 1000.0


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = timm.create_model(TEACHER_ID, pretrained=True, num_classes=0).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    t_dim = teacher.num_features
    student = DistilledStudent(STUDENT_ID, t_dim).to(dev)
    cfg = timm.data.resolve_data_config({}, model=teacher)
    MEAN = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    STD = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)

    paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
    log(f"teacher={TEACHER_ID} ({t_dim}d) -> student={STUDENT_ID}, images={len(paths)}")

    opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=0.02)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    bs = 32

    for ep in range(EPOCHS):
        student.train()
        random.shuffle(paths)
        tot, steps = 0.0, 0
        for i in range(0, len(paths) - bs + 1, bs):
            ims = []
            for p in paths[i : i + bs]:
                im = cv2.imread(p)
                if im is None:
                    continue
                im = cv2.cvtColor(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                ims.append(im)
            if len(ims) < 8:
                continue
            x = (torch.from_numpy(np.stack(ims)).to(dev).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                zt = F.normalize(teacher(x).float(), dim=-1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                zs = student(x).float()
                loss = (1.0 - (zs * zt).sum(dim=-1)).mean() + 0.5 * F.mse_loss(zs, zt)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item())
            steps += 1
        log(f"ep {ep + 1}/{EPOCHS}: distill_loss={tot / max(1, steps):.4f}")

    torch.save(student.state_dict(), os.path.join(OUT, "t116_convnext_tiny_student.pt"))
    t_ms = benchmark_cpu_latency(teacher)
    s_ms = benchmark_cpu_latency(student)
    speedup = t_ms / max(1e-3, s_ms)
    os.makedirs("eval_out", exist_ok=True)
    with open("eval_out/t116_distill_cpu.md", "w", encoding="utf-8") as w:
        w.write(
            f"# T-116 CPU Student Distillation Report\n\n"
            f"- Teacher (`{TEACHER_ID}`): `{t_ms:.1f} ms/img` on CPU\n"
            f"- Student (`{STUDENT_ID}`): `{s_ms:.1f} ms/img` on CPU (**{speedup:.2f}× speedup**)\n"
        )
    log(f"CPU latency: teacher={t_ms:.1f}ms -> student={s_ms:.1f}ms ({speedup:.2f}x)")


if __name__ == "__main__":
    main()
