# T-108 + T-113 Scheme-Photo Bridge Report (Colab T4)

- Model: `vit_small_patch16_dinov3.lvd1689m` · Epochs: `15` · Unfrozen blocks: `2` · Synth v3: `True` · Train pairs: `1749`

## Scheme-to-Photo Evaluation (`n=130` test crops with scheme, `n_unseen=10`)

| Stage | Scheme top-1 | Scheme top-3 | Name top-1 | Name top-3 | Unseen scheme top-1 | Unseen name top-1 / top-3 |
|---|---:|---:|---:|---:|---:|---|
| Frozen baseline | 0.0% | 1.5% | 9.2% | 14.6% | 0.0% | 0.0% / 10.0% |
| Fine-tuned (`T-108 + T-113`) | 48.5% | 70.8% | 56.2% | 77.7% | 50.0% | 50.0% / 80.0% |

## Frozen T2 Benchmark (`n=131`)

- `T2 top-1`: `0.5573` (`95% CI [0.4286–0.6757]`)
- `T2 top-3`: `0.7710` (`95% CI [0.6667–0.8640]`)
