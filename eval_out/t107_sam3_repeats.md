# T-107 SAM 3 Exemplar Repeat Detection Report (T1, Colab T4)

- Model: `facebook/sam3` (`S3_MAXSIDE=2048`, `fp16` autocast) · Total T1 groups: `116` (`99` test / `32` carpets, `17` dev) · Duration: `204s`
- Best dev threshold: `0.70` (`precision=0.445`, `recall=0.651`, `F1=0.529`)

## Frozen Test Benchmark (`T1`, `n=99` groups, `32` carpets)

| System | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] |
|---|---|---|---|
| `Latif` (история карточек) | `0.528` `[0.323–0.781]` | `0.678` `[0.506–0.836]` | `0.594` `[0.396–0.796]` |
| `SAM 3` (1 exemplar, zero-shot) | `0.429` `[0.341–0.537]` | `0.317` `[0.215–0.447]` | `0.365` `[0.280–0.441]` |

- Paired bootstrap (`p(SAM 3 не лучше Latif)`): `F1 p=0.994`, `recall p=1.000`, `precision p=0.791`.
- **Вывод (H3):** В zero-shot режиме по 1 рамке-образцу без дообучения и без DINOv3 пост-фильтрации SAM 3 уступает историческому Latif (`F1 0.365` против `0.594`; на `S3_MAXSIDE=2048` на T4 также возможен единичный OOM на первом крупном кадре).
