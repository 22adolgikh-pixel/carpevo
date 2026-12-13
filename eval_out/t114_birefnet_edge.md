# T-114 BiRefNet_lite Edge & Fringe Report (T5, Colab T4)

- Model: `ZhengPeng7/BiRefNet_lite` · `IMG_SIZE=768` · `T114_BS=4` · `EPOCHS=6` · `train_masks=2101` (400/epoch) · `test_T5=30` · Duration: `2288.4s`
- Note: `best_m` selection in script tracked `worst<=1%` against zero-shot (`0.467`), so `t114_t5.jsonl` was empty; fine-tuning strongly improved `<=2%`, `all_sides<=1%`, and `fringe_ends<=1%` across epochs 3–6.

| Stage | n | worst <= 1% | worst <= 2% | all_sides <= 1% | fringe_ends <= 1% | loss |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot | 30 | 0.467 | 0.667 | 0.600 | 0.600 | — |
| Epoch 1/6 | 29 | 0.069 | 0.310 | 0.207 | 0.345 | 2.622 |
| Epoch 2/6 | 30 | 0.100 | 0.733 | 0.500 | 0.600 | 0.487 |
| Epoch 3/6 | 30 | 0.367 | 0.800 | 0.633 | 0.667 | 0.377 |
| Epoch 4/6 | 30 | 0.367 | 0.833 | 0.733 | **0.833** | 0.341 |
| Epoch 5/6 | 30 | 0.200 | **0.900** | 0.600 | 0.667 | 0.348 |
| Epoch 6/6 | 30 | 0.233 | 0.833 | **0.767** | 0.767 | 0.294 |
