# T-115 Structural School Classifier Report

- Train rugs (non-benchmark, twin-leak excluded): `3342` (`leak_exclude=125`, palette_used=`False` `8/3342`)
- Test T6 evaluated: `25` (frozen `gold.json` test split)
- Selected model saved to `cps/models/school_struct_v1.json`: `struct+dv3_pca128`

## Model Comparison (5-fold GroupKFold by twin cluster & Frozen T6 Test)

| Variant | GKF-5 Acc (7 schools) | GKF-5 BalAcc | GKF-5 Macro-F1 | T6 Test Acc [95% CI] | T6 BalAcc [95% CI] | T6 Macro-F1 |
|---|---:|---:|---:|---|---|---:|
| Structural only (`geom+motifs`) | 0.1765 | 0.2666 | 0.1498 | 0.840 [0.680–0.960] | 0.722 [0.461–0.985] | 0.728 |
| Structural + DINOv3-B PCA-128 | 0.6517 | 0.5880 | 0.5453 | 0.880 [0.760–1.000] | 0.736 [0.484–1.000] | 0.777 |

## Per-School Breakdown (Selected Model)

### 5-fold GroupKFold CV (all 7 schools)
```
              precision    recall  f1-score   support

        baku      0.306     0.434     0.359       228
       ganja      0.453     0.652     0.534        66
      gazakh      0.487     0.632     0.550       277
        guba      0.876     0.725     0.793      1439
    karabakh      0.703     0.683     0.693       934
     shirvan      0.348     0.384     0.365       276
      tabriz      0.460     0.607     0.523       122

    accuracy                          0.652      3342
   macro avg      0.519     0.588     0.545      3342
weighted avg      0.689     0.652     0.665      3342
```

### Frozen T6 Test (`n=25`)
```
              precision    recall  f1-score   support

        baku      1.000     0.500     0.667         2
      gazakh      0.750     1.000     0.857         3
        guba      0.895     0.944     0.919        18
     shirvan      1.000     0.500     0.667         2

    accuracy                          0.880        25
   macro avg      0.911     0.736     0.777        25
weighted avg      0.894     0.880     0.871        25
```
