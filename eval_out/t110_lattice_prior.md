# T-110 Lattice Prior Evaluation (dev_set)

- Dev carpets evaluated: `10` (`has_lattice=True` on `4/10`)
- T1 dev groups evaluated: `17` (total non-exemplar targets: `106`)
- All T1 dev groups @ IoU>=0.35: Precision `0.593` · Recall `0.509` · F1 `0.548` (`54/106` hits, `91` cands)
- All T1 dev groups @ IoU>=0.50: Precision `0.451` · Recall `0.387` · F1 `0.416` (`41/106` hits)
- Repeating-lattice subset only @ IoU>=0.35: Precision `0.593` · Recall `0.761` · F1 `0.667` (`54/71` hits, `91` cands)

## Per-Carpet Lattice Detection (`dev_set`)

| rug_id | img | has_lattice | score | v1 | v2 | T1_groups | reason |
|---|---|---|---:|---|---|---:|---|
| azerbaycan_xalchalari_qarabag_qrupu_p0096_1 | rect | True | 0.478 | [0.33333, 0.35714] | [-0.33939, 0.36607] | 2 | ok |
| azr_kuba_perepedil51 | rect | True | 0.304 | [0.07874, 0.0] | [0.0, 0.09375] | 0 | ok |
| azr_kuba_perepedil55 | rect | False | 0.000 | — | — | 9 | no_periodic_basis |
| azr_kuba_perepedil6 | rect | False | 0.000 | — | — | 0 | no_periodic_basis |
| azr_kuba_shirvan_medallion182 | rect | True | 0.352 | [0.00625, 0.27679] | [-0.63125, 0.00893] | 0 | ok |
| azr_kuba_shirvan_medallion185 | rect | False | 0.000 | — | — | 0 | no_periodic_basis |
| azr_kuba_sumakh21 | rect | False | 0.000 | — | — | 2 | no_periodic_basis |
| azr_kuba_sumakh86 | rect | False | 0.000 | — | — | 0 | no_periodic_basis |
| cm_89e428ea9c | rect | True | 0.749 | [0.0, 0.09821] | [0.37607, 0.0] | 3 | ok |
| intangible_2849_p0076_1 | rect | False | 0.000 | — | — | 1 | no_periodic_basis |

## Per-Group T1 Candidates (`dev_set`)

| rug_id | group | zone | has_lattice | cands | gt | hits@0.35 | prec@0.35 | rec@0.35 | hits@0.50 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| azerbaycan_xalchalari_qarabag_qrupu_p0096_1 | mmxaojnap | field | True | 2 | 7 | 2 | 1.000 | 0.286 | 2 |
| azerbaycan_xalchalari_qarabag_qrupu_p0096_1 | mmxaoqc6j | field | True | 2 | 4 | 2 | 1.000 | 0.500 | 2 |
| azr_kuba_perepedil55 | gm1796211684659x0 | other | False | 0 | 6 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_perepedil55 | gm1796211684672x1 | other | False | 0 | 6 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_perepedil55 | gm1796211684684x3 | other | False | 0 | 2 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_perepedil55 | gm1796211684688x6 | other | False | 0 | 3 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_perepedil55 | gm1796211684689x7 | other | False | 0 | 3 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_perepedil55 | gm1796211719487x0 | other | False | 0 | 2 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_perepedil55 | gm1796211719493x1 | other | False | 0 | 1 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_perepedil55 | gm1796211719503x6 | other | False | 0 | 2 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_perepedil55 | gm1796211719506x7 | other | False | 0 | 3 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_sumakh21 | gm1795699933188x1 | other | False | 0 | 1 | 0 | 0.000 | 0.000 | 0 |
| azr_kuba_sumakh21 | gm1795806293816x3 | other | False | 0 | 5 | 0 | 0.000 | 0.000 | 0 |
| cm_89e428ea9c | mmxaiy71y | field | True | 29 | 29 | 23 | 0.793 | 0.793 | 15 |
| cm_89e428ea9c | mmxaj0v9m | field | True | 29 | 15 | 14 | 0.483 | 0.933 | 14 |
| cm_89e428ea9c | mmxaj3ayz | field | True | 29 | 16 | 13 | 0.448 | 0.812 | 8 |
| intangible_2849_p0076_1 | gclker_t202_f01_intangible_2 | other | False | 0 | 1 | 0 | 0.000 | 0.000 | 0 |
