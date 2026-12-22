# T-155 Audit: Recolors, Etalons, SchemeFit Calibration & Pilot Carpets

## 1. Documentation & Scope Check
- `ops/ASSIGNMENTS.md`, `ops/QA.md`, `ops/MODELS.md` and task `T-155` are **not present** in `ops/` on `cps-v5` (present files: `GLOSSARY.md`, `JOURNAL.md`, `ROADMAP.md`, `STATE.md`, `VISION.md`; roadmap covers `T-001..T-154`).
- Audit executed read-only against local repository state without deploying, modifying user data, or calling paid APIs.

## 2. Existing Recolors & Etalons
- Scanned rug cards (`cps/data/rugs/*.json`): `4918`
- Saved `marks[].recolor` across all rug cards: `0`
- Saved `micro.recolor` votes across all rug cards: `0` (rugs: `0`)
- Etalon log `data/recolor_etalons.jsonl`: exists=`False`, records=`0`
- Etalon log `cps/data/recolor_etalons.jsonl`: exists=`False`, records=`0`
- Scheme variants `data/scheme_variants.jsonl`: exists=`False`, records=`0`
- Scheme variants `cps/data/scheme_variants.jsonl`: exists=`False`, records=`0`
- Revision Center recolor queue (`RC.build_recolor_items`): `all_unfiltered=2815`, `rect_hires=1500`, `pending=2815`, `etalon=0`, `bad=0`

## 3. SchemeFit Calibration (`T-130`)
- Model file `cps/models/schemefit_calib_v1.json` exists: `False`
- Active parameters (`DEFAULT_CALIB` fallback): `{"merge_de": 18.0, "thin_pct": 65.0, "outline_dark_bias": 0.0, "palette_adj_penalty": 18.0, "palette_snap_max_de": 28.0, "palette_min_de": 14.0}`
- Known wiring discrepancies:
  - `cps/tools/calibrate_schemefit.py` CLI defaults point to `data/work`, `data/rug_img`, `data/rect` instead of `cps/data/work`, `cps/data/rug_img`, `cps/data/rug_rect`.
  - `cps/studio_extensions.py` (`POST /api/latif/calibrate_schemefit`) passes `rect_dir=Path(DATA) / 'rect'` instead of `Path(DATA) / 'rug_rect'`.

### SchemeFit Dry-Run on Pilot Carpets (Read-Only)
| Rug ID | Pending Marks | Tested | Fit OK | Time (s) | Sample `R²` |
|---|---:|---:|---:|---:|---|
| `azcm_72` | 6 | 3 | 3 | 1.06 | 0.057, 0.058, 0.08 |
| `azr_kuba_perepedil26` | 74 | 3 | 3 | 1.09 | 0.016, 0.064, 0.001 |
| `cm_6638fc4997` | 77 | 3 | 3 | 0.90 | 0.094, 0.161, 0.042 |
| `wikimedia_File_Аран_jpg` | 28 | 3 | 3 | 0.95 | 0.106, 0.083, 0.049 |

## 4. Showcase Pool & Pilot Carpets Readiness (`T-139`, `T-148`, `T-149`, `T-150`)
- Pool (`/Users/dolgikh/carpevo/data/showcase_pool.json`): `23` items, `ready_count=0/23`, `avg_readiness_pct=40%`
- `pilot_ids` header count: `4` (`azr_kuba_perepedil26`, `cm_6638fc4997`, `azcm_72`, `azcm_117`)
- Items with `pilot=True`: `7`

| Pilot Rug ID | School | Readiness | Mode (Twins) | Local Img (`rect`/`raw`) | Marks (`conf`/`sch`/`full`/`prop`) | Missing Steps |
|---|---|---:|---|---|---|---|
| `azcm_72` | karabakh | 57% (4/7) | `open_twin` (1 twins) | Y/Y | 6/6/6/21 | motifs_schemes, recolor_pbr, showcase_ready |
| `azr_kuba_perepedil26` | guba | 57% (4/7) | `reconstruction_2_5d` | Y/N | 94/74/74/3 | motifs_schemes, recolor_pbr, showcase_ready |
| `cm_6638fc4997` | ganja-gazakh | 57% (4/7) | `open_photo` | Y/N | 77/77/0/12 | motifs_schemes, recolor_pbr, showcase_ready |
| `kerimov_vol2_p133_3` | guba | 43% (3/7) | `open_twin` (3 twins) | N/N | 100/100/64/0 | rect_hires, recolor_pbr, description, showcase_ready |
| `azcm_117` | gazakh | 29% (2/7) | `reconstruction_2_5d` | Y/N | 118/0/0/9 | layout_zones, knot_scale, motifs_schemes, recolor_pbr, showcase_ready |
| `intangible_2850_p0124_1` | karabakh | 29% (2/7) | `reconstruction_2_5d` | N/N | 0/0/0/0 | rect_hires, layout_zones, motifs_schemes, recolor_pbr, showcase_ready |
| `wikimedia_File_Аран_jpg` | karabakh | 29% (2/7) | `open_photo` | Y/Y | 82/28/28/0 | rect_hires, layout_zones, recolor_pbr, description, showcase_ready |
