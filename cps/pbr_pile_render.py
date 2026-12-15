"""T-030: True 8K (7680px) PBR Wool Pile Renderer (`cps/pbr_pile_render.py`).

Generates exact-geometry PBR texture maps directly from a discrete knot matrix
`K (H_knots, W_knots)` and color palette — with ZERO geometric distortion of
the original carpet ornament:
  - `albedo`    (RGB uint8): Ghiordes/Türkbaf two-lobe knot shading, weft-row abrash,
                             spun wool fiber micro-grain, directional nap reflectance.
  - `height`    (L uint8):   Physical pile elevation (two tuft lobes + central cleft + weft valley).
  - `normal`    (RGB uint8): Tangent-space OpenGL normal map computed from pile height gradients.
  - `roughness` (L uint8):   Micro-roughness map (worn crown slightly smoother, deep valleys rougher).

Memory-safe strip-tiled 8K architecture (`render_pbr_tiled`) supports up to 7680px
long side on standard CPU/RAM without OOM, plus optional woven selvedge (`şirazə`)
and warp fringe (`saçaq`), and exports a ready-to-run Blender Cycles PBR setup script.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    from .wool_synth import hex_to_rgb, rows_to_matrix
except ImportError:
    from wool_synth import hex_to_rgb, rows_to_matrix


@dataclass
class PBRRenderConfig:
    target_long_side: int = 2048      # Set to 7680 for true 8K output
    px_per_knot: Optional[int] = None # Overrides target_long_side if set
    abrash_strength: float = 0.045    # Weft-row natural dye lot variation (0..0.15)
    fiber_strength: float = 0.06      # Spun-wool fiber grain amplitude
    nap_light_dir: Tuple[float, float, float] = (0.28, -0.45, 0.85)
    normal_strength: float = 2.6
    age: float = 0.12                 # 0.0 = fresh loom, 1.0 = antique wear
    add_selvedge: bool = False        # Woven side selvedge (şirazə)
    add_fringe: bool = False          # Top/bottom cotton/wool fringe (saçaq)
    seed: int = 42


def _normalize3(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)


def _build_knot_tuft_template(pk: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build a single symmetric Türkbaf (Ghiordes) two-lobe knot height & fiber mask of size (pk, pk)."""
    u = np.linspace(-1.0, 1.0, pk, dtype=np.float32)
    v = np.linspace(-1.0, 1.0, pk, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    # Overlapping wool lobes combed slightly downward along pile nap (avoid hard Lego grid)
    lobe_l = np.exp(-(((uu + 0.36) / 0.56) ** 2 + ((vv - 0.10) / 0.92) ** 2) * 1.15)
    lobe_r = np.exp(-(((uu - 0.36) / 0.56) ** 2 + ((vv - 0.06) / 0.92) ** 2) * 1.15)
    height = 0.42 + 0.58 * np.maximum(lobe_l, lobe_r)

    # Soft horizontal weft transition without dark per-knot trenches
    weft_mask = 1.0 - 0.14 * (vv ** 4)
    height = np.clip(height * weft_mask, 0.0, 1.0)

    # Subtle diagonal fiber orientation
    fiber_phase = (uu * 3.8 + vv * 1.3) * math.pi
    fiber_wave = 0.5 + 0.5 * np.sin(fiber_phase)
    return height.astype(np.float32), fiber_wave.astype(np.float32)


def _compute_normal_map(height: np.ndarray, strength: float = 2.6) -> np.ndarray:
    """Compute tangent-space OpenGL normal map (RGB uint8) from float32 height in [0, 1]."""
    dy, dx = np.gradient(height)
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    rgb = np.stack([(nx * 0.5 + 0.5), (ny * 0.5 + 0.5), (nz * 0.5 + 0.5)], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def compute_px_per_knot(h_knots: int, w_knots: int, cfg: PBRRenderConfig) -> int:
    if cfg.px_per_knot is not None:
        return max(4, int(cfg.px_per_knot))
    long_k = max(1, h_knots, w_knots)
    return max(4, int(round(cfg.target_long_side / float(long_k))))


def render_pbr_maps(
    knot_matrix: np.ndarray,
    palette_hex: Sequence[str],
    cfg: Optional[PBRRenderConfig] = None,
    strip_knots: int = 32,
) -> Dict[str, np.ndarray]:
    """Render physically-based Albedo, Height, Normal, and Roughness maps via strip tiling.

    Args:
        knot_matrix: int array (H_knots, W_knots) with palette indices.
        palette_hex: list of hex colors (`#rrggbb`), indexed by knot_matrix values.
        cfg: PBRRenderConfig (use `target_long_side=7680` for true 8K).
        strip_knots: number of knot rows processed per memory-safe tile strip.

    Returns:
        Dict with keys `albedo` (H,W,3 uint8), `normal` (H,W,3 uint8),
        `roughness` (H,W uint8), `height` (H,W uint8), plus `meta` dict.
    """
    c = cfg or PBRRenderConfig()
    mat = np.asarray(knot_matrix, dtype=np.int32)
    h_k, w_k = mat.shape
    pk = compute_px_per_knot(h_k, w_k, c)
    out_h, out_w = h_k * pk, w_k * pk

    pal_rgb = np.array([hex_to_rgb(hx) for hx in palette_hex], dtype=np.float32)
    if pal_rgb.shape[0] == 0:
        pal_rgb = np.array([[166.0, 44.0, 40.0]], dtype=np.float32)
    safe_mat = np.clip(mat, 0, pal_rgb.shape[0] - 1)

    tuft_h, tuft_fib = _build_knot_tuft_template(pk)
    lx, ly, lz = _normalize3(c.nap_light_dir)

    rng = np.random.default_rng(c.seed)
    # Per-row weft abrash (smooth correlated random walk across rows)
    raw_abrash = rng.normal(0.0, 1.0, size=(h_k, 1)).astype(np.float32)
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32)
    if h_k >= len(kernel):
        smooth_abrash = np.convolve(raw_abrash[:, 0], kernel, mode="same").reshape(h_k, 1)
    else:
        smooth_abrash = raw_abrash
    row_abrash = 1.0 + np.clip(smooth_abrash * c.abrash_strength, -0.18, 0.18)

    albedo_out = np.empty((out_h, out_w, 3), dtype=np.uint8)
    normal_out = np.empty((out_h, out_w, 3), dtype=np.uint8)
    height_out = np.empty((out_h, out_w), dtype=np.uint8)
    rough_out = np.empty((out_h, out_w), dtype=np.uint8)

    for y0 in range(0, h_k, max(1, strip_knots)):
        y1 = min(h_k, y0 + max(1, strip_knots))
        sh = y1 - y0
        sub_mat = safe_mat[y0:y1, :]

        # Base knot color (sh, w_k, 3) with weft-row abrash & subtle per-knot variation
        knot_jitter = rng.uniform(1.0 - 0.03, 1.0 + 0.03, size=(sh, w_k, 1)).astype(np.float32)
        base_k = pal_rgb[sub_mat] * row_abrash[y0:y1, :, None] * knot_jitter

        # Upsample base colors by exact integer factor pk, then add subtle wool-fiber overlap across edges
        base_px = np.repeat(np.repeat(base_k, pk, axis=0), pk, axis=1)
        if pk >= 5:
            # Blend 15% of upper/neighbor knot along the combed nap direction so edges look woven, not Lego
            nap_shift = np.roll(base_px, shift=max(1, pk // 5), axis=0)
            nap_shift[: max(1, pk // 5), :, :] = base_px[: max(1, pk // 5), :, :]
            side_l = np.roll(base_px, shift=1, axis=1)
            side_r = np.roll(base_px, shift=-1, axis=1)
            edge_mix = rng.uniform(0.0, 0.22, size=(sh * pk, w_k * pk, 1)).astype(np.float32)
            base_px = base_px * (1.0 - edge_mix) + (0.6 * nap_shift + 0.2 * side_l + 0.2 * side_r) * edge_mix

        # Tile tuft height and fiber maps across the strip
        h_tile = np.tile(tuft_h, (sh, w_k))
        f_tile = np.tile(tuft_fib, (sh, w_k))

        # Stochastic spun-wool fiber grain (elongated along pile nap) + per-knot variation
        wool_noise = rng.normal(0.0, 1.0, size=(sh * pk, w_k * pk)).astype(np.float32)
        if sh * pk >= 3:
            wool_noise = 0.25 * np.roll(wool_noise, -1, axis=0) + 0.5 * wool_noise + 0.25 * np.roll(wool_noise, 1, axis=0)
        knot_h_var = rng.uniform(0.90, 1.04, size=(sh, w_k)).astype(np.float32)
        knot_h_px = np.repeat(np.repeat(knot_h_var, pk, axis=0), pk, axis=1)
        h_strip = np.clip(h_tile * knot_h_px + wool_noise * 0.055, 0.05, 1.0)
        if c.age > 0:
            h_strip = h_strip * (1.0 - 0.25 * c.age) + 0.12 * c.age

        # Compute gradients & directional nap shading (softer normal & AO for natural wool look)
        dy, dx = np.gradient(h_strip)
        eff_strength = c.normal_strength * 0.65
        nx = -dx * eff_strength
        ny = -dy * eff_strength
        nz = np.ones_like(h_strip, dtype=np.float32)
        inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        nx *= inv_l
        ny *= inv_l
        nz *= inv_l

        ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.42, 1.12)
        ao = 0.84 + 0.16 * h_strip
        fiber_mod = 1.0 + (f_tile - 0.5) * (1.2 * c.fiber_strength) + wool_noise * (0.9 * c.fiber_strength)

        lit_rgb = base_px * (ndotl * ao * fiber_mod)[:, :, None]
        if c.age > 0:
            # Subtle warm patina desaturation with age
            luma = np.mean(lit_rgb, axis=-1, keepdims=True)
            lit_rgb = lit_rgb * (1.0 - 0.18 * c.age) + (luma * np.array([1.03, 0.99, 0.92], dtype=np.float32)) * (0.18 * c.age)

        py0, py1 = y0 * pk, y1 * pk
        albedo_out[py0:py1, :, :] = np.clip(lit_rgb, 0, 255).astype(np.uint8)
        height_out[py0:py1, :] = np.clip(h_strip * 255.0, 0, 255).astype(np.uint8)
        normal_out[py0:py1, :, 0] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        normal_out[py0:py1, :, 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        normal_out[py0:py1, :, 2] = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

        # Roughness: wool is matte (0.68..0.94), slightly smoother on worn tuft crowns
        rough = 0.92 - 0.18 * h_strip - 0.08 * c.age * h_strip
        rough_out[py0:py1, :] = np.clip(rough * 255.0, 120, 250).astype(np.uint8)

    if c.add_selvedge:
        sw = max(4, pk)
        albedo_out[:, :sw] = (albedo_out[:, :sw].astype(np.float32) * 0.72).astype(np.uint8)
        albedo_out[:, -sw:] = (albedo_out[:, -sw:].astype(np.float32) * 0.72).astype(np.uint8)

    if c.add_fringe:
        fh = max(12, pk * 3)
        fringe_top = _make_fringe_strip(out_w, fh, pk, c.seed)
        fringe_bot = np.flipud(_make_fringe_strip(out_w, fh, pk, c.seed + 1))
        albedo_out = np.vstack([fringe_top, albedo_out, fringe_bot])
        pad_h = np.full((fh, out_w), 40, dtype=np.uint8)
        height_out = np.vstack([pad_h, height_out, pad_h])
        pad_r = np.full((fh, out_w), 235, dtype=np.uint8)
        rough_out = np.vstack([pad_r, rough_out, pad_r])
        pad_n = np.full((fh, out_w, 3), [128, 128, 255], dtype=np.uint8)
        normal_out = np.vstack([pad_n, normal_out, pad_n])

    return {
        "albedo": albedo_out,
        "normal": normal_out,
        "roughness": rough_out,
        "height": height_out,
        "meta": {
            "knots_w": w_k,
            "knots_h": h_k,
            "px_per_knot": pk,
            "output_w": int(albedo_out.shape[1]),
            "output_h": int(albedo_out.shape[0]),
            "is_8k": max(albedo_out.shape[0], albedo_out.shape[1]) >= 7000,
        },
    }


def _make_fringe_strip(width: int, height: int, pk: int, seed: int) -> np.ndarray:
    """Generate procedural twisted cotton/wool warp fringe (`saçaq`)."""
    rng = np.random.default_rng(seed)
    strip = np.full((height, width, 3), [245, 241, 234], dtype=np.uint8)
    strand_step = max(3, pk // 2)
    for x in range(0, width, strand_step):
        w = max(1, strand_step // 2)
        shade = int(rng.integers(212, 238))
        tip = int(rng.integers(0, max(1, height // 5)))
        strip[tip:, x:min(width, x + w)] = [shade, shade - 5, shade - 14]
    return strip


def save_pbr_bundle(
    scheme: Dict[str, object],
    out_dir: Path,
    cfg: Optional[PBRRenderConfig] = None,
) -> Dict[str, object]:
    """Render and write `albedo.png`, `normal.png`, `roughness.png`, `height.png`, and `blender_pbr.py`."""
    rows = scheme.get("rows") or []
    palette = scheme.get("palette") or ["#a62c28", "#efe6d2", "#1f3152"]
    mat = rows_to_matrix(rows, w=scheme.get("w"), h=scheme.get("h"))
    maps = render_pbr_maps(mat, palette, cfg=cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    files: Dict[str, str] = {}
    for key in ("albedo", "normal", "roughness", "height"):
        p = out_dir / f"{key}.png"
        Image.fromarray(maps[key]).save(p)
        files[key] = str(p)

    blender_py = out_dir / "blender_pbr.py"
    blender_py.write_text(export_blender_pbr_script(out_dir.name), encoding="utf-8")
    files["blender_script"] = str(blender_py)
    return {"meta": maps["meta"], "files": files}


def export_blender_pbr_script(material_name: str = "Carpevo_8K_Wool") -> str:
    """Generate a headless Blender Cycles Python script wiring the 4 PBR maps to Principled BSDF."""
    return f'''"""Auto-generated Blender Cycles 8K Carpet PBR Material Setup (T-030)."""
import os
import bpy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
mat = bpy.data.materials.new(name={material_name!r})
mat.use_nodes = True
nodes = mat.node_tree.nodes
links = mat.node_tree.links
bsdf = nodes.get("Principled BSDF")

def add_tex(fname, colorspace):
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(os.path.join(BASE_DIR, fname))
    tex.image.colorspace_settings.name = colorspace
    return tex

t_alb = add_tex("albedo.png", "sRGB")
t_nrm = add_tex("normal.png", "Non-Color")
t_rgh = add_tex("roughness.png", "Non-Color")
t_hgt = add_tex("height.png", "Non-Color")

nrm_map = nodes.new("ShaderNodeNormalMap")
nrm_map.inputs["Strength"].default_value = 0.85
disp = nodes.new("ShaderNodeDisplacement")
disp.inputs["Scale"].default_value = 0.008

links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
links.new(t_nrm.outputs["Color"], nrm_map.inputs["Color"])
links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])
links.new(t_hgt.outputs["Color"], disp.inputs["Height"])
out = nodes.get("Material Output")
links.new(disp.outputs["Displacement"], out.inputs["Displacement"])
bsdf.inputs["Sheen Weight"].default_value = 0.45
print("Created PBR carpet material:", mat.name)
'''
