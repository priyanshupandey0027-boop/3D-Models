"""
Procedural high-resolution PBR texture generator (PNG bytes in memory).
Produces realistic albedo, normal, and metallic-roughness maps using numpy, scipy, and PIL.
"""
import io
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image


def _fbm_2d(h, w, scales, weights, seed=42, tileable=True):
    """Multi-octave smooth value noise in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    w_sum = 0.0
    for sc, wt in zip(scales, weights):
        gh = max(2, int(sc))
        gw = max(2, int(sc * w / h))
        grid = rng.random((gh, gw), dtype=np.float32)
        if tileable:
            img = Image.fromarray((grid * 255).astype(np.uint8), mode="L")
            up = np.asarray(img.resize((w, h), resample=Image.BICUBIC), dtype=np.float32) / 255.0
            sigma = max(0.8, min(h, w) / max(sc * 3.0, 1.0))
            up = gaussian_filter(up, sigma=sigma, mode="wrap")
        else:
            img = Image.fromarray((grid * 255).astype(np.uint8), mode="L")
            up = np.asarray(img.resize((w, h), resample=Image.BICUBIC), dtype=np.float32) / 255.0
        acc += up * wt
        w_sum += wt
    acc /= max(w_sum, 1e-6)
    mn, mx = float(acc.min()), float(acc.max())
    if mx > mn:
        acc = (acc - mn) / (mx - mn)
    return acc


def _height_to_normal(height, strength=2.0, wrap=True):
    """Convert scalar heightfield [0..1] to tangent-space RGB normal map [0..255]."""
    mode = "wrap" if wrap else "nearest"
    if wrap:
        dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
        dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
    else:
        dx = np.gradient(height, axis=1)
        dy = np.gradient(height, axis=0)
    nx = -dx * strength
    ny = dy * strength  # glTF OpenGL tangent-space (+Y up)
    nz = np.ones_like(height)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rgb = np.stack([
        (nx / norm * 0.5 + 0.5),
        (ny / norm * 0.5 + 0.5),
        (nz / norm * 0.5 + 0.5),
    ], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _to_png_bytes(arr, mode=None):
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def _gauss2d(u, v, u0, v0, su, sv):
    du = ((u - u0 + 0.5) % 1.0) - 0.5
    dv = v - v0
    return np.exp(-0.5 * ((du / su) ** 2 + (dv / sv) ** 2))


def generate_face_textures(size=1024, y_min=1.39, y_max=1.715):
    """
    Generate matched albedo, normal, and metallicRoughness PNGs for the cylindrical-polar head UV.
    UV convention matching realistic_mesh.py:
      u = (theta + pi) / (2*pi) -> theta = 0 (front +Z) is at u = 0.5
      v = (y - y_min) / (y_max - y_min) -> v=0 is bottom (neck base), v=1 is top (crown)
    Image array row 0 is v=1 (top), row h-1 is v=0 (bottom).
    """
    h = w = size
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]  # row 0 -> v=1

    # Convert UV back to approximate cylindrical coordinates for exact feature alignment
    theta = (u - 0.5) * (2.0 * math.pi)
    y = y_min + v * (y_max - y_min)
    # Approximate horizontal coordinate on the face (for radius ~0.075 m)
    x_approx = np.sin(theta) * 0.076

    # Warm olive-peach fair-medium realistic skin base
    base_r = np.full((h, w), 0.875, dtype=np.float32)
    base_g = np.full((h, w), 0.705, dtype=np.float32)
    base_b = np.full((h, w), 0.605, dtype=np.float32)

    # Organic subsurface / melanin mottling
    mottle = _fbm_2d(h, w, [6, 14, 32, 72], [0.45, 0.28, 0.17, 0.10], seed=101, tileable=True)
    mottle_fine = _fbm_2d(h, w, [48, 110, 220], [0.5, 0.3, 0.2], seed=202, tileable=True)
    pore_noise = _fbm_2d(h, w, [140, 260, 420], [0.35, 0.35, 0.30], seed=303, tileable=True)

    # Subtle warmth/redness/olive variation across skin
    base_r += (mottle - 0.5) * 0.055 + (mottle_fine - 0.5) * 0.025
    base_g += (mottle - 0.5) * 0.045 + (mottle_fine - 0.5) * 0.022
    base_b += (mottle - 0.5) * 0.040 + (mottle_fine - 0.5) * 0.018

    # Delicate natural micro-redness on cheeks, nose tip, chin, ears, upper forehead
    front_mask = np.clip(np.cos(theta), 0.0, 1.0) ** 2
    blush_l = np.exp(-0.5 * (((x_approx - 0.040) / 0.022) ** 2 + ((y - 1.556) / 0.019) ** 2)) * front_mask
    blush_r = np.exp(-0.5 * (((x_approx + 0.040) / 0.022) ** 2 + ((y - 1.556) / 0.019) ** 2)) * front_mask
    nose_blush = np.exp(-0.5 * ((x_approx / 0.014) ** 2 + ((y - 1.547) / 0.011) ** 2)) * front_mask
    chin_blush = np.exp(-0.5 * ((x_approx / 0.020) ** 2 + ((y - 1.486) / 0.013) ** 2)) * front_mask
    neck_shadow = np.clip((1.485 - y) / 0.065, 0.0, 1.0) * np.exp(-0.5 * (theta / 1.1) ** 2) * 0.16

    blush = np.clip(blush_l + blush_r + 0.55 * nose_blush + 0.25 * chin_blush, 0.0, 1.0)
    base_r += blush * 0.045
    base_g -= blush * 0.070
    base_b -= blush * 0.055

    # Natural under-chin / jawline soft ambient occlusion shading
    base_r *= (1.0 - neck_shadow * 0.55)
    base_g *= (1.0 - neck_shadow * 0.65)
    base_b *= (1.0 - neck_shadow * 0.68)

    # Subtle tiny freckles across nose bridge & upper cheeks
    rng = np.random.default_rng(777)
    freckle_mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(95):
        fx = rng.uniform(-0.048, 0.048)
        fy = rng.uniform(1.548, 1.578)
        if abs(fx) > 0.014 and fy > 1.572:
            continue
        ftheta = math.asin(np.clip(fx / 0.076, -0.95, 0.95))
        fu = ftheta / (2.0 * math.pi) + 0.5
        fv = (fy - y_min) / (y_max - y_min)
        rad = rng.uniform(0.0009, 0.0018)
        amp = rng.uniform(0.25, 0.55)
        freckle_mask += amp * _gauss2d(u, v, fu, fv, rad, rad * 1.15)
    freckle_mask = np.clip(freckle_mask, 0.0, 0.65)
    base_r -= freckle_mask * 0.16
    base_g -= freckle_mask * 0.21
    base_b -= freckle_mask * 0.22

    # Soft warm eyeshadow & upper eyelid crease + delicate eyeliner
    shadow_mask = np.zeros((h, w), dtype=np.float32)
    liner_mask = np.zeros((h, w), dtype=np.float32)
    undereye_ao = np.zeros((h, w), dtype=np.float32)
    for side in (-1.0, 1.0):
        # Eye angle approx atan2(side * 0.031, 0.068)
        ec_x = side * 0.031
        ec_y = 1.588
        dx_e = (x_approx - ec_x) * side
        # Gentle almond arch y curve
        arch_y = ec_y + 0.0020 * (dx_e / 0.015) + 0.0068 * np.clip(1.0 - (dx_e / 0.016) ** 2, 0.0, 1.0)
        # Soft bronze-taupe eyeshadow above eye
        shadow_mask += np.exp(-0.5 * ((dx_e / 0.017) ** 2 + ((y - (arch_y + 0.006)) / 0.0065) ** 2)) * front_mask
        # Subtle warm lower lashline shading
        low_y = ec_y + 0.0012 * (dx_e / 0.015) - 0.0052 * np.clip(1.0 - (dx_e / 0.015) ** 2, 0.0, 1.0)
        undereye_ao += np.exp(-0.5 * ((dx_e / 0.014) ** 2 + ((y - low_y) / 0.0028) ** 2)) * front_mask
        # Crisp dark espresso eyeliner right on upper lash line
        liner_mask += np.exp(-0.5 * ((dx_e / 0.0165) ** 2 + ((y - arch_y) / 0.0016) ** 2)) * front_mask

    base_r -= shadow_mask * 0.14 + undereye_ao * 0.08
    base_g -= shadow_mask * 0.19 + undereye_ao * 0.10
    base_b -= shadow_mask * 0.21 + undereye_ao * 0.09

    liner_mask = np.clip(liner_mask, 0.0, 1.0)
    base_r = base_r * (1.0 - liner_mask * 0.88) + 0.06 * liner_mask * 0.88
    base_g = base_g * (1.0 - liner_mask * 0.88) + 0.04 * liner_mask * 0.88
    base_b = base_b * (1.0 - liner_mask * 0.88) + 0.04 * liner_mask * 0.88

    # Soft painted eyebrow base (underneath the 3D individual brow hairs)
    brow_mask = np.zeros((h, w), dtype=np.float32)
    for side in (-1.0, 1.0):
        # Arch peak around |x| = 0.036, tapering smoothly to tail at 0.052
        dx_b = (x_approx - side * 0.031) * side
        in_span = np.exp(-0.5 * (dx_b / 0.019) ** 4)
        brow_y = 1.608 + 0.0065 * np.exp(-0.5 * ((dx_b - 0.007) / 0.010) ** 2) - 0.004 * np.clip(dx_b / 0.02, 0.0, 1.0)
        thickness = 0.0032 * np.clip(1.0 - 0.48 * np.clip(dx_b / 0.018, 0.0, 1.0), 0.3, 1.0)
        brow_mask += in_span * np.exp(-0.5 * ((y - brow_y) / thickness) ** 2) * front_mask
    # Fine hair-stroke modulation inside brow
    brow_strokes = _fbm_2d(h, w, [80, 180], [0.6, 0.4], seed=505, tileable=True)
    brow_mask = np.clip(brow_mask * (0.65 + 0.45 * brow_strokes), 0.0, 0.88)
    base_r = base_r * (1.0 - brow_mask) + 0.14 * brow_mask
    base_g = base_g * (1.0 - brow_mask) + 0.09 * brow_mask
    base_b = base_b * (1.0 - brow_mask) + 0.07 * brow_mask

    # Nostril dark recesses + subtle bridge shading
    nostril_ao = np.zeros((h, w), dtype=np.float32)
    for side in (-1.0, 1.0):
        nostril_ao += np.exp(-0.5 * (((x_approx - side * 0.0085) / 0.0038) ** 2 + ((y - 1.5395) / 0.0022) ** 2))
    # Subtle side-of-nose contour shadow
    nose_contour = (
        np.exp(-0.5 * (((np.abs(x_approx) - 0.013) / 0.0065) ** 2 + ((y - 1.568) / 0.020) ** 2))
        * front_mask * 0.12
    )
    base_r *= (1.0 - np.clip(nostril_ao * 0.72 + nose_contour * 0.4, 0.0, 0.8))
    base_g *= (1.0 - np.clip(nostril_ao * 0.78 + nose_contour * 0.55, 0.0, 0.85))
    base_b *= (1.0 - np.clip(nostril_ao * 0.78 + nose_contour * 0.58, 0.0, 0.85))

    # Sculpted rose-mauve lips with Cupid's bow, lip-line crease, and subtle vertical lip texture
    lip_x = np.abs(x_approx)
    half_w = 0.0245
    t_lip = np.clip(lip_x / half_w, 0.0, 1.0)
    lip_env = np.clip(1.0 - t_lip ** 2.3, 0.0, 1.0)
    # Mouth parting curve (gentle warm slight smile!)
    mouth_y = 1.5185 + 0.0022 * (t_lip ** 2.0)
    # Cupid's bow upper lip edge
    cupid = 0.0068 * lip_env - 0.0020 * np.exp(-0.5 * (lip_x / 0.0034) ** 2) + 0.0014 * np.exp(-0.5 * ((lip_x - 0.0068) / 0.0040) ** 2)
    upper_edge = mouth_y + cupid
    lower_edge = mouth_y - 0.0086 * (lip_env ** 0.88)

    in_lip_u = np.clip((y - mouth_y) / 0.0008, 0.0, 1.0) * np.clip((upper_edge - y) / 0.0015, 0.0, 1.0)
    in_lip_l = np.clip((mouth_y - y) / 0.0008, 0.0, 1.0) * np.clip((y - lower_edge) / 0.0018, 0.0, 1.0)
    lip_mask = np.clip((in_lip_u + in_lip_l) * np.clip((half_w - lip_x) / 0.0035, 0.0, 1.0), 0.0, 1.0) * front_mask
    lip_mask = gaussian_filter(lip_mask, sigma=1.1)

    # Fine vertical lip creases
    lip_lines = 0.5 + 0.5 * np.sin(x_approx * 2900.0 + mottle_fine * 2.5)
    # Rich natural rosy-terracotta lip tint (slightly deeper on upper lip & center)
    lip_r = 0.67 - 0.04 * in_lip_u - 0.03 * lip_lines * lip_mask
    lip_g = 0.31 - 0.04 * in_lip_u - 0.03 * lip_lines * lip_mask
    lip_b = 0.33 - 0.03 * in_lip_u - 0.02 * lip_lines * lip_mask
    base_r = base_r * (1.0 - lip_mask) + lip_r * lip_mask
    base_g = base_g * (1.0 - lip_mask) + lip_g * lip_mask
    base_b = base_b * (1.0 - lip_mask) + lip_b * lip_mask

    # Crisp dark lip parting crease (subtle mouth seam)
    mouth_crease = np.exp(-0.5 * ((y - mouth_y) / 0.00095) ** 2) * np.clip(1.0 - (lip_x / 0.0235) ** 2.6, 0.0, 1.0) * front_mask
    base_r *= (1.0 - mouth_crease * 0.62)
    base_g *= (1.0 - mouth_crease * 0.72)
    base_b *= (1.0 - mouth_crease * 0.72)

    # Gentle hairline baby-hair darkening at top/back so hair blends seamlessly with scalp
    hairline_y = 1.662 - 0.035 * np.clip(np.abs(theta) / 1.4, 0.0, 1.0) ** 1.5 - 0.085 * np.clip((np.abs(theta) - 1.3) / 1.2, 0.0, 1.0)
    scalp_blend = np.clip((y - hairline_y) / 0.018, 0.0, 1.0)
    scalp_blend = gaussian_filter(scalp_blend, sigma=2.0)
    base_r = base_r * (1.0 - scalp_blend * 0.85) + 0.14 * scalp_blend * 0.85
    base_g = base_g * (1.0 - scalp_blend * 0.85) + 0.09 * scalp_blend * 0.85
    base_b = base_b * (1.0 - scalp_blend * 0.85) + 0.06 * scalp_blend * 0.85

    # Subtle cheekbone/nose-tip highlight (dewy realistic glow)
    hi_nose = np.exp(-0.5 * ((x_approx / 0.005) ** 2 + ((y - 1.547) / 0.006) ** 2)) * front_mask
    hi_cheek = (
        np.exp(-0.5 * (((x_approx - 0.039) / 0.014) ** 2 + ((y - 1.566) / 0.009) ** 2))
        + np.exp(-0.5 * (((x_approx + 0.039) / 0.014) ** 2 + ((y - 1.566) / 0.009) ** 2))
    ) * front_mask
    base_r += (hi_nose * 0.045 + hi_cheek * 0.025)
    base_g += (hi_nose * 0.038 + hi_cheek * 0.022)
    base_b += (hi_nose * 0.032 + hi_cheek * 0.020)

    albedo = np.clip(np.stack([base_r, base_g, base_b], axis=-1) * 255.0, 0, 255).astype(np.uint8)

    # Normal map: micro skin pores + fine vertical lip lines + subtle brow ridges
    height = pore_noise * 0.55 + mottle_fine * 0.25 + lip_lines * lip_mask * 0.9 - mouth_crease * 0.8
    normal_rgb = _height_to_normal(height, strength=1.7, wrap=True)

    # MetallicRoughness (glTF: G = Roughness, B = Metallic)
    rough = np.full((h, w), 0.50, dtype=np.float32) + (pore_noise - 0.5) * 0.09
    rough -= hi_nose * 0.14 + hi_cheek * 0.10 + lip_mask * 0.22  # glossy lips & dewy nose/cheeks
    rough += blush * 0.04 + scalp_blend * 0.15
    rough = np.clip(rough, 0.22, 0.78)
    mr = np.zeros((h, w, 3), dtype=np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    mr[..., 2] = 0

    return {
        "albedo": _to_png_bytes(albedo, "RGB"),
        "normal": _to_png_bytes(normal_rgb, "RGB"),
        "mr": _to_png_bytes(mr, "RGB"),
    }


def generate_body_skin_textures(size=1024):
    """Realistic body skin with fine pores, subtle vascular mottling, and satin roughness."""
    h = w = size
    mottle = _fbm_2d(h, w, [6, 16, 40, 96], [0.45, 0.28, 0.17, 0.10], seed=401, tileable=True)
    pores = _fbm_2d(h, w, [120, 260, 420], [0.4, 0.35, 0.25], seed=402, tileable=True)

    r = 0.875 + (mottle - 0.5) * 0.050 + (pores - 0.5) * 0.018
    g = 0.705 + (mottle - 0.5) * 0.042 + (pores - 0.5) * 0.016
    b = 0.605 + (mottle - 0.5) * 0.036 + (pores - 0.5) * 0.014
    albedo = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    normal_rgb = _height_to_normal(pores * 0.7 + mottle * 0.3, strength=1.1, wrap=True)

    rough = np.clip(0.47 + (mottle - 0.5) * 0.10 + (pores - 0.5) * 0.06, 0.32, 0.68)
    mr = np.zeros((h, w, 3), dtype=np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = (rough * 255.0).astype(np.uint8)
    return {
        "albedo": _to_png_bytes(albedo, "RGB"),
        "normal": _to_png_bytes(normal_rgb, "RGB"),
        "mr": _to_png_bytes(mr, "RGB"),
    }


def generate_iris_texture(size=512):
    """Photorealistic fibrous hazel-emerald iris with dark limbal ring and crisp pupil."""
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = (xx / (w - 1) - 0.5) * 2.0
    cy = (yy / (h - 1) - 0.5) * 2.0
    rad = np.sqrt(cx * cx + cy * cy)
    ang = np.arctan2(cy, cx)

    # Multi-frequency radial stroma fibers
    fibers = (
        0.5 + 0.5 * np.sin(ang * 48.0 + 0.4 * np.sin(rad * 18.0))
    ) * 0.40 + (
        0.5 + 0.5 * np.sin(ang * 97.0 - 0.7 * np.cos(rad * 26.0))
    ) * 0.35 + (
        0.5 + 0.5 * np.sin(ang * 173.0 + rad * 12.0)
    ) * 0.25
    noise = _fbm_2d(h, w, [16, 40, 96], [0.5, 0.3, 0.2], seed=601, tileable=False)

    # Outer sclera rim around rad > 0.88
    sclera_r, sclera_g, sclera_b = 0.96, 0.94, 0.92
    # Deep emerald-olive-hazel iris base
    inner_gold = np.exp(-0.5 * ((rad - 0.42) / 0.14) ** 2)
    iris_r = 0.16 + 0.28 * fibers * inner_gold + 0.08 * noise + 0.07 * fibers
    iris_g = 0.32 + 0.22 * fibers + 0.14 * inner_gold + 0.06 * noise
    iris_b = 0.23 + 0.10 * fibers * (1.0 - inner_gold) + 0.05 * noise

    # Dark limbal ring near rad = 0.82
    limbal = np.exp(-0.5 * ((rad - 0.83) / 0.065) ** 2)
    iris_r *= (1.0 - limbal * 0.78)
    iris_g *= (1.0 - limbal * 0.74)
    iris_b *= (1.0 - limbal * 0.72)

    # Crisp dark pupil inside rad = 0.31
    pupil = np.clip((0.32 - rad) / 0.035, 0.0, 1.0)
    iris_r = iris_r * (1.0 - pupil) + 0.015 * pupil
    iris_g = iris_g * (1.0 - pupil) + 0.015 * pupil
    iris_b = iris_b * (1.0 - pupil) + 0.020 * pupil

    # Outer transition to ivory sclera
    to_sclera = np.clip((rad - 0.86) / 0.06, 0.0, 1.0)
    r = iris_r * (1.0 - to_sclera) + sclera_r * to_sclera
    g = iris_g * (1.0 - to_sclera) + sclera_g * to_sclera
    b = iris_b * (1.0 - to_sclera) + sclera_b * to_sclera

    # Subtle outer corner pinkish veins on sclera
    vein_tint = np.clip((rad - 0.89) / 0.18, 0.0, 1.0) * (0.4 + 0.6 * noise)
    r = r
    g -= vein_tint * 0.05
    b -= vein_tint * 0.06

    # Tiny bright specular window reflection hint baked softly? No—leave specular to real PBR/clearcoat!
    albedo = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    normal_rgb = _height_to_normal(fibers * (1.0 - to_sclera) * (1.0 - pupil) * 0.65, strength=2.0, wrap=False)
    return {
        "albedo": _to_png_bytes(albedo, "RGB"),
        "normal": _to_png_bytes(normal_rgb, "RGB"),
    }


def generate_hair_textures(w=512, h=1024):
    """Longitudinal silky chestnut-brown hair strand texture (albedo, normal, roughness)."""
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]  # v=0 root, v=1 tip

    rng = np.random.default_rng(808)
    # High-frequency longitudinal strands across U
    strand_1d = rng.normal(0.0, 1.0, (1, w)).astype(np.float32)
    strand_fine = gaussian_filter(strand_1d, sigma=(0, 0.7), mode="wrap")
    strand_clump = gaussian_filter(rng.normal(0.0, 1.0, (1, w)).astype(np.float32), sigma=(0, 4.5), mode="wrap")
    strand_fine = (strand_fine - strand_fine.min()) / (strand_fine.max() - strand_fine.min() + 1e-6)
    strand_clump = (strand_clump - strand_clump.min()) / (strand_clump.max() - strand_clump.min() + 1e-6)

    # Slight vertical wave wobble so hair looks alive
    wave_shift = np.sin(v * 2.0 * math.pi * 2.0) * 0.03
    streaks = 0.58 * strand_fine + 0.42 * strand_clump + 0.08 * np.sin((u + wave_shift) * 2.0 * math.pi * 90.0)
    streaks = np.clip(streaks, 0.0, 1.0)

    # Slightly darker roots -> warm chestnut mid-lengths -> subtle golden-caramel tips
    root_dark = np.clip(v / 0.22, 0.55, 1.0)
    tip_warm = np.clip((v - 0.55) / 0.45, 0.0, 1.0)

    # Broad horizontal anisotropic sheen band mid-strand
    sheen_band = np.exp(-0.5 * ((v - 0.40) / 0.14) ** 2) * 0.35 + np.exp(-0.5 * ((v - 0.72) / 0.12) ** 2) * 0.18

    r = (0.11 + 0.19 * streaks + 0.07 * tip_warm + 0.14 * sheen_band * streaks) * root_dark
    g = (0.06 + 0.11 * streaks + 0.04 * tip_warm + 0.09 * sheen_band * streaks) * root_dark
    b = (0.038 + 0.065 * streaks + 0.02 * tip_warm + 0.05 * sheen_band * streaks) * root_dark
    albedo = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)

    normal_rgb = _height_to_normal(streaks, strength=3.8, wrap=True)
    rough = np.clip(0.28 + 0.24 * (1.0 - streaks) - 0.08 * sheen_band, 0.18, 0.56)
    mr = np.zeros((h, w, 3), dtype=np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = (rough * 255.0).astype(np.uint8)
    return {
        "albedo": _to_png_bytes(albedo, "RGB"),
        "normal": _to_png_bytes(normal_rgb, "RGB"),
        "mr": _to_png_bytes(mr, "RGB"),
    }


def generate_emerald_satin_textures(size=1024):
    """Rich deep emerald silk-satin dress fabric with fine diagonal twill weave."""
    h = w = size
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, h, endpoint=False, dtype=np.float32)[:, None]

    # Fine diagonal silk twill weave
    warp = 0.5 + 0.5 * np.sin((u * 180.0 + v * 180.0) * 2.0 * math.pi)
    weft = 0.5 + 0.5 * np.sin((u * 360.0 - v * 90.0) * 2.0 * math.pi)
    weave = 0.65 * warp + 0.35 * weft
    macro = _fbm_2d(h, w, [4, 10, 24], [0.5, 0.3, 0.2], seed=909, tileable=True)

    r = 0.025 + 0.032 * macro + 0.014 * weave
    g = 0.235 + 0.115 * macro + 0.035 * weave
    b = 0.185 + 0.080 * macro + 0.028 * weave
    albedo = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)

    normal_rgb = _height_to_normal(weave * 0.6 + macro * 0.4, strength=1.8, wrap=True)
    rough = np.clip(0.28 + 0.16 * (1.0 - macro) + 0.08 * (1.0 - weave), 0.20, 0.52)
    mr = np.zeros((h, w, 3), dtype=np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = (rough * 255.0).astype(np.uint8)
    return {
        "albedo": _to_png_bytes(albedo, "RGB"),
        "normal": _to_png_bytes(normal_rgb, "RGB"),
        "mr": _to_png_bytes(mr, "RGB"),
    }


def generate_leather_textures(size=512):
    """Fine pebbled black leather texture for strappy evening heels."""
    h = w = size
    pebble = _fbm_2d(h, w, [28, 64, 128], [0.45, 0.35, 0.20], seed=1201, tileable=True)
    albedo = np.clip(np.full((h, w, 3), 18, dtype=np.float32) + pebble[..., None] * 14.0, 0, 255).astype(np.uint8)
    normal_rgb = _height_to_normal(pebble, strength=2.6, wrap=True)
    rough = np.clip(0.18 + (1.0 - pebble) * 0.16, 0.14, 0.38)
    mr = np.zeros((h, w, 3), dtype=np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = (rough * 255.0).astype(np.uint8)
    return {
        "albedo": _to_png_bytes(albedo, "RGB"),
        "normal": _to_png_bytes(normal_rgb, "RGB"),
        "mr": _to_png_bytes(mr, "RGB"),
    }


def generate_brushed_gold_textures(size=512):
    """Subtle brushed champagne gold for waist belt clasp, jewelry, and heel tips."""
    h = w = size
    rng = np.random.default_rng(1301)
    streak = gaussian_filter(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), sigma=(0.4, 9.0), mode="wrap")
    streak = (streak - streak.min()) / (streak.max() - streak.min() + 1e-6)
    r = 0.88 + 0.08 * (streak - 0.5)
    g = 0.70 + 0.08 * (streak - 0.5)
    b = 0.33 + 0.05 * (streak - 0.5)
    albedo = np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    normal_rgb = _height_to_normal(streak, strength=1.2, wrap=True)
    rough = np.clip(0.18 + (1.0 - streak) * 0.12, 0.14, 0.32)
    mr = np.zeros((h, w, 3), dtype=np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = (rough * 255.0).astype(np.uint8)
    mr[..., 2] = 240  # ~0.94 metallic
    return {
        "albedo": _to_png_bytes(albedo, "RGB"),
        "normal": _to_png_bytes(normal_rgb, "RGB"),
        "mr": _to_png_bytes(mr, "RGB"),
    }
