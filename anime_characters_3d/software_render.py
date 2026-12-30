"""
Fast vectorized software Z-buffer rasterizer with bilinear texture sampling & studio 3-point lighting.
Used to visually inspect the generated 3D model and textures from multiple angles.
"""
import io
import math
import numpy as np
from PIL import Image


def _decode_png(png_bytes):
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def _look_at(eye, target, up=(0.0, 1.0, 0.0)):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd) + 1e-12
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right) + 1e-12
    cam_up = np.cross(right, fwd)
    return eye, right, cam_up, fwd


def render_view(meshes, mat_defs, eye, target, fov_deg=30.0, width=640, height=840, bg_top=(0.14, 0.16, 0.21), bg_bot=(0.05, 0.06, 0.08)):
    # Studio gradient background
    gy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    bg = np.array(bg_top, dtype=np.float32)[None, None, :] * (1.0 - gy) + np.array(bg_bot, dtype=np.float32)[None, None, :] * gy
    color_buf = np.broadcast_to(bg, (height, width, 3)).copy()
    z_buf = np.full((height, width), np.inf, dtype=np.float32)

    cam_pos, right, cam_up, fwd = _look_at(eye, target)
    focal = (height * 0.5) / math.tan(math.radians(fov_deg * 0.5))

    # 3-point studio lighting directions (pointing TOWARD light)
    key_dir = np.array([0.55, 0.52, 0.65], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.68, 0.28, 0.68], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)
    rim_dir = np.array([-0.25, 0.48, -0.84], dtype=np.float32)
    rim_dir /= np.linalg.norm(rim_dir)

    tex_cache = {}
    for m_name, m_def in mat_defs.items():
        if "albedo_png" in m_def and m_def["albedo_png"] is not None:
            tex_cache[m_name] = _decode_png(m_def["albedo_png"])

    for m in meshes:
        mat_name = m["material"]
        m_def = mat_defs[mat_name]
        double_sided = m_def.get("double_sided", False)
        base_col = np.array(m_def.get("base_color", (1.0, 1.0, 1.0)), dtype=np.float32)
        rough = float(m_def.get("roughness", 0.5))
        metal = float(m_def.get("metallic", 0.0))
        tex = tex_cache.get(mat_name)

        pos = m["positions"]
        nrm = m["normals"]
        uv = m["uvs"]
        idx = m["indices"].reshape(-1, 3)

        # Transform vertices to camera space
        rel = pos - cam_pos[None, :]
        cx = rel @ right
        cy = rel @ cam_up
        cz = rel @ fwd  # positive in front of camera

        # Cull triangles behind near plane
        v_z = cz[idx]
        valid = np.all(v_z > 0.04, axis=1)
        if not np.any(valid):
            continue
        tri = idx[valid]

        sx = (cx[tri] / cz[tri]) * focal + (width * 0.5)
        sy = -(cy[tri] / cz[tri]) * focal + (height * 0.5)
        sz = cz[tri]

        # Bounding boxes & screen culling
        min_x = np.maximum(0, np.floor(sx.min(axis=1)).astype(np.int32))
        max_x = np.minimum(width - 1, np.ceil(sx.max(axis=1)).astype(np.int32))
        min_y = np.maximum(0, np.floor(sy.min(axis=1)).astype(np.int32))
        max_y = np.minimum(height - 1, np.ceil(sy.max(axis=1)).astype(np.int32))

        x0, x1, x2 = sx[:, 0], sx[:, 1], sx[:, 2]
        y0, y1, y2 = sy[:, 0], sy[:, 1], sy[:, 2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

        keep = (min_x <= max_x) & (min_y <= max_y) & (np.abs(area) > 0.05)
        if not double_sided:
            # In screen coords (+Y down), CCW world front-face yields area < 0
            keep &= (area < 0.0)
        if not np.any(keep):
            continue

        tri = tri[keep]
        min_x, max_x, min_y, max_y = min_x[keep], max_x[keep], min_y[keep], max_y[keep]
        x0, x1, x2 = x0[keep], x1[keep], x2[keep]
        y0, y1, y2 = y0[keep], y1[keep], y2[keep]
        sz0, sz1, sz2 = sz[keep, 0], sz[keep, 1], sz[keep, 2]
        inv_area = 1.0 / area[keep]

        # Rasterize kept triangles (fast numpy bbox loop)
        th, tw = (tex.shape[0], tex.shape[1]) if tex is not None else (0, 0)
        spec_pow = float(np.clip(2.0 / max(rough ** 2, 0.015), 6.0, 128.0))
        spec_int = float((1.0 - rough) * (0.45 + 0.55 * metal))

        for k in range(len(tri)):
            xa, xb = min_x[k], max_x[k]
            ya, yb = min_y[k], max_y[k]
            i0, i1, i2 = tri[k, 0], tri[k, 1], tri[k, 2]
            ia = inv_area[k]

            px = np.arange(xa, xb + 1, dtype=np.float32)[None, :] + 0.5
            py = np.arange(ya, yb + 1, dtype=np.float32)[:, None] + 0.5

            w0 = ((x1[k] - px) * (y2[k] - py) - (x2[k] - px) * (y1[k] - py)) * ia
            w1 = ((x2[k] - px) * (y0[k] - py) - (x0[k] - px) * (y2[k] - py)) * ia
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            z_interp = w0 * sz0[k] + w1 * sz1[k] + w2 * sz2[k]
            z_patch = z_buf[ya:yb + 1, xa:xb + 1]
            mask = inside & (z_interp < z_patch)
            if not np.any(mask):
                continue

            z_patch[mask] = z_interp[mask]
            mw0, mw1, mw2 = w0[mask], w1[mask], w2[mask]

            # Interpolated normal
            nn = mw0[:, None] * nrm[i0] + mw1[:, None] * nrm[i1] + mw2[:, None] * nrm[i2]
            nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-8
            if double_sided:
                # Flip normal toward camera
                vp = (mw0[:, None] * pos[i0] + mw1[:, None] * pos[i1] + mw2[:, None] * pos[i2])
                view_d = cam_pos[None, :] - vp
                flip = np.sum(nn * view_d, axis=1) < 0
                nn[flip] = -nn[flip]
            else:
                vp = mw0[:, None] * pos[i0] + mw1[:, None] * pos[i1] + mw2[:, None] * pos[i2]
                view_d = cam_pos[None, :] - vp
            view_d /= np.linalg.norm(view_d, axis=1, keepdims=True) + 1e-8

            # Sample albedo texture (glTF v=0 top row, wrap tiling)
            if tex is not None:
                uu = (mw0 * uv[i0, 0] + mw1 * uv[i1, 0] + mw2 * uv[i2, 0]) % 1.0
                vv = (mw0 * uv[i0, 1] + mw1 * uv[i1, 1] + mw2 * uv[i2, 1]) % 1.0
                ix = np.clip((uu * (tw - 1)).astype(np.int32), 0, tw - 1)
                iy = np.clip((vv * (th - 1)).astype(np.int32), 0, th - 1)
                alb = tex[iy, ix] * base_col[None, :]
            else:
                alb = np.broadcast_to(base_col[None, :], (len(mw0), 3)).copy()

            # 3-point studio shading + subtle Fresnel rim
            nd_k = np.clip(nn @ key_dir, 0.0, 1.0)[:, None]
            nd_f = np.clip(nn @ fill_dir, 0.0, 1.0)[:, None]
            nd_r = np.clip(nn @ rim_dir, 0.0, 1.0)[:, None]
            fres = (1.0 - np.clip(np.sum(nn * view_d, axis=1), 0.0, 1.0))[:, None] ** 3

            h_k = key_dir[None, :] + view_d
            h_k /= np.linalg.norm(h_k, axis=1, keepdims=True) + 1e-8
            spec_k = (np.clip(np.sum(nn * h_k, axis=1), 0.0, 1.0)[:, None] ** spec_pow) * spec_int

            diff_col = alb * (1.0 - 0.72 * metal)
            spec_col = (1.0 - metal) * 1.0 + metal * alb
            lit = (
                diff_col * (0.20 + 0.88 * nd_k * np.array([1.0, 0.96, 0.92]) + 0.36 * nd_f * np.array([0.82, 0.90, 1.0]))
                + spec_col * spec_k * np.array([1.0, 0.97, 0.93])
                + (0.28 * nd_r + 0.16 * fres) * (0.35 + 0.65 * alb) * np.array([0.90, 0.95, 1.0])
            )
            # Soft filmic tone-map / gamma
            lit = np.clip(lit / (lit + 0.25) * 1.25, 0.0, 1.0)
            c_patch = color_buf[ya:yb + 1, xa:xb + 1]
            c_patch[mask] = lit

    return Image.fromarray(np.clip(color_buf * 255.0, 0, 255).astype(np.uint8), mode="RGB")
