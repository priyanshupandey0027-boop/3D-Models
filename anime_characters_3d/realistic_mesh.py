"""
High-detail continuous sculpted 3D female character mesh builder (Right-handed Y-up, +Z forward).
Outputs clean indexed triangle meshes with exact smooth normals, UVs, and material assignments.
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _compute_normals(pos, idx, wrap_cols=None, grid_shape=None):
    """Area-weighted smooth vertex normals; optionally welds seam normals along wrapped columns."""
    p0 = pos[idx[:, 0]]
    p1 = pos[idx[:, 1]]
    p2 = pos[idx[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vn = np.zeros_like(pos, dtype=np.float64)
    np.add.at(vn, idx[:, 0], fn)
    np.add.at(vn, idx[:, 1], fn)
    np.add.at(vn, idx[:, 2], fn)
    if wrap_cols and grid_shape is not None:
        nv, nu = grid_shape
        vn_grid = vn.reshape(nv, nu, 3)
        seam = vn_grid[:, 0, :] + vn_grid[:, -1, :]
        vn_grid[:, 0, :] = seam
        vn_grid[:, -1, :] = seam
        vn = vn_grid.reshape(-1, 3)
    lens = np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    return (vn / lens).astype(np.float32)


def _grid_triangles(nv, nu, outward_hint=None, pos=None):
    """Build triangle indices for an (nv, nu) vertex grid, auto-verifying CCW outward winding."""
    r = np.arange(nv - 1)[:, None]
    c = np.arange(nu - 1)[None, :]
    a = (r * nu + c).ravel()
    b = (r * nu + (c + 1)).ravel()
    d = ((r + 1) * nu + c).ravel()
    e = ((r + 1) * nu + (c + 1)).ravel()
    t1 = np.stack([a, b, d], axis=1)
    t2 = np.stack([b, e, d], axis=1)
    idx = np.concatenate([t1, t2], axis=0).astype(np.uint32)

    if outward_hint is not None and pos is not None:
        p0, p1, p2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        h = (outward_hint[idx[:, 0]] + outward_hint[idx[:, 1]] + outward_hint[idx[:, 2]]) / 3.0
        score = float(np.sum(np.sum(fn * h, axis=1)))
        if score < 0.0:
            idx = idx[:, [0, 2, 1]]
    return idx


def _make_mesh(name, pos, uv, idx, mat_name, wrap_cols=False, grid_shape=None, nrm=None):
    pos = np.asarray(pos, dtype=np.float32)
    uv = np.asarray(uv, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.uint32)
    if nrm is None:
        nrm = _compute_normals(pos.astype(np.float64), idx, wrap_cols=wrap_cols, grid_shape=grid_shape)
    return {
        "name": name,
        "positions": pos,
        "normals": nrm.astype(np.float32),
        "uvs": uv,
        "indices": idx.ravel(),
        "material": mat_name,
    }


def _interp1d_smooth(y, ys, vals, sigma=0.0):
    out = np.interp(y, ys, vals)
    if sigma > 0:
        out = gaussian_filter(out, sigma=sigma, mode="nearest")
    return out


# ==============================================================================
# 1. CONTINUOUS SCULPTED HEAD & NECK (WITH REAL EYE SOCKETS, LIPS, NOSE, JAW)
# ==============================================================================
def build_head_and_neck():
    y_min, y_max = 1.390, 1.715
    nv, nu = 152, 200  # High-density sculpted facial topology (~30k verts)

    # Smooth row spacing concentrating slightly more detail across the face (1.47..1.64)
    v_lin = np.linspace(0.0, 1.0, nv, dtype=np.float64)
    y = y_min + v_lin * (y_max - y_min)

    # Wrap u from 0..1 with duplicate seam column so UV seam sits at back (-Z, theta=+-pi)
    u = np.linspace(0.0, 1.0, nu, dtype=np.float64)
    theta = (u - 0.5) * (2.0 * math.pi)  # 0 at u=0.5 (+Z front)

    Y = y[:, None]
    T = theta[None, :]
    sinT = np.sin(T)
    cosT = np.cos(T)
    absT = np.abs(T)

    # Base anatomical profile curves for female head + slender neck
    ys_prof = np.array([
        1.390, 1.405, 1.425, 1.450, 1.472, 1.484, 1.500, 1.518,
        1.540, 1.564, 1.588, 1.615, 1.645, 1.672, 1.694, 1.707, 1.715
    ])
    # Side-to-side half-width (rx)
    rx_prof = np.array([
        0.072, 0.052, 0.044, 0.0425, 0.044, 0.048, 0.054, 0.060,
        0.065, 0.069, 0.071, 0.074, 0.0755, 0.069, 0.054, 0.032, 0.0025
    ])
    # Front-back half-depth (rz)
    rz_prof = np.array([
        0.060, 0.049, 0.045, 0.045, 0.054, 0.068, 0.078, 0.084,
        0.088, 0.091, 0.094, 0.096, 0.095, 0.087, 0.068, 0.040, 0.0025
    ])
    # Centerline Z drift (forward curve from neck to cranium)
    zc_prof = np.array([
        -0.015, -0.016, -0.014, -0.011, -0.009, -0.008, -0.008, -0.008,
        -0.008, -0.009, -0.010, -0.011, -0.012, -0.012, -0.010, -0.008, -0.006
    ])

    rx = _interp1d_smooth(y, ys_prof, rx_prof, sigma=1.8)[:, None]
    rz = _interp1d_smooth(y, ys_prof, rz_prof, sigma=1.8)[:, None]
    zc = _interp1d_smooth(y, ys_prof, zc_prof, sigma=1.8)[:, None]

    # Base ellipsoid-cylinder radius in polar coordinates
    denom = np.sqrt((sinT / (rx + 1e-9)) ** 2 + (cosT / (rz + 1e-9)) ** 2)
    r = 1.0 / (denom + 1e-12)

    # Mask controlling facial features (strictly front half)
    front_env = _smoothstep(1.35, 0.45, absT)
    x_est = rx * sinT  # approximate lateral x on surface

    # 1. Trapezius / clavicle flare blending smoothly into neck base
    neck_flare = np.exp(-0.5 * ((Y - 1.390) / 0.018) ** 2) * (sinT ** 2) * 0.032
    r += neck_flare

    # 2. Submental / under-chin cut so jawline is sharply defined above the neck!
    under_chin_cut = np.exp(-0.5 * ((Y - 1.452) / 0.020) ** 2) * _smoothstep(1.25, 0.0, absT) * 0.014
    r -= under_chin_cut

    # 3. Sleek tapered female jawline & delicate chin
    jaw_y = np.exp(-0.5 * ((Y - 1.495) / 0.028) ** 2)
    # Narrow the lower jaw corners smoothly (avoid square jaw)
    jaw_taper = jaw_y * np.exp(-0.5 * ((absT - 0.85) / 0.35) ** 2) * 0.009
    r -= jaw_taper
    # Chin tip projection (graceful soft V-oval)
    chin_bump = np.exp(-0.5 * ((x_est / 0.018) ** 2 + ((Y - 1.483) / 0.013) ** 2)) * front_env * 0.0085
    r += chin_bump

    # 4. Sculpted cheekbones (zygoma) & subtle hollow beneath cheekbones
    cheek_l = np.exp(-0.5 * (((x_est - 0.044) / 0.019) ** 2 + ((Y - 1.563) / 0.017) ** 2)) * front_env
    cheek_r = np.exp(-0.5 * (((x_est + 0.044) / 0.019) ** 2 + ((Y - 1.563) / 0.017) ** 2)) * front_env
    hollow_l = np.exp(-0.5 * (((x_est - 0.046) / 0.018) ** 2 + ((Y - 1.528) / 0.017) ** 2)) * front_env
    hollow_r = np.exp(-0.5 * (((x_est + 0.046) / 0.018) ** 2 + ((Y - 1.528) / 0.017) ** 2)) * front_env
    r += (cheek_l + cheek_r) * 0.0065 - (hollow_l + hollow_r) * 0.0040

    # 5. Forehead fullness & gentle brow ridge
    forehead = np.exp(-0.5 * ((x_est / 0.048) ** 2 + ((Y - 1.635) / 0.028) ** 2)) * front_env * 0.0045
    brow_ridge = np.exp(-0.5 * ((x_est / 0.042) ** 2 + ((Y - 1.608) / 0.009) ** 2)) * front_env * 0.0048
    r += forehead + brow_ridge

    # 6. Recessed eye sockets + carved almond eye openings + upper/lower lid rims!
    for side in (-1.0, 1.0):
        ex = x_est - side * 0.031
        ey = Y - 1.588
        # Soft orbital concavity
        orbit = np.exp(-0.5 * ((ex / 0.021) ** 2 + (ey / 0.015) ** 2)) * front_env
        r -= orbit * 0.0090
        # Almond opening recess where eyeball peeks cleanly through
        dx_s = ex * side
        arch_u = 0.0020 * (dx_s / 0.015) + 0.0064 * np.clip(1.0 - (dx_s / 0.016) ** 2, 0.0, 1.0)
        arch_l = 0.0012 * (dx_s / 0.015) - 0.0048 * np.clip(1.0 - (dx_s / 0.015) ** 2, 0.0, 1.0)
        in_x = np.exp(-0.5 * (dx_s / 0.0145) ** 4)
        open_center = 0.5 * (arch_u + arch_l)
        open_half = np.maximum(0.5 * (arch_u - arch_l), 0.001)
        eye_open = in_x * np.exp(-0.5 * ((ey - open_center) / (open_half * 0.88)) ** 2) * front_env
        r -= eye_open * 0.0125
        # Sculpted upper & lower eyelid fold rims framing the eyeball tightly
        u_lid = in_x * np.exp(-0.5 * ((ey - (arch_u + 0.0020)) / 0.0026) ** 2) * front_env
        l_lid = in_x * np.exp(-0.5 * ((ey - (arch_l - 0.0018)) / 0.0022) ** 2) * front_env
        r += u_lid * 0.0038 + l_lid * 0.0022

    # 7. Graceful feminine nose (nasion dip, slender straight bridge, soft tip, alar wings, nostrils)
    nasion_dip = np.exp(-0.5 * ((x_est / 0.011) ** 2 + ((Y - 1.592) / 0.007) ** 2)) * front_env * 0.0045
    r -= nasion_dip
    # Dorsum profile peaks gently at y = 1.547
    t_nose = np.clip((1.590 - Y) / (1.590 - 1.547), 0.0, 1.0)
    nose_len_env = _smoothstep(1.596, 1.584, Y) * _smoothstep(1.535, 1.546, Y)
    nose_w = 0.0065 + 0.0032 * t_nose
    nose_bridge = nose_len_env * np.exp(-0.5 * (x_est / nose_w) ** 2) * (0.004 + 0.020 * (t_nose ** 1.05)) * front_env
    nose_tip = np.exp(-0.5 * ((x_est / 0.0085) ** 2 + ((Y - 1.5465) / 0.0072) ** 2)) * front_env * 0.0075
    r += nose_bridge + nose_tip
    # Alar wings & recessed nostril cavities
    for side in (-1.0, 1.0):
        ala = np.exp(-0.5 * (((x_est - side * 0.0125) / 0.0055) ** 2 + ((Y - 1.543) / 0.0048) ** 2)) * front_env
        nostril = np.exp(-0.5 * (((x_est - side * 0.0085) / 0.0035) ** 2 + ((Y - 1.5395) / 0.0022) ** 2)) * front_env
        r += ala * 0.0048 - nostril * 0.0052

    # 8. Philtrum groove
    philtrum = np.exp(-0.5 * ((x_est / 0.0032) ** 2 + ((Y - 1.531) / 0.0065) ** 2)) * front_env * 0.0024
    r -= philtrum

    # 9. Sculpted full lips + Cupid's bow + mouth parting crease + mentolabial hollow
    lip_x = np.abs(x_est)
    half_w = 0.0245
    t_lip = np.clip(lip_x / half_w, 0.0, 1.0)
    lip_env = np.clip(1.0 - t_lip ** 2.2, 0.0, 1.0)
    mouth_y = 1.5185 + 0.0022 * (t_lip ** 2.0)
    cupid_y = mouth_y + 0.0048 * lip_env - 0.0014 * np.exp(-0.5 * (lip_x / 0.0034) ** 2)
    upper_lip = lip_env * np.exp(-0.5 * ((Y - cupid_y) / 0.0038) ** 2) * front_env * 0.0072
    lower_lip = lip_env * np.exp(-0.5 * ((Y - (mouth_y - 0.0050 * lip_env)) / 0.0046) ** 2) * front_env * 0.0088
    mouth_seam = np.clip(1.0 - (lip_x / 0.0235) ** 2.5, 0.0, 1.0) * np.exp(-0.5 * ((Y - mouth_y) / 0.0012) ** 2) * front_env * 0.0038
    mento_dip = np.exp(-0.5 * ((x_est / 0.017) ** 2 + ((Y - 1.500) / 0.0065) ** 2)) * front_env * 0.0042
    r += upper_lip + lower_lip - mouth_seam - mento_dip

    # 10. Back-of-skull occipital fullness & gentle nape inward curve
    occiput = np.exp(-0.5 * ((Y - 1.605) / 0.048) ** 2) * _smoothstep(1.6, 2.9, absT) * 0.012
    nape_in = np.exp(-0.5 * ((Y - 1.485) / 0.026) ** 2) * _smoothstep(2.0, 3.0, absT) * 0.006
    r += occiput - nape_in

    # Mild smoothing on r so skin transitions are organic and silky
    r_smooth = gaussian_filter(r, sigma=(0.75, 0.75), mode=("nearest", "wrap"))
    # Keep tiny closed crown pole clean
    r_smooth[-1, :] = 0.0015

    # Convert cylindrical polar -> XYZ (Right-handed Y-up, +Z forward)
    X = r_smooth * sinT
    Z = zc + r_smooth * cosT
    YY = np.broadcast_to(Y, X.shape)

    pos = np.stack([X, YY, Z], axis=-1).reshape(-1, 3)
    # glTF UV: v_gltf = 0 is top of image (y_max), v_gltf = 1 is bottom (y_min)
    U_grid = np.broadcast_to(u[None, :], X.shape)
    V_grid = np.broadcast_to(((y_max - y) / (y_max - y_min))[:, None], X.shape)
    uv = np.stack([U_grid, V_grid], axis=-1).reshape(-1, 2)

    out_hint = np.stack([
        np.broadcast_to(sinT, X.shape),
        np.zeros_like(X),
        np.broadcast_to(cosT, X.shape),
    ], axis=-1).reshape(-1, 3)
    idx = _grid_triangles(nv, nu, outward_hint=out_hint, pos=pos)
    head_mesh = _make_mesh("Head_And_Neck", pos, uv, idx, "face_skin", wrap_cols=True, grid_shape=(nv, nu))

    # Measure exact eyeball center Z slightly recessed behind socket opening
    eye_meshes = []
    for side, label in [(1.0, "Left"), (-1.0, "Right")]:
        eye_meshes.extend(build_realistic_eye(side, label))
    ear_meshes = [build_ear(1.0, "Left"), build_ear(-1.0, "Right")]

    return [head_mesh] + eye_meshes + ear_meshes


def build_realistic_eye(side, label):
    """Build glossy textured eyeball + clearcoat cornea dome + 3D curved lashes + 3D brow hairs."""
    meshes = []
    cx = side * 0.031
    cy = 1.588
    cz = 0.0645
    radius = 0.0124

    # Eyeball UV sphere oriented with front pole (+Z) mapped to iris center (0.5, 0.5)
    nu, nv = 40, 28
    phi = np.linspace(0.0, math.pi, nv)[:, None]  # 0 at front pole (+Z)
    th = np.linspace(0.0, 2.0 * math.pi, nu)[None, :]
    lx = np.sin(phi) * np.cos(th)
    ly = np.sin(phi) * np.sin(th)
    lz = np.broadcast_to(np.cos(phi), (nv, nu))
    pos = np.stack([cx + radius * lx, cy + radius * ly, cz + radius * lz], axis=-1).reshape(-1, 3)
    # Planar iris UV on front hemisphere (rad=0.5 corresponds to ~30 deg half-angle? scale so iris radius matches!)
    rad_uv = np.clip(phi / 0.80, 0.0, 1.0) * 0.49
    uu = 0.5 + rad_uv * np.cos(th)
    vv = 0.5 - rad_uv * np.sin(th)
    uv = np.stack([uu, vv], axis=-1).reshape(-1, 2)
    out = np.stack([
        np.broadcast_to(lx, (nv, nu)),
        np.broadcast_to(ly, (nv, nu)),
        np.broadcast_to(lz, (nv, nu)),
    ], axis=-1).reshape(-1, 3)
    idx = _grid_triangles(nv, nu, outward_hint=out, pos=pos)
    meshes.append(_make_mesh(f"Eyeball_{label}", pos, uv, idx, "eye_iris", wrap_cols=True, grid_shape=(nv, nu)))

    # Delicate upper & lower curved eyelash ribbons + individual fanned lashes
    lash_positions = []
    lash_uvs = []
    lash_indices = []
    v_cursor = 0

    # Upper lash strip hugging eyeball rim
    n_upper = 34
    for i in range(n_upper):
        s = (i / (n_upper - 1)) * 2.0 - 1.0  # -1 inner corner .. +1 outer corner
        dx_s = s * 0.0148
        arch_y = 0.0020 * (dx_s / 0.015) + 0.0063 * max(0.0, 1.0 - (dx_s / 0.016) ** 2)
        px = cx + side * dx_s
        py = cy + arch_y
        # Sit just on front surface of eyeball
        dz_eye = math.sqrt(max(0.0, (radius + 0.0007) ** 2 - (px - cx) ** 2 - (py - cy) ** 2))
        pz = cz + dz_eye

        # Lash length flares longer toward outer corner
        length = 0.0046 + 0.0042 * ((s + 1.0) * 0.5) ** 1.3
        flare_x = side * (0.0012 + 0.0026 * max(0.0, s))
        segs = 4
        half_w = 0.00042
        pts_l, pts_r = [], []
        for k in range(segs + 1):
            t = k / segs
            # Graceful upward curl
            lx_p = px + flare_x * (t ** 1.2)
            ly_p = py + length * (0.45 * t + 0.55 * t * t)
            lz_p = pz + length * (0.72 * t - 0.16 * t * t)
            w = half_w * (1.0 - 0.85 * t)
            pts_l.append((lx_p - w, ly_p, lz_p))
            pts_r.append((lx_p + w, ly_p, lz_p))
        for k in range(segs + 1):
            lash_positions.append(pts_l[k])
            lash_positions.append(pts_r[k])
            lash_uvs.append((0.0, k / segs))
            lash_uvs.append((1.0, k / segs))
        for k in range(segs):
            a = v_cursor + 2 * k
            lash_indices.extend([[a, a + 1, a + 2], [a + 1, a + 3, a + 2]])
        v_cursor += 2 * (segs + 1)

    # Lower subtle eyelashes (shorter, finer)
    n_lower = 16
    for i in range(n_lower):
        s = -0.65 + (i / (n_lower - 1)) * 1.45
        dx_s = s * 0.0145
        arch_y = 0.0012 * (dx_s / 0.015) - 0.0048 * max(0.0, 1.0 - (dx_s / 0.015) ** 2)
        px = cx + side * dx_s
        py = cy + arch_y
        dz_eye = math.sqrt(max(0.0, (radius + 0.0006) ** 2 - (px - cx) ** 2 - (py - cy) ** 2))
        pz = cz + dz_eye
        length = 0.0026 + 0.0015 * ((s + 1.0) * 0.5)
        segs = 3
        half_w = 0.00030
        for k in range(segs + 1):
            t = k / segs
            lx_p = px + side * 0.0008 * t
            ly_p = py - length * (0.45 * t + 0.45 * t * t)
            lz_p = pz + length * (0.58 * t)
            w = half_w * (1.0 - 0.8 * t)
            lash_positions.append((lx_p - w, ly_p, lz_p))
            lash_positions.append((lx_p + w, ly_p, lz_p))
            lash_uvs.append((0.0, t))
            lash_uvs.append((1.0, t))
        for k in range(segs):
            a = v_cursor + 2 * k
            lash_indices.extend([[a, a + 1, a + 2], [a + 1, a + 3, a + 2]])
        v_cursor += 2 * (segs + 1)

    meshes.append(_make_mesh(
        f"Eyelashes_{label}",
        np.array(lash_positions, dtype=np.float32),
        np.array(lash_uvs, dtype=np.float32),
        np.array(lash_indices, dtype=np.uint32),
        "eyelash",
    ))

    # Fine 3D eyebrow hairs layered cleanly over the painted brow arc
    rng = np.random.default_rng(100 if side > 0 else 200)
    brow_pos, brow_uv, brow_idx = [], [], []
    bv = 0
    for i in range(62):
        u_b = i / 61.0  # 0 inner .. 1 outer tail
        dx_b = -0.017 + u_b * 0.036
        brow_y = 1.608 + 0.0065 * math.exp(-0.5 * ((dx_b - 0.007) / 0.010) ** 2) - 0.004 * max(0.0, dx_b / 0.02)
        bx = side * (0.031 + dx_b)
        by = brow_y + rng.uniform(-0.0018, 0.0018) * (1.0 - 0.5 * u_b)
        # Estimate face surface Z at (bx, by)
        bz = 0.089 - (bx ** 2) / (2.0 * 0.095) + 0.0015
        ang = 0.95 - 0.85 * u_b + rng.uniform(-0.12, 0.12)
        hlen = rng.uniform(0.0045, 0.0075) * (1.0 - 0.3 * u_b)
        w = 0.00040
        dx_h = side * hlen * math.cos(ang)
        dy_h = hlen * math.sin(ang)
        for k in range(3):
            t = k / 2.0
            px = bx + dx_h * t
            py = by + dy_h * t
            pz = 0.089 - (px ** 2) / (2.0 * 0.092) + 0.0022
            ww = w * (1.0 - 0.65 * t)
            brow_pos.append((px, py - ww, pz))
            brow_pos.append((px, py + ww, pz))
            brow_uv.append((0.0, t))
            brow_uv.append((1.0, t))
        for k in range(2):
            a = bv + 2 * k
            brow_idx.extend([[a, a + 1, a + 2], [a + 1, a + 3, a + 2]])
        bv += 6

    meshes.append(_make_mesh(
        f"Eyebrow_{label}",
        np.array(brow_pos, dtype=np.float32),
        np.array(brow_uv, dtype=np.float32),
        np.array(brow_idx, dtype=np.uint32),
        "eyelash",
    ))
    return meshes


def build_ear(side, label):
    """Sculpted anatomical ear with outer helix rim, inner concha hollow, and earlobe."""
    nu, nv = 24, 30
    u = np.linspace(0.0, 2.0 * math.pi, nu)[None, :]
    v = np.linspace(0.0, 1.0, nv)[:, None]  # 0 inner base .. 1 outer rim tip
    # Ear teardrop height vs width profile
    ang = np.linspace(-math.pi * 0.55, math.pi * 0.55, nv)[:, None]
    r_w = 0.014 * (0.65 + 0.55 * np.sin(v * math.pi))
    h_off = 0.029 * (v - 0.48)
    helix = 0.0045 * np.sin(u) ** 2 * np.sin(v * math.pi)
    concha = -0.004 * np.exp(-0.5 * ((v - 0.48) / 0.22) ** 2) * np.exp(-0.5 * ((u - math.pi) / 0.9) ** 2)

    lx = side * (0.003 + 0.010 * (0.5 + 0.5 * np.cos(u)) * np.sin(v * math.pi) + helix * 0.3)
    ly = np.broadcast_to(h_off, (nv, nu))
    lz = -0.006 - r_w * np.sin(u) * 0.85 + concha

    # Position nestled behind jaw, swept slightly backward
    cx, cy, cz = side * 0.068, 1.564, -0.010
    pos = np.stack([cx + lx, cy + ly, cz + lz], axis=-1).reshape(-1, 3)
    uv = np.stack([
        np.broadcast_to(u / (2.0 * math.pi), (nv, nu)),
        np.broadcast_to(v, (nv, nu)),
    ], axis=-1).reshape(-1, 2)
    out = np.stack([np.full((nv, nu), side), np.zeros((nv, nu)), -np.sin(u) * np.ones((nv, nu))], axis=-1).reshape(-1, 3)
    idx = _grid_triangles(nv, nu, outward_hint=out, pos=pos)
    return _make_mesh(f"Ear_{label}", pos, uv, idx, "body_skin", wrap_cols=True, grid_shape=(nv, nu))


# ==============================================================================
# 2. SCULPTED CONTINUOUS TORSO, ARMS, HANDS, LEGS, FEET & STRAPPY HEELS
# ==============================================================================
def _torso_radii(y, theta):
    """Shared anatomical torso contour function so the dress drapes cleanly with zero clipping!"""
    ys = np.array([0.82, 0.88, 0.92, 0.98, 1.03, 1.075, 1.13, 1.18, 1.235, 1.28, 1.32, 1.355, 1.385, 1.402])
    rx_p = np.array([0.155, 0.165, 0.168, 0.152, 0.128, 0.114, 0.122, 0.128, 0.136, 0.145, 0.158, 0.138, 0.088, 0.056])
    rz_p = np.array([0.105, 0.112, 0.114, 0.100, 0.086, 0.079, 0.086, 0.094, 0.104, 0.094, 0.084, 0.072, 0.058, 0.050])
    zc_p = np.array([0.000, -0.004, -0.008, -0.004, 0.004, 0.008, 0.004, -0.004, -0.006, -0.008, -0.012, -0.014, -0.014, -0.015])

    rx = np.interp(y, ys, rx_p)
    rz = np.interp(y, ys, rz_p)
    zc = np.interp(y, ys, zc_p)

    sinT = np.sin(theta)
    cosT = np.cos(theta)
    absT = np.abs(theta)

    denom = np.sqrt((sinT / (rx + 1e-9)) ** 2 + (cosT / (rz + 1e-9)) ** 2)
    r = 1.0 / (denom + 1e-12)

    front = _smoothstep(1.4, 0.15, absT)
    back = _smoothstep(1.8, 2.9, absT)

    # Tasteful anatomical feminine bust contour (smooth, clothed beneath bodice)
    for side in (-1.0, 1.0):
        dx = rx * sinT - side * 0.068
        bust = np.exp(-0.5 * ((dx / 0.048) ** 2 + ((y - 1.242) / 0.042) ** 2)) * front
        r += bust * 0.032

    # Collarbone ridges & suprasternal notch
    clav = np.exp(-0.5 * ((y - 1.362) / 0.009) ** 2) * _smoothstep(0.08, 0.35, absT) * _smoothstep(1.2, 0.7, absT)
    notch = np.exp(-0.5 * ((y - 1.360) / 0.012) ** 2) * np.exp(-0.5 * (absT / 0.18) ** 2)
    r += clav * 0.005 - notch * 0.006

    # Back lumbar contour, subtle spinal furrow, and natural glutes
    spine = np.exp(-0.5 * ((math.pi - absT) / 0.12) ** 2) * _smoothstep(0.95, 1.15, y) * _smoothstep(1.36, 1.25, y)
    r -= spine * 0.006
    for side in (-1.0, 1.0):
        gx = rx * sinT - side * 0.072
        glute = np.exp(-0.5 * ((gx / 0.064) ** 2 + ((y - 0.905) / 0.060) ** 2)) * back
        r += glute * 0.026

    return r, zc


def build_torso():
    nv, nu = 88, 112
    y = np.linspace(0.82, 1.402, nv, dtype=np.float64)[:, None]
    u = np.linspace(0.0, 1.0, nu, dtype=np.float64)[None, :]
    theta = (u - 0.5) * (2.0 * math.pi)
    r, zc = _torso_radii(y, theta)
    r = gaussian_filter(r, sigma=(0.9, 0.9), mode=("nearest", "wrap"))

    sinT, cosT = np.sin(theta), np.cos(theta)
    X = r * sinT
    Z = zc + r * cosT
    YY = np.broadcast_to(y, X.shape)
    pos = np.stack([X, YY, Z], axis=-1).reshape(-1, 3)
    uv = np.stack([
        np.broadcast_to(u, X.shape),
        np.broadcast_to((1.402 - y) / (1.402 - 0.82), X.shape),
    ], axis=-1).reshape(-1, 2)
    out = np.stack([
        np.broadcast_to(sinT, X.shape),
        np.zeros_like(X),
        np.broadcast_to(cosT, X.shape),
    ], axis=-1).reshape(-1, 3)
    idx = _grid_triangles(nv, nu, outward_hint=out, pos=pos)
    return _make_mesh("Torso", pos, uv, idx, "body_skin", wrap_cols=True, grid_shape=(nv, nu))


def _loft_tube(name, centers, radii_x, radii_z, mat_name, nu=40, cap_start=False, cap_end=False):
    """Loft a smooth organic limb/tube along a 3D spine curve with Frenet-like stabilized frame."""
    centers = np.asarray(centers, dtype=np.float64)
    nv = len(centers)
    tans = np.gradient(centers, axis=0)
    tans /= np.linalg.norm(tans, axis=1, keepdims=True) + 1e-12

    # Build stabilized frame (forward reference = +Z)
    ref = np.array([0.0, 0.0, 1.0])
    u = np.linspace(0.0, 1.0, nu, dtype=np.float64)
    ang = u * (2.0 * math.pi)
    ca, sa = np.cos(ang), np.sin(ang)

    pos = np.zeros((nv, nu, 3), dtype=np.float64)
    out = np.zeros((nv, nu, 3), dtype=np.float64)
    for i in range(nv):
        t = tans[i]
        r_ref = ref if abs(np.dot(t, ref)) < 0.92 else np.array([1.0, 0.0, 0.0])
        side_v = np.cross(r_ref, t)
        side_v /= np.linalg.norm(side_v) + 1e-12
        fwd_v = np.cross(t, side_v)
        fwd_v /= np.linalg.norm(fwd_v) + 1e-12
        dir_v = ca[:, None] * side_v[None, :] + sa[:, None] * fwd_v[None, :]
        pos[i] = centers[i][None, :] + (ca * radii_x[i])[:, None] * side_v[None, :] + (sa * radii_z[i])[:, None] * fwd_v[None, :]
        out[i] = dir_v

    vv = np.linspace(0.0, 1.0, nv)[:, None]
    uv = np.stack([np.broadcast_to(u[None, :], (nv, nu)), np.broadcast_to(vv, (nv, nu))], axis=-1).reshape(-1, 2)
    pos_f = pos.reshape(-1, 3)
    out_f = out.reshape(-1, 3)
    idx = _grid_triangles(nv, nu, outward_hint=out_f, pos=pos_f)
    return _make_mesh(name, pos_f, uv, idx, mat_name, wrap_cols=True, grid_shape=(nv, nu))


def build_arm_and_hand(side, label):
    """Graceful natural A-pose arm seamlessly blending deltoid -> bicep -> elbow -> forearm -> wrist -> hand."""
    meshes = []
    # Smooth centerline spline from tucked shoulder interior down to wrist
    ts = np.linspace(0.0, 1.0, 64)
    kp_t = np.array([0.0, 0.08, 0.25, 0.45, 0.56, 0.78, 0.94, 1.0])
    kp_x = side * np.array([0.132, 0.168, 0.194, 0.214, 0.222, 0.236, 0.244, 0.247])
    kp_y = np.array([1.345, 1.335, 1.245, 1.135, 1.080, 0.960, 0.878, 0.848])
    kp_z = np.array([-0.012, -0.012, -0.018, -0.022, -0.020, 0.004, 0.028, 0.036])

    cx = _interp1d_smooth(ts, kp_t, kp_x, sigma=1.6)
    cy = _interp1d_smooth(ts, kp_t, kp_y, sigma=1.6)
    cz = _interp1d_smooth(ts, kp_t, kp_z, sigma=1.6)
    centers = np.stack([cx, cy, cz], axis=1)

    rx = _interp1d_smooth(ts, kp_t, [0.044, 0.044, 0.038, 0.034, 0.031, 0.029, 0.022, 0.018], sigma=1.4)
    rz = _interp1d_smooth(ts, kp_t, [0.048, 0.048, 0.042, 0.036, 0.032, 0.031, 0.027, 0.024], sigma=1.4)
    meshes.append(_loft_tube(f"Arm_{label}", centers, rx, rz, "body_skin", nu=40))

    # Sculpted Hand (flattened palm + 5 articulated tapered curved fingers + nails)
    wx, wy, wz = cx[-1], cy[-1], cz[-1]
    palm_t = np.linspace(0.0, 1.0, 14)
    p_centers = np.stack([
        wx + side * (0.004 * palm_t),
        wy - 0.072 * palm_t,
        wz + 0.018 * palm_t,
    ], axis=1)
    p_rx = np.interp(palm_t, [0.0, 0.35, 0.85, 1.0], [0.015, 0.013, 0.010, 0.007])
    p_rz = np.interp(palm_t, [0.0, 0.35, 0.85, 1.0], [0.024, 0.034, 0.036, 0.028])
    meshes.append(_loft_tube(f"Palm_{label}", p_centers, p_rx, p_rz, "body_skin", nu=28))

    # 4 Fingers (index, middle, ring, pinky) + Thumb
    finger_specs = [
        ("Index",  0.022, 0.068, 0.0076, 0.000, -0.008),
        ("Middle", 0.006, 0.075, 0.0080, 0.000, -0.004),
        ("Ring",  -0.010, 0.070, 0.0075, 0.000, -0.002),
        ("Pinky", -0.025, 0.056, 0.0063, 0.000,  0.002),
    ]
    for fname, z_off, flen, r0, dx_s, curl_bias in finger_specs:
        ft = np.linspace(0.0, 1.0, 14)
        base_x, base_y, base_z = p_centers[-1][0] + side * dx_s, p_centers[-1][1] + 0.006, p_centers[-1][2] + z_off
        fx = base_x - side * (0.014 * ft ** 1.7 + curl_bias * ft)
        fy = base_y - flen * ft + 0.008 * (ft ** 2.2)
        fz = base_z + 0.012 * ft
        fr = r0 * (1.0 - 0.38 * ft - 0.14 * (ft ** 5))
        meshes.append(_loft_tube(f"Finger_{label}_{fname}", np.stack([fx, fy, fz], axis=1), fr, fr * 0.92, "body_skin", nu=14))

    # Thumb
    tt = np.linspace(0.0, 1.0, 12)
    tbx, tby, tbz = wx - side * 0.006, wy - 0.022, wz + 0.028
    tx = tbx - side * (0.012 * tt)
    ty = tby - 0.048 * tt
    tz = tbz + 0.024 * tt - 0.006 * (tt ** 2)
    tr = 0.0092 * (1.0 - 0.36 * tt)
    meshes.append(_loft_tube(f"Thumb_{label}", np.stack([tx, ty, tz], axis=1), tr, tr * 0.92, "body_skin", nu=14))

    return meshes


def build_leg_foot_and_heel(side, label):
    """Sculpted realistic leg (thigh, knee, calf, ankle) + foot + strappy black stiletto sandal."""
    meshes = []
    ts = np.linspace(0.0, 1.0, 72)
    kp_t = np.array([0.0, 0.22, 0.42, 0.50, 0.62, 0.78, 0.94, 1.0])
    kp_x = side * np.array([0.088, 0.080, 0.070, 0.068, 0.067, 0.066, 0.066, 0.066])
    kp_y = np.array([0.880, 0.710, 0.550, 0.490, 0.385, 0.250, 0.125, 0.095])
    kp_z = np.array([-0.004, 0.004, 0.008, 0.006, -0.010, -0.012, -0.006, -0.002])

    cx = _interp1d_smooth(ts, kp_t, kp_x, sigma=1.6)
    cy = _interp1d_smooth(ts, kp_t, kp_y, sigma=1.6)
    cz = _interp1d_smooth(ts, kp_t, kp_z, sigma=1.6)
    rx = _interp1d_smooth(ts, kp_t, [0.082, 0.072, 0.056, 0.052, 0.055, 0.044, 0.032, 0.031], sigma=1.5)
    rz = _interp1d_smooth(ts, kp_t, [0.086, 0.076, 0.058, 0.055, 0.062, 0.048, 0.037, 0.036], sigma=1.5)
    meshes.append(_loft_tube(f"Leg_{label}", np.stack([cx, cy, cz], axis=1), rx, rz, "body_skin", nu=44))

    # Arch-curved bare foot positioned on a 7.5 cm stiletto heel bed (y=0.0 at ground!)
    lx = 0.066 * side
    ft = np.linspace(0.0, 1.0, 26)
    f_z = -0.025 + 0.168 * ft  # heel at -0.025 .. toe tips at +0.143
    f_y = np.interp(ft, [0.0, 0.18, 0.48, 0.72, 0.90, 1.0], [0.088, 0.080, 0.048, 0.022, 0.019, 0.017])
    f_rx = np.interp(ft, [0.0, 0.20, 0.55, 0.78, 0.94, 1.0], [0.027, 0.028, 0.032, 0.038, 0.034, 0.020])
    f_ry = np.interp(ft, [0.0, 0.25, 0.55, 0.78, 0.95, 1.0], [0.026, 0.024, 0.024, 0.018, 0.012, 0.008])
    meshes.append(_loft_tube(f"Foot_{label}", np.stack([np.full_like(ft, lx), f_y, f_z], axis=1), f_rx, f_ry, "body_skin", nu=24))

    # 5 delicate toes peeking out of open-toe sandal
    toe_specs = [(-0.020, 0.026, 0.0095), (-0.005, 0.028, 0.0072), (0.008, 0.025, 0.0065), (0.019, 0.022, 0.0058), (0.028, 0.018, 0.0050)]
    for ti, (tx_rel, tlen, tr0) in enumerate(toe_specs):
        tt = np.linspace(0.0, 1.0, 8)
        tcx = np.full_like(tt, lx + side * tx_rel)
        tcy = 0.017 - 0.003 * tt
        tcz = 0.128 + tlen * tt
        tr = tr0 * (1.0 - 0.28 * tt)
        meshes.append(_loft_tube(f"Toe_{label}_{ti}", np.stack([tcx, tcy, tcz], axis=1), tr, tr * 0.78, "body_skin", nu=12))

    # Contoured Black Leather Stiletto Sandal: Sole + Heel + Heel Tip + Toe Strap + Ankle Strap
    st = np.linspace(0.0, 1.0, 26)
    s_z = -0.026 + 0.178 * st
    s_y = np.interp(st, [0.0, 0.18, 0.48, 0.74, 0.92, 1.0], [0.078, 0.068, 0.032, 0.008, 0.005, 0.006])
    s_rx = np.interp(st, [0.0, 0.22, 0.55, 0.78, 0.95, 1.0], [0.026, 0.024, 0.028, 0.039, 0.035, 0.018])
    s_ry = np.full_like(st, 0.0055)
    meshes.append(_loft_tube(f"Sandal_Sole_{label}", np.stack([np.full_like(st, lx), s_y, s_z], axis=1), s_rx, s_ry, "leather_black", nu=24))

    # Sculpted stiletto spike heel (y = 0.006 .. 0.076)
    ht = np.linspace(0.0, 1.0, 14)
    hy = 0.006 + 0.070 * ht
    hz = -0.014 - 0.004 * (ht ** 1.5)
    hr = np.interp(ht, [0.0, 0.35, 0.80, 1.0], [0.0048, 0.0052, 0.0095, 0.016])
    meshes.append(_loft_tube(f"Sandal_Heel_{label}", np.stack([np.full_like(ht, lx), hy, hz], axis=1), hr, hr * 1.08, "leather_black", nu=18))
    # Tiny gold heel tip touching ground y=0.0
    meshes.append(_loft_tube(f"Sandal_Tip_{label}", np.stack([np.full_like(ht[:4], lx), np.linspace(0.0, 0.007, 4), np.full(4, -0.014)], axis=1), np.full(4, 0.0050), np.full(4, 0.0054), "gold_metal", nu=14))

    # Delicate forefoot strap arching over toes
    ang = np.linspace(-math.pi * 0.12, math.pi * 1.12, 22)
    str_x = lx + 0.039 * np.cos(ang)
    str_y = 0.014 + 0.023 * np.sin(ang)
    str_z = np.full_like(ang, 0.104)
    meshes.append(_loft_tube(f"Sandal_ToeStrap_{label}", np.stack([str_x, str_y, str_z], axis=1), np.full_like(ang, 0.0038), np.full_like(ang, 0.0072), "leather_black", nu=12))

    # Delicate ankle strap wrapping ankle cleanly + tiny gold buckle
    ang_a = np.linspace(0.0, 2.0 * math.pi, 32)
    ak_x = lx + 0.0345 * np.cos(ang_a)
    ak_y = np.full_like(ang_a, 0.118)
    ak_z = -0.005 + 0.0405 * np.sin(ang_a)
    meshes.append(_loft_tube(f"Sandal_AnkleStrap_{label}", np.stack([ak_x, ak_y, ak_z], axis=1), np.full_like(ang_a, 0.0032), np.full_like(ang_a, 0.0058), "leather_black", nu=12))
    # Tiny gold buckle on outer ankle
    bx = lx + side * 0.036
    meshes.append(_loft_tube(f"Sandal_Buckle_{label}", np.array([[bx, 0.114, -0.005], [bx, 0.122, -0.005]]), np.array([0.0045, 0.0045]), np.array([0.006, 0.006]), "gold_metal", nu=10))

    return meshes


# ==============================================================================
# 3. DRAPED EMERALD SILK-SATIN EVENING DRESS + GOLD WAIST BELT
# ==============================================================================
def build_dress_and_belt():
    meshes = []
    # Dress drapes from sculpted sweetheart neckline (y ~ 1.29 front dip, 1.25 back) down to midi hem (y = 0.36)
    nv, nu = 148, 168
    v_lin = np.linspace(0.0, 1.0, nv, dtype=np.float64)  # 0 = hem (0.36), 1 = top neckline
    u = np.linspace(0.0, 1.0, nu, dtype=np.float64)
    theta = (u - 0.5) * (2.0 * math.pi)
    T = theta[None, :]
    sinT, cosT = np.sin(T), np.cos(T)
    absT = np.abs(T)

    # Sweetheart neckline height curve at top edge
    top_y = (
        1.278
        + 0.022 * np.exp(-0.5 * ((absT - 0.45) / 0.25) ** 2)  # sweetheart bust curves
        - 0.032 * np.exp(-0.5 * (absT / 0.20) ** 2)            # flattering center dip
        - 0.042 * _smoothstep(1.3, 2.5, absT)                  # slightly lower backline
    )
    hem_y = 0.36 + 0.015 * np.sin(T * 4.0 + 0.5)  # soft organic hem wave
    # Graceful midi skirt from hem_y .. top_y
    Y = hem_y + v_lin[:, None] * (top_y - hem_y)

    # Below y=0.84, flare gracefully into A-line satin drape; above y=0.84, hug torso contour closely!
    y_body = np.clip(Y, 0.82, 1.38)
    r_body, zc_body = _torso_radii(y_body, T)

    skirt_t = np.clip((0.92 - Y) / (0.92 - 0.36), 0.0, 1.0)
    waist_t = np.clip((Y - 1.00) / 0.14, 0.0, 1.0)

    # Smooth A-line flare radius from hips downward
    flare_r = 0.105 * (skirt_t ** 1.15)
    clearance = 0.0085 + 0.004 * (1.0 - waist_t)

    # Organic multi-harmonic draped silk folds growing smoothly down the skirt
    folds = (
        0.022 * np.sin(T * 9.0 + 0.4)
        + 0.015 * np.cos(T * 14.0 - 0.8)
        + 0.009 * np.sin(T * 21.0 + Y * 4.5)
    ) * (skirt_t ** 1.18)

    # Subtle diagonal bodice ruching pleats across waist/bust
    ruche = 0.0022 * np.sin((Y - 1.08) * 140.0 + T * 3.0) * _smoothstep(1.04, 1.12, Y) * _smoothstep(1.31, 1.24, Y)

    r_dress = r_body + clearance + flare_r + folds + ruche
    r_dress = gaussian_filter(r_dress, sigma=(0.6, 0.7), mode=("nearest", "wrap"))

    # Add rolled cloth thickness lip at very top neckline edge
    top_lip = _smoothstep(0.97, 1.0, v_lin[:, None]) * 0.0025
    r_dress -= top_lip

    X = r_dress * sinT
    Z = zc_body + r_dress * cosT
    pos = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    # Tile satin twill texture cleanly (u*3, v*2.5)
    uv = np.stack([
        np.broadcast_to(u[None, :] * 3.0, X.shape),
        np.broadcast_to((1.0 - v_lin[:, None]) * 2.5, X.shape),
    ], axis=-1).reshape(-1, 2)
    out = np.stack([
        np.broadcast_to(sinT, X.shape),
        np.zeros_like(X),
        np.broadcast_to(cosT, X.shape),
    ], axis=-1).reshape(-1, 3)
    idx = _grid_triangles(nv, nu, outward_hint=out, pos=pos)
    meshes.append(_make_mesh("Emerald_Dress", pos, uv, idx, "emerald_satin", wrap_cols=True, grid_shape=(nv, nu)))

    # Sculpted Gold Waist Belt + Front Clasp Buckle (y = 1.072)
    by = np.linspace(1.058, 1.088, 14)[:, None]
    r_belt, zc_belt = _torso_radii(by, T)
    r_belt = r_belt + 0.0135
    bx = r_belt * sinT
    bz = zc_belt + r_belt * cosT
    bpos = np.stack([bx, np.broadcast_to(by, bx.shape), bz], axis=-1).reshape(-1, 3)
    buv = np.stack([
        np.broadcast_to(u[None, :] * 4.0, bx.shape),
        np.broadcast_to(np.linspace(0.0, 1.0, 14)[:, None], bx.shape),
    ], axis=-1).reshape(-1, 2)
    bout = np.stack([
        np.broadcast_to(sinT, bx.shape),
        np.zeros_like(bx),
        np.broadcast_to(cosT, bx.shape),
    ], axis=-1).reshape(-1, 3)
    bidx = _grid_triangles(14, nu, outward_hint=bout, pos=bpos)
    meshes.append(_make_mesh("Gold_Waist_Belt", bpos, buv, bidx, "gold_metal", wrap_cols=True, grid_shape=(14, nu)))

    # Front sculpted gold rectangular clasp frame
    bc_z = float(zc_belt[7, 0] + r_belt[7, nu // 2]) + 0.004
    clasp_pts = np.array([
        [-0.022, 1.056, bc_z],
        [ 0.022, 1.056, bc_z],
        [ 0.022, 1.090, bc_z],
        [-0.022, 1.090, bc_z],
        [-0.022, 1.056, bc_z],
    ])
    meshes.append(_loft_tube("Gold_Belt_Clasp", clasp_pts, np.full(5, 0.0045), np.full(5, 0.0055), "gold_metal", nu=12))

    return meshes


# ==============================================================================
# 4. LUSH LAYERED REALISTIC HAIR (~290 CURVED CRESCENT RIBBONS + SCALP UNDERCAP)
# ==============================================================================
def _push_outside_body(p, min_clearance=0.008):
    """Smooth collision push-out against head ellipsoid, neck cylinder, and upper torso/shoulders."""
    x, y, z = p
    # 1. Head ellipsoid (center 0, 1.595, -0.008, radii 0.077, 0.118, 0.097)
    if y > 1.485:
        hx, hy, hz = x / 0.078, (y - 1.595) / 0.120, (z + 0.010) / 0.098
        d = math.sqrt(hx * hx + hy * hy + hz * hz)
        target = 1.0 + min_clearance / 0.085
        if d < target and d > 1e-6:
            scale = target / d
            x = hx * scale * 0.078
            y = 1.595 + hy * scale * 0.120
            z = -0.010 + hz * scale * 0.098
    # 2. Neck cylinder (1.37..1.49)
    elif y > 1.385:
        nx, nz = x, z + 0.014
        dn = math.sqrt(nx * nx + nz * nz)
        nr = 0.056 + min_clearance
        if dn < nr and dn > 1e-6:
            x = nx * (nr / dn)
            z = -0.014 + nz * (nr / dn)
    # 3. Upper torso & shoulders (1.10..1.385)
    elif y > 1.08:
        rx = 0.155 if y > 1.29 else 0.140
        rz = 0.106 if y > 1.22 else 0.096
        zc = -0.010
        tx, tz = x / rx, (z - zc) / rz
        dt = math.sqrt(tx * tx + tz * tz)
        target = 1.0 + min_clearance / 0.095
        if dt < target and dt > 1e-6:
            x = tx * (target / dt) * rx
            z = zc + tz * (target / dt) * rz
    return x, y, z


def build_hair():
    meshes = []

    # Step 1: Close-fitting textured Hair Scalp Undercap so zero bald spots ever appear!
    nv, nu = 56, 84
    v = np.linspace(0.0, 1.0, nv)[:, None]  # 0 bottom back hairline .. 1 crown
    u = np.linspace(0.0, 1.0, nu)[None, :]
    theta = (u - 0.5) * (2.0 * math.pi)
    absT = np.abs(theta)

    # Front hairline curves high (1.662), drops lower behind ears (1.50) and nape (1.47)
    base_y = 1.660 - 0.105 * _smoothstep(0.65, 1.55, absT) - 0.075 * _smoothstep(1.5, 2.7, absT)
    Y = base_y + v * (1.723 - base_y)
    # Head+hair volume radii slightly larger than skull
    t_top = np.clip((Y - 1.590) / (1.723 - 1.590), 0.0, 1.0)
    rx = 0.0835 * np.sqrt(np.clip(1.0 - t_top ** 2.35, 0.001, 1.0)) + 0.002
    rz = 0.1035 * np.sqrt(np.clip(1.0 - t_top ** 2.35, 0.001, 1.0)) + 0.002
    # Keep lower back flared gently
    rx += np.exp(-0.5 * ((Y - 1.52) / 0.04) ** 2) * 0.004
    rz += np.exp(-0.5 * ((Y - 1.52) / 0.04) ** 2) * 0.006
    X = rx * np.sin(theta)
    Z = -0.012 + rz * np.cos(theta)
    pos = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    uv = np.stack([np.broadcast_to(u * 2.0, X.shape), np.broadcast_to(1.0 - v, X.shape)], axis=-1).reshape(-1, 2)
    out = np.stack([
        np.broadcast_to(np.sin(theta), X.shape),
        np.full(X.shape, 0.3),
        np.broadcast_to(np.cos(theta), X.shape),
    ], axis=-1).reshape(-1, 3)
    idx = _grid_triangles(nv, nu, outward_hint=out, pos=pos)
    meshes.append(_make_mesh("Hair_Scalp_Cap", pos, uv, idx, "hair_dark", wrap_cols=True, grid_shape=(nv, nu)))

    # Step 2: ~280 layered V-cambered curved hair ribbons grouped into 3 rich tonal layers!
    rng = np.random.default_rng(2026)
    groups = {"hair_dark": [[], [], [], 0], "hair_chestnut": [[], [], [], 0], "hair_highlight": [[], [], [], 0]}

    def add_ribbon(pts, width_root, width_tip, mat_key):
        buf = groups[mat_key]
        p_list, u_list, i_list, vc = buf
        pts = np.asarray(pts, dtype=np.float64)
        n = len(pts)
        # V-cambered 3-vertex cross section (left edge, raised ridge center, right edge)
        for k in range(n):
            t = k / (n - 1)
            p = pts[k]
            if k == 0:
                tang = pts[1] - p
            elif k == n - 1:
                tang = p - pts[n - 2]
            else:
                tang = pts[k + 1] - pts[k - 1]
            tang /= np.linalg.norm(tang) + 1e-12
            # Outward vector away from head center line (0, y, -0.012)
            out_v = np.array([p[0], 0.08 * (p[1] - 1.595), p[2] + 0.012])
            if np.linalg.norm(out_v) < 1e-5:
                out_v = np.array([0.0, 0.0, -1.0])
            out_v /= np.linalg.norm(out_v) + 1e-12
            side_v = np.cross(tang, out_v)
            if np.linalg.norm(side_v) < 1e-5:
                side_v = np.array([1.0, 0.0, 0.0])
            else:
                side_v /= np.linalg.norm(side_v) + 1e-12
            # Graceful taper near tip + slightly fuller mid-section
            w = (width_root * (1.0 - t) + width_tip * t) * (1.0 + 0.18 * math.sin(t * math.pi))
            ridge = out_v * (w * 0.28)
            p_list.append(p - side_v * w)
            p_list.append(p + ridge)
            p_list.append(p + side_v * w)
            u_list.append((0.0, t))
            u_list.append((0.5, t))
            u_list.append((1.0, t))
        for k in range(n - 1):
            a = vc + 3 * k
            b = a + 3
            i_list.extend([
                [a, a + 1, b], [a + 1, b + 1, b],
                [a + 1, a + 2, b + 1], [a + 2, b + 2, b + 1],
            ])
        buf[3] = vc + 3 * n

    def generate_strand(theta0, layer_clr, length, wave_amp, wave_freq, wave_phase, width_r, width_t, side_sweep, mat_key, n_pts=20):
        # Start near natural off-center part along crown (x ~ +0.010, y ~ 1.716)
        part_x = 0.012
        pts = []
        for k in range(n_pts):
            t = k / (n_pts - 1)
            # Angle slowly drifts outward/sideways for natural organic flow
            th = theta0 + side_sweep * (t ** 1.15)
            # Y drops smoothly from crown down over skull to mid-back / shoulders
            y = 1.716 - length * (t ** 1.06)
            # Radial profile hugging skull then cascading loosely over back/shoulders
            if y > 1.56:
                dt = max(0.0, (y - 1.595) / 0.125)
                rad_base = 0.084 * math.sqrt(max(0.01, 1.0 - dt ** 2.2)) + layer_clr
                rad_z = 0.104 * math.sqrt(max(0.01, 1.0 - dt ** 2.2)) + layer_clr
                # Gently blend root x toward part line
                px = part_x * (1.0 - min(1.0, t * 5.0)) + rad_base * math.sin(th) * min(1.0, t * 5.0)
                pz = -0.012 + rad_z * math.cos(th)
            else:
                # Below cheekbone: hang naturally with gentle outward flare & S-wave curl!
                drop = 1.56 - y
                flare = 0.022 * math.sin(drop * 4.2) + 0.028 * drop
                wave = wave_amp * math.sin(drop * wave_freq + wave_phase)
                px = (0.086 + layer_clr + flare) * math.sin(th) + wave * math.cos(th)
                pz = -0.014 + (0.106 + layer_clr + flare) * math.cos(th) - wave * math.sin(th)
            px, y, pz = _push_outside_body((px, y, pz), min_clearance=layer_clr + 0.005)
            pts.append((px, y, pz))
        add_ribbon(pts, width_r, width_t, mat_key)

    # Layer A: Lush cascading back & side volume (130 strands)
    for i in range(130):
        # Cover angles from -pi .. -0.58 and +0.58 .. +pi (leaving face open!)
        frac = i / 129.0
        th = 0.60 + frac * (2.0 * math.pi - 1.20)
        if th > math.pi:
            th -= 2.0 * math.pi
        layer_clr = rng.uniform(0.006, 0.024)
        length = rng.uniform(0.42, 0.56) if abs(th) > 1.4 else rng.uniform(0.32, 0.48)
        w_amp = rng.uniform(0.008, 0.020)
        w_freq = rng.uniform(13.0, 21.0)
        w_ph = rng.uniform(0.0, 2.0 * math.pi)
        mk = rng.choice(["hair_dark", "hair_chestnut", "hair_highlight"], p=[0.35, 0.45, 0.20])
        generate_strand(th, layer_clr, length, w_amp, w_freq, w_ph, rng.uniform(0.015, 0.026), rng.uniform(0.003, 0.007), rng.uniform(-0.18, 0.18), mk)

    # Layer B: Shoulder-sweeping layered side locks (70 strands)
    for i in range(70):
        side = -1.0 if i % 2 == 0 else 1.0
        th = side * rng.uniform(0.48, 1.35)
        layer_clr = rng.uniform(0.010, 0.028)
        length = rng.uniform(0.28, 0.46)
        mk = rng.choice(["hair_chestnut", "hair_highlight", "hair_dark"], p=[0.48, 0.28, 0.24])
        generate_strand(th, layer_clr, length, rng.uniform(0.008, 0.016), rng.uniform(14.0, 22.0), rng.uniform(0, 6.28), rng.uniform(0.011, 0.020), rng.uniform(0.0025, 0.0055), side * rng.uniform(0.04, 0.28), mk)

    # Layer C: Delicate face-framing curtain bangs (48 fine strands)
    for i in range(48):
        side = -1.0 if i % 2 == 0 else 1.0
        th = side * rng.uniform(0.18, 0.65)
        layer_clr = rng.uniform(0.011, 0.022)
        length = rng.uniform(0.14, 0.28)
        sweep = side * rng.uniform(0.32, 0.62)  # sweeps gently away from eyes!
        mk = rng.choice(["hair_chestnut", "hair_highlight"], p=[0.62, 0.38])
        generate_strand(th, layer_clr, length, rng.uniform(0.004, 0.010), rng.uniform(12.0, 18.0), rng.uniform(0, 6.28), rng.uniform(0.007, 0.013), rng.uniform(0.0018, 0.0038), sweep, mk, n_pts=18)

    # Layer D: Ultra-fine airy flyaway highlight strands breaking up silhouette (44 strands)
    for i in range(44):
        th = rng.uniform(0.55, 2.0 * math.pi - 0.55)
        if th > math.pi:
            th -= 2.0 * math.pi
        layer_clr = rng.uniform(0.022, 0.036)
        length = rng.uniform(0.30, 0.52)
        generate_strand(th, layer_clr, length, rng.uniform(0.012, 0.026), rng.uniform(16.0, 25.0), rng.uniform(0, 6.28), rng.uniform(0.0035, 0.0065), 0.0012, rng.uniform(-0.22, 0.22), "hair_highlight", n_pts=18)

    for mk, (p_list, u_list, i_list, _) in groups.items():
        if p_list:
            meshes.append(_make_mesh(
                f"Hair_Strands_{mk}",
                np.array(p_list, dtype=np.float32),
                np.array(u_list, dtype=np.float32),
                np.array(i_list, dtype=np.uint32),
                mk,
            ))

    return meshes


# ==============================================================================
# 5. DELICATE GOLD & EMERALD JEWELRY (NECKLACE, PENDANT, DROP EARRINGS)
# ==============================================================================
def build_jewelry():
    meshes = []
    # Delicate gold chain resting naturally across collarbones
    ang = np.linspace(-1.35, 1.35, 56)
    nx = 0.058 * np.sin(ang)
    ny = 1.412 - 0.064 * np.cos(ang * 0.92)
    nz = -0.008 + 0.066 * np.cos(ang)
    meshes.append(_loft_tube("Gold_Necklace_Chain", np.stack([nx, ny, nz], axis=1), np.full_like(ang, 0.0016), np.full_like(ang, 0.0016), "gold_metal", nu=10))

    # Emerald teardrop pendant hanging at front center
    pt = np.linspace(0.0, 1.0, 12)
    py = 1.348 - 0.016 * pt
    pr = 0.0065 * np.sin(pt * math.pi) ** 0.75 + 0.0005
    meshes.append(_loft_tube("Emerald_Pendant", np.stack([np.zeros_like(pt), py, np.full_like(pt, 0.061)], axis=1), pr, pr * 0.72, "emerald_gem", nu=16))

    # Gold drop earrings with emerald pearls below each earlobe
    for side, label in [(1.0, "Left"), (-1.0, "Right")]:
        ex, ey, ez = side * 0.075, 1.542, -0.008
        meshes.append(_loft_tube(f"Earring_Stem_{label}", np.array([[ex, ey + 0.006, ez], [ex, ey - 0.014, ez]]), np.array([0.0012, 0.0012]), np.array([0.0012, 0.0012]), "gold_metal", nu=8))
        et = np.linspace(0.0, 1.0, 10)
        er = 0.0046 * np.sin(et * math.pi) + 0.0004
        meshes.append(_loft_tube(f"Earring_Drop_{label}", np.stack([np.full_like(et, ex), ey - 0.014 - 0.011 * et, np.full_like(et, ez)], axis=1), er, er, "emerald_gem", nu=14))

    return meshes


def build_all_meshes():
    meshes = []
    meshes.extend(build_head_and_neck())
    meshes.append(build_torso())
    meshes.extend(build_arm_and_hand(1.0, "Left"))
    meshes.extend(build_arm_and_hand(-1.0, "Right"))
    meshes.extend(build_leg_foot_and_heel(1.0, "Left"))
    meshes.extend(build_leg_foot_and_heel(-1.0, "Right"))
    meshes.extend(build_dress_and_belt())
    meshes.extend(build_hair())
    meshes.extend(build_jewelry())
    return meshes
