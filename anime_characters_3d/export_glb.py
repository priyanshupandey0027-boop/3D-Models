import json
import math
import struct
import os

# ==============================================================================
# PURE-PYTHON GLB (glTF 2.0 BINARY) EXPORTER FOR ANIME GIRL & ANIME BOY
# ==============================================================================

class GLBBuilder:
    def __init__(self):
        self.nodes = []
        self.meshes = []
        self.materials = []
        self.mat_map = {}
        self.accessors = []
        self.buffer_views = []
        self.bin_data = bytearray()

    def add_material(self, name, base_color, roughness=0.5, metallic=0.0, emissive=None):
        if name in self.mat_map:
            return self.mat_map[name]
        mat = {
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(base_color[0]), float(base_color[1]), float(base_color[2]), 1.0],
                "metallicFactor": float(metallic),
                "roughnessFactor": float(roughness),
            },
        }
        if emissive is not None:
            mat["emissiveFactor"] = [float(emissive[0]), float(emissive[1]), float(emissive[2])]
        idx = len(self.materials)
        self.materials.append(mat)
        self.mat_map[name] = idx
        return idx

    def _pad_bin(self):
        while len(self.bin_data) % 4 != 0:
            self.bin_data.append(0)

    def add_mesh_primitive(self, name, positions, normals, indices, mat_idx):
        self._pad_bin()
        pos_offset = len(self.bin_data)
        min_pos = [min(p[i] for p in positions) for i in range(3)]
        max_pos = [max(p[i] for p in positions) for i in range(3)]
        for p in positions:
            self.bin_data.extend(struct.pack("<fff", *p))
        pos_len = len(self.bin_data) - pos_offset

        self._pad_bin()
        norm_offset = len(self.bin_data)
        for n in normals:
            self.bin_data.extend(struct.pack("<fff", *n))
        norm_len = len(self.bin_data) - norm_offset

        self._pad_bin()
        idx_offset = len(self.bin_data)
        for i in indices:
            self.bin_data.extend(struct.pack("<I", i))
        idx_len = len(self.bin_data) - idx_offset

        bv_pos = len(self.buffer_views)
        self.buffer_views.append({"buffer": 0, "byteOffset": pos_offset, "byteLength": pos_len, "target": 34962})
        bv_norm = len(self.buffer_views)
        self.buffer_views.append({"buffer": 0, "byteOffset": norm_offset, "byteLength": norm_len, "target": 34962})
        bv_idx = len(self.buffer_views)
        self.buffer_views.append({"buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len, "target": 34963})

        acc_pos = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": len(positions),
            "type": "VEC3",
            "min": min_pos,
            "max": max_pos,
        })
        acc_norm = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_norm,
            "componentType": 5126,
            "count": len(normals),
            "type": "VEC3",
        })
        acc_idx = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_idx,
            "componentType": 5125,
            "count": len(indices),
            "type": "SCALAR",
        })

        mesh_idx = len(self.meshes)
        self.meshes.append({
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": acc_pos, "NORMAL": acc_norm},
                "indices": acc_idx,
                "material": mat_idx,
            }],
        })
        self.nodes.append({"name": name, "mesh": mesh_idx})

    def save_glb(self, filepath):
        self._pad_bin()
        gltf = {
            "asset": {"version": "2.0", "generator": "AnimeCharacters3D PurePython GLB"},
            "scene": 0,
            "scenes": [{"nodes": list(range(len(self.nodes)))}],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "accessors": self.accessors,
            "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": len(self.bin_data)}],
        }
        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        while len(json_bytes) % 4 != 0:
            json_bytes += b" "

        total_len = 12 + 8 + len(json_bytes) + 8 + len(self.bin_data)
        with open(filepath, "wb") as f:
            # Header
            f.write(struct.pack("<III", 0x46546C67, 2, total_len))
            # JSON chunk
            f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
            f.write(json_bytes)
            # BIN chunk
            f.write(struct.pack("<II", len(self.bin_data), 0x004E4942))
            f.write(self.bin_data)


def rotate_vec(v, rx, ry, rz):
    x, y, z = v
    # X
    cy, sy = math.cos(rx), math.sin(rx)
    y, z = y * cy - z * sy, y * sy + z * cy
    # Y
    cx, sx = math.cos(ry), math.sin(ry)
    x, z = x * cx + z * sx, -x * sx + z * cx
    # Z
    cz, sz = math.cos(rz), math.sin(rz)
    x, y = x * cz - y * sz, x * sz + y * cz
    return (x, y, z)


def normalize(v):
    l = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-8 else (0.0, 1.0, 0.0)


def add_ellipsoid(builder, name, center, scale, mat_idx, segs=24, rings=16):
    # Note: glTF is Y-up, Blender is Z-up. Convert (x, y, z) -> (x, z, -y)
    cx, cy, cz = center[0], center[2], -center[1]
    sx, sy, sz = scale[0], scale[2], scale[1]
    positions, normals, indices = [], [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(segs + 1):
            theta = 2.0 * math.pi * s / segs
            nx = math.sin(phi) * math.cos(theta)
            ny = math.cos(phi)
            nz = math.sin(phi) * math.sin(theta)
            positions.append((cx + nx * sx, cy + ny * sy, cz + nz * sz))
            normals.append(normalize((nx / sx, ny / sy, nz / sz)))
    for r in range(rings):
        for s in range(segs):
            a = r * (segs + 1) + s
            b = a + segs + 1
            indices.extend([a, b, a + 1, b, b + 1, a + 1])
    builder.add_mesh_primitive(name, positions, normals, indices, mat_idx)


def add_cylinder_cone(builder, name, center, r_bottom, r_top, half_h, rot_euler, mat_idx, segs=24):
    # Blender Z-up cylinder -> glTF Y-up
    cx, cy, cz = center[0], center[2], -center[1]
    rx, ry, rz = rot_euler
    positions, normals, indices = [], [], []

    for ring_idx, (y_local, rad) in enumerate([(-half_h, r_bottom), (half_h, r_top)]):
        for s in range(segs + 1):
            theta = 2.0 * math.pi * s / segs
            lx = rad * math.cos(theta)
            lz = rad * math.sin(theta)
            # Rotate in Blender space (x, -lz, y_local) then convert to glTF
            bx, by, bz = rotate_vec((lx, -lz, y_local), rx, ry, rz)
            nx, ny, nz = rotate_vec((math.cos(theta), -math.sin(theta), 0.0), rx, ry, rz)
            positions.append((cx + bx, cy + bz, cz - by))
            normals.append(normalize((nx, nz, -ny)))

    for s in range(segs):
        a = s
        b = s + segs + 1
        indices.extend([a, b, a + 1, b, b + 1, a + 1])

    builder.add_mesh_primitive(name, positions, normals, indices, mat_idx)


def add_tube(builder, name, points, radii, mat_idx, segs=10):
    # Convert Blender points to glTF Y-up
    pts = [(p[0], p[2], -p[1]) for p in points]
    positions, normals, indices = [], [], []
    n_pts = len(pts)
    for i in range(n_pts):
        p = pts[i]
        if i == 0:
            t = (pts[1][0] - p[0], pts[1][1] - p[1], pts[1][2] - p[2])
        elif i == n_pts - 1:
            t = (p[0] - pts[i - 1][0], p[1] - pts[i - 1][1], p[2] - pts[i - 1][2])
        else:
            t = (pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1], pts[i + 1][2] - pts[i - 1][2])
        t = normalize(t)
        up = (0.0, 1.0, 0.0) if abs(t[1]) < 0.9 else (1.0, 0.0, 0.0)
        # cross(t, up)
        b = normalize((t[1] * up[2] - t[2] * up[1], t[2] * up[0] - t[0] * up[2], t[0] * up[1] - t[1] * up[0]))
        n = normalize((b[1] * t[2] - b[2] * t[1], b[2] * t[0] - b[0] * t[2], b[0] * t[1] - b[1] * t[0]))
        rad = radii[i]
        for s in range(segs + 1):
            ang = 2.0 * math.pi * s / segs
            ca, sa = math.cos(ang), math.sin(ang)
            nx = b[0] * ca + n[0] * sa
            ny = b[1] * ca + n[1] * sa
            nz = b[2] * ca + n[2] * sa
            positions.append((p[0] + nx * rad, p[1] + ny * rad, p[2] + nz * rad))
            normals.append(normalize((nx, ny, nz)))

    for i in range(n_pts - 1):
        for s in range(segs):
            a = i * (segs + 1) + s
            b = a + segs + 1
            indices.extend([a, b, a + 1, b, b + 1, a + 1])

    builder.add_mesh_primitive(name, positions, normals, indices, mat_idx)


def build_anime_eye(b, prefix, center, side, iris_m, sclera_m, pupil_m, hi_m, lash_m):
    x, y, z = center
    add_ellipsoid(b, f"{prefix}_Sclera", (x, y, z), (0.026, 0.016, 0.032), sclera_m)
    add_ellipsoid(b, f"{prefix}_Iris", (x + side * 0.002, y - 0.011, z - 0.001), (0.018, 0.008, 0.024), iris_m)
    add_ellipsoid(b, f"{prefix}_Pupil", (x + side * 0.002, y - 0.016, z - 0.001), (0.009, 0.005, 0.013), pupil_m)
    add_ellipsoid(b, f"{prefix}_Hi1", (x + side * 0.007, y - 0.019, z + 0.009), (0.0045, 0.003, 0.0045), hi_m)
    add_ellipsoid(b, f"{prefix}_Hi2", (x - side * 0.005, y - 0.019, z - 0.008), (0.0025, 0.002, 0.0025), hi_m)
    add_tube(b, f"{prefix}_Lash", [(x - side * 0.024, y - 0.010, z + 0.014), (x, y - 0.017, z + 0.026), (x + side * 0.026, y - 0.008, z + 0.012)], [0.003, 0.0055, 0.002], lash_m)
    add_tube(b, f"{prefix}_Brow", [(x - side * 0.022, y - 0.013, z + 0.038), (x, y - 0.016, z + 0.043), (x + side * 0.024, y - 0.010, z + 0.036)], [0.0025, 0.0035, 0.0018], lash_m)


def main():
    b = GLBBuilder()

    # Shared Eye Materials
    sclera_m = b.add_material("Anime_Sclera", (0.98, 0.98, 0.99), roughness=0.2)
    pupil_m = b.add_material("Anime_Pupil", (0.04, 0.03, 0.06), roughness=0.1)
    hi_m = b.add_material("Anime_Highlight", (1.0, 1.0, 1.0), roughness=0.05, emissive=(1.0, 1.0, 1.0))

    # --- ANIME GIRL (ox = -0.55) ---
    ox = -0.55
    g_skin = b.add_material("Girl_Skin", (0.98, 0.84, 0.76), roughness=0.55)
    g_hair = b.add_material("Girl_Hair_Pink", (0.92, 0.42, 0.62), roughness=0.35)
    g_iris = b.add_material("Girl_Iris_Violet", (0.35, 0.22, 0.78), roughness=0.15)
    g_lash = b.add_material("Girl_Lash", (0.12, 0.06, 0.10), roughness=0.4)
    g_blazer = b.add_material("Girl_Blazer_Navy", (0.10, 0.14, 0.28), roughness=0.6)
    g_shirt = b.add_material("Girl_Shirt_White", (0.95, 0.96, 0.98), roughness=0.55)
    g_skirt = b.add_material("Girl_Skirt_Plaid", (0.55, 0.12, 0.20), roughness=0.55)
    g_ribbon = b.add_material("Girl_Ribbon_Red", (0.82, 0.12, 0.18), roughness=0.4)
    g_sock = b.add_material("Girl_Socks_White", (0.94, 0.94, 0.96), roughness=0.6)
    g_shoe = b.add_material("Girl_Shoes_Brown", (0.22, 0.12, 0.08), roughness=0.35)

    add_ellipsoid(b, "Girl_Head", (ox, 0.0, 1.50), (0.105, 0.110, 0.120), g_skin)
    add_ellipsoid(b, "Girl_Chin", (ox, -0.028, 1.425), (0.052, 0.055, 0.052), g_skin)
    add_cylinder_cone(b, "Girl_Nose", (ox, -0.108, 1.480), 0.008, 0.002, 0.009, (math.radians(-75), 0, 0), g_skin)
    add_tube(b, "Girl_Mouth", [(ox - 0.014, -0.095, 1.445), (ox, -0.099, 1.442), (ox + 0.014, -0.095, 1.445)], [0.0018, 0.0024, 0.0018], g_lash)
    for side in (-1, 1):
        add_ellipsoid(b, f"Girl_Ear_{side}", (ox + side * 0.102, 0.005, 1.485), (0.016, 0.022, 0.032), g_skin)

    build_anime_eye(b, "Girl_Eye_L", (ox + 0.044, -0.088, 1.505), 1, g_iris, sclera_m, pupil_m, hi_m, g_lash)
    build_anime_eye(b, "Girl_Eye_R", (ox - 0.044, -0.088, 1.505), -1, g_iris, sclera_m, pupil_m, hi_m, g_lash)

    add_ellipsoid(b, "Girl_Hair_Cap", (ox, 0.008, 1.525), (0.116, 0.122, 0.125), g_hair)
    for idx, (bx, by, bz, r0, r1) in enumerate([
        (0.0, -0.112, 1.565, 0.024, 0.004),
        (-0.038, -0.106, 1.562, 0.020, 0.004),
        (0.038, -0.106, 1.562, 0.020, 0.004),
        (-0.072, -0.088, 1.555, 0.018, 0.004),
        (0.072, -0.088, 1.555, 0.018, 0.004),
    ]):
        add_tube(b, f"Girl_Bang_{idx}", [(ox + bx * 0.5, by + 0.04, bz + 0.06), (ox + bx, by, bz), (ox + bx * 1.05, by - 0.012, bz - 0.055)], [r0, r0 * 0.85, r1], g_hair)

    for side in (-1, 1):
        add_tube(b, f"Girl_TwinTail_{side}", [
            (ox + side * 0.115, 0.02, 1.56),
            (ox + side * 0.175, 0.05, 1.46),
            (ox + side * 0.210, 0.07, 1.28),
            (ox + side * 0.225, 0.08, 1.08),
            (ox + side * 0.205, 0.09, 0.92),
        ], [0.028, 0.042, 0.038, 0.024, 0.006], g_hair)
        add_ellipsoid(b, f"Girl_HairTie_{side}", (ox + side * 0.118, 0.022, 1.558), (0.022, 0.022, 0.022), g_ribbon)

    add_cylinder_cone(b, "Girl_Neck", (ox, 0.0, 1.365), 0.034, 0.034, 0.055, (0, 0, 0), g_skin)
    add_cylinder_cone(b, "Girl_UpperTorso", (ox, 0.0, 1.22), 0.105, 0.115, 0.125, (0, 0, 0), g_blazer)
    add_cylinder_cone(b, "Girl_Waist", (ox, 0.0, 1.07), 0.085, 0.085, 0.075, (0, 0, 0), g_blazer)
    add_cylinder_cone(b, "Girl_Shirt_V", (ox, -0.055, 1.275), 0.045, 0.015, 0.045, (math.radians(15), 0, 0), g_shirt)
    add_ellipsoid(b, "Girl_Ribbon_Center", (ox, -0.088, 1.265), (0.016, 0.012, 0.016), g_ribbon)
    for side in (-1, 1):
        add_cylinder_cone(b, f"Girl_Ribbon_Wing_{side}", (ox + side * 0.028, -0.085, 1.262), 0.018, 0.004, 0.021, (0, side * math.radians(75), 0), g_ribbon)
    add_cylinder_cone(b, "Girl_Skirt", (ox, 0.0, 0.91), 0.185, 0.092, 0.12, (0, 0, 0), g_skirt, segs=32)

    for side in (-1, 1):
        add_ellipsoid(b, f"Girl_Shoulder_{side}", (ox + side * 0.128, 0.0, 1.295), (0.036, 0.036, 0.036), g_blazer)
        add_cylinder_cone(b, f"Girl_UpperArm_{side}", (ox + side * 0.148, 0.0, 1.18), 0.028, 0.028, 0.105, (0, side * math.radians(-8), 0), g_blazer)
        add_cylinder_cone(b, f"Girl_Forearm_{side}", (ox + side * 0.168, -0.015, 0.99), 0.024, 0.024, 0.095, (math.radians(8), side * math.radians(-4), 0), g_blazer)
        add_ellipsoid(b, f"Girl_Hand_{side}", (ox + side * 0.175, -0.028, 0.885), (0.020, 0.026, 0.032), g_skin)
        lx = ox + side * 0.058
        add_cylinder_cone(b, f"Girl_Thigh_{side}", (lx, 0.0, 0.68), 0.044, 0.046, 0.16, (0, 0, 0), g_skin)
        add_cylinder_cone(b, f"Girl_Calf_{side}", (lx, 0.0, 0.34), 0.034, 0.036, 0.19, (0, 0, 0), g_sock)
        add_ellipsoid(b, f"Girl_Shoe_{side}", (lx, -0.035, 0.055), (0.038, 0.075, 0.036), g_shoe)

    # --- ANIME BOY (ox = 0.55) ---
    ox = 0.55
    b_skin = b.add_material("Boy_Skin", (0.95, 0.80, 0.71), roughness=0.55)
    b_hair = b.add_material("Boy_Hair_DarkBlue", (0.08, 0.12, 0.24), roughness=0.38)
    b_iris = b.add_material("Boy_Iris_Amber", (0.85, 0.48, 0.12), roughness=0.15)
    b_lash = b.add_material("Boy_Lash", (0.05, 0.06, 0.12), roughness=0.4)
    b_jacket = b.add_material("Boy_Jacket_Charcoal", (0.14, 0.15, 0.18), roughness=0.6)
    b_shirt = b.add_material("Boy_Shirt_White", (0.94, 0.95, 0.97), roughness=0.55)
    b_tie = b.add_material("Boy_Tie_Crimson", (0.68, 0.10, 0.14), roughness=0.45)
    b_pants = b.add_material("Boy_Pants_Slate", (0.12, 0.14, 0.18), roughness=0.65)
    b_shoe = b.add_material("Boy_Shoes_Black", (0.06, 0.06, 0.07), roughness=0.3)

    add_ellipsoid(b, "Boy_Head", (ox, 0.0, 1.60), (0.104, 0.112, 0.122), b_skin)
    add_ellipsoid(b, "Boy_Chin", (ox, -0.030, 1.522), (0.048, 0.054, 0.052), b_skin)
    add_cylinder_cone(b, "Boy_Nose", (ox, -0.110, 1.580), 0.008, 0.002, 0.010, (math.radians(-75), 0, 0), b_skin)
    add_tube(b, "Boy_Mouth", [(ox - 0.014, -0.096, 1.545), (ox, -0.098, 1.544), (ox + 0.014, -0.096, 1.545)], [0.0018, 0.0022, 0.0018], b_lash)
    for side in (-1, 1):
        add_ellipsoid(b, f"Boy_Ear_{side}", (ox + side * 0.102, 0.005, 1.585), (0.016, 0.022, 0.034), b_skin)

    build_anime_eye(b, "Boy_Eye_L", (ox + 0.043, -0.088, 1.605), 1, b_iris, sclera_m, pupil_m, hi_m, b_lash)
    build_anime_eye(b, "Boy_Eye_R", (ox - 0.043, -0.088, 1.605), -1, b_iris, sclera_m, pupil_m, hi_m, b_lash)

    add_ellipsoid(b, "Boy_Hair_Cap", (ox, 0.008, 1.625), (0.115, 0.122, 0.124), b_hair)
    for idx, (sx, sy, sz, r0, r1) in enumerate([
        (0.0, -0.115, 1.675, 0.024, 0.003),
        (-0.042, -0.108, 1.668, 0.022, 0.003),
        (0.042, -0.108, 1.668, 0.022, 0.003),
        (-0.085, -0.082, 1.655, 0.020, 0.003),
        (0.085, -0.082, 1.655, 0.020, 0.003),
        (-0.095, 0.02, 1.69, 0.025, 0.004),
        (0.095, 0.02, 1.69, 0.025, 0.004),
        (0.0, 0.08, 1.71, 0.028, 0.005),
    ]):
        add_tube(b, f"Boy_Spike_{idx}", [(ox + sx * 0.4, sy * 0.5, sz + 0.04), (ox + sx, sy, sz), (ox + sx * 1.15, sy - 0.015, sz - 0.055)], [r0, r0 * 0.8, r1], b_hair)

    add_cylinder_cone(b, "Boy_Neck", (ox, 0.0, 1.460), 0.040, 0.040, 0.055, (0, 0, 0), b_skin)
    add_cylinder_cone(b, "Boy_UpperTorso", (ox, 0.0, 1.30), 0.130, 0.145, 0.145, (0, 0, 0), b_jacket)
    add_cylinder_cone(b, "Boy_Waist", (ox, 0.0, 1.11), 0.110, 0.110, 0.085, (0, 0, 0), b_jacket)
    add_cylinder_cone(b, "Boy_Shirt_V", (ox, -0.062, 1.365), 0.048, 0.015, 0.05, (math.radians(15), 0, 0), b_shirt)
    add_cylinder_cone(b, "Boy_Tie", (ox, -0.088, 1.29), 0.022, 0.008, 0.07, (math.radians(180), 0, 0), b_tie)

    for side in (-1, 1):
        add_ellipsoid(b, f"Boy_Shoulder_{side}", (ox + side * 0.158, 0.0, 1.385), (0.042, 0.042, 0.042), b_jacket)
        add_cylinder_cone(b, f"Boy_UpperArm_{side}", (ox + side * 0.178, 0.0, 1.26), 0.034, 0.034, 0.115, (0, side * math.radians(-6), 0), b_jacket)
        add_cylinder_cone(b, f"Boy_Forearm_{side}", (ox + side * 0.194, -0.015, 1.05), 0.028, 0.028, 0.105, (math.radians(6), side * math.radians(-3), 0), b_jacket)
        add_ellipsoid(b, f"Boy_Hand_{side}", (ox + side * 0.200, -0.025, 0.935), (0.024, 0.028, 0.036), b_skin)
        lx = ox + side * 0.068
        add_cylinder_cone(b, f"Boy_Thigh_{side}", (lx, 0.0, 0.80), 0.055, 0.058, 0.20, (0, 0, 0), b_pants)
        add_cylinder_cone(b, f"Boy_Calf_{side}", (lx, 0.0, 0.39), 0.044, 0.046, 0.22, (0, 0, 0), b_pants)
        add_ellipsoid(b, f"Boy_Shoe_{side}", (lx, -0.042, 0.058), (0.044, 0.088, 0.040), b_shoe)

    out_path = os.path.join(os.path.dirname(__file__), "anime_characters.glb")
    b.save_glb(out_path)
    print("Exported:", out_path, f"({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
