import json
import math
import struct
import os

# ==============================================================================
# HYPERREALISTIC HIGH-DETAIL FEMALE 3D MODEL - PURE PYTHON GLB EXPORTER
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
            "asset": {"version": "2.0", "generator": "RealisticGirl3D HighDetail GLB"},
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
            f.write(struct.pack("<III", 0x46546C67, 2, total_len))
            f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
            f.write(json_bytes)
            f.write(struct.pack("<II", len(self.bin_data), 0x004E4942))
            f.write(self.bin_data)


def rotate_vec(v, rx, ry, rz):
    x, y, z = v
    cy, sy = math.cos(rx), math.sin(rx)
    y, z = y * cy - z * sy, y * sy + z * cy
    cx, sx = math.cos(ry), math.sin(ry)
    x, z = x * cx + z * sx, -x * sx + z * cx
    cz, sz = math.cos(rz), math.sin(rz)
    x, y = x * cz - y * sz, x * sz + y * cz
    return (x, y, z)


def normalize(v):
    l = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-8 else (0.0, 1.0, 0.0)


def add_ellipsoid(builder, name, center, scale, mat_idx, rot=(0.0, 0.0, 0.0), segs=40, rings=28):
    cx, cy, cz = center[0], center[2], -center[1]
    sx, sy, sz = scale[0], scale[2], scale[1]
    rx, ry, rz = rot
    positions, normals, indices = [], [], []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(segs + 1):
            theta = 2.0 * math.pi * s / segs
            nx = math.sin(phi) * math.cos(theta)
            ny = math.cos(phi)
            nz = math.sin(phi) * math.sin(theta)
            px, py, pz = rotate_vec((nx * sx, -nz * sz, ny * sy), rx, ry, rz)
            rnx, rny, rnz = rotate_vec((nx / sx, -nz / sz, ny / sy), rx, ry, rz)
            positions.append((cx + px, cy + pz, cz - py))
            normals.append(normalize((rnx, rnz, -rny)))
    for r in range(rings):
        for s in range(segs):
            a = r * (segs + 1) + s
            b = a + segs + 1
            indices.extend([a, b, a + 1, b, b + 1, a + 1])
    builder.add_mesh_primitive(name, positions, normals, indices, mat_idx)


def add_cylinder_cone(builder, name, center, r_bottom, r_top, half_h, rot_euler, mat_idx, segs=36):
    cx, cy, cz = center[0], center[2], -center[1]
    rx, ry, rz = rot_euler
    positions, normals, indices = [], [], []
    for y_local, rad in [(-half_h, r_bottom), (half_h, r_top)]:
        for s in range(segs + 1):
            theta = 2.0 * math.pi * s / segs
            lx = rad * math.cos(theta)
            lz = rad * math.sin(theta)
            bx, by, bz = rotate_vec((lx, -lz, y_local), rx, ry, rz)
            nx, ny, nz = rotate_vec((math.cos(theta), -math.sin(theta), 0.0), rx, ry, rz)
            positions.append((cx + bx, cy + bz, cz - by))
            normals.append(normalize((nx, nz, -ny)))
    for s in range(segs):
        a = s
        b = s + segs + 1
        indices.extend([a, b, a + 1, b, b + 1, a + 1])
    builder.add_mesh_primitive(name, positions, normals, indices, mat_idx)


def add_tube(builder, name, points, radii, mat_idx, segs=14):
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


def build_realistic_eye(b, prefix, center, side, iris_m, sclera_m, pupil_m, hi_m, lash_m, skin_m):
    x, y, z = center
    # Realistic almond-shaped eye proportions
    add_ellipsoid(b, f"{prefix}_Sclera", (x, y, z), (0.015, 0.013, 0.012), sclera_m, segs=32, rings=20)
    add_ellipsoid(b, f"{prefix}_Iris", (x + side * 0.001, y - 0.009, z), (0.0085, 0.005, 0.0085), iris_m, segs=32, rings=20)
    add_ellipsoid(b, f"{prefix}_Pupil", (x + side * 0.001, y - 0.0125, z), (0.0038, 0.003, 0.0038), pupil_m, segs=24, rings=16)
    add_ellipsoid(b, f"{prefix}_CorneaHi", (x + side * 0.003, y - 0.0135, z + 0.003), (0.0018, 0.0015, 0.0018), hi_m, segs=16, rings=12)
    # Upper & Lower Eyelids
    add_tube(b, f"{prefix}_UpperLid", [(x - side * 0.016, y - 0.004, z + 0.002), (x, y - 0.012, z + 0.0085), (x + side * 0.016, y - 0.003, z + 0.001)], [0.0018, 0.0026, 0.0015], skin_m)
    add_tube(b, f"{prefix}_Lash", [(x - side * 0.015, y - 0.006, z + 0.003), (x, y - 0.013, z + 0.009), (x + side * 0.016, y - 0.005, z + 0.002)], [0.0012, 0.0020, 0.0010], lash_m)
    add_tube(b, f"{prefix}_LowerLid", [(x - side * 0.014, y - 0.004, z - 0.003), (x, y - 0.011, z - 0.0075), (x + side * 0.014, y - 0.003, z - 0.002)], [0.0012, 0.0016, 0.0010], skin_m)
    # Eyebrow
    add_tube(b, f"{prefix}_Brow", [(x - side * 0.017, y - 0.008, z + 0.019), (x, y - 0.012, z + 0.023), (x + side * 0.019, y - 0.005, z + 0.017)], [0.0018, 0.0025, 0.0012], lash_m)


def main():
    b = GLBBuilder()

    # Realistic PBR Materials
    skin_m = b.add_material("Real_Skin", (0.91, 0.73, 0.63), roughness=0.48)
    lip_m = b.add_material("Real_Lips", (0.76, 0.40, 0.42), roughness=0.35)
    hair_m = b.add_material("Real_Hair_Chestnut", (0.18, 0.10, 0.07), roughness=0.32)
    iris_m = b.add_material("Real_Iris_HazelGreen", (0.24, 0.42, 0.28), roughness=0.12)
    sclera_m = b.add_material("Real_Sclera", (0.96, 0.95, 0.94), roughness=0.18)
    pupil_m = b.add_material("Real_Pupil", (0.02, 0.02, 0.02), roughness=0.05)
    hi_m = b.add_material("Real_Highlight", (1.0, 1.0, 1.0), roughness=0.02, emissive=(0.9, 0.9, 0.9))
    lash_m = b.add_material("Real_Lash", (0.06, 0.04, 0.03), roughness=0.4)
    dress_m = b.add_material("Real_Dress_Emerald", (0.06, 0.28, 0.24), roughness=0.58)
    belt_m = b.add_material("Real_Belt_Gold", (0.78, 0.62, 0.28), roughness=0.25, metallic=0.85)
    shoe_m = b.add_material("Real_Heels_Black", (0.05, 0.05, 0.06), roughness=0.22)

    # --- HEAD & SCULPTED FACIAL ANATOMY ---
    add_ellipsoid(b, "Head_Cranium", (0.0, 0.005, 1.595), (0.076, 0.092, 0.096), skin_m)
    add_ellipsoid(b, "Head_Jaw", (0.0, -0.022, 1.535), (0.056, 0.062, 0.052), skin_m)
    add_ellipsoid(b, "Head_Chin", (0.0, -0.064, 1.495), (0.022, 0.024, 0.018), skin_m)
    for side in (-1, 1):
        add_ellipsoid(b, f"Cheekbone_{side}", (side * 0.046, -0.054, 1.560), (0.026, 0.024, 0.022), skin_m)
        add_ellipsoid(b, f"Ear_{side}", (side * 0.076, 0.004, 1.572), (0.010, 0.018, 0.028), skin_m, rot=(0, 0, side * math.radians(12)))

    # Nose (Bridge + Tip + Nostrils)
    add_cylinder_cone(b, "Nose_Bridge", (0.0, -0.084, 1.568), 0.008, 0.006, 0.020, (math.radians(-18), 0, 0), skin_m)
    add_ellipsoid(b, "Nose_Tip", (0.0, -0.094, 1.546), (0.009, 0.010, 0.008), skin_m)
    for side in (-1, 1):
        add_ellipsoid(b, f"Nostril_{side}", (side * 0.008, -0.088, 1.543), (0.005, 0.006, 0.005), skin_m)

    # Lips (Upper & Lower)
    add_tube(b, "Upper_Lip", [(-0.020, -0.075, 1.521), (-0.008, -0.086, 1.523), (0.0, -0.088, 1.521), (0.008, -0.086, 1.523), (0.020, -0.075, 1.521)], [0.0025, 0.0045, 0.0040, 0.0045, 0.0025], lip_m)
    add_tube(b, "Lower_Lip", [(-0.018, -0.075, 1.517), (0.0, -0.087, 1.514), (0.018, -0.075, 1.517)], [0.0025, 0.0055, 0.0025], lip_m)

    # Eyes
    build_realistic_eye(b, "Eye_L", (0.031, -0.075, 1.582), 1, iris_m, sclera_m, pupil_m, hi_m, lash_m, skin_m)
    build_realistic_eye(b, "Eye_R", (-0.031, -0.075, 1.582), -1, iris_m, sclera_m, pupil_m, hi_m, lash_m, skin_m)

    # --- FLOWING LAYERED REALISTIC HAIR ---
    add_ellipsoid(b, "Hair_Scalp", (0.0, 0.012, 1.612), (0.084, 0.100, 0.098), hair_m)
    # Front curtain bangs & side locks
    for side in (-1, 1):
        add_tube(b, f"Hair_FrontLock_{side}", [
            (side * 0.012, -0.035, 1.695),
            (side * 0.068, -0.065, 1.625),
            (side * 0.088, -0.045, 1.510),
            (side * 0.096, -0.020, 1.380),
        ], [0.018, 0.022, 0.016, 0.006], hair_m)
        add_tube(b, f"Hair_SideWave_{side}", [
            (side * 0.055, 0.010, 1.670),
            (side * 0.096, 0.015, 1.540),
            (side * 0.110, 0.025, 1.360),
            (side * 0.102, 0.035, 1.180),
        ], [0.024, 0.028, 0.022, 0.008], hair_m)

    # Back cascading hair strands
    for i in range(-4, 5):
        ang = i * 0.18
        sx = math.sin(ang) * 0.082
        sy = math.cos(ang) * 0.088
        add_tube(b, f"Hair_Back_{i+4}", [
            (sx * 0.6, sy * 0.6, 1.675),
            (sx * 1.05, sy * 1.05, 1.560),
            (sx * 1.18, sy * 1.15, 1.380),
            (sx * 1.10, sy * 1.22, 1.190),
        ], [0.024, 0.028, 0.024, 0.008], hair_m)

    # --- NECK, SHOULDERS & TORSO ---
    add_cylinder_cone(b, "Neck", (0.0, 0.004, 1.445), 0.042, 0.038, 0.055, (0, 0, 0), skin_m)
    add_ellipsoid(b, "Upper_Chest", (0.0, 0.0, 1.355), (0.135, 0.082, 0.065), skin_m)
    # Dress / Fitted Bodice
    add_cylinder_cone(b, "Torso_Bodice", (0.0, 0.0, 1.225), 0.102, 0.132, 0.115, (0, 0, 0), dress_m)
    add_cylinder_cone(b, "Torso_Waist", (0.0, 0.0, 1.075), 0.118, 0.100, 0.055, (0, 0, 0), dress_m)
    # Gold Waist Belt
    add_cylinder_cone(b, "Waist_Belt", (0.0, 0.0, 1.095), 0.104, 0.104, 0.014, (0, 0, 0), belt_m)
    # Flowing Midi Skirt
    add_cylinder_cone(b, "Skirt", (0.0, 0.0, 0.875), 0.215, 0.118, 0.175, (0, 0, 0), dress_m, segs=48)

    # --- ARMS & HANDS WITH FINGERS ---
    for side in (-1, 1):
        add_ellipsoid(b, f"Shoulder_{side}", (side * 0.145, 0.0, 1.345), (0.038, 0.038, 0.038), skin_m)
        add_cylinder_cone(b, f"UpperArm_{side}", (side * 0.165, 0.0, 1.215), 0.032, 0.036, 0.125, (0, side * math.radians(-7), 0), skin_m)
        add_ellipsoid(b, f"Elbow_{side}", (side * 0.180, 0.005, 1.090), (0.030, 0.030, 0.030), skin_m)
        add_cylinder_cone(b, f"Forearm_{side}", (side * 0.192, -0.012, 0.975), 0.024, 0.030, 0.115, (math.radians(8), side * math.radians(-4), 0), skin_m)
        # Palm & Fingers
        hx, hy, hz = side * 0.200, -0.028, 0.845
        add_ellipsoid(b, f"Palm_{side}", (hx, hy, hz), (0.014, 0.024, 0.032), skin_m)
        for f_idx in range(4):
            fy = hy - 0.012 + f_idx * 0.008
            add_cylinder_cone(b, f"Finger_{side}_{f_idx}", (hx, fy, hz - 0.042), 0.0035, 0.0045, 0.020, (0, 0, 0), skin_m, segs=12)
        add_cylinder_cone(b, f"Thumb_{side}", (hx - side * 0.008, hy - 0.022, hz - 0.015), 0.004, 0.005, 0.015, (math.radians(25), 0, 0), skin_m, segs=12)

    # --- LEGS & HEELED SHOES ---
    for side in (-1, 1):
        lx = side * 0.068
        add_cylinder_cone(b, f"Thigh_{side}", (lx, 0.0, 0.66), 0.052, 0.068, 0.18, (0, 0, 0), skin_m)
        add_ellipsoid(b, f"Knee_{side}", (lx, -0.005, 0.48), (0.044, 0.046, 0.044), skin_m)
        add_cylinder_cone(b, f"Calf_{side}", (lx, 0.005, 0.29), 0.034, 0.048, 0.19, (0, 0, 0), skin_m)
        # Heeled Shoe
        add_ellipsoid(b, f"Shoe_Body_{side}", (lx, -0.038, 0.048), (0.036, 0.088, 0.028), shoe_m, rot=(math.radians(12), 0, 0))
        add_cylinder_cone(b, f"Shoe_Heel_{side}", (lx, 0.032, 0.035), 0.006, 0.010, 0.035, (0, 0, 0), shoe_m, segs=16)

    out_path = os.path.join(os.path.dirname(__file__), "realistic_girl.glb")
    b.save_glb(out_path)
    print("Exported:", out_path, f"({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
