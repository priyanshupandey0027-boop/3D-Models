"""
Assemble hyper-detailed sculpted realistic girl meshes + embedded high-resolution PBR PNG textures
into a self-contained glTF 2.0 Binary (.glb) file and render multi-angle visual inspection previews.
"""
import json
import os
import struct
import time
import numpy as np

from realistic_textures import (
    generate_face_textures,
    generate_body_skin_textures,
    generate_iris_texture,
    generate_hair_textures,
    generate_emerald_satin_textures,
    generate_leather_textures,
    generate_brushed_gold_textures,
)
from realistic_mesh import build_all_meshes
from software_render import render_view


class HighDetailGLBWriter:
    def __init__(self):
        self.bin_data = bytearray()
        self.buffer_views = []
        self.accessors = []
        self.images = []
        self.textures = []
        self.materials = []
        self.mat_idx_map = {}
        self.meshes = []
        self.nodes = []
        self.tex_cache = {}
        self.extensions_used = set()

    def _pad4(self):
        while len(self.bin_data) % 4 != 0:
            self.bin_data.append(0)

    def _append_bytes(self, raw, target=None):
        self._pad4()
        off = len(self.bin_data)
        self.bin_data.extend(raw)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def add_png_texture(self, name, png_bytes):
        key = id(png_bytes)
        if key in self.tex_cache:
            return self.tex_cache[key]
        bv = self._append_bytes(png_bytes)
        img_idx = len(self.images)
        self.images.append({"name": name, "bufferView": bv, "mimeType": "image/png"})
        tex_idx = len(self.textures)
        self.textures.append({"source": img_idx, "sampler": 0})
        self.tex_cache[key] = tex_idx
        return tex_idx

    def add_material(self, name, spec):
        pbr = {
            "baseColorFactor": [float(c) for c in spec.get("base_color", (1.0, 1.0, 1.0))] + [1.0],
            "metallicFactor": float(spec.get("metallic", 0.0)),
            "roughnessFactor": float(spec.get("roughness", 0.5)),
        }
        if spec.get("albedo_png"):
            pbr["baseColorTexture"] = {"index": self.add_png_texture(f"{name}_albedo", spec["albedo_png"])}
        if spec.get("mr_png"):
            pbr["metallicRoughnessTexture"] = {"index": self.add_png_texture(f"{name}_mr", spec["mr_png"])}

        mat = {"name": name, "pbrMetallicRoughness": pbr}
        if spec.get("normal_png"):
            mat["normalTexture"] = {
                "index": self.add_png_texture(f"{name}_normal", spec["normal_png"]),
                "scale": float(spec.get("normal_scale", 1.0)),
            }
        if spec.get("double_sided", False):
            mat["doubleSided"] = True
        if spec.get("clearcoat", 0.0) > 0.0:
            self.extensions_used.add("KHR_materials_clearcoat")
            mat.setdefault("extensions", {})["KHR_materials_clearcoat"] = {
                "clearcoatFactor": float(spec["clearcoat"]),
                "clearcoatRoughnessFactor": float(spec.get("clearcoat_roughness", 0.08)),
            }
        if spec.get("sheen", 0.0) > 0.0:
            self.extensions_used.add("KHR_materials_sheen")
            sc = spec.get("sheen_color", (0.25, 0.70, 0.55))
            mat.setdefault("extensions", {})["KHR_materials_sheen"] = {
                "sheenColorFactor": [float(c) for c in sc],
                "sheenRoughnessFactor": float(spec.get("sheen_roughness", 0.35)),
            }
        idx = len(self.materials)
        self.materials.append(mat)
        self.mat_idx_map[name] = idx
        return idx

    def add_mesh(self, mesh):
        pos = np.ascontiguousarray(mesh["positions"], dtype=np.float32)
        nrm = np.ascontiguousarray(mesh["normals"], dtype=np.float32)
        uv = np.ascontiguousarray(mesh["uvs"], dtype=np.float32)
        ind = np.ascontiguousarray(mesh["indices"], dtype=np.uint32)

        bv_pos = self._append_bytes(pos.tobytes(), target=34962)
        bv_nrm = self._append_bytes(nrm.tobytes(), target=34962)
        bv_uv = self._append_bytes(uv.tobytes(), target=34962)
        bv_ind = self._append_bytes(ind.tobytes(), target=34963)

        acc_pos = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": int(len(pos)),
            "type": "VEC3",
            "min": [float(x) for x in pos.min(axis=0)],
            "max": [float(x) for x in pos.max(axis=0)],
        })
        acc_nrm = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_nrm,
            "componentType": 5126,
            "count": int(len(nrm)),
            "type": "VEC3",
        })
        acc_uv = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_uv,
            "componentType": 5126,
            "count": int(len(uv)),
            "type": "VEC2",
        })
        acc_ind = len(self.accessors)
        self.accessors.append({
            "bufferView": bv_ind,
            "componentType": 5125,
            "count": int(len(ind)),
            "type": "SCALAR",
        })

        mi = len(self.meshes)
        self.meshes.append({
            "name": mesh["name"],
            "primitives": [{
                "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv},
                "indices": acc_ind,
                "material": self.mat_idx_map[mesh["material"]],
            }],
        })
        self.nodes.append({"name": mesh["name"], "mesh": mi})

    def save(self, filepath):
        self._pad4()
        gltf = {
            "asset": {"version": "2.0", "generator": "RealisticGirlHD High-Detail GLB Pipeline"},
            "scene": 0,
            "scenes": [{"name": "Scene", "nodes": list(range(len(self.nodes)))}],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "textures": self.textures,
            "images": self.images,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
            "accessors": self.accessors,
            "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": len(self.bin_data)}],
        }
        if self.extensions_used:
            gltf["extensionsUsed"] = sorted(self.extensions_used)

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


def main():
    t0 = time.time()
    print("1/4 Generating high-resolution procedural PBR textures...")
    face_tex = generate_face_textures(size=1024)
    body_tex = generate_body_skin_textures(size=1024)
    iris_tex = generate_iris_texture(size=512)
    hair_tex = generate_hair_textures(w=512, h=1024)
    satin_tex = generate_emerald_satin_textures(size=1024)
    leather_tex = generate_leather_textures(size=512)
    gold_tex = generate_brushed_gold_textures(size=512)

    mat_defs = {
        "face_skin": {
            "albedo_png": face_tex["albedo"],
            "normal_png": face_tex["normal"],
            "mr_png": face_tex["mr"],
            "normal_scale": 0.75,
            "roughness": 1.0,
            "metallic": 0.0,
            "base_color": (1.0, 1.0, 1.0),
        },
        "body_skin": {
            "albedo_png": body_tex["albedo"],
            "normal_png": body_tex["normal"],
            "mr_png": body_tex["mr"],
            "normal_scale": 0.55,
            "roughness": 1.0,
            "metallic": 0.0,
            "base_color": (1.0, 1.0, 1.0),
        },
        "eye_iris": {
            "albedo_png": iris_tex["albedo"],
            "normal_png": iris_tex["normal"],
            "normal_scale": 0.45,
            "roughness": 0.04,
            "metallic": 0.0,
            "clearcoat": 1.0,
            "clearcoat_roughness": 0.02,
            "base_color": (1.0, 1.0, 1.0),
        },
        "eyelash": {
            "base_color": (0.045, 0.028, 0.022),
            "roughness": 0.45,
            "metallic": 0.0,
            "double_sided": True,
        },
        "hair_dark": {
            "albedo_png": hair_tex["albedo"],
            "normal_png": hair_tex["normal"],
            "mr_png": hair_tex["mr"],
            "normal_scale": 1.1,
            "base_color": (0.68, 0.62, 0.58),
            "roughness": 1.0,
            "double_sided": True,
            "clearcoat": 0.25,
            "clearcoat_roughness": 0.32,
        },
        "hair_chestnut": {
            "albedo_png": hair_tex["albedo"],
            "normal_png": hair_tex["normal"],
            "mr_png": hair_tex["mr"],
            "normal_scale": 1.1,
            "base_color": (1.0, 0.94, 0.90),
            "roughness": 1.0,
            "double_sided": True,
            "clearcoat": 0.30,
            "clearcoat_roughness": 0.28,
        },
        "hair_highlight": {
            "albedo_png": hair_tex["albedo"],
            "normal_png": hair_tex["normal"],
            "mr_png": hair_tex["mr"],
            "normal_scale": 1.1,
            "base_color": (1.0, 0.88, 0.72),
            "roughness": 1.0,
            "double_sided": True,
            "clearcoat": 0.38,
            "clearcoat_roughness": 0.24,
        },
        "emerald_satin": {
            "albedo_png": satin_tex["albedo"],
            "normal_png": satin_tex["normal"],
            "mr_png": satin_tex["mr"],
            "normal_scale": 0.85,
            "base_color": (1.0, 1.0, 1.0),
            "roughness": 1.0,
            "double_sided": True,
            "sheen": 0.65,
            "sheen_color": (0.18, 0.65, 0.50),
            "sheen_roughness": 0.30,
        },
        "leather_black": {
            "albedo_png": leather_tex["albedo"],
            "normal_png": leather_tex["normal"],
            "mr_png": leather_tex["mr"],
            "normal_scale": 0.85,
            "base_color": (1.0, 1.0, 1.0),
            "roughness": 1.0,
            "clearcoat": 0.7,
            "clearcoat_roughness": 0.14,
        },
        "gold_metal": {
            "albedo_png": gold_tex["albedo"],
            "normal_png": gold_tex["normal"],
            "mr_png": gold_tex["mr"],
            "normal_scale": 0.5,
            "base_color": (1.0, 1.0, 1.0),
            "roughness": 1.0,
            "metallic": 1.0,
        },
        "emerald_gem": {
            "base_color": (0.04, 0.52, 0.34),
            "roughness": 0.05,
            "metallic": 0.05,
            "clearcoat": 1.0,
            "clearcoat_roughness": 0.02,
        },
    }

    # Check raw texture bytes size
    tex_bytes = sum(len(v) for k in mat_defs for vk, v in mat_defs[k].items() if vk.endswith("_png") and v)
    print(f"   Textures ready ({len(mat_defs)} materials, raw unique/shared PNG refs sum ~ {tex_bytes / 1e6:.2f} MB)")

    print("2/4 Building continuous sculpted 3D meshes...")
    meshes = build_all_meshes()
    total_verts = sum(len(m["positions"]) for m in meshes)
    total_tris = sum(len(m["indices"]) // 3 for m in meshes)
    print(f"   Meshes: {len(meshes)} | Vertices: {total_verts:,} | Triangles: {total_tris:,}")

    print("3/4 Packing GLB file...")
    writer = HighDetailGLBWriter()
    for m_name, m_spec in mat_defs.items():
        writer.add_material(m_name, m_spec)
    for m in meshes:
        writer.add_mesh(m)

    out_glb = os.path.join(os.path.dirname(__file__), "realistic_girl_hd.glb")
    writer.save(out_glb)
    size_mb = os.path.getsize(out_glb) / (1024 * 1024)
    print(f"   Saved {out_glb} ({os.path.getsize(out_glb):,} bytes = {size_mb:.2f} MB)")

    # Render inspection previews into artifact folder
    preview_dir = r"C:\Users\Aradhya Pandey\.gemini\antigravity\brain\6354a027-7820-4ac3-bf97-98adc543a62b\scratch"
    os.makedirs(preview_dir, exist_ok=True)
    print("4/4 Rendering visual inspection previews...")
    views = [
        ("preview_front.png",   (0.0,  0.96, 3.05), (0.0, 0.88, 0.0), 34.0, 520, 760),
        ("preview_34.png",      (1.85, 1.05, 2.55), (0.0, 0.88, 0.0), 34.0, 520, 760),
        ("preview_back.png",    (0.0,  1.05, -2.95), (0.0, 0.90, 0.0), 34.0, 520, 760),
        ("preview_face.png",    (0.0,  1.565, 0.56), (0.0, 1.562, 0.02), 34.0, 560, 620),
        ("preview_face_34.png", (0.34, 1.585, 0.48), (0.0, 1.560, 0.02), 34.0, 560, 620),
    ]
    for fname, eye, target, fov, w, h in views:
        img = render_view(meshes, mat_defs, eye, target, fov_deg=fov, width=w, height=h)
        p = os.path.join(preview_dir, fname)
        img.save(p)
        print(f"   Rendered {p}")

    print(f"Done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
