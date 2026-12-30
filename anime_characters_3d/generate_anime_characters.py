import bpy
import bmesh
import math
from mathutils import Vector, Euler

# ==============================================================================
# ANIME GIRL & ANIME BOY - HIGH-DETAIL PROCEDURAL BLENDER 4.2 GENERATOR
# ==============================================================================

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def get_or_create_collection(name, parent=None):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col

def link_obj(obj, collection):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)

def make_material(name, base_color, roughness=0.45, metallic=0.0, specular=0.35, emission=None, emission_strength=0.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular

    if emission is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission_strength

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat

def add_smooth_subsurf(obj, levels=2, render_levels=2):
    for poly in obj.data.polygons:
        poly.use_smooth = True
    mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = render_levels

def add_bevel(obj, width=0.004, segments=2):
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = width
    mod.segments = segments

def create_sphere(name, location, scale, collection, mat=None, segments=24, rings=16, subsurf=1):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, radius=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    link_obj(obj, collection)
    if mat:
        obj.data.materials.append(mat)
    if subsurf > 0:
        add_smooth_subsurf(obj, levels=subsurf, render_levels=subsurf)
    else:
        for p in obj.data.polygons:
            p.use_smooth = True
    return obj

def create_cylinder(name, location, scale, rotation, collection, mat=None, vertices=20, subsurf=1):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=1.0, depth=2.0, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    link_obj(obj, collection)
    if mat:
        obj.data.materials.append(mat)
    if subsurf > 0:
        add_smooth_subsurf(obj, levels=subsurf, render_levels=subsurf)
    else:
        for p in obj.data.polygons:
            p.use_smooth = True
    return obj

def create_cone(name, location, radius1, radius2, depth, rotation, collection, mat=None, vertices=20, subsurf=1):
    bpy.ops.mesh.primitive_cone_add(vertices=vertices, radius1=radius1, radius2=radius2, depth=depth, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    link_obj(obj, collection)
    if mat:
        obj.data.materials.append(mat)
    if subsurf > 0:
        add_smooth_subsurf(obj, levels=subsurf, render_levels=subsurf)
    else:
        for p in obj.data.polygons:
            p.use_smooth = True
    return obj

def create_hair_strand(name, points, radii, collection, mat, bevel_res=6):
    curve_data = bpy.data.curves.new(name=name + "_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 12
    curve_data.bevel_depth = 1.0
    curve_data.bevel_resolution = bevel_res
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new("NURBS")
    spline.points.add(len(points) - 1)
    for i, (pt, rad) in enumerate(zip(points, radii)):
        spline.points[i].co = (pt[0], pt[1], pt[2], 1.0)
        spline.points[i].radius = rad
    spline.use_endpoint_u = True
    spline.order_u = min(4, len(points))

    obj = bpy.data.objects.new(name, curve_data)
    link_obj(obj, collection)
    obj.data.materials.append(mat)
    return obj

def create_anime_eye(prefix, center, side, iris_mat, sclera_mat, pupil_mat, highlight_mat, lash_mat, collection):
    # side: +1 for left (positive X), -1 for right (negative X)
    x, y, z = center
    # Sclera
    create_sphere(f"{prefix}_Sclera", (x, y, z), (0.026, 0.016, 0.032), collection, sclera_mat, subsurf=1)
    # Iris
    create_sphere(f"{prefix}_Iris", (x + side * 0.002, y - 0.011, z - 0.001), (0.018, 0.008, 0.024), collection, iris_mat, subsurf=1)
    # Pupil
    create_sphere(f"{prefix}_Pupil", (x + side * 0.002, y - 0.016, z - 0.001), (0.009, 0.005, 0.013), collection, pupil_mat, subsurf=1)
    # Specular Highlights (anime style)
    create_sphere(f"{prefix}_Highlight1", (x + side * 0.007, y - 0.019, z + 0.009), (0.0045, 0.003, 0.0045), collection, highlight_mat, subsurf=0)
    create_sphere(f"{prefix}_Highlight2", (x - side * 0.005, y - 0.019, z - 0.008), (0.0025, 0.002, 0.0025), collection, highlight_mat, subsurf=0)
    # Upper Eyelash
    create_hair_strand(
        f"{prefix}_Eyelash",
        [
            (x - side * 0.024, y - 0.010, z + 0.014),
            (x, y - 0.017, z + 0.026),
            (x + side * 0.026, y - 0.008, z + 0.012),
        ],
        [0.003, 0.0055, 0.002],
        collection,
        lash_mat,
    )
    # Eyebrow
    create_hair_strand(
        f"{prefix}_Eyebrow",
        [
            (x - side * 0.022, y - 0.013, z + 0.038),
            (x, y - 0.016, z + 0.043),
            (x + side * 0.024, y - 0.010, z + 0.036),
        ],
        [0.0025, 0.0035, 0.0018],
        collection,
        lash_mat,
    )

def build_anime_girl(offset_x=-0.55):
    col = get_or_create_collection("Anime_Girl")

    # Materials
    skin_mat = make_material("Girl_Skin", (0.98, 0.84, 0.76), roughness=0.55, specular=0.25)
    hair_mat = make_material("Girl_Hair_Pink", (0.92, 0.42, 0.62), roughness=0.35, specular=0.5)
    iris_mat = make_material("Girl_Iris_Violet", (0.35, 0.22, 0.78), roughness=0.15, specular=0.8)
    sclera_mat = make_material("Anime_Sclera", (0.98, 0.98, 0.99), roughness=0.2)
    pupil_mat = make_material("Anime_Pupil", (0.04, 0.03, 0.06), roughness=0.1)
    highlight_mat = make_material("Anime_Highlight", (1.0, 1.0, 1.0), roughness=0.05, emission=(1.0, 1.0, 1.0), emission_strength=1.5)
    lash_mat = make_material("Girl_Lash", (0.12, 0.06, 0.10), roughness=0.4)
    blazer_mat = make_material("Girl_Blazer_Navy", (0.10, 0.14, 0.28), roughness=0.6)
    shirt_mat = make_material("Girl_Shirt_White", (0.95, 0.96, 0.98), roughness=0.55)
    skirt_mat = make_material("Girl_Skirt_Plaid", (0.55, 0.12, 0.20), roughness=0.55)
    ribbon_mat = make_material("Girl_Ribbon_Red", (0.82, 0.12, 0.18), roughness=0.4)
    sock_mat = make_material("Girl_Socks_White", (0.94, 0.94, 0.96), roughness=0.6)
    shoe_mat = make_material("Girl_Shoes_Brown", (0.22, 0.12, 0.08), roughness=0.35, specular=0.5)

    ox = offset_x

    # Head & Face (stylized anime proportions)
    create_sphere("Girl_Head", (ox, 0.0, 1.50), (0.105, 0.110, 0.120), col, skin_mat, subsurf=2)
    # Chin / Jawline
    create_sphere("Girl_Chin", (ox, -0.028, 1.425), (0.052, 0.055, 0.052), col, skin_mat, subsurf=2)
    # Nose (subtle anime nose)
    create_cone("Girl_Nose", (ox, -0.108, 1.480), 0.008, 0.002, 0.018, (math.radians(-75), 0, 0), col, skin_mat, subsurf=1)
    # Mouth
    create_hair_strand(
        "Girl_Mouth",
        [(ox - 0.014, -0.095, 1.445), (ox, -0.099, 1.442), (ox + 0.014, -0.095, 1.445)],
        [0.0018, 0.0024, 0.0018],
        col,
        lash_mat,
    )
    # Ears
    for side in (-1, 1):
        create_sphere(f"Girl_Ear_{side}", (ox + side * 0.102, 0.005, 1.485), (0.016, 0.022, 0.032), col, skin_mat, subsurf=1)

    # Eyes
    create_anime_eye("Girl_Eye_L", (ox + 0.044, -0.088, 1.505), 1, iris_mat, sclera_mat, pupil_mat, highlight_mat, lash_mat, col)
    create_anime_eye("Girl_Eye_R", (ox - 0.044, -0.088, 1.505), -1, iris_mat, sclera_mat, pupil_mat, highlight_mat, lash_mat, col)

    # Hair Cap
    create_sphere("Girl_Hair_Cap", (ox, 0.008, 1.525), (0.116, 0.122, 0.125), col, hair_mat, subsurf=2)

    # Layered Anime Bangs
    bang_configs = [
        (0.0, -0.112, 1.565, 0.024, 0.004),
        (-0.038, -0.106, 1.562, 0.020, 0.004),
        (0.038, -0.106, 1.562, 0.020, 0.004),
        (-0.072, -0.088, 1.555, 0.018, 0.004),
        (0.072, -0.088, 1.555, 0.018, 0.004),
    ]
    for idx, (bx, by, bz, r0, r1) in enumerate(bang_configs):
        create_hair_strand(
            f"Girl_Bang_{idx}",
            [
                (ox + bx * 0.5, by + 0.04, bz + 0.06),
                (ox + bx, by, bz),
                (ox + bx * 1.05, by - 0.012, bz - 0.055),
            ],
            [r0, r0 * 0.85, r1],
            col,
            hair_mat,
        )

    # Twin-tails (long flowing anime twin-tails)
    for side in (-1, 1):
        create_hair_strand(
            f"Girl_TwinTail_{side}",
            [
                (ox + side * 0.115, 0.02, 1.56),
                (ox + side * 0.175, 0.05, 1.46),
                (ox + side * 0.210, 0.07, 1.28),
                (ox + side * 0.225, 0.08, 1.08),
                (ox + side * 0.205, 0.09, 0.92),
            ],
            [0.028, 0.042, 0.038, 0.024, 0.006],
            col,
            hair_mat,
        )
        # Hair tie
        create_sphere(f"Girl_HairTie_{side}", (ox + side * 0.118, 0.022, 1.558), (0.022, 0.022, 0.022), col, ribbon_mat, subsurf=1)

    # Neck
    create_cylinder("Girl_Neck", (ox, 0.0, 1.365), (0.034, 0.034, 0.055), (0, 0, 0), col, skin_mat)

    # Torso (School Blazer + Shirt)
    create_cylinder("Girl_UpperTorso", (ox, 0.0, 1.22), (0.115, 0.082, 0.125), (0, 0, 0), col, blazer_mat)
    create_cylinder("Girl_Waist", (ox, 0.0, 1.07), (0.085, 0.068, 0.075), (0, 0, 0), col, blazer_mat)
    # Shirt Collar & Front
    create_cone("Girl_Shirt_V", (ox, -0.055, 1.275), 0.045, 0.015, 0.09, (math.radians(15), 0, 0), col, shirt_mat, subsurf=1)
    # Ribbon Bow
    create_sphere("Girl_Ribbon_Center", (ox, -0.088, 1.265), (0.016, 0.012, 0.016), col, ribbon_mat, subsurf=1)
    for side in (-1, 1):
        create_cone(f"Girl_Ribbon_Wing_{side}", (ox + side * 0.028, -0.085, 1.262), 0.018, 0.004, 0.042, (0, side * math.radians(75), 0), col, ribbon_mat, subsurf=1)

    # Pleated Skirt
    create_cone("Girl_Skirt", (ox, 0.0, 0.91), 0.185, 0.092, 0.24, (0, 0, 0), col, skirt_mat, vertices=32, subsurf=1)

    # Arms & Hands
    for side in (-1, 1):
        # Shoulder
        create_sphere(f"Girl_Shoulder_{side}", (ox + side * 0.128, 0.0, 1.295), (0.036, 0.036, 0.036), col, blazer_mat, subsurf=1)
        # Upper Arm
        create_cylinder(f"Girl_UpperArm_{side}", (ox + side * 0.148, 0.0, 1.18), (0.028, 0.028, 0.105), (0, side * math.radians(-8), 0), col, blazer_mat)
        # Forearm
        create_cylinder(f"Girl_Forearm_{side}", (ox + side * 0.168, -0.015, 0.99), (0.024, 0.024, 0.095), (math.radians(8), side * math.radians(-4), 0), col, blazer_mat)
        # Hand
        create_sphere(f"Girl_Hand_{side}", (ox + side * 0.175, -0.028, 0.885), (0.020, 0.026, 0.032), col, skin_mat, subsurf=1)

    # Legs, Socks & Shoes
    for side in (-1, 1):
        lx = ox + side * 0.058
        # Thigh
        create_cylinder(f"Girl_Thigh_{side}", (lx, 0.0, 0.68), (0.044, 0.046, 0.16), (0, 0, 0), col, skin_mat)
        # Knee-high Sock
        create_cylinder(f"Girl_Calf_{side}", (lx, 0.0, 0.34), (0.034, 0.036, 0.19), (0, 0, 0), col, sock_mat)
        # Shoe
        create_sphere(f"Girl_Shoe_{side}", (lx, -0.035, 0.055), (0.038, 0.075, 0.036), col, shoe_mat, subsurf=1)

def build_anime_boy(offset_x=0.55):
    col = get_or_create_collection("Anime_Boy")

    # Materials
    skin_mat = make_material("Boy_Skin", (0.95, 0.80, 0.71), roughness=0.55, specular=0.25)
    hair_mat = make_material("Boy_Hair_DarkBlue", (0.08, 0.12, 0.24), roughness=0.38, specular=0.45)
    iris_mat = make_material("Boy_Iris_Amber", (0.85, 0.48, 0.12), roughness=0.15, specular=0.8)
    sclera_mat = make_material("Anime_Sclera", (0.98, 0.98, 0.99), roughness=0.2)
    pupil_mat = make_material("Anime_Pupil", (0.04, 0.03, 0.06), roughness=0.1)
    highlight_mat = make_material("Anime_Highlight", (1.0, 1.0, 1.0), roughness=0.05, emission=(1.0, 1.0, 1.0), emission_strength=1.5)
    lash_mat = make_material("Boy_Lash", (0.05, 0.06, 0.12), roughness=0.4)
    jacket_mat = make_material("Boy_Jacket_Charcoal", (0.14, 0.15, 0.18), roughness=0.6)
    shirt_mat = make_material("Boy_Shirt_White", (0.94, 0.95, 0.97), roughness=0.55)
    tie_mat = make_material("Boy_Tie_Crimson", (0.68, 0.10, 0.14), roughness=0.45)
    pants_mat = make_material("Boy_Pants_Slate", (0.12, 0.14, 0.18), roughness=0.65)
    shoe_mat = make_material("Boy_Shoes_Black", (0.06, 0.06, 0.07), roughness=0.3, specular=0.55)

    ox = offset_x

    # Head & Face (slightly sharper/taller anime boy proportions)
    create_sphere("Boy_Head", (ox, 0.0, 1.60), (0.104, 0.112, 0.122), col, skin_mat, subsurf=2)
    create_sphere("Boy_Chin", (ox, -0.030, 1.522), (0.048, 0.054, 0.052), col, skin_mat, subsurf=2)
    create_cone("Boy_Nose", (ox, -0.110, 1.580), 0.008, 0.002, 0.020, (math.radians(-75), 0, 0), col, skin_mat, subsurf=1)
    create_hair_strand(
        "Boy_Mouth",
        [(ox - 0.014, -0.096, 1.545), (ox, -0.098, 1.544), (ox + 0.014, -0.096, 1.545)],
        [0.0018, 0.0022, 0.0018],
        col,
        lash_mat,
    )
    for side in (-1, 1):
        create_sphere(f"Boy_Ear_{side}", (ox + side * 0.102, 0.005, 1.585), (0.016, 0.022, 0.034), col, skin_mat, subsurf=1)

    # Eyes
    create_anime_eye("Boy_Eye_L", (ox + 0.043, -0.088, 1.605), 1, iris_mat, sclera_mat, pupil_mat, highlight_mat, lash_mat, col)
    create_anime_eye("Boy_Eye_R", (ox - 0.043, -0.088, 1.605), -1, iris_mat, sclera_mat, pupil_mat, highlight_mat, lash_mat, col)

    # Hair Cap
    create_sphere("Boy_Hair_Cap", (ox, 0.008, 1.625), (0.115, 0.122, 0.124), col, hair_mat, subsurf=2)

    # Spiky / Layered Anime Boy Hair
    spikes = [
        (0.0, -0.115, 1.675, 0.024, 0.003),
        (-0.042, -0.108, 1.668, 0.022, 0.003),
        (0.042, -0.108, 1.668, 0.022, 0.003),
        (-0.085, -0.082, 1.655, 0.020, 0.003),
        (0.085, -0.082, 1.655, 0.020, 0.003),
        (-0.095, 0.02, 1.69, 0.025, 0.004),
        (0.095, 0.02, 1.69, 0.025, 0.004),
        (0.0, 0.08, 1.71, 0.028, 0.005),
    ]
    for idx, (sx, sy, sz, r0, r1) in enumerate(spikes):
        create_hair_strand(
            f"Boy_Spike_{idx}",
            [
                (ox + sx * 0.4, sy * 0.5, sz + 0.04),
                (ox + sx, sy, sz),
                (ox + sx * 1.15, sy - 0.015, sz - 0.055),
            ],
            [r0, r0 * 0.8, r1],
            col,
            hair_mat,
        )

    # Neck
    create_cylinder("Boy_Neck", (ox, 0.0, 1.460), (0.040, 0.040, 0.055), (0, 0, 0), col, skin_mat)

    # Torso (Athletic/Slender Anime Boy)
    create_cylinder("Boy_UpperTorso", (ox, 0.0, 1.30), (0.145, 0.092, 0.145), (0, 0, 0), col, jacket_mat)
    create_cylinder("Boy_Waist", (ox, 0.0, 1.11), (0.110, 0.080, 0.085), (0, 0, 0), col, jacket_mat)
    # Shirt V & Tie
    create_cone("Boy_Shirt_V", (ox, -0.062, 1.365), 0.048, 0.015, 0.10, (math.radians(15), 0, 0), col, shirt_mat, subsurf=1)
    create_cone("Boy_Tie", (ox, -0.088, 1.29), 0.022, 0.008, 0.14, (math.radians(180), 0, 0), col, tie_mat, subsurf=1)

    # Arms & Hands
    for side in (-1, 1):
        create_sphere(f"Boy_Shoulder_{side}", (ox + side * 0.158, 0.0, 1.385), (0.042, 0.042, 0.042), col, jacket_mat, subsurf=1)
        create_cylinder(f"Boy_UpperArm_{side}", (ox + side * 0.178, 0.0, 1.26), (0.034, 0.034, 0.115), (0, side * math.radians(-6), 0), col, jacket_mat)
        create_cylinder(f"Boy_Forearm_{side}", (ox + side * 0.194, -0.015, 1.05), (0.028, 0.028, 0.105), (math.radians(6), side * math.radians(-3), 0), col, jacket_mat)
        create_sphere(f"Boy_Hand_{side}", (ox + side * 0.200, -0.025, 0.935), (0.024, 0.028, 0.036), col, skin_mat, subsurf=1)

    # Trousers & Shoes
    for side in (-1, 1):
        lx = ox + side * 0.068
        create_cylinder(f"Boy_Thigh_{side}", (lx, 0.0, 0.80), (0.055, 0.058, 0.20), (0, 0, 0), col, pants_mat)
        create_cylinder(f"Boy_Calf_{side}", (lx, 0.0, 0.39), (0.044, 0.046, 0.22), (0, 0, 0), col, pants_mat)
        create_sphere(f"Boy_Shoe_{side}", (lx, -0.042, 0.058), (0.044, 0.088, 0.040), col, shoe_mat, subsurf=1)

def setup_studio():
    col = get_or_create_collection("Studio_Setup")
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "CYCLES"

    # Key Light
    bpy.ops.object.light_add(type="AREA", location=(1.8, -2.5, 2.8))
    key = bpy.context.active_object
    key.name = "Key_Light"
    key.data.energy = 350
    key.data.size = 2.0
    key.rotation_euler = (math.radians(55), 0, math.radians(35))
    link_obj(key, col)

    # Fill Light
    bpy.ops.object.light_add(type="AREA", location=(-2.2, -2.0, 2.0))
    fill = bpy.context.active_object
    fill.name = "Fill_Light"
    fill.data.energy = 140
    fill.data.size = 2.5
    fill.rotation_euler = (math.radians(65), 0, math.radians(-45))
    link_obj(fill, col)

    # Rim Light
    bpy.ops.object.light_add(type="AREA", location=(0.0, 2.5, 2.4))
    rim = bpy.context.active_object
    rim.name = "Rim_Light"
    rim.data.energy = 260
    rim.data.size = 2.0
    rim.rotation_euler = (math.radians(-65), 0, 0)
    link_obj(rim, col)

    # Camera
    bpy.ops.object.camera_add(location=(0.0, -3.4, 1.15), rotation=(math.radians(84), 0, 0))
    cam = bpy.context.active_object
    cam.name = "Main_Camera"
    scene.camera = cam
    link_obj(cam, col)

def main():
    clear_scene()
    build_anime_girl(offset_x=-0.55)
    build_anime_boy(offset_x=0.55)
    setup_studio()

    out_dir = r"C:\Users\Aradhya Pandey\.gemini\antigravity\scratch\anime_characters_3d"
    blend_path = out_dir + r"\anime_characters.blend"
    glb_path = out_dir + r"\anime_characters.glb"

    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    bpy.ops.export_scene.gltf(filepath=glb_path, export_format="GLB")
    print("Successfully generated:", blend_path, "and", glb_path)

if __name__ == "__main__":
    main()
