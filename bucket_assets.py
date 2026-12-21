from pathlib import Path
import numpy as np
from PIL import Image

from bucket_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

Resample = getattr(Image, "Resampling", Image)

BUCKET_SPECS = [
    ("bucket",               ["bucket_empty"],       "empty",   (0.28, 0.30, 0.34), (0.20, 0.22, 0.25),   0,  75, None,               None,               101),
    ("water_bucket",         ["bucket_water"],       "fluid",   (0.18, 0.54, 0.92), (0.10, 0.34, 0.72),   0,  16, None,               None,               127),
    ("lava_bucket",          ["bucket_lava"],        "fluid",   (1.00, 0.68, 0.14), (0.86, 0.22, 0.06), 248,  34, None,               None,               151),
    ("milk_bucket",          ["bucket_milk"],        "fluid",   (0.97, 0.97, 0.95), (0.88, 0.89, 0.88),   0,  42, None,               None,               179),
    ("powder_snow_bucket",   ["bucket_powder_snow"], "mound",   (0.95, 0.98, 1.00), (0.80, 0.88, 0.96),   0, 192, None,               None,               211),
    ("cod_bucket",           ["bucket_cod"],         "fish",    (0.18, 0.54, 0.92), (0.10, 0.34, 0.72),   0,  16, (0.72, 0.60, 0.48), (0.48, 0.38, 0.30), 239),
    ("salmon_bucket",        ["bucket_salmon"],      "fish",    (0.18, 0.54, 0.92), (0.10, 0.34, 0.72),   0,  16, (0.68, 0.26, 0.24), (0.32, 0.44, 0.38), 269),
    ("tropical_fish_bucket", ["bucket_tropical"],    "fish",    (0.18, 0.56, 0.94), (0.10, 0.36, 0.74),   0,  16, (0.96, 0.48, 0.14), (0.96, 0.96, 0.96), 293),
    ("pufferfish_bucket",    ["bucket_pufferfish"],  "puffer",  (0.18, 0.54, 0.92), (0.10, 0.34, 0.72),   0,  16, (0.92, 0.74, 0.24), (0.34, 0.60, 0.72), 317),
    ("axolotl_bucket",       ["bucket_axolotl"],     "axolotl", (0.18, 0.56, 0.94), (0.10, 0.36, 0.74),   0,  16, (0.96, 0.70, 0.80), (0.88, 0.26, 0.50), 347),
    ("tadpole_bucket",       ["bucket_tadpole"],     "tadpole", (0.18, 0.54, 0.92), (0.10, 0.34, 0.72),   0,  16, (0.32, 0.24, 0.18), (0.48, 0.38, 0.28), 379),
]


def synthesize_bucket_2d_pbr(geo_mode: str, fill_c, edge_c, fill_em: int, fill_r: int, crit_c, acc_c, seed: int, res: int = 128):
    ux = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    vy = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    yy, xx = np.meshgrid(vy, ux, indexing="ij")

    n_metal = fbm_2d((xx + 1.0) * 14.0, (yy + 1.0) * 14.0, octaves=4, seed=seed)
    n_fluid = fbm_2d((xx + 1.0) * 10.0, (yy + 1.0) * 10.0, octaves=4, seed=seed + 31)

    t_y = np.clip((yy + 0.24) / 0.96, 0.0, 1.0)
    half_w = 0.56 - 0.17 * t_y
    in_pail = (yy >= -0.24) & (yy <= 0.72) & (np.abs(xx) <= half_w)

    d_rim_outer = (xx / 0.58) ** 2 + ((yy + 0.24) / 0.22) ** 2
    d_rim_inner = (xx / 0.49) ** 2 + ((yy + 0.24) / 0.165) ** 2
    in_rim = (d_rim_outer <= 1.0) & (d_rim_inner > 1.0)
    in_cavity = d_rim_inner <= 1.0

    d_base = (xx / 0.39) ** 2 + ((yy - 0.70) / 0.12) ** 2
    in_base_cap = (d_base <= 1.0) & (yy >= 0.66)
    hoop_y = 0.24 + 0.07 * (1.0 - (xx / 0.50) ** 2)
    in_hoop = in_pail & (np.abs(yy - hoop_y) <= 0.042)
    in_rivets = in_pail & (((np.abs(xx + 0.34) <= 0.032) | (np.abs(xx - 0.34) <= 0.032)) & (np.abs(yy - 0.02) <= 0.032))

    bail_r = np.sqrt((xx / 0.62) ** 2 + ((yy + 0.20) / 0.50) ** 2)
    in_bail = (np.abs(bail_r - 1.0) <= 0.065) & (yy <= -0.16)
    in_grip = in_bail & (np.abs(xx) <= 0.20) & (yy <= -0.60)

    cyl = np.sqrt(np.clip(1.0 - (xx / np.maximum(half_w + 0.02, 0.2)) ** 2, 0.0, 1.0))
    spec_streak = np.exp(-(((xx + 0.20) / 0.13) ** 2)) * 0.34
    steel_base = np.array([0.66, 0.70, 0.75], np.float32) * (0.54 + 0.50 * cyl[..., None]) * (0.88 + 0.22 * n_metal[..., None]) + spec_streak[..., None]
    steel_rim = np.array([0.76, 0.80, 0.85], np.float32) * (0.72 + 0.32 * n_metal[..., None])

    mask = in_bail | in_pail | in_base_cap | in_rim | in_cavity
    rgb = np.zeros((res, res, 3), dtype=np.float32)
    h = np.zeros((res, res), dtype=np.float32)
    m_f = np.zeros((res, res), dtype=np.float32)
    e_f = np.zeros((res, res), dtype=np.float32)
    r_f = np.full((res, res), 180.0, dtype=np.float32)

    rgb = np.where(in_bail[..., None], np.clip(steel_rim * 0.88, 0.0, 1.0), rgb)
    h = np.where(in_bail, 0.62, h)
    m_f = np.where(in_bail, 236.0, m_f)
    r_f = np.where(in_bail, 46.0, r_f)

    rgb = np.where(in_grip[..., None], np.array([0.42, 0.28, 0.16], np.float32) * (0.82 + 0.30 * n_metal[..., None]), rgb)
    m_f = np.where(in_grip, 0.0, m_f)
    r_f = np.where(in_grip, 168.0, r_f)

    pail_all = in_pail | in_base_cap
    rgb = np.where(pail_all[..., None], np.clip(steel_base, 0.0, 1.0), rgb)
    rgb = np.where((in_hoop | in_rivets)[..., None], np.clip(steel_base * 1.14, 0.0, 1.0), rgb)
    h = np.where(pail_all, 0.42 + cyl * 0.32 + n_metal * 0.08, h)
    h = np.where(in_hoop, h + 0.10, h)
    h = np.where(in_rivets, 0.86, h)
    m_f = np.where(pail_all, 238.0, m_f)
    r_f = np.where(pail_all, np.clip(44.0 + (1.0 - n_metal) * 28.0, 32.0, 82.0), r_f)

    fc = np.array(fill_c, dtype=np.float32)
    ec = np.array(edge_c, dtype=np.float32)
    if geo_mode == "empty":
        cav_grad = np.clip((yy + 0.40) / 0.34, 0.0, 1.0)
        cav_col = np.array([0.24, 0.26, 0.30], np.float32) * (0.55 + 0.55 * cav_grad[..., None])
        rgb = np.where(in_cavity[..., None], np.clip(cav_col, 0.0, 1.0), rgb)
        h = np.where(in_cavity, 0.22 + cav_grad * 0.12, h)
        m_f = np.where(in_cavity, 215.0, m_f)
        r_f = np.where(in_cavity, 74.0, r_f)
    elif geo_mode == "mound":
        d_snow = (xx / 0.52) ** 2 + ((yy + 0.30) / 0.25) ** 2
        in_snow = d_snow <= 1.0
        mask |= in_snow
        snow_dome = np.sqrt(np.clip(1.0 - np.minimum(d_snow, 1.0), 0.0, 1.0))
        snow_col = ec * (1.0 - snow_dome[..., None]) + fc * snow_dome[..., None] * (0.90 + 0.16 * n_fluid[..., None])
        rgb = np.where((in_cavity | in_snow)[..., None], np.clip(snow_col, 0.0, 1.0), rgb)
        h = np.where(in_cavity | in_snow, 0.64 + snow_dome * 0.24 + n_fluid * 0.08, h)
        m_f = np.where(in_cavity | in_snow, 0.0, m_f)
        r_f = np.where(in_cavity | in_snow, float(fill_r), r_f)
    else:
        ripple = 0.5 + 0.5 * np.sin(np.sqrt(d_rim_inner) * 16.0 + n_fluid * 4.0)
        fl_col = ec * (0.45 + 0.40 * (1.0 - ripple)[..., None]) + fc * (0.55 + 0.50 * ripple[..., None])
        if fill_em > 0:
            veins = np.power(np.clip(n_fluid * 1.35 - 0.15, 0.0, 1.0), 1.6)
            fl_col = ec * (1.0 - veins[..., None]) + np.array([1.0, 0.88, 0.32], np.float32) * veins[..., None]
        rgb = np.where(in_cavity[..., None], np.clip(fl_col, 0.0, 1.0), rgb)
        h = np.where(in_cavity, 0.52 + ripple * 0.08, h)
        m_f = np.where(in_cavity, 0.0, m_f)
        e_f = np.where(in_cavity, float(fill_em) * (0.72 + 0.28 * n_fluid) if fill_em > 0 else 0.0, e_f)
        r_f = np.where(in_cavity, float(fill_r), r_f)

    front_rim = in_rim & (yy >= -0.24)
    back_rim = in_rim & (yy < -0.24)
    rgb = np.where(back_rim[..., None], np.clip(steel_rim, 0.0, 1.0), rgb)
    h = np.where(back_rim, 0.78, h)
    m_f = np.where(back_rim, 242.0, m_f)
    r_f = np.where(back_rim, 34.0, r_f)

    if crit_c is not None:
        cc = np.array(crit_c, dtype=np.float32)
        ac = np.array(acc_c, dtype=np.float32)
        cx, cy = xx - 0.04, yy + 0.34
        if geo_mode == "axolotl":
            d_head = (cx / 0.24) ** 2 + (cy / 0.17) ** 2
            in_head = d_head <= 1.0
            gills = (
                (((np.abs(cx) - 0.26) / 0.11) ** 2 + ((cy + 0.08) / 0.045) ** 2 <= 1.0)
                | (((np.abs(cx) - 0.28) / 0.11) ** 2 + ((cy + 0.00) / 0.045) ** 2 <= 1.0)
                | (((np.abs(cx) - 0.25) / 0.10) ** 2 + ((cy - 0.08) / 0.045) ** 2 <= 1.0)
            )
            eyes = ((np.abs(cx) - 0.11) ** 2 + (cy + 0.01) ** 2) <= 0.0014
            in_crit = in_head | gills
            c_dome = np.sqrt(np.clip(1.0 - np.minimum(d_head, 1.0), 0.0, 1.0))
            c_col = np.where(gills[..., None], ac, cc * (0.74 + 0.34 * c_dome[..., None]))
            c_col = np.where(eyes[..., None], np.array([0.08, 0.06, 0.10], np.float32), c_col)
        elif geo_mode == "puffer":
            d_puf = (cx / 0.24) ** 2 + (cy / 0.21) ** 2
            spikes = (np.abs(d_puf - 1.05) <= 0.22) & (np.sin(np.arctan2(cy, cx) * 14.0) > 0.45)
            eyes = ((np.abs(cx) - 0.11) ** 2 + (cy + 0.03) ** 2) <= 0.0018
            in_crit = (d_puf <= 1.0) | spikes
            c_dome = np.sqrt(np.clip(1.0 - np.minimum(d_puf, 1.0), 0.0, 1.0))
            c_col = np.where((cy > 0.04)[..., None], np.array([0.95, 0.92, 0.80], np.float32), cc * (0.72 + 0.36 * c_dome[..., None]))
            c_col = np.where(spikes[..., None], ac, c_col)
            c_col = np.where(eyes[..., None], np.array([0.10, 0.12, 0.16], np.float32), c_col)
        elif geo_mode == "tadpole":
            d_tad = ((cx + 0.06) / 0.14) ** 2 + ((cy + 0.02) / 0.11) ** 2
            tail = (np.abs(cy + 0.02 - 0.05 * np.sin(cx * 18.0)) <= 0.05 * np.clip(1.4 - cx * 3.0, 0.0, 1.0)) & (cx >= 0.04) & (cx <= 0.34)
            in_crit = (d_tad <= 1.0) | tail
            c_dome = np.sqrt(np.clip(1.0 - np.minimum(d_tad, 1.0), 0.0, 1.0))
            c_col = np.where(tail[..., None], ac, cc * (0.70 + 0.40 * c_dome[..., None]))
        else:
            fx = cx * 0.82 + cy * 0.57
            fy = -cx * 0.57 + cy * 0.82
            d_body = (fx / 0.27) ** 2 + (fy / 0.13) ** 2
            in_tail = (fx >= 0.20) & (fx <= 0.40) & (np.abs(fy) <= (fx - 0.16) * 0.75)
            stripes = np.sin(fx * 28.0) > 0.25
            eye = ((fx + 0.15) ** 2 + (fy + 0.02) ** 2) <= 0.0014
            in_crit = (d_body <= 1.0) | in_tail
            c_dome = np.sqrt(np.clip(1.0 - np.minimum(d_body, 1.0), 0.0, 1.0))
            base_f = np.where((stripes & (geo_mode == "fish"))[..., None], cc * 0.75 + ac * 0.25, cc)
            if seed == 293:
                base_f = np.where((np.abs(np.sin(fx * 19.0)) > 0.72)[..., None], ac, cc)
            c_col = base_f * (0.70 + 0.38 * c_dome[..., None])
            c_col = np.where(eye[..., None], np.array([0.08, 0.08, 0.10], np.float32), c_col)

        mask |= in_crit
        rgb = np.where(in_crit[..., None], np.clip(c_col, 0.0, 1.0), rgb)
        h = np.where(in_crit, 0.76 + c_dome * 0.16, h)
        m_f = np.where(in_crit, 0.0, m_f)
        e_f = np.where(in_crit, 0.0, e_f)
        r_f = np.where(in_crit, 64.0, r_f)

    rgb = np.where(front_rim[..., None], np.clip(steel_rim, 0.0, 1.0), rgb)
    h = np.where(front_rim, 0.80, h)
    m_f = np.where(front_rim, 242.0, m_f)
    e_f = np.where(front_rim, 0.0, e_f)
    r_f = np.where(front_rim, 34.0, r_f)

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.where(mask, 255, 0).astype(np.uint8)[..., None]], axis=-1)
    norm = height_to_normal_dx(h, strength=4.0)
    mer = np.stack([
        np.clip(np.rint(m_f), 0, 255).astype(np.uint8),
        np.clip(np.rint(e_f), 0, 255).astype(np.uint8),
        np.clip(np.rint(r_f), 0, 255).astype(np.uint8),
        np.full((res, res), 255, dtype=np.uint8)
    ], axis=-1)
    return rgba, norm, mer


def build_3d_buckets(pack_root: Path):
    items_dir = pack_root / "textures" / "items"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_buckets"
    models_dir = pack_root / "models" / "entity"
    anim_dir = pack_root / "animations"
    att_dir = pack_root / "attachables"

    def _base_pail_bones():
        return [
            {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
            {
                "name": "pail_shell",
                "parent": "root_item",
                "pivot": [0.0, 3.5, 0.0],
                "cubes": [
                    {"origin": [-2.7, 0.0, -2.7], "size": [5.4, 0.9, 5.4], "uv": [0, 0]},
                    {"origin": [-3.2, 0.8, -3.2], "size": [6.4, 5.8, 0.8], "uv": [0, 0]},
                    {"origin": [-3.2, 0.8,  2.4], "size": [6.4, 5.8, 0.8], "uv": [0, 0]},
                    {"origin": [-3.2, 0.8, -2.4], "size": [0.8, 5.8, 4.8], "uv": [0, 0]},
                    {"origin": [ 2.4, 0.8, -2.4], "size": [0.8, 5.8, 4.8], "uv": [0, 0]}
                ]
            },
            {
                "name": "bail_handle",
                "parent": "pail_shell",
                "pivot": [0.0, 6.2, 0.0],
                "rotation": [26.0, 0.0, 0.0],
                "cubes": [
                    {"origin": [-3.5,  5.8,  -0.35], "size": [0.45, 3.6, 0.7], "uv": [0, 0]},
                    {"origin": [ 3.05, 5.8,  -0.35], "size": [0.45, 3.6, 0.7], "uv": [0, 0]},
                    {"origin": [-3.5,  9.0,  -0.35], "size": [7.0,  0.5, 0.7], "uv": [0, 0]},
                    {"origin": [-1.3,  8.85, -0.55], "size": [2.6,  0.8, 1.1], "uv": [32, 32]}
                ]
            }
        ]

    extra_bones = {
        "empty": [],
        "fluid": [
            {
                "name": "fluid_surface",
                "parent": "pail_shell",
                "pivot": [0.0, 5.4, 0.0],
                "cubes": [{"origin": [-2.4, 0.9, -2.4], "size": [4.8, 4.8, 4.8], "uv": [32, 0]}]
            }
        ],
        "mound": [
            {
                "name": "fluid_surface",
                "parent": "pail_shell",
                "pivot": [0.0, 5.8, 0.0],
                "cubes": [
                    {"origin": [-2.5, 0.9, -2.5], "size": [5.0, 5.5, 5.0], "uv": [32, 0]},
                    {"origin": [-2.0, 6.2, -2.0], "size": [4.0, 1.2, 4.0], "uv": [32, 0]}
                ]
            }
        ],
        "fish": [
            {
                "name": "fluid_surface",
                "parent": "pail_shell",
                "pivot": [0.0, 5.4, 0.0],
                "cubes": [{"origin": [-2.4, 0.9, -2.4], "size": [4.8, 4.7, 4.8], "uv": [32, 0]}]
            },
            {
                "name": "critter_body",
                "parent": "fluid_surface",
                "pivot": [0.0, 5.8, 0.0],
                "rotation": [-18.0, 14.0, 8.0],
                "cubes": [{"origin": [-0.9, 4.4, -1.9], "size": [1.8, 2.3, 3.6], "uv": [0, 32]}]
            },
            {
                "name": "critter_tail",
                "parent": "critter_body",
                "pivot": [0.0, 5.7, 1.7],
                "cubes": [{"origin": [-0.25, 4.7, 1.6], "size": [0.5, 2.0, 1.8], "uv": [32, 32]}]
            }
        ],
        "puffer": [
            {
                "name": "fluid_surface",
                "parent": "pail_shell",
                "pivot": [0.0, 5.4, 0.0],
                "cubes": [{"origin": [-2.4, 0.9, -2.4], "size": [4.8, 4.7, 4.8], "uv": [32, 0]}]
            },
            {
                "name": "critter_body",
                "parent": "fluid_surface",
                "pivot": [0.0, 5.8, 0.0],
                "cubes": [
                    {"origin": [-1.7, 4.5, -1.7], "size": [3.4, 2.9, 3.4], "uv": [0, 32]},
                    {"origin": [-2.2, 5.6, -0.4], "size": [4.4, 0.7, 0.8], "uv": [32, 32]}
                ]
            }
        ],
        "axolotl": [
            {
                "name": "fluid_surface",
                "parent": "pail_shell",
                "pivot": [0.0, 5.4, 0.0],
                "cubes": [{"origin": [-2.4, 0.9, -2.4], "size": [4.8, 4.7, 4.8], "uv": [32, 0]}]
            },
            {
                "name": "critter_body",
                "parent": "fluid_surface",
                "pivot": [0.0, 5.9, 0.0],
                "rotation": [-10.0, -12.0, 0.0],
                "cubes": [
                    {"origin": [-1.6, 4.7, -1.5], "size": [3.2, 2.1, 2.8], "uv": [0, 32]},
                    {"origin": [-2.5, 5.3, -0.4], "size": [5.0, 1.5, 0.4], "uv": [32, 32]}
                ]
            },
            {
                "name": "critter_tail",
                "parent": "critter_body",
                "pivot": [0.0, 5.6, 1.3],
                "cubes": [{"origin": [-0.35, 4.9, 1.2], "size": [0.7, 1.5, 2.2], "uv": [32, 32]}]
            }
        ],
        "tadpole": [
            {
                "name": "fluid_surface",
                "parent": "pail_shell",
                "pivot": [0.0, 5.4, 0.0],
                "cubes": [{"origin": [-2.4, 0.9, -2.4], "size": [4.8, 4.7, 4.8], "uv": [32, 0]}]
            },
            {
                "name": "critter_body",
                "parent": "fluid_surface",
                "pivot": [0.0, 5.7, -0.3],
                "cubes": [{"origin": [-0.95, 5.0, -1.3], "size": [1.9, 1.4, 2.0], "uv": [0, 32]}]
            },
            {
                "name": "critter_tail",
                "parent": "critter_body",
                "pivot": [0.0, 5.7, 0.7],
                "cubes": [{"origin": [-0.2, 5.2, 0.6], "size": [0.4, 1.0, 2.1], "uv": [32, 32]}]
            }
        ]
    }

    for g_mode, ex in extra_bones.items():
        write_json_nobom(models_dir / f"mifjpn_bucket_{g_mode}.geo.json", {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {
                    "identifier": f"geometry.mifjpn.bucket_{g_mode}",
                    "texture_width": 64,
                    "texture_height": 64,
                    "visible_bounds_width": 2,
                    "visible_bounds_height": 2,
                    "visible_bounds_offset": [0, 0.4, 0]
                },
                "bones": _base_pail_bones() + ex
            }]
        })

    is_drink = "(q.main_hand_item_use_duration > 0.0)"
    drink_p = "(1.0 - q.main_hand_item_use_duration / math.max(q.main_hand_item_max_duration, 1.0))"

    write_json_nobom(anim_dir / "mifjpn_buckets_3d.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.bucket.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [
                            f"{is_drink} ? -1.4 : 1.9",
                            f"{is_drink} ? (-1.1 + math.sin(q.life_time * 620.0) * 0.28) : -2.8",
                            f"{is_drink} ? -3.2 : -1.7"
                        ],
                        "rotation": [
                            f"{is_drink} ? (52.0 + {drink_p} * 16.0) : 14.0",
                            f"{is_drink} ? 0.0 : -24.0",
                            "-5.0"
                        ],
                        "scale": 0.76
                    },
                    "bail_handle": {
                        "rotation": ["28.0 + math.sin(q.life_time * 145.0) * 4.5", "0.0", "0.0"]
                    },
                    "fluid_surface": {
                        "rotation": ["math.sin(q.life_time * 170.0) * 1.8", "0.0", "math.cos(q.life_time * 155.0) * 1.8"]
                    },
                    "critter_body": {
                        "position": ["0.0", "math.sin(q.life_time * 240.0) * 0.24", "0.0"],
                        "rotation": ["0.0", "math.sin(q.life_time * 280.0) * 9.0", "0.0"]
                    },
                    "critter_tail": {
                        "rotation": ["0.0", "math.sin(q.life_time * 680.0) * 22.0", "0.0"]
                    }
                }
            },
            "animation.mifjpn.bucket.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 0.8, -1.6],
                        "rotation": [68.0, 4.0, 0.0],
                        "scale": 0.68
                    },
                    "bail_handle": {
                        "rotation": ["24.0 + math.sin(q.life_time * 145.0) * 4.0", "0.0", "0.0"]
                    },
                    "critter_tail": {
                        "rotation": ["0.0", "math.sin(q.life_time * 680.0) * 22.0", "0.0"]
                    }
                }
            }
        }
    })

    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")
    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    for item_id, b_stems, g_mode, fc, ec, fem, fr, cc, ac, seed in BUCKET_SPECS:
        rgba2d, norm2d, mer2d = synthesize_bucket_2d_pbr(g_mode, fc, ec, fem, fr, cc, ac, seed, res=128)
        for st in set(b_stems + [item_id]):
            save_pbr_triplet(items_dir, st, rgba2d, norm2d, mer2d)

        n_m = fbm_2d(xx * 22.0, yy * 22.0, octaves=4, seed=seed + 400)
        n_f = fbm_2d(xx * 14.0, yy * 14.0, octaves=4, seed=seed + 433)
        hoops = (np.abs(yy - 0.14) < 0.025) | (np.abs(yy - 0.36) < 0.025)

        steel_arr = np.array([0.68, 0.72, 0.77], np.float32) * (0.80 + 0.32 * n_m[..., None]) * np.where(hoops[..., None], 1.12, 1.0)
        f_arr = np.array(ec, dtype=np.float32) * (0.45 + 0.45 * (1.0 - n_f)[..., None]) + np.array(fc, dtype=np.float32) * (0.55 + 0.50 * n_f[..., None])
        c_arr = np.array(cc if cc is not None else (0.44, 0.30, 0.18), dtype=np.float32) * (0.78 + 0.34 * n_f[..., None])
        a_arr = np.array(ac if ac is not None else (0.44, 0.30, 0.18), dtype=np.float32) * (0.80 + 0.32 * n_m[..., None])

        a_rgb = np.zeros((s, s, 3), dtype=np.float32)
        a_rgb = np.where(tl[..., None], np.clip(steel_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(tr[..., None], np.clip(f_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(bl[..., None], np.clip(c_arr, 0.0, 1.0), a_rgb)
        a_rgb = np.where(br[..., None], np.clip(a_arr, 0.0, 1.0), a_rgb)

        a_h = np.where(tl, 0.54 + n_m * 0.12 + hoops.astype(np.float32) * 0.12, np.where(tr, 0.50 + n_f * 0.10, 0.58 + n_f * 0.12))
        a_m = np.where(tl, 238.0, 0.0).astype(np.uint8)
        a_e = np.where(tr, float(fem), 0.0).astype(np.uint8)
        a_r = np.where(tl, 44.0, np.where(tr, float(fr), 86.0)).astype(np.uint8)

        atlas_stem = f"bucket3d_{item_id}"
        save_pbr_triplet(
            ent_tex_dir, atlas_stem,
            np.concatenate([np.clip(np.rint(a_rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1),
            height_to_normal_dx(a_h, strength=3.6),
            np.stack([a_m, a_e, a_r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
        )

        write_json_nobom(att_dir / f"{item_id}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{item_id}",
                    "materials": {
                        "default": "entity_alphatest",
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": f"textures/entity/mifjpn_buckets/{atlas_stem}",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": f"geometry.mifjpn.bucket_{g_mode}"
                    },
                    "animations": {
                        "fp_hold": "animation.mifjpn.bucket.first_person",
                        "tp_hold": "animation.mifjpn.bucket.third_person"
                    },
                    "scripts": {
                        "animate": [
                            {"fp_hold": "c.is_first_person"},
                            {"tp_hold": "!c.is_first_person"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })


def build_pack_icon(pack_root: Path):
    items_dir = pack_root / "textures" / "items"
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)

    bg = (
        np.array([0.05, 0.08, 0.13], np.float32) * (1.0 - np.clip(r * 0.54, 0.0, 0.72))[..., None]
        + np.array([0.12, 0.38, 0.64], np.float32) * np.exp(-((xx + 0.18) ** 2 + yy ** 2) * 2.4)[..., None] * 0.60
        + np.array([0.58, 0.24, 0.08], np.float32) * np.exp(-((xx - 0.32) ** 2 + yy ** 2) * 2.7)[..., None] * 0.52
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.78, 0.82, 0.88], np.float32), bg)
    canvas = bg.copy()

    for fname, ang, sz, ox, oy in [
        ("bucket_tropical.png",  12.0, 72,  4, 32),
        ("bucket_lava.png",     -12.0, 72, 52, 32),
        ("bucket_axolotl.png",    0.0, 86, 21, 18),
    ]:
        im = Image.open(items_dir / fname).convert("RGBA").resize((sz, sz), Resample.LANCZOS).rotate(ang, resample=Resample.BICUBIC)
        sp = np.array(im, dtype=np.float32) / 255.0
        fg_a = sp[..., 3:4]
        sub = canvas[oy:oy + sz, ox:ox + sz]
        canvas[oy:oy + sz, ox:ox + sz] = sub * (1.0 - fg_a) + sp[..., :3] * fg_a

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8).save(pack_root / "pack_icon.png", format="PNG", compress_level=5)