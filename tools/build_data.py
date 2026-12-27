# Copyright (C) 2026 Andreas Borkenhagen
# SPDX-License-Identifier: GPL-3.0-or-later
"""Export SCRAPSCRAP map data for the Three.js viewer (writes ../data.js).

Reads the game install directly:
- level2 (main scene): positions of trinket spawn points, puzzle robots, cranes and base machines.
- sharedassets2.assets: heightmap of the "Core (gameplay)" terrain tile, and the baked scrap world
  (every scrap piece; gives the safes, how buried each trinket, safe and puzzle robot is, a coarse
  scrap density grid and the buildings' models for showing an item's surroundings).
- resources.assets: localization table (German and English names and bonus texts).
- globalgamemanagers: the game's version, shown on the page.

Trinkets, puzzle robots and safes also get a "saveKey": how the game's savegames refer to them, so the
viewer can sync the progress.

Positions are written relative to the hut, in metres, in Unity axes: [east, up, north].
The viewer converts them to Three.js axes itself (north becomes -z).

data.js is a classic script that sets window.SCRAPMAP, so index.html also works when
opened by double-click (file://), where browsers block fetch() of local files.

Requirements: Python 3.10+, UnityPy, numpy, matplotlib (only for the colour ramp).
Usage: python build_data.py "<Steam>/steamapps/common/SCRAPSCRAP/scrapscrap_Data"
"""
import base64
import csv
import io
import json
import math
import re
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import UnityPy
from matplotlib import colormaps

sys.path.insert(0, str(Path(__file__).parent))
import positions_lib as pl  # noqa: E402

CROP_RADIUS_M = 250  # terrain exported around the hut; the playable canyon ends at ~190 m
SAMPLE_STEP = 2  # every 2nd heightmap sample: 0.59 m -> 1.17 m grid, plenty for a browser
ELEVATED_THRESHOLD_M = 5.0  # trinket spawn points sit ~2 m above ground; more means a structure below
RAMP_ALPHA = 0.85  # same look as the 2D map: matplotlib "terrain" colours at 85 % over white

HUT_PATH = "Level/Base/Base_House"
CORE_TERRAIN_PATH = "Level/ScrapCanyon/Terrain Tiles/Core (gameplay)"
CORE_TERRAIN_DATA = "Core (gameplay) Data"

COMPASS = {
    "de": ["N", "NNO", "NO", "ONO", "O", "OSO", "SO", "SSO", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"],
    "en": ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"],
}

# The two Scrap Press trinkets share a templated bonus text whose numbers are only filled in at runtime.
PRESS_BONUS = {
    "de": "Schrottpresse: +1 Stufe „Pressladung“ (mehr Schrott → mehr Müllwürfel pro Durchgang)",
    "en": "Scrap Press: +1 “Press Batch” tier (more scrap → more trash cubes per run)",
}

# Base machines: scene path -> localization key, or fixed names where the game has no string.
BASE_MACHINES = {
    "Level/Base/Machine_ScrapPress": "text.scrap_press",
    "Level/Base/Machine_PowerPress": "text.power_press",
    "Level/Base/Machine_Magnet": "text.magnet",
    "Level/Base/RobotDock": {"de": "Roboterdock", "en": "Robot Dock"},
    "Level/Base/SkillUpgradePc": {"de": "Fähigkeiten-Terminal", "en": "Skill Terminal"},
}

# Machine_ScrapPress_2 and _3 also stand in the scene, but the upgrades that would unlock
# them (Skill_ScrapPress_T1/T2) are not on the skill terminal: leftovers, so they are left out.


def game_version(data_dir):
    """The game's version (Unity bundleVersion, e.g. "1.0.120-e0c64") from PlayerSettings.

    UnityPy cannot parse PlayerSettings of this Unity version, so take the length-prefixed string
    that looks like a version (the shorter "1.0" entries next to it are other settings).
    """
    raw = next(o for o in UnityPy.load(f"{data_dir}/globalgamemanagers").objects
               if o.type.name == "PlayerSettings").get_raw_data()
    for match in re.finditer(rb"\d+\.\d+\.\d+[-+.\w]*", raw):
        start = match.start()
        if start >= 4 and struct.unpack_from("<i", raw, start - 4)[0] == len(match.group()):
            return match.group().decode("ascii")
    return None


def load_strings(env):
    """Rows of the game's localization CSV, keyed by string key."""
    asset = next(o.read() for o in env.objects if o.type.name == "TextAsset" and o.read().m_Name == "strings")
    text = asset.m_Script if isinstance(asset.m_Script, str) else asset.m_Script.decode("utf-8")
    return {row["key"]: row for row in csv.DictReader(io.StringIO(text))}


def relic_texts(strings):
    """(ActorRelic id, field) -> {de, en}, from context lines like 'ActorRelic._bonus on ActorRelic_Cooldown'."""
    texts = {}
    for row in strings.values():
        match = re.match(r"(.*?) on (.*)", row["context"] or "")
        if not match:
            continue
        fields = [f.strip() for f in match.group(1).split(",") if f.strip().startswith("ActorRelic.")]
        for owner in re.findall(r"ActorRelic_\w+", match.group(2)):
            for field in fields:
                texts[(owner, field.split(".")[1])] = {"de": row["de"], "en": row["en"]}
    return texts


# Safes are not scene objects: they are part of the baked scrap world, a ~17 MB MonoBehaviour
# whose type tree is stripped. Each placed piece there holds a PPtr to its scrap definition
# (int32 fileID = 0, int64 pathID) followed by position (3 floats), rotation (4) and scale (3).
# The two sizes only differ in width and hold the same, so the viewer just says "safe"; the size
# is exported in case a game update makes it matter.
SAFE_DEFINITIONS = {"SD_DiskSafe_Large": "large", "SD_DiskSafe_Small": "small"}
SAFE_NAME = {"de": "Tresor", "en": "Safe"}


def puzzle_reward(env, puzzle_transform):
    """(RAM, floppy disks) a puzzle robot pays out when solved, from its Puzzle component.

    Its fields _ram and _floppy are PPtrs to the Actor_Ram and Actor_Floppy prefabs (in
    sharedassets2), each directly followed by an int count (_ramCount, _floppyCount).
    """
    scene = puzzle_transform.assets_file
    shared = next(i + 1 for i, e in enumerate(scene.externals) if e.path.endswith("sharedassets2.assets"))
    actors = {mono_name(o): o.path_id for o in env.objects
              if o.type.name == "MonoBehaviour" and o.assets_file.name.endswith("sharedassets2.assets")
              and mono_name(o) in ("Actor_Ram", "Actor_Floppy")}
    counts = {}
    for obj in component_objects(puzzle_transform):
        if obj.type.name != "MonoBehaviour":
            continue
        raw = obj.get_raw_data()
        for kind, path_id in actors.items():
            at = raw.find(struct.pack("<iq", shared, path_id))
            if at != -1 and at % 4 == 0:
                counts[kind] = struct.unpack_from("<i", raw, at + 12)[0]
    return counts.get("Actor_Ram"), counts.get("Actor_Floppy")


def category_reward(rewards):
    """The one reward all items of a category share, or None if they differ."""
    return rewards[0] if rewards and all(r == rewards[0] for r in rewards) else None


def mono_name(obj):
    """m_Name of a MonoBehaviour read from raw bytes (works without a type tree)."""
    raw = obj.get_raw_data()
    length = struct.unpack_from("<i", raw, 28)[0]
    return raw[32:32 + length].decode("utf-8", "replace") if 0 < length < 256 else ""


def save_guid(objects, what):
    """The GUID the savegame lists a trinket or puzzle robot by: the one length-prefixed 32-digit hex string."""
    found = {match.decode("ascii") for obj in objects if obj.type.name == "MonoBehaviour"
             for match in re.findall(rb"\x20\0\0\0([0-9a-f]{32})", obj.get_raw_data())}
    if len(found) != 1:
        raise ValueError(f"{what}: expected one GUID, found {len(found)}")
    return found.pop()


def component_objects(transform):
    """The components on a transform's GameObject, unparsed."""
    components = transform.m_GameObject.read().m_Component
    pointers = [c.component if hasattr(c, "component") else c for c in components]
    return [transform.assets_file.objects[p.m_PathID] for p in pointers]


def quaternion_matrices(q):
    """Rotation matrices (n, 3, 3) for Unity quaternions given as rows of x, y, z, w."""
    x, y, z, w = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], 1)


class ScrapWorld:
    """Every piece of the baked scrap world (~246,000), each as an oriented box.

    A placement stores position, rotation and the half extents of the piece's collision box (already
    scaled). The box is centred on the piece's mesh; the piece's (uniform) scale is not stored, so it
    is estimated as the median ratio of those half extents to the mesh's, which is what drawing the
    real model needs.
    """

    def __init__(self, env):
        monos = [o for o in env.objects
                 if o.type.name == "MonoBehaviour" and o.assets_file.name.endswith("sharedassets2.assets")]
        objects = monos[0].assets_file.objects
        names = {o.path_id: mono_name(o) for o in monos}
        boxes = {}  # definition path id -> (mesh box centre, half extents)
        self.meshes = {}  # definition name -> its Mesh object
        for o in monos:
            if not names[o.path_id].startswith("SD_"):
                continue
            raw = o.get_raw_data()
            for at in range(0, len(raw) - 12, 4):
                file_id, path_id = struct.unpack_from("<iq", raw, at)
                if file_id == 0 and path_id in objects and objects[path_id].type.name == "Mesh":
                    self.meshes[names[o.path_id]] = objects[path_id]
                    box = objects[path_id].read().m_LocalAABB
                    boxes[o.path_id] = ([box.m_Center.x, box.m_Center.y, box.m_Center.z],
                                        [box.m_Extent.x, box.m_Extent.y, box.m_Extent.z])
                    break

        blob = next(o for o in monos if names[o.path_id].startswith("BakedWorld_")).get_raw_data()
        words = np.frombuffer(blob, "<i4", len(blob) // 4)
        floats = words.view("<f4")
        # A placed piece: PPtr to its definition (int32 fileID 0, int64 pathID), then position (3 floats),
        # rotation (4) and collision half extents (3). Look for that at every 4-byte step; chance matches of the
        # pattern are dropped because their "rotation" is not a unit quaternion.
        path_ids = (words[1:-2].astype(np.int64) & 0xFFFFFFFF) | (words[2:-1].astype(np.int64) << 32)
        starts = np.flatnonzero((words[:-3] == 0) & np.isin(path_ids, list(boxes)))
        starts = starts[starts + 13 <= len(words)]
        values = floats[starts[:, None] + np.arange(3, 13)].astype(np.float64)
        real = np.abs(np.linalg.norm(values[:, 3:7], axis=1) - 1) < 1e-3
        starts, values = starts[real], values[real]

        # The savegame names a piece by its section of the bake (1, 2, ...; high 32 bits) and the number stored
        # in the last word of its 17-word record. A gap between records starts the next section.
        section = 1 + np.concatenate([[0], np.cumsum(np.diff(starts) != 17)])
        self.save_key = (section.astype(np.int64) << 32) | (words[starts + 16].astype(np.int64) & 0xFFFFFFFF)

        # Bake hash: after the 28-byte header, the padded name and a version number. Savegames repeat it.
        name_length = int(words[7])
        self.bake_hash = int(words[8 + (name_length + 3) // 4 + 1])

        definition = path_ids[starts]
        self.name = np.array([names[d] for d in definition])
        self.pos = values[:, :3]
        self.quat = values[:, 3:7]
        self.rot = quaternion_matrices(self.quat)
        self.half = np.abs(values[:, 7:])
        mesh_half = np.maximum(np.array([boxes[d][1] for d in definition]), 1e-4)
        self.scale = np.median(self.half / mesh_half, axis=1)
        mesh_centre = np.array([boxes[d][0] for d in definition])
        self.center = self.pos + np.einsum("nij,nj->ni", self.rot, mesh_centre * self.scale[:, None])

    def safes(self):
        """[(piece index, definition name)] of every safe."""
        return [(i, n) for i, n in enumerate(self.name) if n in SAFE_DEFINITIONS]


# Reachability: how much scrap has to go before you can get at an item. From the item, straight
# shafts about 2 m wide run out over the upper half of the sky; each counts the pieces it cuts through
# until it reaches open air, and the cheapest shaft is the effort. The terrain blocks a shaft completely.
# The traffic light asks "can one battery charge (5-6 batteries) clear it, or does it take several
# runs?": the game has no number for that, so the red limit is a judgement call.
ACCESS_RAY_LENGTH_M = 40.0
ACCESS_RAYS = [np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
               for e in np.radians([5, 20, 35, 50, 65, 80])
               for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)] + [np.array([0.0, 1.0, 0.0])]
ACCESS_SHAFT_RADIUS_M = 1.0  # half the shaft width: room for the robot and its arms
ACCESS_BURIED_PIECES = 11  # pieces to clear from here on: more than one battery charge


# Surroundings of an item in the viewer: loose scrap as see-through cubes from a coarse density grid,
# buildings (shacks, containers, watch towers; pieces of the scrap world, too) as their real models.
BUILDING_PREFIXES = ("SD_Slum_", "SD_LargeContainer_", "SD_WatchingPost_")
GRID_CELL_M = 1.0
GRID_SAMPLES = 2  # samples per cell and axis: a cell holds 0 (empty) to 8 (full)
MESH_WELD_M = 0.25  # vertex clustering for building models: drops corrugation and bolts, keeps the shape


def b64z(data):
    return base64.b64encode(zlib.compress(data, 9)).decode("ascii")


def scrap_grid(world, hut, keep):
    """Sparse density grid of the pieces in `keep`, over the whole world.

    Each piece's box is sampled every GRID_CELL_M / GRID_SAMPLES; a piece too small to hold a sample
    still marks the sample at its centre. Cells are sent as sorted linear indices (delta-coded uint32)
    with a density byte each, both zlib-compressed.
    """
    step = GRID_CELL_M / GRID_SAMPLES
    reach = np.linalg.norm(world.half, axis=1)[:, None]  # no box pokes out further than this from its centre
    origin = np.floor((world.center - reach)[keep].min(axis=0)) - GRID_CELL_M
    samples = []
    for i in np.flatnonzero(keep):
        rot, centre, half = world.rot[i], world.center[i], world.half[i]
        extent = np.abs(rot) @ half  # the piece's axis-aligned bounds
        lo = np.ceil((centre - extent - origin) / step - 0.5).astype(int)
        hi = np.floor((centre + extent - origin) / step - 0.5).astype(int) + 1
        hits = np.empty((0, 3), dtype=int)
        if (hi > lo).all():
            grid = np.stack(np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi)), indexing="ij"), -1).reshape(-1, 3)
            local = (origin + (grid + 0.5) * step - centre) @ rot  # sample positions in the piece's own frame
            hits = grid[np.all(np.abs(local) <= half, axis=1)]
        samples.append(hits if len(hits) else np.floor((centre - origin) / step).astype(int)[None])
    cells = np.unique(np.concatenate(samples), axis=0) // GRID_SAMPLES
    dims = cells.max(axis=0) + 1
    linear, density = np.unique((cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2], return_counts=True)
    return {
        "origin": [round(float(v), 3) for v in origin - hut],  # corner of cell 0, [east, up, north] from the hut
        "cell": GRID_CELL_M, "full": GRID_SAMPLES ** 3, "dims": dims.tolist(),
        "cells": b64z(np.diff(linear, prepend=0).astype("<u4").tobytes()),
        "density": b64z(density.astype(np.uint8).tobytes()),
    }


def simplified_mesh(mesh):
    """(vertices, triangles) of a Mesh in Unity axes, welded on a MESH_WELD_M grid (vertex clustering)."""
    vertices, triangles = [], []
    for line in mesh.read().export().splitlines():
        if line.startswith("v "):
            x, y, z = (float(v) for v in line.split()[1:4])
            vertices.append((-x, y, z))  # UnityPy's OBJ export mirrors x
        elif line.startswith("f "):
            triangles.append([int(v.split("/")[0]) - 1 for v in line.split()[1:4]])
    vertices, triangles = np.array(vertices), np.array(triangles)
    _, cluster = np.unique(np.round(vertices / MESH_WELD_M), axis=0, return_inverse=True)
    cluster = cluster.ravel()
    welded = np.zeros((cluster.max() + 1, 3))
    np.add.at(welded, cluster, vertices)
    welded /= np.bincount(cluster)[:, None]
    triangles = cluster[triangles]
    triangles = triangles[(triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2])
                          & (triangles[:, 0] != triangles[:, 2])]
    triangles = np.unique(triangles, axis=0)
    used, triangles = np.unique(triangles, return_inverse=True)
    return welded[used], triangles.reshape(-1, 3)


def buildings(world, hut, keep):
    """Building models and where they stand.

    Per model: vertices quantized to uint16 within its bounds, uint16 triangle indices. Per placement:
    position in cm from the hut (int16 x 3), rotation quaternion x 32767 (int16 x 4) and uniform scale
    x 1000 (int16), all in Unity axes [east, up, north]; the viewer mirrors north itself.
    """
    models = []
    for name in sorted(set(world.name[keep])):
        vertices, triangles = simplified_mesh(world.meshes[name])
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        size = np.maximum(high - low, 1e-6)
        quantized = np.round((vertices - low) / size * 65535).astype("<u2")
        placed = np.flatnonzero(keep & (world.name == name))
        transform = np.concatenate([
            np.round((world.pos[placed] - hut) * 100),
            np.round(world.quat[placed] * 32767),
            np.round(world.scale[placed, None] * 1000),
        ], axis=1).astype("<i2")
        models.append({
            "name": name, "low": low.round(4).tolist(), "size": size.round(4).tolist(),
            "vertices": b64z(quantized.tobytes()), "triangles": b64z(triangles.astype("<u2").tobytes()),
            "placements": b64z(transform.tobytes()),
        })
    return models


def reachability(world, point, below_terrain, skip=-1):
    """{"level": free | covered | buried, "pieces": scrap pieces to clear on the cheapest shaft}.

    A shaft counts the pieces it passes, and those lying above it, until it reaches a spot with
    open sky above.

    `below_terrain(points)` tells which world points lie under the ground; `skip` is the item's
    own piece (safes are part of the scrap world themselves).
    """
    near = np.flatnonzero(np.linalg.norm(world.center - point, axis=1) < ACCESS_RAY_LENGTH_M + 10)
    near = near[near != skip]
    # A box the point sits in is what the item rests on or in (collision boxes are a bit fuller than
    # the models): it does not wall the item in, so leave it out.
    local = np.einsum("nji,nj->ni", world.rot[near], point - world.center[near])
    near = near[~np.all(np.abs(local) < world.half[near], axis=1)]
    # A piece is in a shaft's way if the shaft's centre line passes within the radius of it, i.e.
    # through its box grown by the radius (slab test in the box's own frame).
    rot, center, half = world.rot[near], world.center[near], world.half[near]

    def crossings(origins, direction, grow):
        """Where rays from origins (k×3) along direction enter and leave each box grown by `grow` (k×n each)."""
        local_origin = np.einsum("nji,knj->kni", rot, origins[:, None, :] - center)
        local_dir = np.einsum("nji,j->ni", rot, direction)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-half - grow - local_origin) / local_dir
            t2 = (half + grow - local_origin) / local_dir
        enter = np.maximum(np.nanmax(np.minimum(t1, t2), axis=2), 0)
        return enter, np.nanmin(np.maximum(t1, t2), axis=2)

    up = np.array([0.0, 1.0, 0.0])
    steps = np.linspace(0, ACCESS_RAY_LENGTH_M, 81)[:, None]  # from the item itself: open sky there means free
    least = None
    for direction in ACCESS_RAYS:
        samples = point + steps * direction
        if below_terrain(samples).any():
            continue
        # The shaft is out of the pile where nothing lies above it any more. A gap alone is not
        # enough: an item in a buried hut has a free room around it with metres of scrap on top.
        # Scrap is loose: what lies above the shaft falls into it, so it has to go as well.
        # "Above" is a plain vertical line: grown boxes would make the piece an item lies on, or
        # a post beside it, count as a roof.
        enter, leave = crossings(point[None], direction, ACCESS_SHAFT_RADIUS_M)
        sky_enter, sky_leave = crossings(samples, up, 0.0)
        overhead = sky_leave > sky_enter  # samples × pieces
        open_sky = ~overhead.any(axis=1)
        if not open_sky.any():
            continue  # still under the pile at the end of the shaft
        inside = steps[:, 0] < steps[np.argmax(open_sky), 0]
        in_shaft = (leave[0] > enter[0]) & (enter[0] < steps[np.argmax(open_sky), 0])
        pieces = int((in_shaft | overhead[inside].any(axis=0)).sum())
        least = pieces if least is None else min(least, pieces)
    if least is None:  # every direction runs into the ground
        return {"level": "buried", "pieces": None}
    level = "free" if least == 0 else "buried" if least >= ACCESS_BURIED_PIECES else "covered"
    return {"level": level, "pieces": least}


def split_camel(name):
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)


def main(data_dir):
    env = UnityPy.load(f"{data_dir}/level2", f"{data_dir}/sharedassets2.assets", f"{data_dir}/resources.assets")
    pl.index(env)
    by_path = {}
    for t in pl.transforms.values():
        by_path.setdefault(pl.hierarchy_path(t), t)

    def world(path):
        return pl.world_matrix(by_path[path])[:3, 3]

    hut = world(HUT_PATH)
    strings = load_strings(env)
    relics = relic_texts(strings)

    # Terrain: Unity stores int16 heights (0..32766) scaled by the terrain height.
    terrain = next(o.read() for o in env.objects
                   if o.type.name == "TerrainData" and o.read().m_Name == CORE_TERRAIN_DATA)
    hm = terrain.m_Heightmap
    res, spacing = hm.m_Resolution, hm.m_Scale.x  # square tile, equal spacing on x and z
    origin = world(CORE_TERRAIN_PATH)
    heights = np.array(hm.m_Heights, dtype=np.float64).reshape(res, res) / 32766.0 * hm.m_Scale.y
    rel_heights = heights + origin[1] - hut[1]  # rows = north, cols = east; metres relative to the hut

    def ground(east, north):
        """Terrain height below points (scalars or arrays), bilinearly interpolated (items often sit on slopes)."""
        col_f = (np.asarray(east) + hut[0] - origin[0]) / spacing
        row_f = (np.asarray(north) + hut[2] - origin[2]) / spacing
        col = np.clip(np.floor(col_f).astype(int), 0, res - 2)
        row = np.clip(np.floor(row_f).astype(int), 0, res - 2)
        fx, fz = col_f - col, row_f - row
        return (rel_heights[row, col] * (1 - fx) * (1 - fz) + rel_heights[row, col + 1] * fx * (1 - fz)
                + rel_heights[row + 1, col] * (1 - fx) * fz + rel_heights[row + 1, col + 1] * fx * fz)

    def below_terrain(points):
        """Which world-space points lie more than 0.3 m under the ground (a little slack for slopes)."""
        rel = points - hut
        return rel[:, 1] < ground(rel[:, 0], rel[:, 2]) - 0.3

    scrap = ScrapWorld(env)

    col_min = math.ceil((hut[0] - CROP_RADIUS_M - origin[0]) / spacing)
    col_max = math.floor((hut[0] + CROP_RADIUS_M - origin[0]) / spacing)
    row_min = math.ceil((hut[2] - CROP_RADIUS_M - origin[2]) / spacing)
    row_max = math.floor((hut[2] + CROP_RADIUS_M - origin[2]) / spacing)
    crop = rel_heights[row_min:row_max + 1:SAMPLE_STEP, col_min:col_max + 1:SAMPLE_STEP]
    h_min, h_max = float(crop.min()), float(crop.max())
    quantized = np.round((crop - h_min) / (h_max - h_min) * 65535).astype("<u2")

    cmap = colormaps["terrain"]
    ramp = [round(255 * (RAMP_ALPHA * c + (1 - RAMP_ALPHA))) for i in range(256) for c in cmap(i / 255)[:3]]

    def item(name, pos_world, **extra):
        east, up, north = (float(v) for v in pos_world - hut)
        bearing = math.degrees(math.atan2(east, north)) % 360
        sector = round(bearing / 22.5) % 16
        below = float(ground(east, north))
        above = up - below
        return {
            "name": name,
            "pos": [round(east, 2), round(up, 2), round(north, 2)],
            "ground": round(below, 2),
            "aboveGround": round(above),  # whole metres, as shown on the map
            "elevated": above > ELEVATED_THRESHOLD_M,
            "bearing": round(bearing),
            "compass": {lang: points[sector] for lang, points in COMPASS.items()},
            "distance": round(math.hypot(east, north)),
            "height": round(up),
            **extra,
        }

    relic_assets = {mono_name(o): o for o in env.objects
                    if o.type.name == "MonoBehaviour" and o.assets_file.name.endswith("sharedassets2.assets")
                    and mono_name(o).startswith("ActorRelic_")}
    trinkets = []
    for path in by_path:
        if path.startswith("Level/Relic/ActorRelic_"):
            relic_id = path.rsplit("/", 1)[1]
            bonus = PRESS_BONUS if relic_id.startswith("ActorRelic_PressSpeed") else {
                lang: text.rstrip(".") for lang, text in relics[(relic_id, "_bonus")].items()}
            trinkets.append(item(relics[(relic_id, "_displayName")], world(path), id=relic_id, bonus=bonus,
                                 saveKey=save_guid([relic_assets[relic_id]], relic_id),
                                 access=reachability(scrap, world(path), below_terrain)))
    trinkets.sort(key=lambda t: t["distance"])  # numbering matches the PDF checklist
    for number, t in enumerate(trinkets, 1):
        t["number"] = number

    puzzles, puzzle_rewards = [], []
    for path in by_path:
        if re.fullmatch(r"Level/Puzzle/Puzzle_\w+", path):
            # Puzzle types have no localized names in the game; "Puzzle_LoopMarkPuzzle" -> "Loop Mark".
            name = split_camel(path.split("Puzzle_")[1].removesuffix("Puzzle"))
            puzzle_rewards.append(puzzle_reward(env, by_path[path]))
            puzzles.append(item({"de": name, "en": name}, world(path), id=path.rsplit("/", 1)[1],
                                saveKey=save_guid(component_objects(by_path[path]), name),
                                access=reachability(scrap, world(path), below_terrain)))
    puzzles.sort(key=lambda p: p["distance"])

    crane = {"de": strings["text.crane"]["de"], "en": strings["text.crane"]["en"]}
    cranes = [item(dict(crane), world(p), id=p.rsplit("/", 1)[1])
              for p in by_path if re.fullmatch(r"Level/Cranes/Machine_Crane( \(\d+\))?", p)]
    cranes.sort(key=lambda c: c["distance"])

    base = []
    for path, name in BASE_MACHINES.items():
        if isinstance(name, str):
            name = {"de": strings[name]["de"], "en": strings[name]["en"]}
        base.append(item(dict(name), world(path), id=path.rsplit("/", 1)[1]))

    safes = []
    for piece, kind in scrap.safes():
        pos = scrap.pos[piece]
        # Measured from the middle of the safe's box: its pivot sits on the bottom face.
        safes.append(item(dict(SAFE_NAME), pos, id=f"{kind}_{round(pos[0])}_{round(pos[2])}",
                          size=SAFE_DEFINITIONS[kind],
                          saveKey=int(scrap.save_key[piece]),
                          access=reachability(scrap, scrap.center[piece], below_terrain, skip=piece)))
    safes.sort(key=lambda s: s["distance"])

    is_building = np.char.startswith(scrap.name.astype(str), BUILDING_PREFIXES[0])
    for prefix in BUILDING_PREFIXES[1:]:
        is_building |= np.char.startswith(scrap.name.astype(str), prefix)
    is_safe = np.isin(scrap.name, list(SAFE_DEFINITIONS))  # safes are items of their own

    # Rewards are shown per category, and only if every item of it gives the same. Not for safes:
    # their definition says 2 floppy disks, but in the game two of them gave 4; the code decides, not the data.
    puzzle_reward_all = category_reward(puzzle_rewards)

    puzzle_robot = {"de": strings["text.puzzle_robot"]["de"], "en": strings["text.puzzle_robot"]["en"]}
    data = {
        "source": "SCRAPSCRAP game files: level2, sharedassets2.assets, resources.assets",
        "gameVersion": game_version(data_dir),
        "bakeHash": scrap.bake_hash,  # tells whether a savegame's piece keys (safes) fit this data
        "scrap": scrap_grid(scrap, hut, ~is_building & ~is_safe),
        "buildings": buildings(scrap, hut, is_building),
        "terrain": {
            "cols": quantized.shape[1],
            "rows": quantized.shape[0],
            "spacing": spacing * SAMPLE_STEP,
            "x0": round(origin[0] + col_min * spacing - hut[0], 3),  # east of first sample
            "z0": round(origin[2] + row_min * spacing - hut[2], 3),  # north of first sample
            "hMin": round(h_min, 3),
            "hMax": round(h_max, 3),
            "heights": base64.b64encode(quantized.tobytes()).decode("ascii"),
        },
        "ramp": {"min": float(rel_heights.min()), "max": float(rel_heights.max()), "rgb": ramp},
        "categories": [
            {"id": "trinkets", "name": {"de": "Trinkets", "en": "Trinkets"}, "on": True, "surroundings": True, "items": trinkets},
            {"id": "puzzles", "name": {"de": "Rätselroboter", "en": "Puzzle robots"},
             "single": puzzle_robot, "on": True, "surroundings": True, "items": puzzles,
             "reward": dict(zip(("ram", "discs"), puzzle_reward_all)) if puzzle_reward_all else None},
            {"id": "safes", "name": {"de": "Tresore", "en": "Safes"},
             "single": SAFE_NAME, "on": True, "surroundings": True, "items": safes},
            {"id": "cranes", "name": {"de": "Kräne", "en": "Cranes"}, "single": crane, "on": True, "items": cranes},
            {"id": "base", "name": {"de": "Basis-Maschinen", "en": "Base machines"},
             "single": {"de": "Basis", "en": "Base"}, "on": False, "items": base},
        ],
    }

    out = Path(__file__).parent.parent / "data.js"
    out.write_text("// Generated by tools/build_data.py from the game files. Do not edit by hand.\n"
                   "window.SCRAPMAP = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8", newline="\n")
    levels = [i["access"]["level"] for c in data["categories"] for i in c["items"] if "access" in i]
    print("reachability: " + ", ".join(f"{level}={levels.count(level)}" for level in ("free", "covered", "buried")))
    print(f"game version {data['gameVersion']}; "
          f"(RAM, floppy disks) per puzzle robot {sorted(set(puzzle_rewards))}")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB): terrain {quantized.shape[1]}x{quantized.shape[0]}, "
          + ", ".join(f"{c['id']}={len(c['items'])}" for c in data["categories"]))


if __name__ == "__main__":
    main(sys.argv[1])
