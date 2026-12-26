# Copyright (C) 2026 Andreas Borkenhagen
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared helpers: Transform index and world-space matrices for a loaded Unity scene."""
import numpy as np

transforms = {}  # path_id -> Transform data


def index(env, file_suffix="level2"):
    """Index transforms of one serialized file only: path_ids are unique per file, not per env."""
    for obj in env.objects:
        if obj.type.name in ("Transform", "RectTransform") and obj.assets_file.name.endswith(file_suffix):
            transforms[obj.path_id] = obj.read()


def quat_to_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def local_matrix(t):
    m = np.eye(4)
    s = t.m_LocalScale
    m[:3, :3] = quat_to_matrix(t.m_LocalRotation) @ np.diag([s.x, s.y, s.z])
    p = t.m_LocalPosition
    m[:3, 3] = [p.x, p.y, p.z]
    return m


def world_matrix(t):
    m = local_matrix(t)
    father = t.m_Father.path_id
    while father:
        parent = transforms[father]
        m = local_matrix(parent) @ m
        father = parent.m_Father.path_id
    return m


def hierarchy_path(t):
    names = []
    while t is not None:
        names.append(t.m_GameObject.read().m_Name)
        t = transforms.get(t.m_Father.path_id)
    return "/".join(reversed(names))
