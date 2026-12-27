import math

import numpy as np
import pygame


WIDTH, HEIGHT = 720, 1280
INTRO_SECONDS = 4.0
LOOP_SECONDS = 11.0
TOTAL_SECONDS = INTRO_SECONDS + LOOP_SECONDS
TAU = math.tau
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))

EMPTY, LILY, STAMEN, ROSE, LEAF, PAPER, RIBBON, WING, DEW, SPARK = range(10)

LILY_WHITE = np.array((255, 252, 254), dtype=np.float32)
LILY_PINK = np.array((255, 84, 172), dtype=np.float32)
LILY_DEEP = np.array((232, 10, 108), dtype=np.float32)
LILY_SPOT = np.array((132, 0, 50), dtype=np.float32)
LILY_THROAT = np.array((204, 232, 92), dtype=np.float32)
PETAL_SHADOW = np.array((236, 128, 184), dtype=np.float32)
ROSE_PINK = np.array((248, 158, 182), dtype=np.float32)
ROSE_PINK_DARK = np.array((126, 28, 56), dtype=np.float32)
ROSE_CREAM = np.array((255, 234, 214), dtype=np.float32)
ROSE_CREAM_DARK = np.array((156, 108, 86), dtype=np.float32)
LEAF_LIGHT = np.array((118, 184, 84), dtype=np.float32)
LEAF_DARK = np.array((18, 56, 30), dtype=np.float32)
PAPER_LIGHT = np.array((252, 176, 198), dtype=np.float32)
PAPER_DARK = np.array((158, 62, 96), dtype=np.float32)
RIBBON_LIGHT = np.array((255, 236, 226), dtype=np.float32)
RIBBON_DARK = np.array((176, 120, 124), dtype=np.float32)


def smoothstep(edge0, edge1, value):
    q = np.clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def normalize(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def direction(polar, azimuth):
    return np.array(
        (math.sin(polar) * math.sin(azimuth), math.cos(polar), math.sin(polar) * math.cos(azimuth)),
        dtype=np.float32,
    )


def flower_frame(axis, spin):
    reference = np.array((0, 0, 1), dtype=np.float32) if abs(axis[1]) > 0.9 else np.array((0, 1, 0), dtype=np.float32)
    side = normalize(np.cross(reference, axis))
    other = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack((c * side + s * other, axis, c * other - s * side))


def cubic(points, count):
    points = np.asarray(points, dtype=np.float32)
    t = np.linspace(0.0, 1.0, count, dtype=np.float32)[:, None]
    u = 1.0 - t
    return u**3 * points[0] + 3 * t * u**2 * points[1] + 3 * t**2 * u * points[2] + t**3 * points[3]


def color_mix(a, b, t):
    t = np.asarray(t, dtype=np.float32)
    return a + (b - a) * t[..., None]


class PointCloud:
    def __init__(self):
        self.positions = []
        self.normals = []
        self.colors = []
        self.materials = []

    def add(self, position, normal, color, material):
        position = np.asarray(position, dtype=np.float32).reshape(-1, 3)
        normal = np.asarray(normal, dtype=np.float32)
        if normal.ndim > 2:
            normal = normal.reshape(-1, 3)
        normal = np.broadcast_to(normal, position.shape)
        color = np.asarray(color, dtype=np.float32)
        if color.ndim > 2:
            color = color.reshape(-1, 3)
        if color.ndim == 1:
            color = np.broadcast_to(color, position.shape)
        else:
            color = np.broadcast_to(color.reshape(-1, 3), position.shape)
        self.positions.append(position)
        self.normals.append(normal)
        self.colors.append(color)
        self.materials.append(np.full(len(position), material, dtype=np.uint8))

    def build(self):
        return tuple(np.concatenate(parts, axis=0) for parts in (self.positions, self.normals, self.colors, self.materials))


def arrange_flowers(seed=4):
    rng = np.random.default_rng(seed)
    lilies = []
    for count, polar_degrees, turn_degrees in ((1, 4.0, 0.0), (5, 34.0, 18.0), (9, 68.0, 0.0)):
        for index in range(count):
            polar = math.radians(polar_degrees + rng.uniform(-3.0, 3.0))
            azimuth = TAU * index / count + math.radians(turn_degrees + rng.uniform(-4.0, 4.0))
            lilies.append(direction(polar, azimuth))

    candidates = normalize(rng.normal(size=(7000, 3)))
    candidates = candidates[candidates[:, 1] > math.cos(math.radians(93.0))]
    roses = []
    for axis in candidates:
        if lilies and max(float(axis @ other) for other in lilies) > math.cos(0.25):
            continue
        if roses and max(float(axis @ other) for other in roses) > math.cos(0.38):
            continue
        roses.append(axis)
        if len(roses) >= 16:
            break
    return lilies, roses


def tube_points(path, radii, spacing, color, material, builder):
    path = np.asarray(path, dtype=np.float32)
    distance = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    count = max(3, int(distance / spacing))
    old_t = np.linspace(0.0, 1.0, len(path))
    new_t = np.linspace(0.0, 1.0, count)
    center = np.stack([np.interp(new_t, old_t, path[:, k]) for k in range(3)], axis=1)
    radius = np.interp(new_t, np.linspace(0.0, 1.0, len(radii)), radii)
    tangent = normalize(np.gradient(center, axis=0))
    reference = np.broadcast_to(np.array((0.31, 0.22, 0.92), dtype=np.float32), tangent.shape)
    side = normalize(np.cross(tangent, reference))
    up = np.cross(side, tangent)
    around = max(6, int(TAU * radius.max() / spacing))
    angle = np.linspace(0.0, TAU, around, endpoint=False, dtype=np.float32)[None, :, None]
    normal = side[:, None, :] * np.cos(angle) + up[:, None, :] * np.sin(angle)
    position = center[:, None, :] + normal * radius[:, None, None]
    builder.add(position, normal, color, material)


def add_sphere(builder, center, radius, count, color, material, seed):
    rng = np.random.default_rng(seed)
    normal = normalize(rng.normal(size=(count, 3)))
    radial = radius * rng.random(count) ** (1.0 / 3.0)
    builder.add(center + normal * radial[:, None], normal, color, material)


def build_lily_cloud(axes, bloom, breath=0.0):
    builder = PointCloud()
    rng = np.random.default_rng(6)
    dome = np.array((0.0, -0.45, 0.0), dtype=np.float32)
    steps, across_count = 22, 9
    sample_s = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    sample_v = np.linspace(-1.0, 1.0, across_count, dtype=np.float32)[None, :]
    s = np.broadcast_to(sample_s, (steps, across_count))
    v = np.broadcast_to(sample_v, (steps, across_count))
    closed_knots = np.array((0, 0.2, 0.4, 0.6, 0.8, 1.0))
    closed_curve = np.array((24, 14, 4, -4, -10, -15), dtype=np.float32)
    opened_curve = np.array((22, 38, 56, 76, 108, 158), dtype=np.float32)
    theta_closed = np.interp(sample_s[:, 0], closed_knots, closed_curve)
    theta_open = np.interp(sample_s[:, 0], closed_knots, opened_curve)
    step_length = 1.45 / steps

    origins = []
    for lily, axis in enumerate(axes):
        frame = flower_frame(axis, rng.uniform(0.0, TAU))
        origin = dome + axis * 1.80
        size = rng.uniform(0.95, 1.06)
        origins.append(origin)
        open_amount = np.clip(bloom * (0.88 + 0.12 * math.sin(breath + lily)), 0.0, 1.0)
        theta = np.radians(theta_closed + (theta_open - theta_closed) * open_amount)
        radial = np.maximum(0.05 + np.cumsum(np.sin(theta) * step_length), 0.01)
        height = np.cumsum(np.cos(theta) * step_length)
        shape = np.maximum(np.sin(math.pi * (0.07 + 0.93 * s) ** 0.95), 0.0) ** 0.80
        wave_phase = rng.uniform(0.0, TAU)
        wave = 17.0 * s + wave_phase + 1.2 * np.sign(v)
        lift = (0.17 * v**2 - 0.055 * np.exp(-(v / 0.16) ** 2)) * shape * 0.45 / 0.29
        lift += 0.050 * np.sin(wave) * np.abs(v) ** 2.5 * shape
        across = v * shape * 0.45 * (0.55 + 0.45 * open_amount)

        for petal in range(6):
            phi = TAU * petal / 6.0
            c, sn = math.cos(phi), math.sin(phi)
            local = np.stack(
                (radial[:, None] * c - across * sn, height[:, None] + lift,
                 radial[:, None] * sn + across * c),
                axis=-1,
            )
            position = origin + (local.reshape(-1, 3) * size) @ frame
            local_nrm = np.stack((np.full_like(s, 0.32 * c) - v * sn * 0.2,
                                  np.full_like(s, 0.84) + lift * 0.15,
                                  np.full_like(s, 0.32 * sn) + v * c * 0.2), axis=-1)
            normal = normalize(local_nrm.reshape(-1, 3) @ frame)

            blush = smoothstep(0.48, 0.92, s) * (0.78 - 0.38 * np.abs(v))
            color = color_mix(LILY_WHITE, LILY_PINK, blush)
            heart = np.exp(-(v / (0.46 - 0.22 * s)) ** 2) * smoothstep(1.02, 0.50, s)
            color = color_mix(color, LILY_DEEP, 0.80 * heart)
            vein = 0.5 + 0.5 * np.cos(v * 30.0 * (1.0 - 0.15 * s))
            color = color_mix(color, LILY_DEEP, 0.20 * vein**3 * blush)
            rib = np.exp(-(v / 0.055) ** 2) * smoothstep(0.95, 0.60, s)
            color = color_mix(color, LILY_WHITE, 0.28 * rib)
            nectar = smoothstep(0.30, 0.12, s) * np.exp(-(v / 0.30) ** 2)
            color = color_mix(color, LILY_THROAT, nectar)

            freckle_count = 18
            fs = 0.16 + 0.48 * rng.random(freckle_count) ** 0.9
            fv = rng.uniform(-0.70, 0.70, freckle_count)
            size_spot = rng.uniform(0.012, 0.024, freckle_count)
            ds = (s[..., None] - fs) * 1.45 / 1.5
            dv = (v[..., None] - fv) * 0.45
            bump = np.exp(-(ds**2 + dv**2) / size_spot**2)
            peak = bump.max(axis=-1)
            color = color_mix(color, LILY_SPOT, 0.92 * np.minimum(1.25 * peak, 1.0))
            builder.add(position, normal, color.reshape(-1, 3), LILY)

    return builder.build(), np.asarray(origins, dtype=np.float32)


def build_lily_stamens(builder, axes):
    rng = np.random.default_rng(6)
    dome = np.array((0.0, -0.45, 0.0), dtype=np.float32)
    for lily, axis in enumerate(axes):
        frame = flower_frame(axis, rng.uniform(0.0, TAU))
        origin = dome + axis * 1.80
        for filament in range(6):
            angle = TAU * (filament + 0.5) / 6.0
            out = np.array((math.cos(angle), 0.0, math.sin(angle)), dtype=np.float32)
            reach = 0.66
            path = cubic(
                (np.array((0.0, 0.06, 0.0)),
                 np.array((out[0] * 0.10, reach * 0.34, out[2] * 0.10)),
                 np.array((out[0] * 0.22, reach * 0.78, out[2] * 0.22)),
                 np.array((out[0] * 0.36, reach, out[2] * 0.36))),
                12,
            )
            world_path = origin + path @ frame
            tube_points(world_path, (0.018, 0.015, 0.012), 0.055, (224, 226, 172), STAMEN, builder)
            end = world_path[-1]
            add_sphere(builder, end, 0.055, 24, (164, 60, 16), STAMEN, lily * 20 + filament)
        add_sphere(builder, origin + axis * 0.80, 0.060, 48, (150, 70, 110), STAMEN, lily + 73)


def build_rose(builder, axis, light, dark, spin, size, seed):
    frame = flower_frame(axis, spin)
    dome = np.array((0.0, -0.45, 0.0), dtype=np.float32)
    origin = dome + axis * 1.60
    rng = np.random.default_rng(seed)
    petals = 17
    for k in range(petals):
        q = k / (petals - 1)
        reach = size * (0.95 + 0.22 * q)
        span = 1.35 - 0.50 * q
        ns = max(8, int(0.75 * reach / 0.035))
        nu = max(8, int(2 * span * size * (0.25 + 0.75 * q) / 0.035))
        s = np.linspace(0.25, 1.0, ns, dtype=np.float32)[:, None]
        u = np.linspace(-1.0, 1.0, nu, dtype=np.float32)[None, :]
        lean = math.radians(3 + 62 * q**1.15)
        curl = 0.55 * q * smoothstep(0.62, 1.0, s)
        edge = 1.0 - 0.20 * np.abs(u) ** 2.6
        radius = 0.035 + 0.11 * q + reach * s * edge * math.sin(lean) * 0.80 + 0.11 * curl
        radius += 0.03 * u * (1 - 0.4 * q)
        height = reach * s * edge * math.cos(lean) * (1.0 - 0.12 * q) - 0.09 * curl + 0.06 * (1 - q)
        angle = GOLDEN * k + u * span + spin
        local = np.stack((radius * np.cos(angle), height, radius * np.sin(angle)), axis=-1)
        position = origin + local.reshape(-1, 3) @ frame
        local_nrm = np.stack((np.cos(angle) * 0.48, np.full_like(angle, 0.68), np.sin(angle) * 0.48), axis=-1)
        normal = normalize(np.broadcast_to(local_nrm, local.shape).reshape(-1, 3) @ frame)
        tone = smoothstep(0.58, 1.0, s) * (0.84 + 0.16 * q) + 0.09 * math.sin(k * 2.13)
        color = color_mix(dark, light, np.clip(tone, 0.0, 1.0))
        color = color * (0.86 + 0.14 * np.cos(u * 3.0) ** 2)[..., None]
        builder.add(position, normal, color.reshape(-1, 3), ROSE)


def build_leaves(builder, axes, lily_axes, rose_axes, rng):
    # A dark green sphere of foliage closes the gaps behind the flower heads.
    count = 430
    index = np.arange(count)
    y = 1.0 - 2.0 * (index + 0.5) / count
    turn = GOLDEN * index
    ring = np.sqrt(np.maximum(1.0 - y**2, 0.0))
    dirs = np.stack((ring * np.sin(turn), y, ring * np.cos(turn)), axis=1)
    keep = y > -0.37
    dirs = dirs[keep]
    tone = 0.30 + 0.20 * np.sin(9 * turn[keep] + 14 * np.arccos(y[keep])) * np.sin(17 * np.arccos(y[keep]) - 4 * turn[keep])
    builder.add(dirs * 1.56 + np.array((0.0, -0.45, 0.0)), dirs, color_mix(LEAF_DARK, LEAF_LIGHT, tone), LEAF)

    leaves = 48
    for k in range(leaves):
        azimuth = TAU * (k + rng.uniform(-0.3, 0.3)) / leaves
        axis = direction(math.radians(rng.uniform(58.0, 86.0)), azimuth)
        if lily_axes and max(float(axis @ other) for other in lily_axes) > math.cos(0.36):
            continue
        side = normalize(np.cross(axis, np.array((0.0, 1.0, 0.0))))
        side = normalize(side + rng.uniform(-0.5, 0.5) * np.cross(axis, side))
        back = np.cross(side, axis)
        length, width = rng.uniform(0.95, 1.25), rng.uniform(0.13, 0.19)
        s = np.linspace(0, 1, max(14, int(length / 0.05)), dtype=np.float32)[:, None]
        v = np.linspace(-1, 1, max(7, int(2 * width / 0.05)), dtype=np.float32)[None, :]
        shape = np.maximum(0.0, np.sin(math.pi * s**0.8)) ** 0.8
        across = width * shape * v
        root = np.array((0.0, -0.45, 0.0), dtype=np.float32) + axis * 1.45
        grid = (root + axis * (length * s)[..., None] + side * across[..., None]
                + back * (0.22 * s**2 + 0.05 * np.abs(v))[..., None])
        normal = normalize(back + axis * (0.18 + 0.36 * (1.0 - s)))
        shade = np.clip(0.32 + 0.44 * s - 0.33 * np.exp(-(v / 0.22) ** 2) + rng.uniform(-0.08, 0.08), 0, 1)
        builder.add(grid.reshape(-1, 3), np.broadcast_to(normal[:, None, :], grid.shape).reshape(-1, 3),
                    color_mix(LEAF_DARK, LEAF_LIGHT, shade).reshape(-1, 3), LEAF)


def build_paper(builder):
    stops = np.array((0.0, 0.10, 0.16, 0.50, 0.78, 1.0, 1.2), dtype=np.float32)
    radii = np.array((0.95, 0.42, 0.36, 1.34, 2.16, 2.76, 3.18), dtype=np.float32)
    heights = np.array((-5.15, -4.42, -4.10, -2.10, -0.80, 0.02, 0.52), dtype=np.float32)
    angles = np.linspace(0, TAU, 184, endpoint=False, dtype=np.float32)[None, :]
    s = np.linspace(0, 1, 112, dtype=np.float32)[:, None]
    for layer, (corners, turn, gap) in enumerate(((5, 0.2, 0.0), (6, 0.75, 0.09))):
        wedge = np.abs(((angles / TAU * corners + turn) % 1.0) * 2 - 1)
        q = s * (0.84 + (0.25 - 0.05 * layer) * wedge**1.2)
        fold = np.sin(angles * corners * 3 + 1.4 * layer) + 0.5 * np.sin(angles * corners * 5 + 2.0)
        r = np.interp(q.ravel(), stops, radii).reshape(q.shape)
        r += gap * smoothstep(0.2, 0.8, q)
        r *= 1 + 0.040 * fold * smoothstep(0.02, 0.35, q) * (1 - 0.45 * q)
        r += 0.05 * fold * smoothstep(0.12, 0.0, q)
        y = np.interp(q.ravel(), stops, heights).reshape(q.shape) - 0.10 * layer * smoothstep(0.3, 0.9, q)
        pos = np.stack((r * np.sin(angles), y, r * np.cos(angles)), axis=-1)
        normal = normalize(np.stack((0.65 * np.broadcast_to(np.sin(angles), pos[..., 1].shape),
                                     np.full_like(pos[..., 1], 0.55),
                                     0.65 * np.broadcast_to(np.cos(angles), pos[..., 1].shape)), axis=-1))
        tone = np.clip(0.60 + 0.10 * fold + 0.22 * smoothstep(0.35, 1.0, s)
                       - 0.42 * np.exp(-((q - 0.14) / 0.06) ** 2), 0, 1)
        color = color_mix(PAPER_DARK, PAPER_LIGHT, tone)
        edge = smoothstep(0.96, 0.995, s)
        color = color_mix(color, np.array((255, 226, 232), dtype=np.float32), 0.75 * edge)
        builder.add(pos.reshape(-1, 3), normal.reshape(-1, 3), color.reshape(-1, 3), PAPER)


def ribbon_strip(builder, controls, width, color_a, color_b, count=72):
    center = cubic(controls, count)
    tangent = normalize(np.gradient(center, axis=0))
    across = normalize(np.cross(tangent, np.array((0.0, 0.0, 1.0), dtype=np.float32)))
    if np.linalg.norm(across) < 0.1:
        across = np.broadcast_to(np.array((1.0, 0.0, 0.0), dtype=np.float32), tangent.shape)
    v = np.linspace(-1.0, 1.0, 9, dtype=np.float32)[None, :]
    pos = center[:, None, :] + across[:, None, :] * (width * v)[..., None]
    normal = np.broadcast_to(np.array((0.0, 0.0, 1.0), dtype=np.float32), pos.shape)
    tone = 0.50 + 0.35 * np.abs(v) + 0.15 * np.sin(np.linspace(0, TAU, count)[:, None] * 3)
    color = color_mix(color_a, color_b, np.clip(tone, 0, 1))
    builder.add(pos.reshape(-1, 3), normal.reshape(-1, 3), color.reshape(-1, 3), RIBBON)


def build_ribbon(builder):
    angle = np.linspace(0, TAU, 160, endpoint=False, dtype=np.float32)[None, :]
    h = np.linspace(-0.17, 0.17, 9, dtype=np.float32)[:, None]
    radius = 0.44 + 0.03 * np.cos(h * 2.5)
    band = np.stack((radius * np.sin(angle), -4.22 + h * np.ones_like(angle), radius * np.cos(angle)), axis=-1)
    tone = 0.72 + 0.24 * np.sin(h * 9) * np.ones_like(angle)
    normal = normalize(np.stack((np.broadcast_to(np.sin(angle), band[..., 1].shape),
                                 0.20 * np.ones_like(band[..., 1]),
                                 np.broadcast_to(np.cos(angle), band[..., 1].shape)), axis=-1))
    builder.add(band.reshape(-1, 3), normal.reshape(-1, 3),
                color_mix(RIBBON_DARK, RIBBON_LIGHT, tone).reshape(-1, 3), RIBBON)

    front = np.array((0.0, -4.20, 0.52), dtype=np.float32)
    for sign in (-1.0, 1.0):
        loop = np.array(((0.0, 0.0, 0.0), (sign * 0.85, 0.80, 0.16),
                         (sign * 1.45, -0.25, 0.20), (0.0, 0.0, 0.10)), dtype=np.float32)
        tail = np.array(((0.0, 0.0, 0.05), (sign * 0.20, -0.35, 0.22),
                         (sign * 0.28, -0.75, 0.20), (sign * 0.62, -1.22, 0.30)), dtype=np.float32)
        ribbon_strip(builder, front + loop, 0.14, RIBBON_DARK, RIBBON_LIGHT, 68)
        ribbon_strip(builder, front + tail, 0.11, RIBBON_DARK, RIBBON_LIGHT, 58)
    add_sphere(builder, front + np.array((0.0, 0.0, 0.08)), 0.14, 380, RIBBON_LIGHT, RIBBON, 89)


def build_gypsophila(builder, lily_axes, rng):
    dome = np.array((0.0, -0.45, 0.0), dtype=np.float32)
    for spray in range(34):
        polar = math.radians(rng.uniform(18.0, 84.0))
        azimuth = TAU * (spray + rng.uniform(-0.35, 0.35)) / 34
        axis = direction(polar, azimuth)
        if max(float(axis @ lily) for lily in lily_axes) > math.cos(0.20):
            continue
        frame = flower_frame(axis, rng.uniform(0, TAU))
        base = dome + axis * rng.uniform(1.62, 1.92)
        florets = int(rng.integers(8, 13))
        for _ in range(florets):
            center = base + np.array((rng.normal(0, 0.22), rng.uniform(0.04, 0.55), rng.normal(0, 0.22))) @ frame
            normal = normalize(rng.normal(size=(18, 3)))
            pos = center + normal * (rng.uniform(0.035, 0.060) * rng.random((18, 1)) ** 0.45)
            builder.add(pos, normal, rng.uniform(245, 255, (18, 1)) * np.array((1.0, 0.985, 0.99)), LILY)
            add_sphere(builder, center, 0.015, 10, (255, 244, 228), DEW, spray * 17 + florets)


def build_stems(builder, lily_axes, rose_axes):
    dome = np.array((0.0, -0.45, 0.0), dtype=np.float32)
    all_axes = list(lily_axes) + list(rose_axes)
    for index, axis in enumerate(all_axes):
        origin = dome + axis * (1.80 if index < len(lily_axes) else 1.60)
        finish = np.array((math.sin(index * 2.1) * 0.25, -4.18, math.cos(index * 1.8) * 0.20), dtype=np.float32)
        middle = origin * 0.48 + finish * 0.52
        offset = np.array((math.sin(index * 3.2) * 0.20, 0.0, math.cos(index * 2.7) * 0.18), dtype=np.float32)
        path = cubic((origin, origin + offset, middle - offset, finish), 28)
        tube_points(path, (0.030, 0.024, 0.018), 0.045, (42, 104, 57), LEAF, builder)


def build_butterfly_cloud(seconds):
    builder = PointCloud()
    phase = TAU * seconds / LOOP_SECONDS
    early = max(0.0, -seconds / INTRO_SECONDS)
    orbit = phase - TAU * 1.3 * early**1.6
    y = 2.15 + 0.28 * math.sin(2 * phase + 0.6) + 0.10 * math.sin(5 * phase) - 6.6 * early**1.4
    center = np.array((2.30 * math.sin(orbit) - 5.0 * early**7, y, (1.9 + 0.5 * early) * math.cos(orbit)), dtype=np.float32)
    flap = math.radians(24 + 40 * math.sin(30 * phase))
    heading = math.atan2(math.cos(orbit), -math.sin(orbit))
    gx = np.linspace(0.0, 0.48, 38, dtype=np.float32)
    gy = np.linspace(-0.31, 0.31, 45, dtype=np.float32)
    x, ygrid = np.meshgrid(gx, gy)
    wing_limit = (0.10 + 0.34 * np.sin(np.pi * np.clip(x / 0.56, 0, 1)) ** 0.62) * (1 - 0.12 * x)
    mask = np.abs(ygrid) < wing_limit
    x, ygrid = x[mask], ygrid[mask]
    edge = np.abs(ygrid) / np.maximum(wing_limit[mask], 1e-4)
    color = color_mix(np.array((160, 244, 255), dtype=np.float32),
                      np.array((26, 142, 255), dtype=np.float32), smoothstep(0.12, 0.78, edge))
    color = color_mix(color, np.array((16, 36, 98), dtype=np.float32), smoothstep(0.88, 1.0, edge))
    wing_points, wing_colors = [], []
    for sign in (-1.0, 1.0):
        wx = sign * x
        wz = sign * x * math.sin(flap)
        wy = ygrid + np.abs(x) * math.cos(flap) * 0.16
        local = np.stack((wx * math.cos(heading) + wz * math.sin(heading),
                          wy, -wx * math.sin(heading) + wz * math.cos(heading)), axis=1)
        wing_points.append(center + local)
        wing_colors.append(color)
    points = np.concatenate(wing_points)
    colors = np.concatenate(wing_colors)
    normals = np.broadcast_to(np.array((0.0, 0.0, 1.0), dtype=np.float32), points.shape)
    builder.add(points, normals, colors, WING)

    body_y = np.linspace(-0.48, 0.52, 48, dtype=np.float32)
    body = center + np.stack((np.zeros_like(body_y), body_y, np.zeros_like(body_y)), axis=1)
    builder.add(body, (0.0, 0.0, 1.0), (86, 70, 62), WING)
    return builder.build()


class BouquetRenderer:
    GLYPH_SETS = (
        " .,:;!*+@",
        " .,:petal",
        " .,:;!+*#",
        " .,:;rose",
        " .,:;leaf",
        " .,:;~-=+",
        " .,:;=+-@",
        " .,:;wing",
        " .,:;*oO@",
        " .,:;*+#@",
    )

    def __init__(self):
        self.lily_axes, self.rose_axes = arrange_flowers()
        rng = np.random.default_rng(11)
        builder = PointCloud()
        build_paper(builder)
        build_ribbon(builder)
        build_lily_stamens(builder, self.lily_axes)
        build_stems(builder, self.lily_axes, self.rose_axes)
        build_leaves(builder, None, self.lily_axes, self.rose_axes, rng)
        build_gypsophila(builder, self.lily_axes, rng)
        self.rose_types = []
        self.rose_origins = []
        for index, axis in enumerate(self.rose_axes):
            cream = rng.random() < 0.48
            light, dark = (ROSE_CREAM, ROSE_CREAM_DARK) if cream else (ROSE_PINK, ROSE_PINK_DARK)
            spin = rng.uniform(0.0, TAU)
            size = rng.uniform(0.38, 0.48)
            build_rose(builder, axis, light, dark, spin, size, index + 40)
            self.rose_types.append(cream)
            self.rose_origins.append(np.array((0.0, -0.45, 0.0)) + axis * 1.60)
        self.fixed_pos, self.fixed_nrm, self.fixed_color, self.fixed_mat = builder.build()

        self.width, self.height = WIDTH, HEIGHT
        self.camera_distance = 17.0
        self.view_width = 7.55
        self.focal = self.width * self.camera_distance / self.view_width
        self.center_height = 1.05
        self.cell_font = pygame.font.SysFont("consolas", 6, bold=True)
        self.cell_width = max(1, self.cell_font.size("0")[0])
        self.cell_height = max(1, round(self.cell_font.get_linesize() * 0.95))
        self.cols = self.width // self.cell_width
        self.rows = self.height // self.cell_height
        self.cell_count = self.cols * self.rows
        self.atlas, self.glyph_lookup = self._build_glyph_atlas()
        self.hud_font = pygame.font.SysFont("consolas", 17)
        rng = np.random.default_rng(33)
        self.dust = rng.uniform((0.0, 0.0), (self.width, self.height), (820, 2)).astype(np.float32)
        self.dust_phase = rng.uniform(0.0, TAU, len(self.dust)).astype(np.float32)
        self.dust_color = rng.choice((0, 1, 2), size=len(self.dust), p=(0.63, 0.22, 0.15))
        self.intro_rng = np.random.default_rng(44)
        self.intro_pick = self.intro_rng.choice(len(self.fixed_pos), min(22000, len(self.fixed_pos)), replace=False)
        self._intro_flight = self.intro_rng.uniform(0.12, 0.24, len(self.intro_pick))
        self._intro_arrive = self.intro_rng.uniform(0.0, 1.0, len(self.intro_pick))
        self._intro_seed = self.intro_rng.uniform(0.0, TAU, len(self.intro_pick))

    def _build_glyph_atlas(self):
        characters = sorted(set("".join(self.GLYPH_SETS)))
        character_index = {char: index for index, char in enumerate(characters)}
        atlas = np.zeros((len(characters), self.cell_height, self.cell_width), dtype=np.uint8)
        for index, char in enumerate(characters):
            glyph = self.cell_font.render(char, True, (255, 255, 255))
            surface = pygame.Surface((self.cell_width, self.cell_height), pygame.SRCALPHA)
            surface.blit(glyph, (0, (self.cell_height - glyph.get_height()) // 2))
            pixels = pygame.surfarray.array3d(surface).max(axis=2).T
            atlas[index, :pixels.shape[0], :pixels.shape[1]] = pixels
        lookup = np.array([[character_index[c] for c in word] for word in self.GLYPH_SETS], dtype=np.uint8)
        return atlas, lookup

    def _camera(self, phase):
        yaw = phase * TAU + 0.62 * math.sin(phase * TAU) + math.radians(30.0)
        cy, sy = math.cos(yaw), math.sin(yaw)
        tilt = math.radians(30.0)
        ct, st = math.cos(tilt), math.sin(tilt)
        yaw_matrix = np.array(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)), dtype=np.float32)
        tilt_matrix = np.array(((1.0, 0.0, 0.0), (0.0, ct, -st), (0.0, st, ct)), dtype=np.float32)
        return (tilt_matrix @ yaw_matrix).T, yaw

    @staticmethod
    def _closeup(phase):
        times = (0.16, 0.42, 0.62, 0.88)
        best, active = 0.0, -1
        for index, center in enumerate(times):
            amount = smoothstep(0.105, 0.060, abs(phase - center))
            if amount > best:
                best, active = amount, index
        return best, active

    def _arrival(self, position, material):
        climb = np.clip((position[:, 1] + 5.2) / 7.0, 0.0, 1.0)
        is_wrap = (material == PAPER) | (material == RIBBON)
        is_lily = (material == LILY) | (material == STAMEN) | (material == DEW)
        arrive = np.where(is_wrap, 0.70 * climb, np.where(is_lily, 0.02 + 0.80 * climb, 0.05 + 0.80 * climb))
        return np.clip(arrive, 0.0, 1.0)

    def _lighting(self, position, normal, color, material, camera):
        normal = normalize(normal @ camera.T)
        facing = normal[:, 2]
        normal = normal * np.where(facing < 0.0, -1.0, 1.0)[:, None]
        key = normalize(np.array((-0.50, 0.68, 0.54), dtype=np.float32))
        rim = normalize(np.array((0.80, 0.35, 0.10), dtype=np.float32))
        diffuse = np.maximum((normal @ key + 0.35) / 1.35, 0.0)
        edge = np.maximum(normal @ rim, 0.0) * (1.0 - np.abs(facing)) ** 2
        ambient = np.array((0.0, 0.50, 0.54, 0.46, 0.38, 0.60, 0.58, 0.66, 0.62, 0.70), dtype=np.float32)[material]
        shine = np.array((0.0, 0.13, 0.25, 0.04, 0.12, 0.10, 0.38, 0.30, 0.20, 0.15), dtype=np.float32)[material]
        light = ambient + (1.10 - ambient) * diffuse + 0.30 * edge
        shaded = color * light[:, None]
        petal = (material == LILY) | (material == DEW)
        shadow = np.clip(1.05 - light[petal], 0.0, 0.5) * 2.0
        shaded[petal] *= 1.0 + shadow[:, None] * (PETAL_SHADOW / 255.0 - 1.0)
        reflected = np.maximum(normal[:, 2] * 0.4 + diffuse * 0.6, 0.0) ** 18
        shaded += (255.0 * shine * reflected)[:, None]
        return np.clip(shaded, 0.0, 255.0)

    def _cell_image(self, screen_x, screen_y, depth, shade, material, progress, intro_targets, yaw, bloom):
        valid = (screen_x >= 0) & (screen_x < self.width) & (screen_y >= 0) & (screen_y < self.height) & (depth > 0)
        if not valid.any():
            return pygame.Surface((self.width, self.height)), 0
        x = (screen_x[valid] / self.cell_width).astype(np.int32)
        y = (screen_y[valid] / self.cell_height).astype(np.int32)
        cell = y * self.cols + x
        d = depth[valid]
        rgb = shade[valid]
        mats = material[valid]
        near = np.full(self.cell_count, np.inf, dtype=np.float32)
        np.minimum.at(near, cell, d)
        front = d <= near[cell] + 0.035
        cell, d, rgb, mats = cell[front], d[front], rgb[front], mats[front]
        count = np.bincount(cell, minlength=self.cell_count).astype(np.float32)
        color_sum = np.stack(
            [np.bincount(cell, weights=rgb[:, channel], minlength=self.cell_count) for channel in range(3)],
            axis=1,
        )
        colors = color_sum / np.maximum(count[:, None], 1.0)
        coverage = np.clip(count / 2.4, 0.0, 1.0)
        colors *= coverage[:, None]
        material_grid = np.zeros(self.cell_count, dtype=np.uint8)
        first = d == near[cell]
        material_grid[cell[first]] = mats[first]

        occupied = count > 0
        depth_grid = np.where(occupied, near, 999.0).reshape(self.rows, self.cols)
        color_grid = colors.reshape(self.rows, self.cols, 3)
        mat_grid = material_grid.reshape(self.rows, self.cols)
        for axis in (1, 0):
            before_depth = np.roll(depth_grid, 1, axis=axis)
            after_depth = np.roll(depth_grid, -1, axis=axis)
            before = np.roll(occupied.reshape(self.rows, self.cols), 1, axis=axis)
            after = np.roll(occupied.reshape(self.rows, self.cols), -1, axis=axis)
            gaps = (~occupied.reshape(self.rows, self.cols)) & before & after
            gaps &= (np.abs(before_depth - after_depth) < 0.18) & (np.maximum(before_depth, after_depth) < 999.0)
            color_grid[gaps] = 0.5 * (
                np.roll(color_grid, 1, axis=axis)[gaps] + np.roll(color_grid, -1, axis=axis)[gaps]
            )
            mat_grid[gaps] = np.roll(mat_grid, 1, axis=axis)[gaps]
            occupied.reshape(self.rows, self.cols)[gaps] = True

        luma = color_grid @ np.array((0.30, 0.59, 0.11), dtype=np.float32)
        level = np.clip(np.rint(luma / 255.0 * 8), 0, 8).astype(np.intp)
        glyph = self.glyph_lookup[mat_grid, level]
        ink = self.atlas[glyph].astype(np.float32) / 255.0
        ink = (0.36 + 0.64 * ink) * occupied.reshape(self.rows, self.cols)[..., None, None]
        tiles = (ink[..., None] * np.clip(color_grid * 1.28, 0, 255)[:, :, None, None, :]).astype(np.uint8)
        pixels = tiles.transpose(0, 2, 1, 3, 4).reshape(
            self.rows * self.cell_height, self.cols * self.cell_width, 3
        )
        image = pygame.Surface((self.cols * self.cell_width, self.rows * self.cell_height))
        pygame.surfarray.blit_array(image, pixels.transpose(1, 0, 2))
        image = image.convert()
        if intro_targets is not None:
            self._draw_intro(image, intro_targets, progress)
        self._draw_digital_dust(image, progress, yaw)
        self._draw_hud(image, yaw, bloom, int(occupied.sum()))
        return image, int(occupied.sum())

    def _draw_intro(self, image, targets, progress):
        target_x, target_y, arrival, duration, seed, color = targets
        start = arrival - duration / INTRO_SECONDS
        active = (progress >= start) & (progress < arrival)
        if not active.any():
            return
        local = np.clip((progress - start[active]) / np.maximum(duration[active] / INTRO_SECONDS, 1e-5), 0, 1)
        eased = local * local * (3.0 - 2.0 * local)
        theta = seed[active] + progress * TAU * 1.3
        radius = self.width * (0.65 + 0.20 * np.sin(seed[active] * 3.0))
        origin_x = self.width * 0.5 + np.cos(theta) * radius
        origin_y = self.height * 0.46 + np.sin(theta) * radius * 1.35
        x = origin_x * (1 - eased) + target_x[active] * eased + np.sin(local * math.pi) * np.cos(theta) * 26
        y = origin_y * (1 - eased) + target_y[active] * eased + np.sin(local * math.pi) * np.sin(theta) * 30
        pixels = pygame.surfarray.pixels3d(image)
        for px, py, rgb in zip(np.rint(x).astype(int), np.rint(y).astype(int), color[active].astype(np.uint8)):
            if 0 <= px < image.get_width() and 0 <= py < image.get_height():
                pixels[px, py] = rgb
        del pixels

    def _draw_digital_dust(self, image, progress, yaw):
        width, height = image.get_size()
        phase = progress * TAU
        pixels = pygame.surfarray.pixels3d(image)
        dust_phase = self.dust_phase
        x = ((self.dust[:, 0] + np.sin(phase * 0.35 + dust_phase) * (3.0 + self.dust_color * 2.0)) % width).astype(int)
        y = ((self.dust[:, 1] + np.cos(phase + dust_phase) * 2.0) % height).astype(int)
        twinkle = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(phase * 2 + dust_phase))
        palette = np.array(((34, 104, 123), (38, 138, 158), (42, 86, 112)), dtype=np.float32)[self.dust_color]
        pixels[x, y] = (palette * twinkle[:, None]).astype(np.uint8)
        del pixels

    def _draw_hud(self, image, yaw, bloom, points):
        label = f"ORBIT {math.degrees(yaw) % 360:05.1f}   BLOOM {bloom:3.0%}   POINTS {points:,}"
        text = self.hud_font.render(label, True, (112, 145, 153))
        image.blit(text, (22, image.get_height() - text.get_height() - 18))

    def render(self, seconds):
        seconds %= TOTAL_SECONDS
        intro = seconds < INTRO_SECONDS
        if intro:
            progress = seconds / INTRO_SECONDS
            phase = 0.0
            bloom = 0.55 + 0.35 * smoothstep(0.0, 1.0, progress)
            loop_seconds = seconds - INTRO_SECONDS
        else:
            loop_seconds = seconds - INTRO_SECONDS
            phase = (loop_seconds % LOOP_SECONDS) / LOOP_SECONDS
            bloom = 0.90 + 0.10 * math.sin(math.pi * phase) ** 2

        camera, yaw = self._camera(phase)
        lily_cloud, lily_origins = build_lily_cloud(self.lily_axes, bloom, phase * TAU)
        moving = [self.fixed_pos, lily_cloud[0]]
        moving_nrm = [self.fixed_nrm, lily_cloud[1]]
        moving_color = [self.fixed_color, lily_cloud[2]]
        moving_mat = [self.fixed_mat, lily_cloud[3]]

        butterfly_seconds = (seconds - INTRO_SECONDS) if not intro else (seconds - INTRO_SECONDS)
        butterfly = build_butterfly_cloud(butterfly_seconds)
        for collection, array in zip((moving, moving_nrm, moving_color, moving_mat), butterfly):
            collection.append(array)
        position = np.concatenate(moving)
        normal = np.concatenate(moving_nrm)
        color = np.concatenate(moving_color)
        material = np.concatenate(moving_mat)

        view = position @ camera.T
        depth = self.camera_distance - view[:, 2]
        zoom, active = (0.0, -1) if intro else self._closeup(phase)
        zoom_factor = 2.3**zoom
        scale = self.focal * zoom_factor / np.maximum(depth, 1e-4)
        screen_x = self.width * 0.5 + scale * view[:, 0]
        screen_y = self.height * 0.5 - scale * (view[:, 1] + self.center_height)

        if active >= 0 and zoom > 0:
            hero_index = (1, 5, 9, 13)[active]
            hero_view = lily_origins[hero_index] @ camera.T
            hero_depth = self.camera_distance - hero_view[2]
            hero_x = self.width * 0.5 + self.focal * hero_view[0] / hero_depth
            hero_y = self.height * 0.5 - self.focal * (hero_view[1] + self.center_height) / hero_depth
            screen_x = self.width * 0.5 + (screen_x - hero_x) * zoom_factor
            screen_y = self.height * 0.5 + (screen_y - hero_y) * zoom_factor

        if intro:
            arrival = self._arrival(position, material)
            visible = progress >= arrival
            lighting = self._lighting(position[visible], normal[visible], color[visible], material[visible], camera)
            px, py, dep = screen_x[visible], screen_y[visible], depth[visible]
            mats = material[visible]
            render_progress = progress
        else:
            lighting = self._lighting(position, normal, color, material, camera)
            px, py, dep, mats = screen_x, screen_y, depth, material
            render_progress = phase

        intro_targets = None
        if intro:
            pick = self.intro_pick
            target_x = screen_x[pick]
            target_y = screen_y[pick]
            target_y_norm = np.clip(position[pick, 1] + 5.2, 0, 7.0) / 7.0
            arrival = np.clip(0.02 + target_y_norm * 0.80, 0.0, 1.0)
            duration = self._intro_flight / INTRO_SECONDS
            color_spark = np.tile(np.array((135, 220, 247), dtype=np.float32), (len(pick), 1))
            intro_targets = (target_x, target_y, arrival, duration, self._intro_seed, color_spark)

        image, points = self._cell_image(px, py, dep, lighting, mats, render_progress, intro_targets, yaw, bloom)
        return image
