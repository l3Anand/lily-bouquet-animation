import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 540, 960
FPS = 30
INTRO_SECONDS = 4.0
LOOP_SECONDS = 11.0
TOTAL_SECONDS = INTRO_SECONDS + LOOP_SECONDS
TAU = math.tau
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
BACKGROUND = (5, 6, 9)

LILY_STOPS = (
    (0.00, (204, 232, 92)),
    (0.10, (132, 0, 50)),
    (0.28, (232, 10, 108)),
    (0.48, (250, 94, 164)),
    (0.72, (255, 202, 224)),
    (1.00, (255, 252, 254)),
)
ROSE_STOPS = (
    (0.00, (118, 24, 50)),
    (0.25, (166, 42, 75)),
    (0.57, (232, 111, 146)),
    (0.82, (255, 190, 202)),
    (1.00, (255, 230, 219)),
)
CREAM_ROSE_STOPS = (
    (0.00, (129, 68, 61)),
    (0.25, (184, 104, 87)),
    (0.57, (230, 164, 133)),
    (0.82, (255, 222, 190)),
    (1.00, (255, 242, 222)),
)


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def smooth(value):
    value = clamp(value)
    return value * value * (3.0 - 2.0 * value)


def blend(a, b, amount):
    amount = clamp(amount)
    return tuple(round(a[i] + (b[i] - a[i]) * amount) for i in range(3))


def gradient(stops, amount):
    amount = clamp(amount)
    for index in range(len(stops) - 1):
        start, first = stops[index]
        end, second = stops[index + 1]
        if amount <= end:
            return blend(first, second, (amount - start) / max(end - start, 1e-8))
    return stops[-1][1]


def curve(points, count=24):
    result = []
    for index in range(count + 1):
        t = index / count
        u = 1.0 - t
        x = u**3 * points[0][0] + 3 * u**2 * t * points[1][0] + 3 * u * t**2 * points[2][0] + t**3 * points[3][0]
        y = u**3 * points[0][1] + 3 * u**2 * t * points[1][1] + 3 * u * t**2 * points[2][1] + t**3 * points[3][1]
        result.append((round(x), round(y)))
    return result


def petal_point(cx, cy, angle, length, width, t, across, bend):
    direction_x, direction_y = math.cos(angle), math.sin(angle)
    side_x, side_y = -direction_y, direction_x
    shape = max(0.0, math.sin(math.pi * (0.04 + 0.96 * t))) ** 0.68
    shape *= 0.30 + 0.70 * t
    center_bend = bend * length * math.sin(math.pi * t)
    return (
        round(cx + direction_x * length * t + side_x * center_bend + side_x * width * shape * across),
        round(cy + direction_y * length * t + side_y * center_bend + side_y * width * shape * across),
    )


def draw_petal(surface, cx, cy, angle, length, width, stops, bend=0.0, bands=5):
    t_edges = [0.0, 0.12, 0.28, 0.48, 0.69, 0.86, 1.0]
    v_edges = [-1.0, -0.36, 0.36, 1.0]
    for row in range(min(bands, len(t_edges) - 1)):
        t0, t1 = t_edges[row], t_edges[row + 1]
        for col in range(len(v_edges) - 1):
            v0, v1 = v_edges[col], v_edges[col + 1]
            points = [
                petal_point(cx, cy, angle, length, width, t0, v0, bend),
                petal_point(cx, cy, angle, length, width, t1, v0, bend),
                petal_point(cx, cy, angle, length, width, t1, v1, bend),
                petal_point(cx, cy, angle, length, width, t0, v1, bend),
            ]
            color = gradient(stops, (t0 + t1) * 0.5)
            edge_tint = 0.18 + 0.42 * max(abs(v0), abs(v1))
            color = blend(color, (255, 244, 249), edge_tint)
            pygame.draw.polygon(surface, color, points)

    midrib = [
        petal_point(cx, cy, angle, length, width, t, 0.0, bend)
        for t in (0.12, 0.28, 0.48, 0.68, 0.86)
    ]
    pygame.draw.aalines(surface, (255, 194, 216), False, midrib)


def draw_lily(surface, cx, cy, radius, rotation, bloom, seed):
    if radius < 2:
        return
    opening = 0.22 + 0.78 * smooth(bloom)
    rng = np.random.default_rng(seed)

    # Six separate swept petals give the flower a star-lily silhouette rather
    # than a stack of flat triangles.
    for petal in range(6):
        angle = rotation + TAU * petal / 6.0
        outer = petal % 2 == 0
        length = radius * (0.52 + 0.55 * opening) * (1.04 if outer else 0.91)
        width = radius * (0.19 + 0.20 * opening) * (1.06 if outer else 0.92)
        start_x = cx + math.cos(angle) * radius * 0.035
        start_y = cy + math.sin(angle) * radius * 0.035
        draw_petal(
            surface,
            start_x,
            start_y,
            angle,
            length,
            width,
            LILY_STOPS,
            bend=(0.12 if petal % 2 else -0.09),
            bands=6,
        )

        # Stargazer-like freckles sit along the saturated inner half of each petal.
        side_x, side_y = -math.sin(angle), math.cos(angle)
        for spot in range(5):
            t = 0.22 + spot * 0.052
            across = (0.20 + 0.10 * (spot % 2)) * (-1 if spot % 2 else 1)
            x, y = petal_point(start_x, start_y, angle, length, width, t, across, 0.0)
            radius_dot = max(1, round(radius * (0.018 + rng.random() * 0.012)))
            pygame.draw.circle(surface, (123, 0, 42), (x, y), radius_dot)
            pygame.draw.circle(surface, (217, 39, 104), (x + 1, y - 1), max(1, radius_dot // 2))

        # A fine warm edge catches the light on the upper side of each petal.
        edge = [
            petal_point(start_x, start_y, angle, length, width, t, -0.92, 0.12 if petal % 2 else -0.09)
            for t in (0.24, 0.43, 0.63, 0.82)
        ]
        pygame.draw.aalines(surface, (255, 232, 243), False, edge)

    center_radius = max(3, round(radius * 0.13))
    pygame.draw.circle(surface, (154, 9, 59), (round(cx), round(cy)), center_radius + 2)
    pygame.draw.circle(surface, (204, 232, 92), (round(cx), round(cy)), center_radius)

    if bloom > 0.16:
        filament_reach = radius * (0.19 + 0.22 * smooth(bloom))
        for filament in range(5):
            angle = rotation + TAU * filament / 5.0 + 0.2
            end_x = cx + math.cos(angle) * filament_reach
            end_y = cy + math.sin(angle) * filament_reach
            path = curve(
                [(cx, cy), (cx + math.cos(angle + 0.45) * filament_reach * 0.35,
                            cy + math.sin(angle + 0.45) * filament_reach * 0.35),
                 (end_x - math.sin(angle) * 2, end_y - math.cos(angle) * 2), (end_x, end_y)],
                7,
            )
            pygame.draw.lines(surface, (246, 228, 166), False, path, max(1, round(radius * 0.014)))
            anther = max(2, round(radius * 0.035))
            pygame.draw.ellipse(
                surface,
                (157, 61, 25),
                (round(end_x - anther), round(end_y - anther * 0.55), anther * 2, anther),
            )
            pygame.draw.ellipse(
                surface,
                (237, 153, 66),
                (round(end_x - anther * 0.45), round(end_y - anther * 0.5), anther, max(1, anther // 2)),
            )

    for drop in (1, 4):
        angle = rotation + TAU * drop / 6 + 0.2
        x, y = petal_point(cx, cy, angle, radius * opening, radius * 0.34, 0.74, 0.12, 0.0)
        pygame.draw.circle(surface, (255, 255, 255), (x, y), max(1, round(radius * 0.025)))
        pygame.draw.circle(surface, (203, 222, 245), (x + 1, y + 1), max(1, round(radius * 0.016)))


def draw_rose(surface, cx, cy, radius, rotation, bloom, cream, seed):
    opening = 0.58 + 0.42 * smooth(bloom)
    palette = CREAM_ROSE_STOPS if cream else ROSE_STOPS
    rng = np.random.default_rng(seed)
    rings = ((8, 0.82, 0.34), (7, 0.63, 0.31), (5, 0.43, 0.27), (4, 0.25, 0.23))
    for ring, (count, reach, width_ratio) in enumerate(rings):
        for petal in range(count):
            angle = rotation + TAU * (petal + 0.5 * (ring % 2)) / count
            base_distance = radius * (0.10 + ring * 0.025)
            start_x = cx + math.cos(angle) * base_distance
            start_y = cy + math.sin(angle) * base_distance
            length = radius * reach * opening
            width = radius * width_ratio * (1.0 - ring * 0.035)
            draw_petal(
                surface,
                start_x,
                start_y,
                angle,
                length,
                width,
                palette,
                bend=(0.08 if petal % 2 else -0.06),
                bands=4,
            )
            if ring < 2 and petal % 2 == 0:
                tip = petal_point(start_x, start_y, angle, length, width, 0.72, 0.0, 0.0)
                speck = max(1, round(radius * 0.025))
                pygame.draw.circle(surface, (120, 27, 56), tip, speck)
    heart = (115, 28, 55) if not cream else (143, 71, 52)
    pygame.draw.circle(surface, heart, (round(cx), round(cy)), max(2, round(radius * 0.12)))
    pygame.draw.circle(surface, palette[-1][1], (round(cx - radius * 0.025), round(cy - radius * 0.025)),
                       max(1, round(radius * 0.055)))


def draw_leaf(surface, start, angle, length, width, tone=0.5):
    cx, cy = start
    dx, dy = math.cos(angle), math.sin(angle)
    px, py = -dy, dx
    edge_left, edge_right, midrib = [], [], []
    for step in range(13):
        t = step / 12
        center_x = cx + dx * length * t + px * length * 0.09 * math.sin(math.pi * t)
        center_y = cy + dy * length * t + py * length * 0.09 * math.sin(math.pi * t)
        blade = width * (math.sin(math.pi * t) ** 0.76) * (0.5 + 0.5 * t)
        edge_left.append((round(center_x + px * blade), round(center_y + py * blade)))
        edge_right.append((round(center_x - px * blade), round(center_y - py * blade)))
        midrib.append((round(center_x), round(center_y)))
    color = blend((22, 62, 38), (111, 166, 83), tone)
    pygame.draw.polygon(surface, color, edge_left + edge_right[::-1])
    pygame.draw.aalines(surface, (145, 182, 101), False, midrib)
    for vein in (0.36, 0.54, 0.70):
        center_x = cx + dx * length * vein + px * length * 0.09 * math.sin(math.pi * vein)
        center_y = cy + dy * length * vein + py * length * 0.09 * math.sin(math.pi * vein)
        blade = width * (math.sin(math.pi * vein) ** 0.76) * (0.5 + 0.5 * vein)
        tip_x = center_x + px * blade * 0.8
        tip_y = center_y + py * blade * 0.8
        pygame.draw.aaline(surface, (101, 151, 77), (round(center_x), round(center_y)), (round(tip_x), round(tip_y)))


def screen_positions(yaw):
    lilies = []
    for count, polar_degrees, turn_degrees, ring in ((1, 4, 0, 0), (5, 34, 18, 1), (9, 68, 0, 2)):
        polar = math.radians(polar_degrees)
        for index in range(count):
            azimuth = TAU * index / count + math.radians(turn_degrees)
            x = math.sin(polar) * math.sin(azimuth)
            y = math.cos(polar)
            z = math.sin(polar) * math.cos(azimuth)
            rotated_x = x * math.cos(yaw) + z * math.sin(yaw)
            depth = z * math.cos(yaw) - x * math.sin(yaw)
            size = (69, 51, 42)[ring] * (0.91 + 0.14 * depth)
            point = (
                WIDTH * 0.5 + rotated_x * 221,
                411 - y * 207 + depth * 49,
            )
            lilies.append((point[0], point[1], size, azimuth + yaw * 0.28, depth, ring, index))

    roses = []
    for count, polar_degrees, phase, size in ((8, 50, 0.22, 31), (7, 79, 0.48, 24)):
        polar = math.radians(polar_degrees)
        for index in range(count):
            azimuth = TAU * (index + 0.5) / count + phase
            x = math.sin(polar) * math.sin(azimuth)
            y = math.cos(polar)
            z = math.sin(polar) * math.cos(azimuth)
            rotated_x = x * math.cos(yaw) + z * math.sin(yaw)
            depth = z * math.cos(yaw) - x * math.sin(yaw)
            point = (
                WIDTH * 0.5 + rotated_x * 221,
                411 - y * 207 + depth * 49,
            )
            roses.append((point[0], point[1], size * (0.91 + 0.13 * depth), azimuth, depth, index))
    return lilies, roses


def draw_background(surface, time):
    surface.fill(BACKGROUND)
    glow = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    for ring in range(18, 0, -1):
        radius = round(300 * ring / 18)
        alpha = round((19 - ring) * 0.38)
        pygame.draw.circle(glow, (76, 22, 46, alpha), (WIDTH // 2, 382), radius)
    surface.blit(glow, (0, 0))

    dust_rng = np.random.default_rng(42)
    dust = dust_rng.uniform((0, 0), (WIDTH, HEIGHT), (180, 2))
    for index, (x, y) in enumerate(dust):
        twinkle = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(time * 1.7 + index * 2.3))
        if index % 7 == 0:
            pygame.draw.circle(surface, (round(45 * twinkle), round(86 * twinkle), round(98 * twinkle)),
                               (round(x), round(y)), 1)
        elif index % 13 == 0:
            pygame.draw.circle(surface, (round(112 * twinkle), round(64 * twinkle), round(82 * twinkle)),
                               (round(x), round(y)), 1)


def draw_stems_and_leaves(surface, lilies, roses, time):
    bouquet_base = (WIDTH * 0.5, 659)
    all_heads = [(flower[0], flower[1], flower[4], flower[6]) for flower in lilies]
    all_heads += [(flower[0], flower[1], flower[4], flower[5] + 30) for flower in roses]
    for index, (x, y, depth, seed) in enumerate(all_heads):
        end_x = bouquet_base[0] + math.sin(index * 2.7) * (26 + 25 * (1 - depth))
        path = curve(
            [(round(x), round(y + 8)),
             (round(x + math.sin(index * 3.1) * 36), round(y + 115)),
             (round(end_x + math.sin(index * 1.9) * 28), 583),
             (round(end_x), round(bouquet_base[1]))],
            20,
        )
        stem_color = (39, 82 + seed % 16, 48)
        pygame.draw.lines(surface, stem_color, False, path, 2 if index % 3 else 3)
        for leaf_index, t in enumerate((0.42, 0.59, 0.72)):
            if (index + leaf_index) % 2:
                continue
            location = path[min(len(path) - 1, round(t * (len(path) - 1)))]
            side = -1 if (index + leaf_index) % 4 < 2 else 1
            sway = 0.14 * math.sin(time * 0.7 + index)
            angle = (-math.pi / 2 + side * (0.68 + sway))
            draw_leaf(surface, location, angle, 48 + (index * 7 % 27), 10 + (index * 3 % 8),
                      0.24 + (index * 11 % 60) / 100)

    for index in range(22):
        angle = TAU * index / 22 + 0.13
        start = (WIDTH * 0.5 + math.cos(angle) * 28, 572 + (index % 5) * 6)
        draw_leaf(surface, start, angle - math.pi / 2, 90 + index % 4 * 13, 19 + index % 3 * 3,
                  0.35 + (index % 6) * 0.08)


def draw_babys_breath(surface, time):
    rng = np.random.default_rng(901)
    for branch in range(24):
        angle = TAU * branch / 24 + 0.2
        base_x = WIDTH * 0.5 + math.cos(angle) * rng.uniform(22, 120)
        base_y = rng.uniform(425, 553)
        reach = rng.uniform(32, 90)
        tip_x = base_x + math.cos(angle) * reach
        tip_y = base_y - rng.uniform(20, 72)
        stem = curve(
            [(round(base_x), round(base_y)), (round(base_x - 8), round(base_y - 28)),
             (round(tip_x + 6), round(tip_y + 20)), (round(tip_x), round(tip_y))],
            12,
        )
        pygame.draw.lines(surface, (91, 133, 87), False, stem, 1)
        for twig in range(4):
            t = 0.35 + twig * 0.15
            point = stem[round(t * (len(stem) - 1))]
            for side in (-1, 1):
                x = point[0] + side * rng.uniform(4, 13)
                y = point[1] - rng.uniform(4, 13)
                pygame.draw.line(surface, (103, 143, 99), point, (round(x), round(y)), 1)
                bloom_size = rng.choice((2, 3, 4))
                pulse = 0.8 + 0.2 * math.sin(time + branch * 3 + twig)
                color = (round(222 * pulse), round(232 * pulse), round(239 * pulse))
                pygame.draw.circle(surface, color, (round(x), round(y)), bloom_size)
                pygame.draw.circle(surface, (255, 228, 196), (round(x), round(y)), 1)


def draw_wrapping(surface):
    cx = WIDTH * 0.5
    top = 553
    bottom = 864
    left = (cx - 223, top + 8)
    right = (cx + 223, top + 8)
    tip = (cx, bottom)
    pygame.draw.polygon(surface, (111, 46, 67), [(cx - 232, top + 1), (cx + 234, top + 1), tip])
    pygame.draw.polygon(surface, (206, 120, 142), [left, (cx - 82, top + 73), (cx - 118, bottom - 25), tip])
    pygame.draw.polygon(surface, (160, 76, 101), [(cx - 200, top + 46), (cx + 52, top + 87), (cx + 4, bottom - 35), tip])
    pygame.draw.polygon(surface, (229, 154, 170), [(cx + 200, top + 45), (cx - 38, top + 112), (cx - 8, bottom - 31), tip])
    pygame.draw.polygon(surface, (123, 49, 74), [(cx + 223, top + 8), (cx + 200, top + 45), (cx - 38, top + 112), (cx - 3, bottom - 29), tip])
    pygame.draw.polygon(surface, (239, 178, 191), [left, (cx - 112, top + 55), (cx + 7, top + 117), (cx, bottom - 12)])

    for index in range(12):
        t = index / 11
        x1 = cx - 190 + t * 360
        y1 = top + 24 + 34 * math.sin(t * math.pi)
        pygame.draw.aaline(surface, (245, 194, 204), (round(x1), round(y1)), (round(cx + (x1 - cx) * 0.20), round(bottom - 34)))

    pygame.draw.aalines(surface, (255, 213, 221), False, [left, (cx - 118, bottom - 25), tip, (cx + 200, top + 45), right])
    pygame.draw.aaline(surface, (108, 40, 64), (round(cx - 194), top + 43), (round(cx + 197), top + 49))


def draw_ribbon(surface, time):
    cx = WIDTH * 0.5
    y = 714
    flutter = math.sin(time * 1.8) * 4
    pygame.draw.polygon(surface, (114, 55, 70), [(cx - 214, y - 9), (cx + 213, y - 9), (cx + 184, y + 33), (cx - 183, y + 34)])
    pygame.draw.polygon(surface, (248, 220, 202), [(cx - 208, y - 6), (cx + 209, y - 6), (cx + 181, y + 23), (cx - 181, y + 23)])
    pygame.draw.aaline(surface, (255, 247, 235), (cx - 202, y - 3), (cx + 198, y - 3))

    left_loop = curve(
        [(round(cx - 8), round(y + 3)), (round(cx - 45), round(y - 72 + flutter)),
         (round(cx - 155), round(y - 62 + flutter)), (round(cx - 114), round(y + 18))],
        24,
    )
    right_loop = curve(
        [(round(cx + 8), round(y + 3)), (round(cx + 48), round(y - 72 - flutter)),
         (round(cx + 157), round(y - 58 - flutter)), (round(cx + 116), round(y + 18))],
        24,
    )
    pygame.draw.lines(surface, (132, 70, 81), False, left_loop, 22)
    pygame.draw.lines(surface, (255, 226, 211), False, left_loop, 15)
    pygame.draw.lines(surface, (137, 71, 82), False, right_loop, 22)
    pygame.draw.lines(surface, (241, 204, 190), False, right_loop, 15)

    left_tail = [(cx - 9, y + 9), (cx - 45, y + 49), (cx - 74, y + 121), (cx - 111, y + 160), (cx - 95, y + 82)]
    right_tail = [(cx + 9, y + 9), (cx + 48, y + 47), (cx + 72, y + 115), (cx + 126, y + 155), (cx + 104, y + 78)]
    pygame.draw.polygon(surface, (239, 201, 188), left_tail)
    pygame.draw.polygon(surface, (255, 224, 204), right_tail)
    pygame.draw.polygon(surface, (188, 124, 129), [(cx - 20, y - 9), (cx + 20, y - 9), (cx + 17, y + 23), (cx - 17, y + 23)])
    pygame.draw.ellipse(surface, (255, 230, 214), (round(cx - 14), y - 6, 28, 25))
    pygame.draw.ellipse(surface, (190, 127, 128), (round(cx - 14), y + 4, 28, 21), 2)


def draw_butterfly(surface, x, y, flap, size=1.0):
    squeeze = 0.20 + 0.80 * abs(math.sin(flap))
    for sign, color in ((-1, (44, 120, 220)), (1, (54, 155, 236))):
        wing = [
            (x, y),
            (x + sign * 11 * size, y - 26 * size),
            (x + sign * 43 * size * squeeze, y - 43 * size),
            (x + sign * 51 * size * squeeze, y - 17 * size),
            (x + sign * 37 * size * squeeze, y + 14 * size),
            (x + sign * 15 * size, y + 10 * size),
        ]
        pygame.draw.polygon(surface, (14, 35, 83), wing)
        inner = [
            (x + sign * 3 * size, y),
            (x + sign * 13 * size, y - 23 * size),
            (x + sign * 38 * size * squeeze, y - 35 * size),
            (x + sign * 43 * size * squeeze, y - 16 * size),
            (x + sign * 32 * size * squeeze, y + 9 * size),
            (x + sign * 14 * size, y + 7 * size),
        ]
        pygame.draw.polygon(surface, color, inner)
        pygame.draw.aalines(surface, (174, 231, 255), False, inner[:4])
        for spot in range(4):
            px = round(x + sign * (17 + spot * 6) * size * squeeze)
            py = round(y - (11 + (spot % 2) * 8) * size)
            pygame.draw.circle(surface, (182, 232, 255), (px, py), max(1, round(2 * size)))
    pygame.draw.line(surface, (20, 34, 61), (round(x), round(y - 12 * size)), (round(x), round(y + 15 * size)), max(1, round(3 * size)))
    pygame.draw.aaline(surface, (20, 34, 61), (round(x), round(y - 10 * size)), (round(x - 9 * size), round(y - 23 * size)))
    pygame.draw.aaline(surface, (20, 34, 61), (round(x), round(y - 10 * size)), (round(x + 9 * size), round(y - 23 * size)))


def closeup_amount(phase):
    centers = (0.16, 0.42, 0.62, 0.88)
    amount = 0.0
    active = -1
    for index, center in enumerate(centers):
        distance = abs(phase - center)
        zoom = smooth((0.105 - distance) / 0.038)
        if zoom > amount:
            amount = zoom
            active = index
    return amount, active


def draw_vector_scene(time):
    scene = pygame.Surface((WIDTH, HEIGHT))
    draw_background(scene, time)

    intro = time < INTRO_SECONDS
    if intro:
        progress = clamp(time / INTRO_SECONDS)
        loop_time = 0.0
        yaw = -0.36 + progress * 0.62
        bloom = 0.28 + 0.34 * progress
    else:
        loop_time = time - INTRO_SECONDS
        phase = (loop_time % LOOP_SECONDS) / LOOP_SECONDS
        yaw = 0.25 + phase * TAU + 0.30 * math.sin(phase * TAU)
        bloom = smooth((phase - 0.46) / 0.54)
        bloom *= 0.96 + 0.04 * math.sin(phase * TAU)

    lilies, roses = screen_positions(yaw)
    draw_stems_and_leaves(scene, lilies, roses, time)
    draw_babys_breath(scene, time)
    draw_wrapping(scene)

    flower_heads = []
    for flower in lilies:
        x, y, size, angle, depth, ring, index = flower
        flower_heads.append((depth, "lily", x, y, size, angle, ring * 12 + index, False))
    for flower in roses:
        x, y, size, angle, depth, index = flower
        flower_heads.append((depth, "rose", x, y, size, angle, index, index % 3 == 0))
    flower_heads.sort(key=lambda item: item[0])

    for _, kind, x, y, size, angle, index, cream in flower_heads:
        breath = 0.025 * math.sin(time * 1.6 + index * 0.8)
        if kind == "lily":
            draw_lily(scene, x, y, size * (1.0 + breath), angle, bloom, index + 10)
        else:
            draw_rose(scene, x, y, size * (1.0 + breath), angle, bloom, cream, index + 70)

    draw_ribbon(scene, time)

    if not intro:
        phase = (loop_time % LOOP_SECONDS) / LOOP_SECONDS
        butterfly_x = (phase * 1.35 % 1.0) * (WIDTH + 120) - 60
        butterfly_y = 180 + math.sin(time * 2.0) * 42
        draw_butterfly(scene, butterfly_x, butterfly_y, time * 8.5, 0.78)

    focus = (WIDTH * 0.5, HEIGHT * 0.42)
    zoom = 1.0
    if not intro:
        phase = (loop_time % LOOP_SECONDS) / LOOP_SECONDS
        amount, active = closeup_amount(phase)
        if active >= 0:
            hero_index = (1, 5, 9, 13)[active]
            hero = lilies[hero_index]
            focus = hero[0], hero[1]
            zoom = 1.0 + amount * 1.28

    if zoom > 1.01:
        enlarged = pygame.transform.smoothscale(scene, (round(WIDTH * zoom), round(HEIGHT * zoom)))
        left = round(focus[0] * zoom - WIDTH * 0.5)
        top = round(focus[1] * zoom - HEIGHT * 0.5)
        left = max(0, min(enlarged.get_width() - WIDTH, left))
        top = max(0, min(enlarged.get_height() - HEIGHT, top))
        scene = enlarged.subsurface((left, top, WIDTH, HEIGHT)).copy()

    return scene, bloom, yaw, intro


class GlyphPainter:
    GLYPH_SETS = (
        " .,:;!*+@",
        " .,:;lily",
        " .,:;leaf",
        " .,:;rose",
        " .,:;fly#",
    )

    def __init__(self):
        self.font = pygame.font.SysFont("consolas", 5, bold=True)
        self.hud_font = pygame.font.SysFont("consolas", 11)
        self.cell_width = max(1, self.font.size("W")[0])
        self.cell_height = max(1, self.font.get_linesize())
        self.cols = WIDTH // self.cell_width
        self.rows = HEIGHT // self.cell_height
        self.glyphs = sorted(set("".join(self.GLYPH_SETS)))
        self.glyph_ids = {char: index for index, char in enumerate(self.glyphs)}
        self.atlas = np.zeros((len(self.glyphs), self.cell_height, self.cell_width), dtype=np.uint8)
        for index, char in enumerate(self.glyphs):
            glyph = self.font.render(char, True, (255, 255, 255))
            canvas = pygame.Surface((self.cell_width, self.cell_height), pygame.SRCALPHA)
            canvas.blit(glyph, (0, (self.cell_height - glyph.get_height()) // 2))
            pixels = pygame.surfarray.array3d(canvas).max(axis=2).T
            self.atlas[index, :pixels.shape[0], :pixels.shape[1]] = pixels
        self.lookup = np.array(
            [[self.glyph_ids[char] for char in glyph_set] for glyph_set in self.GLYPH_SETS],
            dtype=np.uint8,
        )
        rng = np.random.default_rng(321)
        self.cell_jitter = rng.uniform(-0.15, 0.15, (self.rows, self.cols))
        self.targets = None

    def convert(self, image, time):
        source = pygame.surfarray.array3d(image).transpose(1, 0, 2)
        source = source[:self.rows * self.cell_height, :self.cols * self.cell_width]
        cells = source.reshape(
            self.rows, self.cell_height, self.cols, self.cell_width, 3
        ).mean(axis=(1, 3))
        red, green, blue = cells[..., 0], cells[..., 1], cells[..., 2]
        luminance = 0.30 * red + 0.59 * green + 0.11 * blue
        particle_luminance = luminance.copy()
        level = np.clip(np.rint(luminance / 245 * 8), 0, 8).astype(np.intp)
        material = np.zeros((self.rows, self.cols), dtype=np.intp)
        material[(red > green * 1.12) & (red > blue * 1.03)] = 1
        material[(green > red * 1.16) & (green > blue * 1.02)] = 2
        material[(red > green * 1.02) & (green > blue * 1.03) & (luminance < 190)] = 3
        material[(blue > red * 1.10) & (blue > green * 1.02)] = 4
        glyph_index = self.lookup[material, level]
        ink = self.atlas[glyph_index].astype(np.float32) / 255.0

        if time < INTRO_SECONDS:
            progress = clamp(time / INTRO_SECONDS)
            row_progress = 1.0 - np.arange(self.rows, dtype=np.float32)[:, None] / max(1, self.rows - 1)
            arrival = np.clip(0.08 + row_progress * 0.60 + self.cell_jitter * 0.45, 0, 1)
            visible = arrival <= progress
            cells = cells * visible[..., None]
            luminance = luminance * visible
            ink = 0.58 + 0.42 * ink
            ink *= visible[..., None, None]
        else:
            ink = 0.58 + 0.42 * ink

        color_tiles = np.clip(cells * 1.15, 0, 255).astype(np.uint8)
        rendered = (
            ink[..., None] * color_tiles[:, :, None, None, :].astype(np.float32)
        ).astype(np.uint8)
        rendered = rendered.transpose(0, 2, 1, 3, 4).reshape(
            self.rows * self.cell_height, self.cols * self.cell_width, 3
        )
        output = pygame.Surface((self.cols * self.cell_width, self.rows * self.cell_height))
        pygame.surfarray.blit_array(output, rendered.transpose(1, 0, 2))

        if time < INTRO_SECONDS:
            self.draw_arrival_particles(output, particle_luminance, time)
        return output

    def draw_arrival_particles(self, output, luminance, time):
        if self.targets is None:
            ys, xs = np.nonzero(luminance > 18)
            rng = np.random.default_rng(553)
            if len(xs):
                choice = rng.choice(len(xs), min(1500, len(xs)), replace=len(xs) < 1500)
                self.targets = np.stack([xs[choice], ys[choice]], axis=1).astype(np.float32)
            else:
                self.targets = np.empty((0, 2), dtype=np.float32)
            self.flight = rng.uniform(0.13, 0.25, len(self.targets))
            row_order = 1.0 - self.targets[:, 1] / max(1, self.rows)
            self.arrival = np.clip(0.13 + row_order * 0.58 + rng.uniform(-0.10, 0.12, len(self.targets)), 0, 1)
            self.index = np.arange(len(self.targets))

        progress = time / INTRO_SECONDS
        launch = self.arrival - self.flight / INTRO_SECONDS
        active = (progress >= launch) & (progress < self.arrival)
        if not active.any():
            return
        local = np.clip((progress - launch[active]) / np.maximum(self.flight[active] / INTRO_SECONDS, 1e-6), 0, 1)
        eased = local * local * (3 - 2 * local)
        ids = self.index[active]
        phase = ids * GOLDEN_ANGLE + progress * TAU * 1.30
        radius = 570 * (1.0 - 0.30 * local)
        start_x = WIDTH * 0.5 + np.cos(phase) * radius
        start_y = HEIGHT * 0.49 + np.sin(phase) * radius * 1.28
        target = self.targets[active]
        x = start_x * (1 - eased) + target[:, 0] * self.cell_width * eased
        y = start_y * (1 - eased) + target[:, 1] * self.cell_height * eased - np.sin(local * math.pi) * 28
        for point_x, point_y in zip(x, y):
            pygame.draw.circle(output, (159, 231, 249), (round(point_x), round(point_y)), 1)


def render_frame(painter, time):
    time %= TOTAL_SECONDS
    scene, bloom, yaw, intro = draw_vector_scene(time)
    frame = painter.convert(scene, time)
    if not intro:
        phase = ((time - INTRO_SECONDS) % LOOP_SECONDS) / LOOP_SECONDS
        label = f"TURN {math.degrees(yaw) % 360:05.1f}   BLOOM {bloom:3.0%}   GLYPHS {painter.cols * painter.rows:,}"
        shadow = painter.hud_font.render(label, True, (18, 31, 35))
        text = painter.hud_font.render(label, True, (109, 132, 143))
        y = frame.get_height() - 22
        frame.blit(shadow, (15, y + 1))
        frame.blit(text, (14, y))
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description="A portrait, glyph-shaded animated lily bouquet.")
    parser.add_argument("--width", type=int, default=540)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="Render a fixed number of frames and quit.")
    parser.add_argument("--export", type=Path, help="Save PNG frames to a directory.")
    parser.add_argument("--start-at", type=float, default=0.0, help="Start at a point in the 15-second sequence.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.frames > 0:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    pygame.display.set_caption("Lily Bouquet — Nocturne")
    flags = pygame.FULLSCREEN if args.fullscreen else 0
    screen = pygame.display.set_mode((args.width, args.height), flags)
    clock = pygame.time.Clock()
    painter = GlyphPainter()
    export_dir = args.export
    if export_dir:
        export_dir.mkdir(parents=True, exist_ok=True)

    initial_ticks = pygame.time.get_ticks()
    time_offset = args.start_at
    paused_at = 0
    pause_offset = 0
    paused = False
    frame_number = 0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    if paused:
                        paused_at = pygame.time.get_ticks()
                    else:
                        pause_offset += pygame.time.get_ticks() - paused_at
                elif event.key == pygame.K_r:
                    initial_ticks = pygame.time.get_ticks()
                    time_offset = 0.0
                    pause_offset = 0
                    frame_number = 0
                elif event.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()
                elif event.key == pygame.K_s:
                    filename = Path("bouquet_frame.png")
                    pygame.image.save(screen, filename)
                    print(f"Saved {filename.resolve()}")

        now = paused_at if paused else pygame.time.get_ticks()
        elapsed = time_offset + (now - initial_ticks - pause_offset) / 1000.0
        frame = render_frame(painter, elapsed)
        screen.fill((0, 0, 0))
        scale = min(args.width / frame.get_width(), args.height / frame.get_height())
        output_size = (round(frame.get_width() * scale), round(frame.get_height() * scale))
        scaled = pygame.transform.smoothscale(frame, output_size)
        screen.blit(scaled, ((args.width - output_size[0]) // 2, (args.height - output_size[1]) // 2))
        pygame.display.flip()

        if export_dir:
            pygame.image.save(frame, export_dir / f"frame_{frame_number:05d}.png")
        frame_number += 1
        if args.frames and frame_number >= args.frames:
            running = False
        clock.tick(args.fps)

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
