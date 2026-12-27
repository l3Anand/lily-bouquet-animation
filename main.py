import argparse
import math
import random
import sys
from pathlib import Path

import pygame


FPS = 30
LOOP_SECONDS = 12.0
TAU = math.tau
GOLDEN = (1.0 + math.sqrt(5.0)) / 2.0


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def smoothstep(value):
    value = clamp(value)
    return value * value * (3.0 - 2.0 * value)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_color(a, b, t):
    t = clamp(t)
    return tuple(int(lerp(a[i], b[i], t)) for i in range(3))


def ellipse_point(cx, cy, rx, ry, angle):
    return cx + math.cos(angle) * rx, cy + math.sin(angle) * ry


class Lily:
    def __init__(self, cx, cy, scale, phase, palette):
        self.cx = cx
        self.cy = cy
        self.scale = scale
        self.phase = phase
        self.palette = palette

    def draw(self, surface, bloom, glow):
        bloom = smoothstep(bloom)
        cx = self.cx
        cy = self.cy
        scale = self.scale

        if bloom <= 0.02:
            return

        stem_top = cy - 18 * scale
        pygame.draw.line(
            surface,
            (46, 92 + int(20 * bloom), 57),
            (cx, cy + 145 * scale),
            (cx, stem_top),
            max(2, int(5 * scale)),
        )

        for ring, count, distance in ((0, 6, 0.82), (1, 3, 0.58)):
            for index in range(count):
                angle = TAU * index / count + ring * 0.42 + self.phase
                center_angle = angle - math.pi / 2
                spread = (0.24 + 0.56 * bloom) * distance
                tip_x = cx + math.cos(center_angle) * 88 * scale * spread
                tip_y = cy + math.sin(center_angle) * 74 * scale * spread
                inner = ellipse_point(cx, cy - 8 * scale, 12 * scale, 10 * scale, angle)
                side_a = ellipse_point(
                    cx,
                    cy,
                    42 * scale * spread,
                    30 * scale * spread,
                    angle - 0.24,
                )
                side_b = ellipse_point(
                    cx,
                    cy,
                    42 * scale * spread,
                    30 * scale * spread,
                    angle + 0.24,
                )
                petal = [inner, side_a, (tip_x, tip_y), side_b]
                color = lerp_color(self.palette[1], self.palette[0], bloom)
                pygame.draw.polygon(surface, color, petal)
                pygame.draw.line(surface, lerp_color(color, (255, 255, 255), 0.35), side_a, (tip_x, tip_y), 1)
                pygame.draw.line(surface, lerp_color(color, (255, 255, 255), 0.35), (tip_x, tip_y), side_b, 1)

        for index in range(7):
            angle = TAU * index / 7 + self.phase * 0.25
            filament_x = cx + math.cos(angle) * 22 * scale * bloom
            filament_y = cy + math.sin(angle) * 17 * scale * bloom
            pygame.draw.line(
                surface,
                (235, 232, 168),
                (cx, cy),
                (filament_x, filament_y),
                max(1, int(2 * scale)),
            )
            pygame.draw.circle(surface, (174, 76, 24), (int(filament_x), int(filament_y)), max(2, int(4 * scale)))

        pygame.draw.circle(surface, (190, 92, 130), (int(cx), int(cy)), max(3, int(7 * scale)))
        if glow > 0:
            halo = pygame.Surface((int(180 * scale), int(180 * scale)), pygame.SRCALPHA)
            radius = int(60 * scale * (0.6 + glow))
            pygame.draw.circle(halo, (*self.palette[2], int(28 * glow)), (halo.get_width() // 2, halo.get_height() // 2), radius)
            surface.blit(halo, (int(cx - halo.get_width() // 2), int(cy - halo.get_height() // 2)), special_flags=pygame.BLEND_RGBA_ADD)


class Rose:
    def __init__(self, cx, cy, scale, phase, cream=False):
        self.cx = cx
        self.cy = cy
        self.scale = scale
        self.phase = phase
        self.cream = cream

    def draw(self, surface, bloom):
        bloom = smoothstep(bloom)
        cx, cy = self.cx, self.cy
        scale = self.scale
        if bloom <= 0.02:
            return

        outer = (247, 143, 177) if not self.cream else (255, 224, 197)
        middle = (211, 77, 125) if not self.cream else (218, 156, 122)
        deep = (137, 35, 74) if not self.cream else (158, 105, 84)

        for ring in range(8, 0, -1):
            radius = 48 * scale * (ring / 8.0) * (0.38 + 0.62 * bloom)
            count = 5 + ring
            points = []
            for index in range(count * 2):
                angle = TAU * index / (count * 2) + self.phase + ring * 0.09
                r = radius * (1.0 if index % 2 == 0 else 0.68)
                points.append((cx + math.cos(angle) * r, cy + math.sin(angle) * r * 0.82))
            color = lerp_color(deep, middle if ring > 3 else outer, ring / 8.0)
            pygame.draw.polygon(surface, color, points)
        pygame.draw.circle(surface, outer, (int(cx), int(cy)), max(3, int(10 * scale * bloom)))


class Butterfly:
    def draw(self, surface, time, cx, cy):
        wing = (math.sin(time * TAU * 2.4) + 1.0) * 0.5
        color_l = lerp_color((72, 152, 230), (172, 246, 255), wing)
        color_r = lerp_color((32, 96, 190), (92, 184, 255), 1.0 - wing)
        left = [
            (cx - 3, cy),
            (cx - 32 - wing * 12, cy - 28),
            (cx - 27 - wing * 8, cy + 20),
        ]
        right = [
            (cx + 3, cy),
            (cx + 32 + wing * 12, cy - 28),
            (cx + 27 + wing * 8, cy + 20),
        ]
        pygame.draw.polygon(surface, color_l, left)
        pygame.draw.polygon(surface, color_r, right)
        pygame.draw.line(surface, (18, 52, 104), (cx, cy - 16), (cx, cy + 18), 3)
        pygame.draw.line(surface, (18, 52, 104), (cx, cy - 14), (cx - 8, cy - 24), 1)
        pygame.draw.line(surface, (18, 52, 104), (cx, cy - 14), (cx + 8, cy - 24), 1)


def draw_leaf(surface, cx, cy, angle, length, width, light=True):
    dx = math.cos(angle)
    dy = math.sin(angle)
    px = -dy
    py = dx
    tip = (cx + dx * length, cy + dy * length)
    left = (cx + px * width, cy + py * width)
    right = (cx - px * width, cy - py * width)
    color = (86, 158, 91) if light else (36, 101, 54)
    pygame.draw.polygon(surface, color, [(cx, cy), left, tip, right])
    pygame.draw.line(surface, (128, 178, 112), (cx, cy), tip, 2)


def draw_wrapping(surface, cx, cy, base_y, scale):
    top_y = int(base_y - 250 * scale)
    left = (int(cx - 310 * scale), top_y)
    right = (int(cx + 310 * scale), top_y)
    bottom_left = (int(cx - 220 * scale), int(base_y + 155 * scale))
    bottom_right = (int(cx + 220 * scale), int(base_y + 155 * scale))
    pygame.draw.polygon(surface, (224, 153, 172), [left, right, bottom_right, bottom_left])
    pygame.draw.polygon(surface, (246, 190, 205), [left, (cx, int(base_y + 70 * scale)), bottom_left])
    pygame.draw.polygon(surface, (186, 95, 120), [right, (cx, int(base_y + 70 * scale)), bottom_right])
    pygame.draw.line(surface, (255, 225, 232), left, bottom_left, 2)
    pygame.draw.line(surface, (255, 225, 232), right, bottom_right, 2)


def draw_ribbon(surface, cx, cy, scale, flutter):
    band_y = cy + 95 * scale
    pygame.draw.rect(surface, (229, 188, 180), (int(cx - 230 * scale), int(band_y), int(460 * scale), int(34 * scale)))
    offset = int(18 * math.sin(flutter) * scale)
    pygame.draw.polygon(
        surface,
        (255, 223, 208),
        [(int(cx - 8 * scale), int(band_y)),
         (int(cx - 105 * scale), int(band_y - 55 * scale + offset)),
         (int(cx - 165 * scale), int(band_y + 20 * scale)),
         (int(cx - 35 * scale), int(band_y + 28 * scale))],
    )
    pygame.draw.polygon(
        surface,
        (233, 188, 178),
        [(int(cx + 8 * scale), int(band_y)),
         (int(cx + 105 * scale), int(band_y - 55 * scale - offset)),
         (int(cx + 165 * scale), int(band_y + 20 * scale)),
         (int(cx + 35 * scale), int(band_y + 28 * scale))],
    )


def render_frame(surface, width, height, time, export=False):
    loop = time % LOOP_SECONDS
    phase = loop / LOOP_SECONDS
    cx = width * 0.50
    cy = height * 0.58
    scale = min(width / 960.0, height / 540.0)

    zoom = 1.0
    closeup_windows = ((0.18, 0.30), (0.68, 0.79))
    for start, end in closeup_windows:
        if start <= phase <= end:
            local = smoothstep((phase - start) / (end - start))
            zoom = lerp(1.0, 1.16, math.sin(local * math.pi))

    world = pygame.Surface((width, height), pygame.SRCALPHA)
    surface.fill((6, 10, 18))

    halo = pygame.Surface((width, height), pygame.SRCALPHA)
    pygame.draw.circle(halo, (72, 45, 76, 35), (int(cx), int(cy - 60 * scale)), int(280 * scale))
    surface.blit(halo, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)

    reveal = smoothstep(clamp((loop - 0.4) / 2.8))
    bloom = smoothstep(clamp((loop - 3.0) / 4.2))
    fade_out = smoothstep(clamp((loop - 10.2) / 1.8))

    random.seed(100)
    for _ in range(90):
        px = random.randrange(width)
        py = random.randrange(height)
        drift = math.sin(time * 0.8 + px * 0.03) * 5
        radius = random.choice((1, 1, 2))
        alpha = int(35 + 45 * random.random())
        pygame.draw.circle(world, (135, 205, 215, alpha), (int(px + drift), py), radius)

    for index in range(22):
        angle = TAU * index / 22.0 + 0.18
        length = (100 + (index % 5) * 24) * scale
        sx = cx + math.cos(angle) * 35 * scale
        sy = cy + 120 * scale
        draw_leaf(world, sx, sy, angle - math.pi / 2, length, 24 * scale, index % 3 != 0)

    for index in range(12):
        angle = TAU * index / 12.0
        sx = cx + math.cos(angle) * 80 * scale
        sy = cy + 30 * scale + math.sin(angle) * 28 * scale
        stem = pygame.Surface((width, height), pygame.SRCALPHA)
        pygame.draw.line(stem, (54, 111, 66), (int(cx), int(cy + 150 * scale)), (int(sx), int(sy)), max(2, int(4 * scale)))
        world.blit(stem, (0, 0))

    draw_wrapping(world, cx, cy, cy + 100 * scale, scale)

    rose_positions = [
        (-185, -48, 0.72, 0.3, False),
        (190, -54, 0.76, 1.7, True),
        (-95, 20, 0.82, 2.4, True),
        (105, 35, 0.78, 3.1, False),
        (-12, -92, 0.92, 4.2, False),
    ]
    for dx, dy, size, phase, cream in rose_positions:
        rose = Rose(cx + dx * scale, cy + dy * scale, size * scale, phase, cream)
        rose.draw(world, bloom)

    lily_positions = [
        (-250, -130, 0.80, 0.2),
        (250, -115, 0.76, 1.3),
        (0, -180, 0.94, 2.1),
        (-135, -205, 0.68, 3.2),
        (145, -210, 0.70, 4.1),
    ]
    for dx, dy, size, phase in lily_positions:
        lily = Lily(
            cx + dx * scale,
            cy + dy * scale,
            size * scale,
            phase,
            ((255, 235, 245), (247, 105, 170), (255, 180, 214)),
        )
        lily.draw(world, bloom, reveal)

    draw_ribbon(world, cx, cy + 130 * scale, scale, time * 2.0)

    if reveal > 0.25:
        butterfly = Butterfly()
        fly_phase = (loop / LOOP_SECONDS)
        bx = lerp(-80 * scale, width + 80 * scale, smoothstep(fly_phase * 1.35 - 0.25))
        by = cy - 180 * scale + math.sin(time * 2.2) * 38 * scale
        butterfly.draw(world, time * 0.25, bx, by)

    reveal_alpha = int(255 * reveal)
    world.set_alpha(reveal_alpha)

    if zoom != 1.0:
        scaled_width = int(width * zoom)
        scaled_height = int(height * zoom)
        enlarged = pygame.transform.smoothscale(world, (scaled_width, scaled_height))
        surface.blit(enlarged, (-(scaled_width - width) // 2, -(scaled_height - height) // 2))
    else:
        surface.blit(world, (0, 0))

    vignette = pygame.Surface((width, height), pygame.SRCALPHA)
    for ring in range(8):
        alpha = int(18 * (1.0 - ring / 8.0))
        inset = ring * 28
        pygame.draw.rect(vignette, (0, 0, 0, alpha), (inset, inset, width - 2 * inset, height - 2 * inset), 28)
    surface.blit(vignette, (0, 0))

    if fade_out > 0:
        surface.fill((0, 0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        surface.fill((6, 10, 18, int(220 * fade_out)), special_flags=pygame.BLEND_RGBA_ADD)


def parse_args():
    parser = argparse.ArgumentParser(description="A procedural lily and rose bouquet animation.")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="Run this many frames headless, then exit.")
    parser.add_argument("--export", type=Path, help="Export rendered PNG frames to a directory.")
    parser.add_argument("--quiet", action="store_true", help="Hide the on-screen help text.")
    return parser.parse_args()


def main():
    args = parse_args()
    headless = args.frames > 0
    if headless:
        os_env = __import__("os")
        os_env.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    pygame.init()
    pygame.display.set_caption("Lily & Rose Nocturne")
    flags = pygame.FULLSCREEN if args.fullscreen else 0
    surface = pygame.display.set_mode((args.width, args.height), flags)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 15)

    export_dir = args.export
    if export_dir:
        export_dir.mkdir(parents=True, exist_ok=True)

    start_ticks = pygame.time.get_ticks()
    frame_number = 0
    paused = False
    elapsed_offset = 0
    paused_at = 0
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
                        elapsed_offset += pygame.time.get_ticks() - paused_at
                elif event.key == pygame.K_r:
                    start_ticks = pygame.time.get_ticks()
                    elapsed_offset = 0
                    frame_number = 0
                elif event.key == pygame.K_s:
                    frame_path = Path("bouquet_frame.png")
                    pygame.image.save(surface, frame_path)
                    print(f"Saved {frame_path.resolve()}")
                elif event.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()

        if not paused:
            elapsed_ms = pygame.time.get_ticks() - start_ticks - elapsed_offset
            time = elapsed_ms / 1000.0
        else:
            elapsed_ms = paused_at - start_ticks - elapsed_offset
            time = elapsed_ms / 1000.0

        render_frame(surface, args.width, args.height, time)

        if not args.quiet:
            help_text = "SPACE pause  R restart  S save  F fullscreen  Q quit"
            label = font.render(help_text, True, (170, 188, 196))
            surface.blit(label, (18, args.height - 32))

        pygame.display.flip()

        if export_dir:
            pygame.image.save(surface, export_dir / f"frame_{frame_number:05d}.png")

        frame_number += 1
        if args.frames and frame_number >= args.frames:
            running = False

        clock.tick(args.fps)

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
