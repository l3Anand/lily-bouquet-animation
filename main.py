import argparse
import os
import sys
from pathlib import Path

import pygame

from bouquet import BouquetRenderer, TOTAL_SECONDS


def parse_args():
    parser = argparse.ArgumentParser(description="A point-cloud lily and rose bouquet animation.")
    parser.add_argument("--width", type=int, default=540, help="preview window width")
    parser.add_argument("--height", type=int, default=960, help="preview window height")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="render a fixed frame count and exit")
    parser.add_argument("--export", type=Path, help="save full-resolution PNG frames to a directory")
    parser.add_argument("--start-at", type=float, default=0.0, help="start at a time in the 15-second sequence")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.frames > 0:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    pygame.display.set_caption("Lily Bouquet / Point Garden")
    flags = pygame.FULLSCREEN if args.fullscreen else 0
    screen = pygame.display.set_mode((args.width, args.height), flags)
    clock = pygame.time.Clock()
    renderer = BouquetRenderer()

    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)

    start_ticks = pygame.time.get_ticks()
    time_offset = args.start_at
    pause_started = 0
    pause_total = 0
    frame_number = 0
    paused = False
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
                        pause_started = pygame.time.get_ticks()
                    else:
                        pause_total += pygame.time.get_ticks() - pause_started
                elif event.key == pygame.K_r:
                    start_ticks = pygame.time.get_ticks()
                    time_offset = 0.0
                    pause_total = 0
                    frame_number = 0
                elif event.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()
                elif event.key == pygame.K_s:
                    filename = Path("bouquet_frame.png")
                    pygame.image.save(screen, filename)
                    print(f"Saved {filename.resolve()}")

        now = pause_started if paused else pygame.time.get_ticks()
        elapsed = (time_offset + (now - start_ticks - pause_total) / 1000.0) % TOTAL_SECONDS
        frame = renderer.render(elapsed)
        scaled = pygame.transform.smoothscale(frame, screen.get_size())
        screen.blit(scaled, (0, 0))
        pygame.display.flip()

        if args.export:
            pygame.image.save(frame, args.export / f"frame_{frame_number:05d}.png")
        frame_number += 1
        if args.frames and frame_number >= args.frames:
            running = False
        clock.tick(args.fps)

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
