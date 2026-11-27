"""Keyboard and mouse input handler for simulation controls and layer toggles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass
class VisualizationOptions:
    show_path: bool = True
    show_sensors: bool = True
    show_trails: bool = True
    show_grid: bool = True
    show_targets: bool = True


@dataclass
class InputCommand:
    quit_requested: bool = False
    toggle_pause: bool = False
    reset_requested: bool = False
    step_once: bool = False
    speed_multiplier: Optional[float] = None
    speed_delta: int = 0
    cycle_scenario: bool = False
    toggles: Dict[str, bool] = field(default_factory=dict)


class Input:
    """Processes Pygame keyboard and mouse events into structured simulation commands."""

    SPEED_PRESETS: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)

    def __init__(self) -> None:
        self.quit = False
        self.button_rects: Dict[str, Tuple[int, int, int, int]] = {}

    def register_buttons(self, rects: Dict[str, Tuple[int, int, int, int]]) -> None:
        """Register clickable UI button bounding boxes (x, y, w, h) from Graphics."""
        self.button_rects = rects

    def poll(self) -> InputCommand:
        """Poll all queued Pygame events and return an InputCommand."""
        import pygame

        cmd = InputCommand()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit = True
                cmd.quit_requested = True

            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    self.quit = True
                    cmd.quit_requested = True
                elif event.key == pygame.K_SPACE:
                    cmd.toggle_pause = True
                elif event.key == pygame.K_r:
                    cmd.reset_requested = True
                elif event.key == pygame.K_s:
                    cmd.step_once = True
                elif event.key == pygame.K_m:
                    cmd.cycle_scenario = True
                elif event.key == pygame.K_1:
                    cmd.speed_multiplier = 0.5
                elif event.key == pygame.K_2:
                    cmd.speed_multiplier = 1.0
                elif event.key == pygame.K_3:
                    cmd.speed_multiplier = 2.0
                elif event.key == pygame.K_4:
                    cmd.speed_multiplier = 4.0
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    cmd.speed_delta = 1
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    cmd.speed_delta = -1
                elif event.key == pygame.K_p:
                    cmd.toggles["show_path"] = True
                elif event.key == pygame.K_v:
                    cmd.toggles["show_sensors"] = True
                elif event.key == pygame.K_t:
                    cmd.toggles["show_trails"] = True
                elif event.key == pygame.K_g:
                    cmd.toggles["show_grid"] = True

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                self._handle_click(mx, my, cmd)

        return cmd

    def _handle_click(self, mx: int, my: int, cmd: InputCommand) -> None:
        for name, (bx, by, bw, bh) in self.button_rects.items():
            if bx <= mx <= bx + bw and by <= my <= by + bh:
                if name == "play_pause":
                    cmd.toggle_pause = True
                elif name == "reset":
                    cmd.reset_requested = True
                elif name == "step":
                    cmd.step_once = True
                elif name == "scenario":
                    cmd.cycle_scenario = True
                elif name.startswith("speed_"):
                    try:
                        cmd.speed_multiplier = float(name.split("_", 1)[1])
                    except ValueError:
                        pass
                elif name.startswith("toggle_"):
                    key = name.split("_", 1)[1]
                    cmd.toggles[key] = True
                break

    def update(self) -> InputCommand:
        """Backward-compatible alias for poll()."""
        return self.poll()
