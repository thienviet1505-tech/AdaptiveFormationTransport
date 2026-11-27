"""Real-time 2D Pygame renderer for the 3-AMR cooperative payload simulation."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from component.processor import ControlOutput, FormationState
from core.amr import AMR
from core.config import Vec2
from core.input import VisualizationOptions
from core.map import EnvironmentMap
from core.payload import Payload


class Graphics:
    """Renders the 2D arena, AMRs, rigid rectangular payload, paths, sensors, and HUD."""

    # Clean engineering light palette
    BG_COLOR = (248, 250, 252)
    ARENA_BG = (255, 255, 255)
    PANEL_BG = (255, 255, 255)
    BORDER_COLOR = (226, 232, 240)
    GRID_MINOR = (241, 245, 249)
    GRID_MAJOR = (226, 232, 240)
    WALL_FILL = (51, 65, 85)
    OBSTACLE_FILL = (100, 116, 139)
    OBSTACLE_EDGE = (51, 65, 85)
    NARROW_TINT = (254, 243, 199)
    NARROW_BORDER = (217, 119, 6)
    START_COLOR = (5, 150, 105)
    GOAL_COLOR = (2, 132, 199)
    PATH_COLOR = (14, 165, 233)
    PAYLOAD_FILL = (254, 240, 138)
    PAYLOAD_EDGE = (180, 83, 9)
    LINK_COLOR = (71, 85, 105)
    TEXT_PRIMARY = (15, 23, 42)
    TEXT_MUTED = (100, 116, 139)

    def __init__(self, screen_size: Tuple[int, int] = (1360, 760)) -> None:
        import pygame

        self.pygame = pygame
        pygame.init()
        pygame.display.set_caption("Project 05 — Multi-AMR Adaptive Formation Control")
        self.screen_width, self.screen_height = screen_size
        self.screen = pygame.display.set_mode(
            (self.screen_width, self.screen_height),
            pygame.RESIZABLE,
        )
        self.font_title = pygame.font.SysFont("dejavusans", 18, bold=True)
        self.font_heading = pygame.font.SysFont("dejavusans", 14, bold=True)
        self.font_body = pygame.font.SysFont("dejavusans", 13)
        self.font_mono = pygame.font.SysFont("dejavusansmono", 12)
        self.font_small = pygame.font.SysFont("dejavusans", 11)

        self.panel_width = 360
        self.margin = 18
        self._scale = 36.0
        self._origin_x = 20.0
        self._origin_y = 20.0
        self._arena_px_h = 600.0
        self.button_rects: Dict[str, Tuple[int, int, int, int]] = {}

    def _compute_viewport(self, env_map: EnvironmentMap) -> None:
        self.screen_width, self.screen_height = self.screen.get_size()
        avail_w = max(320, self.screen_width - self.panel_width - self.margin * 3)
        avail_h = max(240, self.screen_height - self.margin * 2)

        scale_x = avail_w / env_map.world_width
        scale_y = avail_h / env_map.world_height
        self._scale = min(scale_x, scale_y)

        arena_w = env_map.world_width * self._scale
        arena_h = env_map.world_height * self._scale
        self._arena_px_h = arena_h
        self._origin_x = self.margin + (avail_w - arena_w) * 0.5
        self._origin_y = self.margin + (avail_h - arena_h) * 0.5

    def world_to_screen(self, pt: Vec2) -> Tuple[int, int]:
        sx = self._origin_x + pt[0] * self._scale
        sy = self._origin_y + self._arena_px_h - pt[1] * self._scale
        return (int(round(sx)), int(round(sy)))

    def rect_to_screen(self, rect: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        x, y, w, h = rect
        left, bottom = self.world_to_screen((x, y))
        right, top = self.world_to_screen((x + w, y + h))
        return (left, top, max(1, right - left), max(1, bottom - top))

    def draw_dashed_line(
        self,
        color: Tuple[int, int, int],
        p1: Tuple[int, int],
        p2: Tuple[int, int],
        dash_len: int = 8,
        gap_len: int = 6,
        width: int = 2,
    ) -> None:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            return
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash_len)
            s_pt = (int(p1[0] + ux * pos), int(p1[1] + uy * pos))
            e_pt = (int(p1[0] + ux * end), int(p1[1] + uy * end))
            self.pygame.draw.line(self.screen, color, s_pt, e_pt, width)
            pos += dash_len + gap_len

    def render(
        self,
        env_map: EnvironmentMap,
        robots: Sequence[AMR],
        payload: Payload,
        path: Sequence[Vec2],
        control: Optional[ControlOutput],
        metrics: Dict[str, object],
        options: VisualizationOptions,
        paused: bool,
        speed: float,
    ) -> Dict[str, Tuple[int, int, int, int]]:
        """Render one full simulation frame and return clickable HUD button bounds."""
        pg = self.pygame
        self._compute_viewport(env_map)
        self.screen.fill(self.BG_COLOR)

        # Arena backdrop
        arena_rect = pg.Rect(
            int(self._origin_x),
            int(self._origin_y),
            int(env_map.world_width * self._scale),
            int(env_map.world_height * self._scale),
        )
        pg.draw.rect(self.screen, self.ARENA_BG, arena_rect)
        pg.draw.rect(self.screen, self.BORDER_COLOR, arena_rect, 2)

        # 1. Metric grid
        if options.show_grid:
            self._draw_grid(env_map)

        # 2. Narrow passage zones
        self._draw_narrow_zones(env_map)

        # 3. Start & Goal bays
        self._draw_bays(env_map)

        # 4. Walls and static obstacles
        self._draw_obstacles(env_map)

        # 5. Shared A* planned reference path
        if options.show_path and len(path) >= 2:
            self._draw_path(path)

        # 6. Sensor rays and corridor scan indicators
        if options.show_sensors:
            self._draw_sensors(robots, control)

        # 7. Robot and payload trails
        if options.show_trails:
            self._draw_trails(robots, payload)

        # 8. Virtual Leader frame & formation target slots
        if control is not None and options.show_targets:
            self._draw_virtual_leader(control)

        # 9. Articulated links + rigid rectangular payload + 3 AMR robots
        self._draw_links(robots, payload)
        self._draw_payload(payload)
        for robot in robots:
            self._draw_amr(robot)

        # 10. Right-hand telemetry & control sidebar
        self.button_rects = self._draw_sidebar(env_map, robots, control, metrics, options, paused, speed)

        pg.display.flip()
        return self.button_rects

    def _draw_grid(self, env_map: EnvironmentMap) -> None:
        pg = self.pygame
        max_x = int(env_map.world_width)
        max_y = int(env_map.world_height)
        for x in range(1, max_x):
            color = self.GRID_MAJOR if x % 2 == 0 else self.GRID_MINOR
            pg.draw.line(
                self.screen,
                color,
                self.world_to_screen((float(x), 0.0)),
                self.world_to_screen((float(x), env_map.world_height)),
                1,
            )
        for y in range(1, max_y):
            color = self.GRID_MAJOR if y % 2 == 0 else self.GRID_MINOR
            pg.draw.line(
                self.screen,
                color,
                self.world_to_screen((0.0, float(y))),
                self.world_to_screen((env_map.world_width, float(y))),
                1,
            )

    def _draw_narrow_zones(self, env_map: EnvironmentMap) -> None:
        pg = self.pygame
        for nz in env_map.narrow_zones:
            r = self.rect_to_screen(nz)
            pg.draw.rect(self.screen, self.NARROW_TINT, r)
            pg.draw.rect(self.screen, self.NARROW_BORDER, r, 1)
            label = self.font_small.render(f"Narrow Passage ({nz[3]:.2f} m)", True, (180, 83, 9))
            self.screen.blit(label, (r[0] + 6, r[1] + 4))

    def _draw_bays(self, env_map: EnvironmentMap) -> None:
        pg = self.pygame
        sx, sy = self.world_to_screen((env_map.start[0], env_map.start[1]))
        gx, gy = self.world_to_screen(env_map.goal)

        pg.draw.circle(self.screen, (209, 250, 229), (sx, sy), int(0.85 * self._scale))
        pg.draw.circle(self.screen, self.START_COLOR, (sx, sy), int(0.85 * self._scale), 2)
        s_txt = self.font_small.render("START", True, self.START_COLOR)
        self.screen.blit(s_txt, (sx - s_txt.get_width() // 2, sy + int(0.95 * self._scale)))

        pg.draw.circle(self.screen, (224, 242, 254), (gx, gy), int(0.90 * self._scale))
        pg.draw.circle(self.screen, self.GOAL_COLOR, (gx, gy), int(0.90 * self._scale), 2)
        g_txt = self.font_small.render("GOAL", True, self.GOAL_COLOR)
        self.screen.blit(g_txt, (gx - g_txt.get_width() // 2, gy + int(0.98 * self._scale)))

    def _draw_obstacles(self, env_map: EnvironmentMap) -> None:
        pg = self.pygame
        for wall in env_map.walls:
            pg.draw.rect(self.screen, self.WALL_FILL, self.rect_to_screen(wall))
        for obs in env_map.obstacles:
            rect = self.rect_to_screen(obs)
            pg.draw.rect(self.screen, self.OBSTACLE_FILL, rect)
            pg.draw.rect(self.screen, self.OBSTACLE_EDGE, rect, 2)

    def _draw_path(self, path: Sequence[Vec2]) -> None:
        pg = self.pygame
        pts = [self.world_to_screen(p) for p in path]
        if len(pts) >= 2:
            pg.draw.lines(self.screen, self.PATH_COLOR, False, pts, 2)
        for i in range(0, len(pts), 6):
            pg.draw.circle(self.screen, (2, 132, 199), pts[i], 3)

    def _draw_sensors(self, robots: Sequence[AMR], control: Optional[ControlOutput]) -> None:
        pg = self.pygame
        for robot in robots:
            origin = self.world_to_screen(robot.position)
            for ray in robot.last_sensor.rays:
                hit = self.world_to_screen(ray.hit_point)
                col = (245, 158, 11) if ray.distance < 1.1 else (203, 213, 225)
                pg.draw.line(self.screen, col, origin, hit, 1)
                if ray.hit_obstacle and ray.distance < 1.8:
                    pg.draw.circle(self.screen, (217, 119, 6), hit, 2)

        if control is not None:
            for pt, left_pt, right_pt in control.corridor_scan.scan_points:
                p_l = self.world_to_screen(left_pt)
                p_r = self.world_to_screen(right_pt)
                col = (217, 119, 6) if control.corridor_scan.narrow_ahead else (14, 165, 233)
                self.draw_dashed_line(col, p_l, p_r, dash_len=4, gap_len=4, width=1)

    def _draw_trails(self, robots: Sequence[AMR], payload: Payload) -> None:
        pg = self.pygame
        if len(payload.trail) >= 2:
            pts = [self.world_to_screen(p) for p in payload.trail]
            pg.draw.lines(self.screen, (217, 119, 6), False, pts, 1)
        for robot in robots:
            if len(robot.path_points) >= 2:
                pts = [self.world_to_screen(p) for p in robot.path_points]
                pg.draw.lines(self.screen, robot.color, False, pts, 1)

    def _draw_virtual_leader(self, control: ControlOutput) -> None:
        pg = self.pygame
        lx, ly = self.world_to_screen(control.leader_pos)
        pg.draw.circle(self.screen, (15, 23, 42), (lx, ly), 5, 1)
        pg.draw.line(self.screen, (15, 23, 42), (lx - 8, ly), (lx + 8, ly), 1)
        pg.draw.line(self.screen, (15, 23, 42), (lx, ly - 8), (lx, ly + 8), 1)
        for tgt in control.target_positions:
            tx, ty = self.world_to_screen(tgt)
            pg.draw.circle(self.screen, (148, 163, 184), (tx, ty), 5, 1)

    def _draw_links(self, robots: Sequence[AMR], payload: Payload) -> None:
        pg = self.pygame
        attachments = payload.get_attachment_points_world()
        for robot, att in zip(robots, attachments):
            p_r = self.world_to_screen(robot.position)
            p_a = self.world_to_screen(att)
            pg.draw.line(self.screen, self.LINK_COLOR, p_r, p_a, 3)
            pg.draw.circle(self.screen, self.PAYLOAD_EDGE, p_a, 4)

    def _draw_payload(self, payload: Payload) -> None:
        pg = self.pygame
        corners = [self.world_to_screen(c) for c in payload.get_corners()]
        pg.draw.polygon(self.screen, self.PAYLOAD_FILL, corners)
        pg.draw.polygon(self.screen, self.PAYLOAD_EDGE, corners, 2)

        center = self.world_to_screen(payload.position)
        nose = self.world_to_screen((
            payload.x + math.cos(payload.heading) * (payload.length * 0.34),
            payload.y + math.sin(payload.heading) * (payload.length * 0.34),
        ))
        pg.draw.line(self.screen, self.PAYLOAD_EDGE, center, nose, 2)
        lbl = self.font_small.render("PAYLOAD", True, (120, 53, 15))
        self.screen.blit(lbl, (center[0] - lbl.get_width() // 2, center[1] - lbl.get_height() // 2))

    def _draw_amr(self, robot: AMR) -> None:
        pg = self.pygame
        corners = [self.world_to_screen(c) for c in robot.get_corners()]
        pg.draw.polygon(self.screen, robot.color, corners)
        pg.draw.polygon(self.screen, (15, 23, 42), corners, 2)

        center = self.world_to_screen(robot.position)
        front = self.world_to_screen((
            robot.x + math.cos(robot.heading) * (robot.length * 0.55),
            robot.y + math.sin(robot.heading) * (robot.length * 0.55),
        ))
        pg.draw.line(self.screen, (255, 255, 255), center, front, 2)
        pg.draw.circle(self.screen, (255, 255, 255), center, 3)

        lbl = self.font_small.render(robot.robot_id, True, self.TEXT_PRIMARY)
        self.screen.blit(lbl, (center[0] - lbl.get_width() // 2, center[1] - 22))

    def _draw_sidebar(
        self,
        env_map: EnvironmentMap,
        robots: Sequence[AMR],
        control: Optional[ControlOutput],
        metrics: Dict[str, object],
        options: VisualizationOptions,
        paused: bool,
        speed: float,
    ) -> Dict[str, Tuple[int, int, int, int]]:
        pg = self.pygame
        buttons: Dict[str, Tuple[int, int, int, int]] = {}
        px = self.screen_width - self.panel_width - self.margin
        py = self.margin
        pw = self.panel_width
        ph = self.screen_height - self.margin * 2

        panel_rect = pg.Rect(px, py, pw, ph)
        pg.draw.rect(self.screen, self.PANEL_BG, panel_rect, border_radius=8)
        pg.draw.rect(self.screen, self.BORDER_COLOR, panel_rect, 1, border_radius=8)

        x = px + 16
        y = py + 16

        # Header
        title = self.font_title.render("AMR Formation Control", True, self.TEXT_PRIMARY)
        self.screen.blit(title, (x, y))
        y += 24
        sub = self.font_small.render(f"Map: {env_map.scenario.name}", True, self.TEXT_MUTED)
        self.screen.blit(sub, (x, y))
        y += 22

        # FSM Status Section
        state_val = control.fsm_state if control else FormationState.WIDE_FORMATION
        state_label = state_val.value.replace("_", " ").title()
        alpha = control.formation_alpha if control else 0.0

        pg.draw.line(self.screen, self.BORDER_COLOR, (x, y), (px + pw - 16, y), 1)
        y += 10
        self.screen.blit(self.font_heading.render("Formation State (FSM)", True, self.TEXT_PRIMARY), (x, y))
        y += 20
        state_color = (5, 150, 105) if state_val == FormationState.GOAL_REACHED else (
            (217, 119, 6) if state_val != FormationState.WIDE_FORMATION else (2, 132, 199)
        )
        self.screen.blit(self.font_body.render(state_label, True, state_color), (x, y))
        y += 22

        # Formation blend bar
        bar_w = pw - 32
        pg.draw.rect(self.screen, (226, 232, 240), (x, y, bar_w, 8), border_radius=4)
        fill_w = int(bar_w * max(0.0, min(1.0, alpha)))
        if fill_w > 0:
            pg.draw.rect(self.screen, (217, 119, 6), (x, y, fill_w, 8), border_radius=4)
        y += 12
        self.screen.blit(self.font_small.render(f"Wide (0%)  ->  Narrow ({int(alpha * 100)}%)", True, self.TEXT_MUTED), (x, y))
        y += 22

        # Controls
        pg.draw.line(self.screen, self.BORDER_COLOR, (x, y), (px + pw - 16, y), 1)
        y += 10
        self.screen.blit(self.font_heading.render("Simulation Controls", True, self.TEXT_PRIMARY), (x, y))
        y += 22

        btn_h = 30
        b1 = (x, y, 102, btn_h)
        b2 = (x + 110, y, 102, btn_h)
        b3 = (x + 220, y, 106, btn_h)
        buttons["play_pause"] = b1
        buttons["reset"] = b2
        buttons["scenario"] = b3
        self._draw_button(b1, "Resume" if paused else "Pause", primary=True)
        self._draw_button(b2, "Reset")
        self._draw_button(b3, "Switch Map")
        y += btn_h + 10

        # Speed buttons
        speeds = (0.5, 1.0, 2.0, 4.0)
        sw = 76
        for idx, sp in enumerate(speeds):
            rect = (x + idx * (sw + 7), y, sw, 26)
            buttons[f"speed_{sp}"] = rect
            self._draw_button(rect, f"{sp:g}x", active=(abs(speed - sp) < 1e-3))
        y += 34

        # Layer toggles
        toggles = [
            ("show_path", "Path", options.show_path),
            ("show_sensors", "Sensors", options.show_sensors),
            ("show_trails", "Trails", options.show_trails),
            ("show_grid", "Grid", options.show_grid),
        ]
        for idx, (key, lbl, active) in enumerate(toggles):
            rect = (x + idx * (sw + 7), y, sw, 24)
            buttons[f"toggle_{key}"] = rect
            self._draw_button(rect, lbl, active=active)
        y += 36

        # Metrics Table
        pg.draw.line(self.screen, self.BORDER_COLOR, (x, y), (px + pw - 16, y), 1)
        y += 10
        self.screen.blit(self.font_heading.render("Performance Metrics", True, self.TEXT_PRIMARY), (x, y))
        y += 22

        rows = [
            ("Mission Time", f"{float(metrics.get('sim_time', 0.0)):.2f} s"),
            ("Path Progress", f"{float(metrics.get('path_progress', 0.0)) * 100.0:.1f} %"),
            ("Formation Error", f"{float(metrics.get('formation_error', 0.0)):.3f} m"),
            ("Mean Error (RMS)", f"{float(metrics.get('rms_formation_error', 0.0)):.3f} m"),
            ("Min Obs Clearance", f"{float(metrics.get('min_obstacle_clearance', 0.0)):.2f} m"),
            ("Min Robot Spacing", f"{float(metrics.get('min_robot_spacing', 0.0)):.2f} m"),
            ("Corridor Ahead", f"{float(metrics.get('corridor_width_ahead', 0.0)):.2f} m"),
            ("Collisions", f"{int(metrics.get('collisions', 0))}"),
            ("Transitions", f"{int(metrics.get('transitions', 0))}"),
        ]
        for label_txt, val_txt in rows:
            self.screen.blit(self.font_body.render(label_txt, True, self.TEXT_MUTED), (x, y))
            val_surf = self.font_mono.render(val_txt, True, self.TEXT_PRIMARY)
            self.screen.blit(val_surf, (px + pw - 16 - val_surf.get_width(), y + 1))
            y += 20

        # Robot Telemetry
        y += 8
        pg.draw.line(self.screen, self.BORDER_COLOR, (x, y), (px + pw - 16, y), 1)
        y += 10
        self.screen.blit(self.font_heading.render("AMR Fleet Telemetry", True, self.TEXT_PRIMARY), (x, y))
        y += 22
        for r in robots:
            txt = f"{r.robot_id}  v={r.linear_velocity:+.2f}  w={r.angular_velocity:+.2f}  e={r.tracking_error:.2f}m"
            self.screen.blit(self.font_mono.render(txt, True, self.TEXT_PRIMARY), (x, y))
            y += 19

        # Shortcuts footer
        y = py + ph - 44
        self.screen.blit(
            self.font_small.render("Keys: Space Pause | R Reset | S Step | M Map", True, self.TEXT_MUTED),
            (x, y),
        )
        self.screen.blit(
            self.font_small.render("1-4 Speed | P Path | V Sensors | T Trails | G Grid", True, self.TEXT_MUTED),
            (x, y + 16),
        )
        return buttons

    def _draw_button(
        self,
        rect: Tuple[int, int, int, int],
        label: str,
        primary: bool = False,
        active: bool = False,
    ) -> None:
        pg = self.pygame
        if primary:
            bg = (2, 132, 199)
            fg = (255, 255, 255)
            border = (2, 132, 199)
        elif active:
            bg = (224, 242, 254)
            fg = (3, 105, 161)
            border = (14, 165, 233)
        else:
            bg = (248, 250, 252)
            fg = (51, 65, 85)
            border = (203, 213, 225)
        pg.draw.rect(self.screen, bg, rect, border_radius=6)
        pg.draw.rect(self.screen, border, rect, 1, border_radius=6)
        txt = self.font_small.render(label, True, fg)
        tx = rect[0] + (rect[2] - txt.get_width()) // 2
        ty = rect[1] + (rect[3] - txt.get_height()) // 2
        self.screen.blit(txt, (tx, ty))
