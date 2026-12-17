from dataclasses import dataclass
import math
import random
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    import pygame
except ImportError:
    pygame = None


@dataclass
class Bullet:
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 6.0


class BulletDodgeEnv:
    """Środowisko 2D unikania pocisków zgodne z formalizacją MDP."""

    ACTION_NAMES = {
        0: "stay",
        1: "up",
        2: "down",
        3: "left",
        4: "right",
    }

    def __init__(
        self,
        width: int = 600,
        height: int = 600,
        agent_radius: float = 12.0,
        agent_speed: float = 6.0,
        bullet_radius: float = 6.0,
        bullet_speed_min: float = 2.5,
        bullet_speed_max: float = 5.5,
        spawn_prob: float = 0.25,
        max_bullets: int = 40,
        num_nearest_bullets: int = 5,
        edge_margin: float = 35.0,
        max_steps: int = 1000,
        render_mode: Optional[str] = None,
        fps: int = 60,
    ) -> None:
        if num_nearest_bullets < 1:
            raise ValueError("num_nearest_bullets musi być >= 1")

        self.width = float(width)
        self.height = float(height)
        self.agent_radius = float(agent_radius)
        self.agent_speed = float(agent_speed)
        self.bullet_radius = float(bullet_radius)
        self.bullet_speed_min = float(bullet_speed_min)
        self.bullet_speed_max = float(bullet_speed_max)
        self.spawn_prob = float(spawn_prob)
        self.max_bullets = int(max_bullets)
        self.num_nearest_bullets = int(num_nearest_bullets)
        self.edge_margin = float(edge_margin)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode
        self.fps = int(fps)

        self.action_space_n = 5
        # 2 współrzędne agenta + 4 cechy (dx, dy, vx, vy) * k najbliższych pocisków
        self.observation_dim = 2 + 4 * self.num_nearest_bullets

        self.rng = random.Random()
        self.agent_x: float = self.width / 2.0
        self.agent_y: float = self.height / 2.0
        self.bullets: List[Bullet] = []
        self.steps: int = 0
        self.dodged_bullets: int = 0

        self._screen = None
        self._clock = None

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Inicjalizuje nowy epizod i zwraca początkowy wektor stanu."""
        if seed is not None:
            self.rng = random.Random(seed)

        self.agent_x = self.width / 2.0
        self.agent_y = self.height / 2.0
        self.bullets = []
        self.steps = 0
        self.dodged_bullets = 0

        # Na start kilka pocisków, żeby epizod od razu miał dynamikę
        for _ in range(3):
            self._spawn_bullet()

        if self.render_mode == "human":
            self._init_pygame()
            self.render()

        return self._get_obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Wykonuje jeden krok symulacji dla zadanej akcji (0..4)."""
        if action not in self.ACTION_NAMES:
            raise ValueError(f"Niepoprawna akcja: {action}. Dozwolone wartości: 0..4")

        self.steps += 1
        self._apply_agent_action(action)

        if len(self.bullets) < self.max_bullets and self.rng.random() < self.spawn_prob:
            self._spawn_bullet()

        self._update_bullets()

        collision = self._check_collision()
        terminated = collision
        truncated = (not terminated) and (self.steps >= self.max_steps)
        done = terminated or truncated

        reward = self._compute_reward(collision=collision)
        obs = self._get_obs()

        info: Dict[str, Any] = {
            "steps": self.steps,
            "collision": collision,
            "dodged_bullets": self.dodged_bullets,
            "active_bullets": len(self.bullets),
            "truncated": truncated,
        }

        if self.render_mode == "human":
            self.render()

        return obs, reward, done, info

    def _apply_agent_action(self, action: int) -> None:
        dx, dy = 0.0, 0.0
        if action == 1:  # góra
            dy = -self.agent_speed
        elif action == 2:  # dół
            dy = self.agent_speed
        elif action == 3:  # lewo
            dx = -self.agent_speed
        elif action == 4:  # prawo
            dx = self.agent_speed

        min_x = self.agent_radius
        max_x = self.width - self.agent_radius
        min_y = self.agent_radius
        max_y = self.height - self.agent_radius

        self.agent_x = min(max(self.agent_x + dx, min_x), max_x)
        self.agent_y = min(max(self.agent_y + dy, min_y), max_y)

    def _spawn_bullet(self) -> None:
        """Tworzy pocisk na losowej krawędzi planszy celując w okolice planszy/agenta."""
        edge = self.rng.randint(0, 3)
        if edge == 0:  # góra
            x = self.rng.uniform(0.0, self.width)
            y = -self.bullet_radius
        elif edge == 1:  # dół
            x = self.rng.uniform(0.0, self.width)
            y = self.height + self.bullet_radius
        elif edge == 2:  # lewo
            x = -self.bullet_radius
            y = self.rng.uniform(0.0, self.height)
        else:  # prawo
            x = self.width + self.bullet_radius
            y = self.rng.uniform(0.0, self.height)

        # Celujemy w punkt w pobliżu aktualnej pozycji agenta z lekkim rozrzutem
        target_x = self.agent_x + self.rng.uniform(-120.0, 120.0)
        target_y = self.agent_y + self.rng.uniform(-120.0, 120.0)

        angle = math.atan2(target_y - y, target_x - x)
        speed = self.rng.uniform(self.bullet_speed_min, self.bullet_speed_max)

        vx = math.cos(angle) * speed
        vy = math.sin(angle) * speed
        self.bullets.append(Bullet(x=x, y=y, vx=vx, vy=vy, radius=self.bullet_radius))

    def _update_bullets(self) -> None:
        remaining: List[Bullet] = []
        margin = 60.0

        for b in self.bullets:
            b.x += b.vx
            b.y += b.vy

            out_of_bounds = (
                b.x < -margin
                or b.x > self.width + margin
                or b.y < -margin
                or b.y > self.height + margin
            )
            if out_of_bounds:
                self.dodged_bullets += 1
            else:
                remaining.append(b)

        self.bullets = remaining

    def _check_collision(self) -> bool:
        for b in self.bullets:
            dist = math.hypot(self.agent_x - b.x, self.agent_y - b.y)
            if dist <= (self.agent_radius + b.radius):
                return True
        return False

    def _is_near_edge(self) -> bool:
        return (
            self.agent_x < self.edge_margin
            or self.agent_x > (self.width - self.edge_margin)
            or self.agent_y < self.edge_margin
            or self.agent_y > (self.height - self.edge_margin)
        )

    def _compute_reward(self, collision: bool) -> float:
        if collision:
            return -100.0

        reward = 1.0
        if self._is_near_edge():
            reward -= 0.1
        return reward

    def _get_obs(self) -> np.ndarray:
        """Zwraca znormalizowany wektor stanu: [x_a, y_a, (dx_i, dy_i, vx_i, vy_i) * k]."""
        norm_ax = self.agent_x / self.width
        norm_ay = self.agent_y / self.height

        sorted_bullets = sorted(
            self.bullets,
            key=lambda b: math.hypot(b.x - self.agent_x, b.y - self.agent_y),
        )

        features: List[float] = [norm_ax, norm_ay]
        max_speed = max(self.bullet_speed_max, 1e-6)

        for i in range(self.num_nearest_bullets):
            if i < len(sorted_bullets):
                b = sorted_bullets[i]
                rel_dx = (b.x - self.agent_x) / self.width
                rel_dy = (b.y - self.agent_y) / self.height
                norm_vx = b.vx / max_speed
                norm_vy = b.vy / max_speed
                features.extend([rel_dx, rel_dy, norm_vx, norm_vy])
            else:
                # Brak pocisku w danym slocie -> neutralne wartości zero
                features.extend([0.0, 0.0, 0.0, 0.0])

        return np.array(features, dtype=np.float32)

    def _init_pygame(self) -> None:
        if pygame is None:
            raise RuntimeError("Zainstaluj pygame, aby używać render_mode='human'.")
        if self._screen is None:
            pygame.init()
            pygame.display.set_caption("RL Bullet Dodge")
            self._screen = pygame.display.set_mode((int(self.width), int(self.height)))
            self._clock = pygame.time.Clock()

    def render(self) -> None:
        if self._screen is None or pygame is None:
            return

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        self._screen.fill((20, 24, 32))

        # Strefa krawędzi (wizualne przypomnienie o karze brzegowej)
        pygame.draw.rect(
            self._screen,
            (55, 35, 40),
            pygame.Rect(
                self.edge_margin,
                self.edge_margin,
                self.width - 2 * self.edge_margin,
                self.height - 2 * self.edge_margin,
            ),
            width=1,
        )

        # Agent
        pygame.draw.circle(
            self._screen,
            (60, 200, 120),
            (int(self.agent_x), int(self.agent_y)),
            int(self.agent_radius),
        )

        # Pociski
        for b in self.bullets:
            pygame.draw.circle(
                self._screen,
                (235, 75, 75),
                (int(b.x), int(b.y)),
                int(b.radius),
            )

        pygame.display.flip()
        if self._clock is not None:
            self._clock.tick(self.fps)

    def close(self) -> None:
        if pygame is not None and self._screen is not None:
            pygame.quit()
            self._screen = None
            self._clock = None

