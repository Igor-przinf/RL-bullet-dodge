import argparse
import json
from pathlib import Path
from typing import Dict, List
import numpy as np

from environment import BulletDodgeEnv
from random_agent import RandomAgent


def evaluate_baseline(
    num_episodes: int = 100,
    base_seed: int = 42,
    render: bool = False,
) -> Dict[str, float]:
    render_mode = "human" if render else None
    env = BulletDodgeEnv(render_mode=render_mode)
    agent = RandomAgent(num_actions=env.action_space_n, seed=base_seed)

    episode_returns: List[float] = []
    episode_lengths: List[int] = []
    episode_dodged: List[int] = []
    success_count = 0

    try:
        for ep in range(num_episodes):
            _obs = env.reset(seed=base_seed + ep)
            done = False
            total_reward = 0.0

            while not done:
                action = agent.act(_obs)
                _obs, reward, done, info = env.step(action)
                total_reward += reward

            episode_returns.append(total_reward)
            episode_lengths.append(float(info["steps"]))
            episode_dodged.append(float(info["dodged_bullets"]))
            if info["truncated"]:
                success_count += 1
    finally:
        env.close()

    return {
        "episodes": float(num_episodes),
        "mean_return": float(np.mean(episode_returns)),
        "std_return": float(np.std(episode_returns)),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "std_episode_length": float(np.std(episode_lengths)),
        "mean_dodged_bullets": float(np.mean(episode_dodged)),
        "success_rate": float(success_count / num_episodes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ewaluacja agenta bazowego (RandomAgent).")
    parser.add_argument("--episodes", type=int, default=100, help="Liczba epizodów testowych")
    parser.add_argument("--seed", type=int, default=42, help="Ziarno losowości")
    parser.add_argument("--render", action="store_true", help="Włącz podgląd Pygame")
    parser.add_argument(
        "--output",
        type=str,
        default="results/baseline_results.json",
        help="Ścieżka do pliku wynikowego JSON",
    )
    args = parser.parse_args()

    metrics = evaluate_baseline(
        num_episodes=args.episodes,
        base_seed=args.seed,
        render=args.render,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=== Wyniki agenta bazowego (RandomAgent) ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    print(f"Zapisano do: {output_path}")


if __name__ == "__main__":
    main()

