import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dqn_agent import DQNAgent
from environment import BulletDodgeEnv


def evaluate_agent(agent: DQNAgent, episodes: int = 50, base_seed: int = 1000) -> Dict[str, float]:
    env = BulletDodgeEnv()
    returns: List[float] = []
    lengths: List[float] = []
    dodged: List[float] = []
    successes = 0

    try:
        for ep in range(episodes):
            obs = env.reset(seed=base_seed + ep)
            done = False
            ep_return = 0.0
            info = {"steps": 0, "dodged_bullets": 0, "truncated": False}

            while not done:
                action = agent.act(obs, greedy=True)
                obs, reward, done, info = env.step(action)
                ep_return += reward

            returns.append(ep_return)
            lengths.append(float(info["steps"]))
            dodged.append(float(info["dodged_bullets"]))
            if info["truncated"]:
                successes += 1
    finally:
        env.close()

    return {
        "eval_episodes": float(episodes),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_episode_length": float(np.mean(lengths)),
        "mean_dodged_bullets": float(np.mean(dodged)),
        "success_rate": float(successes / episodes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Trening agenta DQN w BulletDodgeEnv.")
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    env = BulletDodgeEnv()
    agent = DQNAgent(
        state_dim=env.observation_dim,
        action_dim=env.action_space_n,
        lr=args.lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    episode_returns: List[float] = []
    episode_lengths: List[int] = []
    episode_losses: List[float] = []

    try:
        for ep in range(1, args.episodes + 1):
            obs = env.reset(seed=args.seed + ep)
            done = False
            total_reward = 0.0
            losses: List[float] = []
            info = {"steps": 0}

            while not done:
                action = agent.act(obs, greedy=False)
                next_obs, reward, done, info = env.step(action)
                agent.remember(obs, action, reward, next_obs, done)
                loss = agent.update()
                if loss is not None:
                    losses.append(loss)
                obs = next_obs
                total_reward += reward

            episode_returns.append(total_reward)
            episode_lengths.append(int(info["steps"]))
            mean_loss = float(np.mean(losses)) if losses else 0.0
            episode_losses.append(mean_loss)

            if ep % 50 == 0 or ep == 1:
                recent_ret = float(np.mean(episode_returns[-50:]))
                recent_len = float(np.mean(episode_lengths[-50:]))
                print(
                    f"Ep {ep:4d}/{args.episodes} | "
                    f"avg_return(50)={recent_ret:7.2f} | "
                    f"avg_len(50)={recent_len:6.1f} | "
                    f"eps={agent.epsilon:.3f} | "
                    f"loss={mean_loss:.4f}"
                )
    finally:
        env.close()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = results_dir / "dqn_policy.pt"
    agent.save(str(model_path))

    eval_metrics = evaluate_agent(agent, episodes=50, base_seed=1000)
    summary = {
        "train_episodes": args.episodes,
        "seed": args.seed,
        "lr": args.lr,
        "gamma": args.gamma,
        "batch_size": args.batch_size,
        "device": str(agent.device),
        "evaluation": eval_metrics,
        "history": {
            "returns": episode_returns,
            "lengths": episode_lengths,
            "losses": episode_losses,
        },
    }

    json_path = results_dir / "dqn_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Wykres procesu uczenia
    window = min(20, len(episode_returns))
    rolling_returns = np.convolve(
        episode_returns, np.ones(window) / window, mode="valid"
    )

    plt.figure(figsize=(8, 4.5))
    plt.plot(episode_returns, alpha=0.35, label="Zwrot epizodu")
    if len(rolling_returns) > 0:
        plt.plot(
            range(window, len(episode_returns) + 1),
            rolling_returns,
            linewidth=2,
            label=f"Średnia krocząca ({window} ep.)",
        )
    plt.xlabel("Epizod")
    plt.ylabel("Suma nagród")
    plt.title("Proces uczenia DQN — Bullet Dodge")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = results_dir / "dqn_learning_curve.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print("=== Ewaluacja DQN (greedy, 50 epizodów) ===")
    for k, v in eval_metrics.items():
        print(f"{k}: {v:.4f}")
    print(f"Zapisano model: {model_path}, wyniki: {json_path}, wykres: {plot_path}")


if __name__ == "__main__":
    main()
