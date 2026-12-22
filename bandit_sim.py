import numpy as np


def run_ucb1(means: np.ndarray, steps: int = 1000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    k = len(means)
    counts = np.zeros(k)
    values = np.zeros(k)
    total_reward = 0.0

    for t in range(1, steps + 1):
        if t <= k:
            arm = t - 1
        else:
            ucb = values + np.sqrt(2.0 * np.log(t) / counts)
            arm = int(np.argmax(ucb))
        reward = rng.normal(means[arm], 1.0)
        counts[arm] += 1
        values[arm] += (reward - values[arm]) / counts[arm]
        total_reward += reward
    return total_reward / steps


if __name__ == "__main__":
    true_means = np.array([0.2, 0.5, 0.85, 0.4, 0.65])
    avg_r = run_ucb1(true_means)
    print(f"UCB1 average reward: {avg_r:.4f} (optimal={true_means.max():.4f})")
