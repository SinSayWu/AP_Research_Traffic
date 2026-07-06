import torch
import numpy as np

from sumo_tls_env import MultiAgentSumoEnv


# This must match the architecture that produced checkpoints/dqn_ep500.pth
# (inferred from the state_dict error: [128, 13] etc.)
class DQN(torch.nn.Module):
    def __init__(self, input_dim: int, action_dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Single-intersection model expects 13-dim input (queues + one-hot phase)
CHECKPOINT_INPUT_DIM = 13
ACTION_DIM = 2


def load_single_tls_policy(model_path: str, device: str = "cpu") -> DQN:
    """
    Load the DQN that was trained on the simple_intersection (single TLS).
    """
    policy = DQN(CHECKPOINT_INPUT_DIM, ACTION_DIM).to(device)
    state_dict = torch.load(model_path, map_location=device)
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy


def pad_obs_to_checkpoint_dim(obs: np.ndarray) -> np.ndarray:
    """
    MultiAgentSumoEnv gives local obs of length env.local_obs_dim (currently 8).
    The checkpoint DQN expects length 13.

    So:
    - if obs is shorter, pad with zeros at the end,
    - if somehow longer, truncate.
    """
    n = obs.shape[0]
    if n == CHECKPOINT_INPUT_DIM:
        return obs
    if n < CHECKPOINT_INPUT_DIM:
        return np.pad(obs, (0, CHECKPOINT_INPUT_DIM - n), mode="constant")
    return obs[:CHECKPOINT_INPUT_DIM]


def select_greedy_action(policy: DQN, obs_np: np.ndarray, device: str = "cpu") -> int:
    """
    Greedy (eps=0) action selection for evaluation.
    """
    obs_13 = pad_obs_to_checkpoint_dim(obs_np)
    obs_tensor = torch.from_numpy(obs_13).float().unsqueeze(0).to(device)

    with torch.no_grad():
        q_values = policy(obs_tensor)
        action = int(torch.argmax(q_values, dim=1).item())
    return action  # 0 = keep, 1 = switch


def run_visual(
    model_path: str,
    sumo_cfg: str = "multi_intersection.sumocfg",
):
    device = "cpu"

    # 4 intersections in your multi_intersection.net.xml
    tls_ids = ["n1", "n2", "n3", "n4"]

    env = MultiAgentSumoEnv(
        sumo_cfg=sumo_cfg,
        tls_ids=tls_ids,
        use_gui=True,
        max_steps=720,
        step_length=1.0,
        rl_step=5.0,
        min_green=10.0,
        seed=42,
    )

    # Load the *single* trained policy once
    base_policy = load_single_tls_policy(model_path, device=device)

    # Create 4 independent copies (same weights) – one per TLS
    policies = {}
    for tls in tls_ids:
        net = DQN(CHECKPOINT_INPUT_DIM, ACTION_DIM).to(device)
        net.load_state_dict(base_policy.state_dict())
        net.eval()
        policies[tls] = net

    # Reset multi-agent env
    obs_dict = env.reset()  # Dict[tls_id, np.ndarray]

    rl_step_count = 0
    done = False

    # For logging, track per-TLS averages using the info dict from the env
    sum_avg_queue = {tls: 0.0 for tls in tls_ids}
    sum_avg_wait = {tls: 0.0 for tls in tls_ids}

    while not done:
        actions = {}

        # One DQN per TLS, all using the same weights, but acting on local obs
        for tls in tls_ids:
            local_obs = obs_dict[tls]
            act = select_greedy_action(policies[tls], local_obs, device=device)
            actions[tls] = act

        next_obs_dict, rewards, done, info = env.step(actions)
        obs_dict = next_obs_dict
        rl_step_count += 1

        # Per-TLS metrics (from MultiAgentSumoEnv.step)
        avg_queue = info.get("avg_queue", {})
        avg_wait = info.get("avg_wait", {})

        for tls in tls_ids:
            sum_avg_queue[tls] += avg_queue.get(tls, 0.0)
            sum_avg_wait[tls] += avg_wait.get(tls, 0.0)

        # Optional hard cutoff based on RL steps just like the single-TLS script
        if rl_step_count * env.rl_step >= env.max_steps:
            break

    env.close()

    # Compute episode averages
    print("\nMulti-intersection DQN results (per-intersection):")
    print("  RL steps =", rl_step_count)
    for tls in tls_ids:
        if rl_step_count > 0:
            avg_q_tls = sum_avg_queue[tls] / rl_step_count
            avg_w_tls = sum_avg_wait[tls] / rl_step_count
        else:
            avg_q_tls = 0.0
            avg_w_tls = 0.0

        print(f"  {tls}: avg_queue = {avg_q_tls:.3f}, avg_wait = {avg_w_tls:.3f}")


if __name__ == "__main__":
    # Same checkpoint you used for the single intersection
    run_visual("checkpoints/dqn_ep500.pth")
