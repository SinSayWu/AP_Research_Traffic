import os
import sys
import math
import random
from collections import deque, namedtuple

from sumo_tls_env import MultiAgentSumoEnv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import traci
from sumolib import checkBinary

# ==============================
#  Multi-Agent SUMO Environment
# ==============================

def select_action(policy_net, obs, eps, action_dim, device="cpu"):
    """
    Epsilon-greedy action selection for single-agent or multi-agent.
    Obs must be a 1D numpy array.
    """
    if np.random.rand() < eps:
        return np.random.randint(action_dim)

    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        q_values = policy_net(obs_t)
    return int(q_values.argmax(dim=1).item())


# ==============================
#  Multi-Agent DQN Components
# ==============================

Transition = namedtuple(
    "Transition", ("state", "action", "reward", "next_state", "done")
)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class MultiAgentDQN:
    """
    Parameter sharing:
    - 1 Q-network for all intersections
    - 1 replay buffer with experiences from all agents
    - each agent acts independently with local obs
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_size: int = 100_000,
        batch_size: int = 64,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.device = device

        self.policy_net = DQN(obs_dim, action_dim).to(device)
        self.target_net = DQN(obs_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(buffer_size)
        self.loss_fn = nn.MSELoss()

        self.update_steps = 0
        self.target_update_interval = 1000

    def select_action(self, obs: np.ndarray, eps: float) -> int:
        if random.random() < eps:
            return random.randrange(self.action_dim)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(obs_t)
        return int(torch.argmax(q_values, dim=1).item())

    def push_transition(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)

    def train_step(self):
        if len(self.replay) < self.batch_size:
            return 0.0

        transitions = self.replay.sample(self.batch_size)
        state_batch = torch.tensor(np.array(transitions.state), dtype=torch.float32, device=self.device)
        action_batch = torch.tensor(transitions.action, dtype=torch.int64, device=self.device).unsqueeze(1)
        reward_batch = torch.tensor(transitions.reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_state_batch = torch.tensor(np.array(transitions.next_state), dtype=torch.float32, device=self.device)
        done_batch = torch.tensor(transitions.done, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Q(s,a)
        q_values = self.policy_net(state_batch).gather(1, action_batch)

        # Target: r + gamma * max_a' Q_target(s', a')
        with torch.no_grad():
            next_q_values = self.target_net(next_state_batch).max(1, keepdim=True)[0]
            target_q = reward_batch + self.gamma * (1.0 - done_batch) * next_q_values

        loss = self.loss_fn(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 5.0)
        self.optimizer.step()

        self.update_steps += 1
        if self.update_steps % self.target_update_interval == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()


# ==============================
#  Training Loop
# ==============================

def train_multi_agent_dqn():
    """
    Main training function.
    Configure your SUMO config and TLS IDs here.
    """

    sumo_cfg = "multi_intersection.sumocfg"
    tls_ids = ["n1", "n2", "n3", "n4"]

    print("TLS IDS =", tls_ids)

    # Hyperparameters
    num_episodes = 500
    max_steps = 720
    step_length = 1.0
    rl_step = 5.0
    min_green = 10.0
    gamma = 0.99
    lr = 1e-3
    batch_size = 64
    buffer_size = 100_000
    eps_start = 1.0
    eps_end = 0.05
    eps_decay = 0.995
    device = "cuda" if torch.cuda.is_available() else "cpu"

    env = MultiAgentSumoEnv(
        sumo_cfg=sumo_cfg,
        tls_ids=tls_ids,
        use_gui=False,
        max_steps=max_steps,
        step_length=step_length,
        rl_step=rl_step,
        min_green=min_green,
        seed=42,
    )

    # Start SUMO first time
    first_obs = env.reset()
    obs_dim = env.local_obs_dim
    action_dim = env.action_dim

    agent = MultiAgentDQN(
        obs_dim=obs_dim,
        action_dim=action_dim,
        lr=lr,
        gamma=gamma,
        buffer_size=buffer_size,
        batch_size=batch_size,
        device=device,
    )

    eps = eps_start

    # === NEW CSV ===
    import csv
    log_f = open("training_log_multi_2.csv", "w", newline="")
    csv_writer = csv.writer(log_f)
    csv_header = [
        "episode",
        "avg_reward",
        "avg_loss",
        "avg_queue",
        "avg_wait",
    ]

    csv_header += [f"avg_queue_{tls}" for tls in tls_ids]
    csv_header += [f"avg_wait_{tls}" for tls in tls_ids]
    csv_header += ["eps"]

    csv_writer.writerow(csv_header)

    for ep in range(1, num_episodes + 1):

        obs_dict = env.reset()
        done = False
        ep_reward_dict = {tls: 0.0 for tls in tls_ids}
        ep_losses = []

        # === NEW === episode-level accumulators
        ep_queue_sum = 0.0
        ep_wait_sum = 0.0
        ep_steps = 0

        # per-intersection accumulators
        ep_queue_tls = {tls: 0.0 for tls in tls_ids}
        ep_wait_tls = {tls: 0.0 for tls in tls_ids}

        while not done:

            action_dict = {}
            for tls_id, obs in obs_dict.items():
                a = agent.select_action(obs, eps)
                action_dict[tls_id] = a

            next_obs_dict, reward_dict, done, info = env.step(action_dict)

            # === NEW === queue/wait logging per RL step
            if "avg_queue" in info and "avg_wait" in info:
                mean_queue = np.mean(list(info["avg_queue"].values()))
                mean_wait = np.mean(list(info["avg_wait"].values()))
                ep_queue_sum += mean_queue
                ep_wait_sum += mean_wait
                ep_steps += 1


                # === NEW: per-intersection accumulation ===
                for tls in tls_ids:
                    ep_queue_tls[tls] += info["avg_queue"][tls]
                    ep_wait_tls[tls]  += info["avg_wait"][tls]

            # Store transitions
            for tls_id in tls_ids:
                s = obs_dict[tls_id]
                a = action_dict[tls_id]
                r = reward_dict[tls_id]
                ns = next_obs_dict[tls_id]
                agent.push_transition(s, a, r, ns, done)

                ep_reward_dict[tls_id] += r

            loss = agent.train_step()
            if loss > 0:
                ep_losses.append(loss)

            obs_dict = next_obs_dict

        # Update eps
        eps = max(eps_end, eps * eps_decay)

        avg_loss = np.mean(ep_losses) if ep_losses else 0.0
        avg_reward = np.mean(list(ep_reward_dict.values()))

        # === NEW === finalize metrics
        avg_queue = ep_queue_sum / max(ep_steps, 1)
        avg_wait = ep_wait_sum / max(ep_steps, 1)
        # === NEW: per-intersection episode averages ===
        avg_queue_tls = {tls: ep_queue_tls[tls] / max(ep_steps, 1) for tls in tls_ids}
        avg_wait_tls  = {tls: ep_wait_tls[tls]  / max(ep_steps, 1) for tls in tls_ids}


        print(
            f"Episode {ep:4d} | eps={eps:.3f} | avg_reward={avg_reward:.2f} "
            f"| avg_loss={avg_loss:.2f} | avgQ={avg_queue:.3f} | avgW={avg_wait:.3f}"
        )

        # === NEW CSV write ===
        csv_header = [
            "episode",
            "avg_reward",
            "avg_loss",
            "avg_queue",
            "avg_wait",
        ]

        # add per-TLS queue columns
        csv_header += [f"avg_queue_{tls}" for tls in tls_ids]

        # add per-TLS wait columns
        csv_header += [f"avg_wait_{tls}" for tls in tls_ids]

        csv_header += ["eps"]

        row = [
            ep,
            avg_reward,
            avg_loss,
            avg_queue,
            avg_wait,
        ]

        for tls in tls_ids:
            row.append(avg_queue_tls[tls])
        for tls in tls_ids:
            row.append(avg_wait_tls[tls])

        row.append(eps)

        csv_writer.writerow(row)


        log_f.flush()

    log_f.close()
    env.close()

    os.makedirs("multiagent_checkpoints", exist_ok=True)
    torch.save(agent.policy_net.state_dict(), "multiagent_checkpoints/multiagent_dqn_final.pth")
    print("Training finished, model saved.")


if __name__ == "__main__":
    train_multi_agent_dqn()
