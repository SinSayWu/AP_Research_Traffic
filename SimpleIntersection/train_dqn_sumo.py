import os
import csv
import argparse
from collections import deque, namedtuple
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sumo_tls_env import SumoTLSEnv

Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))

# ----------------------------------------------------------------------
# Replay Buffer
# ----------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer: List[Transition] = []
        self.position = 0

    def push(self, *args):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = Transition(*args)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> Transition:
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)


# ----------------------------------------------------------------------
# Q-Network
# ----------------------------------------------------------------------
class DQN(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------
# Utils
# ----------------------------------------------------------------------
def epsilon_by_episode(ep, start, end, decay_ep):
    if ep >= decay_ep:
        return end
    t = ep / decay_ep
    return start + t * (end - start)


def select_action(state, policy_net, epsilon, device, n_actions):
    if np.random.rand() < epsilon:
        return np.random.randint(n_actions)
    with torch.no_grad():
        s = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        q = policy_net(s)
        return int(q.argmax(dim=1).item())


def compute_td_loss(batch, policy_net, target_net, optimizer, device, gamma):
    state_batch = torch.tensor(np.array(batch.state), dtype=torch.float32, device=device)
    action_batch = torch.tensor(batch.action, dtype=torch.int64, device=device).unsqueeze(1)
    reward_batch = torch.tensor(batch.reward, dtype=torch.float32, device=device).unsqueeze(1)
    next_state_batch = torch.tensor(np.array(batch.next_state), dtype=torch.float32, device=device)
    done_batch = torch.tensor(batch.done, dtype=torch.float32, device=device).unsqueeze(1)

    q_values = policy_net(state_batch).gather(1, action_batch)

    with torch.no_grad():
        next_actions = policy_net(next_state_batch).argmax(dim=1, keepdim=True)
        next_q_target = target_net(next_state_batch)
        next_q = next_q_target.gather(1, next_actions)
        target = reward_batch + gamma * (1 - done_batch) * next_q

    loss = nn.functional.mse_loss(q_values, target)

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
    optimizer.step()

    return float(loss.item())


def evaluate_policy(env, policy_net, device, n_episodes=3):
    total = 0.0
    for _ in range(n_episodes):
        state = env.reset()
        done = False
        ep_r = 0.0
        while not done:
            with torch.no_grad():
                s = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                q = policy_net(s)
                action = int(q.argmax(dim=1).item())
            next_state, r, done, _ = env.step(action)
            ep_r += r
            state = next_state
        total += ep_r
    return total / n_episodes


def maybe_init_csv(filepath):
    if not os.path.exists(filepath):
        with open(filepath, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "epsilon", "reward", "avg_loss", "eval_reward"])


def append_csv(filepath, ep, eps, reward, loss, eval_r):
    with open(filepath, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([ep, eps, reward, loss, eval_r])


# ----------------------------------------------------------------------
# Training Loop
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumo-cfg", type=str, default="simple_intersection.sumocfg")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-size", type=int, default=50000)
    parser.add_argument("--min-buffer", type=int, default=2000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-frac", type=float, default=0.6)
    parser.add_argument("--target-update-steps", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--log-csv", type=str, default="training_log.csv")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--use-gui", action="store_true")

    args = parser.parse_args()

    device = torch.device(args.device)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Env
    env = SumoTLSEnv(
        sumo_cfg=args.sumo_cfg,
        max_steps=args.max_steps,
        use_gui=args.use_gui,
        seed=args.seed,
    )
    state = env.reset()
    state_dim = env.observation_space_dim
    action_dim = env.action_space_n

    # Networks
    policy_net = DQN(state_dim, action_dim).to(device)
    target_net = DQN(state_dim, action_dim).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=args.lr)
    replay = ReplayBuffer(args.buffer_size)

    os.makedirs(args.save_dir, exist_ok=True)
    maybe_init_csv(args.log_csv)

    eps_decay_ep = int(args.episodes * args.eps_decay_frac)
    global_step = 0
    recent_rewards = deque(maxlen=20)

    for ep in range(1, args.episodes + 1):
        state = env.reset()
        done = False
        ep_reward = 0.0
        losses = []

        eps = epsilon_by_episode(ep, args.eps_start, args.eps_end, eps_decay_ep)

        while not done:
            action = select_action(state, policy_net, eps, device, action_dim)
            next_state, reward, done, info = env.step(action)

            replay.push(state, action, reward, next_state, float(done))
            ep_reward += reward
            state = next_state

            if len(replay) >= args.min_buffer:
                batch = replay.sample(args.batch_size)
                loss = compute_td_loss(
                    batch,
                    policy_net,
                    target_net,
                    optimizer,
                    device,
                    args.gamma,
                )
                losses.append(loss)

                global_step += 1
                if global_step % args.target_update_steps == 0:
                    target_net.load_state_dict(policy_net.state_dict())

        avg_loss = float(np.mean(losses)) if losses else 0.0
        recent_rewards.append(ep_reward)

        eval_r = np.nan
        if ep % args.eval_interval == 0:
            eval_r = evaluate_policy(env, policy_net, device, args.eval_episodes)
            ckpt = os.path.join(args.save_dir, f"checkpoint_ep{ep:04d}.pth")
            torch.save({
                "episode": ep,
                "model": policy_net.state_dict(),
                "target": target_net.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, ckpt)

        append_csv(args.log_csv, ep, eps, ep_reward, avg_loss, eval_r)

        r20 = np.mean(recent_rewards)
        print(
            f"EP {ep:03d} | R={ep_reward:8.1f} | R20={r20:8.1f} "
            f"| eps={eps:5.3f} | loss={avg_loss:7.4f}"
            + (f" | eval={eval_r:8.1f}" if ep % args.eval_interval == 0 else "")
        )

    env.close()


if __name__ == "__main__":
    main()
