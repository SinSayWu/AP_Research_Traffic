import os
import csv
import math
import random
import argparse
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import traci
from sumo_tls_env import SumoTLSEnv


# ============================================================
# Replay Buffer
# ============================================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ============================================================
# DQN Network
# ============================================================
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# Epsilon-greedy action selection
# ============================================================
def select_action(policy_net, state, eps, action_dim, device):
    if random.random() < eps:
        return random.randint(0, action_dim - 1)

    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        q = policy_net(state_t)

    return int(torch.argmax(q).item())


# ============================================================
# Training step (Double DQN)
# ============================================================
def train_step(policy_net, target_net, optimizer, replay_buffer,
               batch_size, gamma, device):

    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    states = states.to(device)
    next_states = next_states.to(device)
    actions = actions.to(device)
    rewards = rewards.to(device)
    dones = dones.to(device)

    # Q(s,a)
    q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    # Double DQN target
    next_actions = policy_net(next_states).argmax(dim=1)
    next_q_vals = target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)

    target = rewards + gamma * next_q_vals * (1 - dones)

    loss = nn.MSELoss()(q_values, target.detach())

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
    optimizer.step()

    return loss.item()


# ============================================================
# Evaluation
# ============================================================
def evaluate(env, policy_net, episodes, device):
    total_reward = 0.0

    for _ in range(episodes):
        state = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            action = select_action(
                policy_net, state, eps=0.0,
                action_dim=env.action_space_n, device=device
            )
            next_state, reward, done, info = env.step(action)
            ep_reward += reward
            state = next_state

        total_reward += ep_reward

    return total_reward / episodes


# ============================================================
# MAIN TRAINING LOOP
# ============================================================
def main():
    parser = argparse.ArgumentParser()

    # SUMO + Env Hyperparameters
    parser.add_argument("--sumo-cfg", type=str, default="simple_intersection.sumocfg")
    parser.add_argument("--max-steps", type=int, default=720)
    parser.add_argument("--step-length", type=float, default=1.0)
    parser.add_argument("--rl-step", type=float, default=5.0)
    parser.add_argument("--min-green", type=float, default=10.0)
    parser.add_argument("--use-gui", action="store_true")
    parser.add_argument("--seed", type=int, default=1)

    # Training
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-size", type=int, default=50000)
    parser.add_argument("--min-buffer", type=int, default=2000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)

    # Epsilon
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-frac", type=float, default=0.6)

    # Target network
    parser.add_argument("--target-update-steps", type=int, default=1000)

    # Evaluation
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=3)

    # Saving
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--log-csv", type=str, default="training_log.csv")

    # Device
    parser.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    env = SumoTLSEnv(
        sumo_cfg=args.sumo_cfg,
        max_steps=args.max_steps,
        step_length=args.step_length,
        rl_step=args.rl_step,
        min_green=args.min_green,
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
    replay_buffer = ReplayBuffer(args.buffer_size)

    # Epsilon schedule
    eps = args.eps_start
    eps_decay_episodes = int(args.eps_decay_frac * args.episodes)

    # ------------------------------------------------------------
    # CSV Logger
    # ------------------------------------------------------------
    log_file = open(args.log_csv, "w", newline="")
    logger = csv.writer(log_file)
    logger.writerow([
        "episode", "reward", "eps", "loss", "eval_reward",
        "avg_queue", "avg_wait", "sim_steps"
    ])

    global_train_steps = 0

    # ------------------------------------------------------------
    # TRAINING LOOP
    # ------------------------------------------------------------
    for ep in range(1, args.episodes + 1):

        state = env.reset()
        done = False

        ep_reward = 0.0
        ep_loss = 0.0

        # Metrics
        total_queue = 0.0
        total_wait = 0.0
        sim_steps = 0

        # Epsilon decay
        if ep < eps_decay_episodes:
            eps = args.eps_end + (args.eps_start - args.eps_end) * \
                  (1 - ep / eps_decay_episodes)
        else:
            eps = args.eps_end

        while not done:
            # RL action
            action = select_action(policy_net, state, eps, action_dim, device)
            next_state, reward, done, info = env.step(action)

            ep_reward += reward
            replay_buffer.push(state, action, reward, next_state, done)
            state = next_state

            # =========================================
            # Collect REAL SUMO-STEP metrics
            # =========================================
            delta = int(args.rl_step / args.step_length)

            for _ in range(delta):
                for lane in env.lanes:
                    total_queue += traci.lane.getLastStepHaltingNumber(lane)
                    total_wait += traci.lane.getWaitingTime(lane)
                sim_steps += 1

            # Train if enough experience
            if len(replay_buffer) >= args.min_buffer:
                loss = train_step(policy_net, target_net, optimizer,
                                  replay_buffer, args.batch_size,
                                  args.gamma, device)
                ep_loss += loss
                global_train_steps += 1

                if global_train_steps % args.target_update_steps == 0:
                    target_net.load_state_dict(policy_net.state_dict())

        # Evaluation
        eval_reward = None
        if ep % args.eval_interval == 0:
            eval_reward = evaluate(env, policy_net, args.eval_episodes, device)

        # Compute metrics
        avg_queue = total_queue / sim_steps if sim_steps > 0 else 0.0
        avg_wait = total_wait / sim_steps if sim_steps > 0 else 0.0

        # Log to CSV
        logger.writerow([
            ep, ep_reward, eps, ep_loss, eval_reward,
            avg_queue, avg_wait, sim_steps
        ])
        log_file.flush()

        print(
            f"Episode {ep:03d} | R={ep_reward:.2f} | eps={eps:.3f} | "
            f"loss={ep_loss:.4f} | eval={eval_reward} | "
            f"avgQ={avg_queue:.2f} | avgW={avg_wait:.2f}"
        )

        # Save checkpoint
        if ep % args.eval_interval == 0:
            save_path = os.path.join(args.save_dir, f"dqn_ep{ep}.pth")
            torch.save(policy_net.state_dict(), save_path)

    log_file.close()
    env.close()


if __name__ == "__main__":
    main()
