import os
import torch
import traci

from sumo_tls_env import MultiAgentSumoEnv
from train_dqn_sumo import MultiAgentDQN, select_action


def run_visual():

    tls_ids = ["n1", "n2", "n3", "n4"]
    model_path = "multiagent_checkpoints/multiagent_dqn_final.pth"

    env = MultiAgentSumoEnv(
        sumo_cfg="multi_intersection.sumocfg",
        tls_ids=tls_ids,
        use_gui=True,
        max_steps=720,
        step_length=1.0,
        rl_step=5.0,
        min_green=10.0,
        seed=42,
    )

    obs = env.reset()

    # shared MARL policy
    agent = MultiAgentDQN(
        obs_dim=env.local_obs_dim,
        action_dim=env.action_dim,
        lr=0.0,
        gamma=0.0,
        buffer_size=1,
        batch_size=1,
        device="cpu",
    )

    if os.path.exists(model_path):
        print(f"Loading shared MARL policy: {model_path}")
        agent.policy_net.load_state_dict(torch.load(model_path, map_location="cpu"))
        agent.policy_net.eval()
    else:
        print(f"[WARN] No checkpoint found: {model_path}. Using random weights.")

    done = False

    # --- global accumulators ---
    total_queue = 0.0
    total_wait = 0.0
    sim_steps = 0

    # --- per-TLS accumulators (MATCHES TRAINING CSV FORMAT) ---
    tls_queue_sum = {tls: 0.0 for tls in tls_ids}
    tls_wait_sum  = {tls: 0.0 for tls in tls_ids}

    while not done:

        # RL actions per-TLS
        actions = {
            tls: select_action(
                agent.policy_net,
                obs[tls],
                eps=0.0,
                action_dim=env.action_dim,
                device="cpu",
            )
            for tls in tls_ids
        }

        obs, rewards, done, info = env.step(actions)

        if not traci.isLoaded():
            print("SUMO closed — stopping simulation safely.")
            break

        # ---------------------------------------------------------
        # METRIC CALCULATION — EXACT MATCH TO TRAINING + FIXED SIGNAL
        # ---------------------------------------------------------
        avg_queue_tls = info["avg_queue"]   # dict {tls: float}
        avg_wait_tls  = info["avg_wait"]    # dict {tls: float}

        # global averages across TLS
        mean_queue_step = float(sum(avg_queue_tls.values()) / len(avg_queue_tls))
        mean_wait_step  = float(sum(avg_wait_tls.values()) / len(avg_wait_tls))

        # accumulate global
        total_queue += mean_queue_step
        total_wait  += mean_wait_step

        # accumulate per-TLS
        for tls in tls_ids:
            tls_queue_sum[tls] += avg_queue_tls[tls]
            tls_wait_sum[tls]  += avg_wait_tls[tls]

        sim_steps += 1

    env.close()

    # ========== FINAL METRICS ==========
    avg_queue = total_queue / sim_steps
    avg_wait  = total_wait / sim_steps

    avg_queue_tls = {tls: tls_queue_sum[tls] / sim_steps for tls in tls_ids}
    avg_wait_tls  = {tls: tls_wait_sum[tls]  / sim_steps for tls in tls_ids}

    # ========== PRINT RESULTS ==========
    print("\n=== MARL VISUAL RESULTS (MATCHING TRAINING METRICS) ===")
    print("Simulation steps:", sim_steps)
    print("--------------------------------------")
    print("GLOBAL METRICS:")
    print(f"  avg_queue = {avg_queue:.4f}")
    print(f"  avg_wait  = {avg_wait:.4f}")
    print("--------------------------------------")
    print("PER-TLS METRICS:")
    for tls in tls_ids:
        print(f"  {tls}:  queue={avg_queue_tls[tls]:.4f},  wait={avg_wait_tls[tls]:.4f}")

    print("\nSimulation complete.")


if __name__ == "__main__":
    run_visual()
