import torch
import traci
from sumo_tls_env import SumoTLSEnv
from train_dqn_sumo import DQN, select_action

def run_visual(model_path, sumo_cfg="simple_intersection.sumocfg"):
    env = SumoTLSEnv(
        sumo_cfg=sumo_cfg,
        use_gui=True,
        max_steps=720,        # real SUMO seconds (unchanged)
        step_length=1.0,
        rl_step=5.0,          # DQN acts every 5 sim-seconds (UNCHANGED)
        min_green=10.0,
        seed=42               # unchanged
    )

    state = env.reset()

    policy_net = DQN(env.observation_space_dim, env.action_space_n)
    policy_net.load_state_dict(torch.load(model_path))
    policy_net.eval()

    # MATCH TRAINING METRICS:
    total_avg_queue = 0.0
    total_avg_wait = 0.0
    rl_step_count = 0       # count RL decisions, not SUMO steps

    done = False

    while not done:
        action = select_action(
            policy_net, state, eps=0.0,
            action_dim=env.action_space_n, device="cpu"
        )

        next_state, reward, done, info = env.step(action)
        state = next_state

        # EXACTLY LIKE TRAINING:
        avg_queue = info.get("avg_queue", 0.0)
        avg_wait  = info.get("avg_wait", 0.0)

        total_avg_queue += avg_queue
        total_avg_wait  += avg_wait
        rl_step_count += 1

        # keep your original stop rule
        if rl_step_count * env.rl_step >= env.max_steps:
            break

    env.close()

    # Compute episode averages (MATCH TRAINING)
    avg_queue_episode = total_avg_queue / rl_step_count
    avg_wait_episode  = total_avg_wait / rl_step_count

    print("\nDQN results (training-metric):")
    print("  RL steps  =", rl_step_count)
    print("  avg_queue =", avg_queue_episode)
    print("  avg_wait  =", avg_wait_episode)


if __name__ == "__main__":
    run_visual("checkpoints/dqn_ep500.pth")
