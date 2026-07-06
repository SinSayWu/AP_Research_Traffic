import torch
import traci
from sumo_tls_env import SumoTLSEnv
from train_dqn_sumo import DQN, select_action

def run_visual(model_path, sumo_cfg="simple_intersection.sumocfg"):
    env = SumoTLSEnv(
        sumo_cfg=sumo_cfg,
        use_gui=True,
        max_steps=720,        # real SUMO seconds
        step_length=1.0,
        rl_step=5.0,          # DQN acts every 5 sim-seconds
        min_green=10.0,
        seed=42
    )

    state = env.reset()

    policy_net = DQN(env.observation_space_dim, env.action_space_n)
    policy_net.load_state_dict(torch.load(model_path))
    policy_net.eval()

    total_queue = 0
    total_wait = 0
    sim_steps = 0     # real SUMO steps

    done = False

    while not done:
        # choose action once per RL step (env internally steps SUMO multiple times)
        action = select_action(policy_net, state, eps=0.0,
                               action_dim=env.action_space_n, device="cpu")

        next_state, reward, done, info = env.step(action)
        state = next_state

        # After env.step(), SUMO has moved forward rl_step seconds
        delta = int(env.rl_step / env.step_length)

        # Collect metrics for EACH real SUMO second simulated inside the RL step
        for _ in range(delta):
            for lane in env.lanes:
                total_queue += traci.lane.getLastStepHaltingNumber(lane)
                total_wait  += traci.lane.getWaitingTime(lane)
            sim_steps += 1

        # stop at exactly the requested duration
        if sim_steps >= env.max_steps:
            break

    env.close()

    avg_queue = total_queue / sim_steps
    avg_wait  = total_wait  / sim_steps

    print("\nDQN results (fair comparison):")
    print("  sim_steps =", sim_steps)
    print("  avg_queue =", avg_queue)
    print("  avg_wait  =", avg_wait)


if __name__ == "__main__":
    run_visual("checkpoints/dqn_ep300.pth")
