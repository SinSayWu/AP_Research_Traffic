import traci
import numpy as np
from sumo_tls_env import SumoTLSEnv

def run_fixed_signal(sumo_cfg="simple_intersection.sumocfg", use_gui=True):
    env = SumoTLSEnv(
        sumo_cfg=sumo_cfg,
        use_gui=use_gui,
        max_steps=720,
        step_length=1.0,
        rl_step=9999,       # never act, TL runs default program
        min_green=10.0,
        seed=1
    )

    env.reset()

    total_avg_queue = 0.0
    total_avg_wait = 0.0
    sim_steps = 0

    while sim_steps < env.max_steps:
        traci.simulationStep()

        lane_queues = []
        lane_waits = []

        for lane in env.lanes:
            lane_queues.append(traci.lane.getLastStepHaltingNumber(lane))
            lane_waits.append(traci.lane.getWaitingTime(lane))

        # Option 1: match DQN metric → average across lanes
        avg_queue = float(np.mean(lane_queues)) if lane_queues else 0.0
        avg_wait  = float(np.mean(lane_waits)) if lane_waits else 0.0

        total_avg_queue += avg_queue
        total_avg_wait  += avg_wait

        sim_steps += 1

    env.close()

    # Average across the episode
    avg_queue_episode = total_avg_queue / sim_steps
    avg_wait_episode  = total_avg_wait  / sim_steps

    print("\nFixed-signal results (Option 1: averaged across lanes):")
    print("  sim_steps =", sim_steps)
    print("  avg_queue =", avg_queue_episode)
    print("  avg_wait  =", avg_wait_episode)

    return avg_queue_episode, avg_wait_episode


if __name__ == "__main__":
    run_fixed_signal()
