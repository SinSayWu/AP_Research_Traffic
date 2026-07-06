import traci
from sumo_tls_env import SumoTLSEnv

def run_fixed_signal(sumo_cfg="simple_intersection.sumocfg", use_gui=True):
    env = SumoTLSEnv(
        sumo_cfg=sumo_cfg,
        use_gui=use_gui,
        max_steps=720,
        step_length=1.0,
        rl_step=9999,       # never act, TL runs default program
        min_green=10.0,
        seed=42
    )

    env.reset()

    total_queue = 0
    total_wait = 0
    sim_steps = 0

    while sim_steps < env.max_steps:
        traci.simulationStep()

        for lane in env.lanes:
            total_queue += traci.lane.getLastStepHaltingNumber(lane)
            total_wait  += traci.lane.getWaitingTime(lane)

        sim_steps += 1

    env.close()

    avg_queue = total_queue / sim_steps
    avg_wait  = total_wait  / sim_steps

    print("\nFixed-signal results (fair comparison):")
    print("  sim_steps =", sim_steps)
    print("  avg_queue =", avg_queue)
    print("  avg_wait  =", avg_wait)


if __name__ == "__main__":
    run_fixed_signal()
