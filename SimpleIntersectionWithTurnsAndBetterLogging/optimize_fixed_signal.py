import itertools
import numpy as np
import traci

from sumo_tls_env import SumoTLSEnv


def eval_fixed_signal(
    ns_green,
    ew_green,
    sumo_cfg="simple_intersection.sumocfg",
    max_seconds=3600,
    step_length=1.0,
    seed=1,
    use_gui=False,
    yellow=4,
):
    """
    Evaluate a fixed-signal plan with given NS/EW green times.

    Returns (avg_queue_episode, avg_wait_episode).
    """

    env = SumoTLSEnv(
        sumo_cfg=sumo_cfg,
        use_gui=use_gui,
        max_steps=max_seconds,   # we'll treat this as "seconds"
        step_length=step_length,
        rl_step=9999,            # no RL actions; static TLS
        min_green=10.0,
        seed=seed,
    )

    env.reset()

    # Override TLS logic to use our custom timings
    tls_id = env.tls_id
    logic = traci.trafficlight.getCompleteRedYellowGreenDefinition(tls_id)[0]
    phases = logic.getPhases()

    # Assumes layout like your file:
    # 0: NS green, 1: yellow, 2: EW green, 3: yellow
    phases[0].duration = ns_green
    phases[1].duration = yellow
    phases[2].duration = ew_green
    phases[3].duration = yellow

    traci.trafficlight.setCompleteRedYellowGreenDefinition(tls_id, logic)

    total_avg_queue = 0.0
    total_avg_wait = 0.0
    sim_steps = 0

    while sim_steps < max_seconds:
        traci.simulationStep()

        lane_queues = []
        lane_waits = []

        for lane in env.lanes:
            lane_queues.append(float(traci.lane.getLastStepHaltingNumber(lane)))
            lane_waits.append(float(traci.lane.getWaitingTime(lane)))

        # Match DQN metric: average across lanes
        avg_queue = float(np.mean(lane_queues)) if lane_queues else 0.0
        avg_wait = float(np.mean(lane_waits)) if lane_waits else 0.0

        total_avg_queue += avg_queue
        total_avg_wait += avg_wait

        sim_steps += 1

    env.close()

    avg_queue_episode = total_avg_queue / sim_steps
    avg_wait_episode = total_avg_wait / sim_steps

    return avg_queue_episode, avg_wait_episode


def main():
    # Grid of green times to try (in seconds)
    ns_greens = [15, 20, 25, 30, 35]
    ew_greens = [15, 20, 25, 30, 35]

    results = []

    for ns_g, ew_g in itertools.product(ns_greens, ew_greens):
        cycle = ns_g + ew_g + 8  # + 4s yellow each way
        # Skip absurd cycles if you want, e.g. > 90 s
        if cycle > 90 or cycle < 40:
            continue

        print(f"Evaluating NS={ns_g}s, EW={ew_g}s (cycle={cycle}s)...")
        avg_q, avg_w = eval_fixed_signal(
            ns_green=ns_g,
            ew_green=ew_g,
            sumo_cfg="simple_intersection.sumocfg",
            max_seconds=3600,
            step_length=1.0,
            seed=1,
            use_gui=False,
            yellow=4,
        )
        results.append((ns_g, ew_g, cycle, avg_q, avg_w))

    # Sort by avg_queue (ascending)
    results.sort(key=lambda x: x[3])

    print("\nTop fixed-signal timings by average queue:")
    print("NS_green  EW_green  cycle  avg_queue  avg_wait")
    for ns_g, ew_g, cycle, avg_q, avg_w in results[:10]:
        print(
            f"{ns_g:7d}  {ew_g:7d}  {cycle:5d}  {avg_q:9.4f}  {avg_w:8.2f}"
        )


if __name__ == "__main__":
    main()
