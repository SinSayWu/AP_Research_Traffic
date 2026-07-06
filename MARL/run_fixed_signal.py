import traci
import numpy as np
from sumo_tls_env import MultiAgentSumoEnv


def run_fixed_signal_multi(
    sumo_cfg="multi_intersection.sumocfg",
    use_gui=True
):
    env = MultiAgentSumoEnv(
        sumo_cfg=sumo_cfg,
        tls_ids=["n1", "n2", "n3", "n4"],   # same intersections as training
        use_gui=use_gui,
        max_steps=720,
        step_length=1.0,
        rl_step=5.0,       # match training step structure
        min_green=10.0,
        seed=42
    )

    obs = env.reset()

    total_queue = 0.0
    total_wait  = 0.0
    steps = 0

    tls_ids = env.tls_ids

    # Per-TLS accumulators
    queue_tls_sum = {tls: 0.0 for tls in tls_ids}
    wait_tls_sum  = {tls: 0.0 for tls in tls_ids}

    done = False
    while not done:

        # === IMPORTANT: MultiAgentSumoEnv REQUIRES AN ACTION DICT ===
        actions = {tls: 0 for tls in tls_ids}   # 0 = “do nothing” (keep default timing)

        _, _, done, info = env.step(actions)

        # Step-level queue/wait (same as DQN)
        avg_queue_tls = info["avg_queue"]
        avg_wait_tls  = info["avg_wait"]

        mean_queue_step = float(np.mean(list(avg_queue_tls.values())))
        mean_wait_step  = float(np.mean(list(avg_wait_tls.values())))

        total_queue += mean_queue_step
        total_wait  += mean_wait_step

        for tls in tls_ids:
            queue_tls_sum[tls] += avg_queue_tls[tls]
            wait_tls_sum[tls]  += avg_wait_tls[tls]

        steps += 1

    env.close()

    avg_queue = total_queue / steps
    avg_wait  = total_wait  / steps

    avg_queue_tls = {tls: queue_tls_sum[tls] / steps for tls in tls_ids}
    avg_wait_tls  = {tls: wait_tls_sum[tls]  / steps for tls in tls_ids}

    print("\n=== FIXED-SIGNAL RESULTS (MULTI-TLS) ===")
    print("Global episodes steps:", steps)
    print("Global avg queue:", avg_queue)
    print("Global avg wait:", avg_wait)

    print("\nPer-TLS averages:")
    for tls in tls_ids:
        print(f"  {tls}: queue={avg_queue_tls[tls]:.3f}, wait={avg_wait_tls[tls]:.3f}")

    return avg_queue, avg_wait, avg_queue_tls, avg_wait_tls


if __name__ == "__main__":
    run_fixed_signal_multi()
