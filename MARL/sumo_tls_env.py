import random
from typing import Optional, Dict, Any
import numpy as np
import traci
from sumolib import checkBinary


# =======================================
#  Single-Agent Environment (unchanged)
# =======================================

class SumoTLSEnv:
    def __init__(
        self,
        sumo_cfg: str,
        tls_id: Optional[str] = None,
        use_gui: bool = False,
        max_steps: int = 720,
        step_length: float = 1.0,
        rl_step: float = 5.0,
        min_green: float = 10.0,
        seed: int = 42,
    ):
        self.sumo_cfg = sumo_cfg
        self.tls_id = tls_id
        self.use_gui = use_gui
        self.max_steps = max_steps
        self.step_length = step_length
        self.rl_step = rl_step
        self.min_green = min_green

        random.seed(seed)
        np.random.seed(seed)

        self.sumo_started = False
        self.sim_step = 0

        self.lanes = []
        self.num_phases = 0
        self.observation_space_dim = 0
        self.action_space_n = 2

        self.last_switch_time = 0.0

    def _start_sumo(self):
        if self.sumo_started:
            traci.close()

        sumo_binary = checkBinary("sumo-gui" if self.use_gui else "sumo")
        cmd = [
            sumo_binary,
            "-c", self.sumo_cfg,
            "--step-length", str(self.step_length),
            "--no-step-log", "true",
            "--time-to-teleport", "-1",
        ]
        traci.start(cmd)
        self.sumo_started = True
        self.sim_step = 0
        self._init_tls()

    def _init_tls(self):
        if self.tls_id is None:
            self.tls_id = traci.trafficlight.getIDList()[0]

        lanes = traci.trafficlight.getControlledLanes(self.tls_id)
        self.lanes = list(dict.fromkeys(lanes))

        logic = traci.trafficlight.getCompleteRedYellowGreenDefinition(self.tls_id)[0]
        self.num_phases = len(logic.getPhases())
        self.observation_space_dim = len(self.lanes) + self.num_phases
        self.last_switch_time = 0.0

    def _get_obs(self):
        q = [traci.lane.getLastStepHaltingNumber(l) for l in self.lanes]
        phase_idx = traci.trafficlight.getPhase(self.tls_id)
        phase_one_hot = [0.0] * self.num_phases
        if 0 <= phase_idx < self.num_phases:
            phase_one_hot[phase_idx] = 1.0
        return np.array(q + phase_one_hot, dtype=np.float32)

    def _get_reward(self):
        q = sum(traci.lane.getLastStepHaltingNumber(l) for l in self.lanes)
        w = sum(traci.lane.getWaitingTime(l) for l in self.lanes)
        return - (q + 0.01 * w)

    def reset(self):
        self._start_sumo()
        for _ in range(10):
            traci.simulationStep()
            self.sim_step += 1
        return self._get_obs()

    def step(self, action: int):
        if action == 1:
            now = self.sim_step * self.step_length
            if now - self.last_switch_time >= self.min_green:
                curr = traci.trafficlight.getPhase(self.tls_id)
                next_p = (curr + 1) % self.num_phases
                traci.trafficlight.setPhase(self.tls_id, next_p)
                self.last_switch_time = now

        for _ in range(int(self.rl_step / self.step_length)):
            traci.simulationStep()
            self.sim_step += 1

        obs = self._get_obs()
        reward = self._get_reward()
        done = self.sim_step >= self.max_steps

        if done:
            traci.close()
            self.sumo_started = False

        return obs, reward, done, {}

    def close(self):
        if self.sumo_started:
            traci.close()
        self.sumo_started = False


# =======================================
#        Multi-Agent Environment
# =======================================

import random
from typing import Dict, List, Any
import numpy as np
import traci
from sumolib import checkBinary


class MultiAgentSumoEnv:
    """
    Multi-intersection SUMO environment.

    Each TLS (traffic light) is an independent agent:
        - local observation (queues + one-hot phase)
        - action: 0 = keep, 1 = switch
    """

    def __init__(
        self,
        sumo_cfg: str,
        tls_ids: List[str],
        use_gui: bool = False,
        max_steps: int = 720,
        step_length: float = 1.0,
        rl_step: float = 5.0,
        min_green: float = 10.0,
        seed: int = 42,
    ):
        self.sumo_cfg = sumo_cfg
        self.tls_ids = tls_ids
        self.use_gui = use_gui

        self.max_steps = max_steps
        self.step_length = step_length
        self.rl_step = rl_step
        self.min_green = min_green

        random.seed(seed)
        np.random.seed(seed)

        self.sim_step = 0
        self.sumo_started = False

        # Per-agent metadata
        self.controlled_lanes: Dict[str, List[str]] = {}
        self.num_phases: Dict[str, int] = {}
        self.last_switch_time: Dict[str, float] = {}

        # Observation/action dims
        self.local_obs_dim = None
        self.action_dim = 2

    # ---------------------------------------------------------

    def _start_sumo(self):
        # Safely close any existing TraCI connection
        try:
            if self.sumo_started and traci.isLoaded():
                traci.close(False)
        except:
            # If SUMO was already dead, ignore the error
            pass

        # Start SUMO fresh
        sumo_binary = checkBinary("sumo-gui" if self.use_gui else "sumo")
        traci.start([
            sumo_binary,
            "-c", self.sumo_cfg,
            "--step-length", str(self.step_length),
            "--no-step-log", "true",
            "--time-to-teleport", "-1"
        ])

        self.sumo_started = True
        self.sim_step = 0

        self._init_tls_data()

    # ---------------------------------------------------------

    def _init_tls_data(self):
        for tls in self.tls_ids:
            lanes = traci.trafficlight.getControlledLanes(tls)
            lanes = list(dict.fromkeys(lanes))  # dedupe
            self.controlled_lanes[tls] = lanes

            logic = traci.trafficlight.getCompleteRedYellowGreenDefinition(tls)[0]
            n_phases = len(logic.getPhases())
            self.num_phases[tls] = n_phases

            self.last_switch_time[tls] = 0.0

        # Observation size = queue per lane + phase one-hot
        sample_tls = self.tls_ids[0]
        self.local_obs_dim = len(self.controlled_lanes[sample_tls]) + self.num_phases[sample_tls]

    # ---------------------------------------------------------

    def _get_obs(self) -> Dict[str, np.ndarray]:
        obs = {}

        for tls in self.tls_ids:
            q = [traci.lane.getLastStepHaltingNumber(l) for l in self.controlled_lanes[tls]]

            phase_idx = traci.trafficlight.getPhase(tls)
            one_hot = np.zeros(self.num_phases[tls], dtype=np.float32)
            one_hot[phase_idx] = 1.0

            TARGET_OBS_DIM = 13

            vec = np.array(q + one_hot.tolist(), dtype=np.float32)

            if vec.shape[0] < TARGET_OBS_DIM:
                vec = np.pad(vec, (0, TARGET_OBS_DIM - vec.shape[0]))
            elif vec.shape[0] > TARGET_OBS_DIM:
                vec = vec[:TARGET_OBS_DIM]

            obs[tls] = vec

        return obs

    # ---------------------------------------------------------

    def _get_reward(self) -> Dict[str, float]:
        rewards = {}

        for tls in self.tls_ids:
            total_q = 0.0
            total_wait = 0.0

            for lane in self.controlled_lanes[tls]:
                total_q += traci.lane.getLastStepHaltingNumber(lane)
                total_wait += traci.lane.getWaitingTime(lane)

            rewards[tls] = -(total_q + 0.01 * total_wait)

        return rewards

    # ---------------------------------------------------------

    def reset(self):
        self._start_sumo()

        # Warmup
        for _ in range(10):
            traci.simulationStep()
            self.sim_step += 1

        return self._get_obs()

    # ---------------------------------------------------------

    def step(self, actions: Dict[str, int]):
        """
        actions[tls] = 0 (keep) or 1 (switch)
        """
        current_time = self.sim_step * self.step_length

        # Apply actions
        for tls_id, act in actions.items():
            if act == 1:
                t_since = current_time - self.last_switch_time[tls_id]
                if t_since >= self.min_green:
                    phase = traci.trafficlight.getPhase(tls_id)
                    next_phase = (phase + 1) % self.num_phases[tls_id]
                    traci.trafficlight.setPhase(tls_id, next_phase)
                    self.last_switch_time[tls_id] = current_time

        # Advance simulation
        steps = int(self.rl_step / self.step_length)
        for _ in range(steps):
            traci.simulationStep()
            self.sim_step += 1

        obs = self._get_obs()
        rewards = self._get_reward()
        done = self.sim_step >= self.max_steps

        # === NEW: compute per-intersection queue + wait ===
        avg_queue = {}
        avg_wait = {}

        for tls in self.tls_ids:
            lanes = self.controlled_lanes[tls]

            q_vals = [traci.lane.getLastStepHaltingNumber(l) for l in lanes]
            w_vals = [traci.lane.getWaitingTime(l) for l in lanes]

            avg_queue[tls] = float(np.mean(q_vals)) if lanes else 0.0
            avg_wait[tls]  = float(np.mean(w_vals)) if lanes else 0.0

        info = {
            "avg_queue": avg_queue,
            "avg_wait": avg_wait,
        }
        # ================================================

        if done:
            traci.close()

        return obs, rewards, done, info



        # ---------------------------------------------------------

    def close(self):
        try:
            if traci.isLoaded():
                traci.close(False)
        except:
            pass

