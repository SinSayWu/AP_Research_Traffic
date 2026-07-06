import os
from typing import List, Tuple, Optional, Dict

import numpy as np

try:
    import traci  # SUMO TraCI interface
except ImportError as e:
    raise ImportError(
        "Could not import 'traci'. Make sure SUMO is installed and "
        "SUMO_HOME is set in your environment."
    ) from e


class SumoTLSEnv:
    """
    Single-intersection SUMO environment for DQN.

    This version adds:

    - SUMO can still step at a fine time resolution (`step_length`),
      but the RL *decision* happens every `rl_step` seconds.
    - A minimum green time (`min_green`) is enforced: the agent
      cannot switch phases faster than this, even if it asks to.
    - The observation includes a "time in current phase" scalar
      so the agent knows how long the light has been green.
    - Actions still choose among a set of "green" phases detected
      from the TLS program.

    Parameters
    ----------
    sumo_cfg:
        Path to the .sumocfg file.
    max_steps:
        Max number of *RL* steps in an episode.
    step_length:
        SUMO simulation step length in seconds (e.g. 1.0).
    rl_step:
        How many seconds of simulation correspond to one RL step
        (i.e. how often the DQN can act).
    use_gui:
        Whether to use sumo-gui instead of sumo.
    tls_id:
        Optional explicit TLS id. If None, uses the first TLS.
    reward_config:
        Dict with keys: queue_weight, wait_weight, switch_penalty.
    min_green:
        Minimum green time (in seconds) before a switch is allowed.
    seed:
        Random seed for SUMO.
    """

    def __init__(
        self,
        sumo_cfg: str,
        max_steps: int = 3600,
        step_length: float = 1.0,
        rl_step: float = 5.0,
        use_gui: bool = False,
        tls_id: Optional[str] = None,
        reward_config: Optional[Dict] = None,
        min_green: float = 10.0,
        seed: int = 1,
    ):
        # Basic config
        self.sumo_cfg = sumo_cfg
        self.max_steps = max_steps
        self.step_length = step_length
        self.rl_step = rl_step
        self.use_gui = use_gui
        self.seed = seed
        self.min_green = float(min_green)

        # Connection state
        self._connected = False
        self._episode_steps = 0

        # TLS metadata populated after connect
        self.tls_id: Optional[str] = tls_id
        self.lanes: List[str] = []
        self.num_lanes = 0
        self.num_phases = 0
        self.control_phases: List[int] = []

        # Phase timing
        self._time_since_switch: float = 0.0

        # Reward config
        default_reward_cfg = {
            "queue_weight": 1.0,
            "wait_weight": 0.1,
            "switch_penalty": 1.0,
        }
        self.reward_cfg = {**default_reward_cfg, **(reward_config or {})}

        self._obs_dim: Optional[int] = None
        self._n_actions: Optional[int] = None

        self.sumo_cmd = self._build_sumo_cmd()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def observation_space_dim(self) -> int:
        if self._obs_dim is None:
            raise RuntimeError("Call reset() first before querying obs dim.")
        return self._obs_dim

    @property
    def action_space_n(self) -> int:
        if self._n_actions is None:
            raise RuntimeError("Call reset() first before querying action count.")
        return self._n_actions

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        """Start or reload the simulation and return the initial state."""
        if self._connected:
            traci.load(["-c", self.sumo_cfg])
        else:
            self._start_sumo()

        self._episode_steps = 0
        self._time_since_switch = 0.0

        # Detect TLS and metadata on first reset
        if self.tls_id is None:
            tls_ids = traci.trafficlight.getIDList()
            if not tls_ids:
                raise RuntimeError("No TLS in network.")
            self.tls_id = tls_ids[0]

        self._init_tls_metadata()

        # Ensure we start in a valid control phase
        current_phase = traci.trafficlight.getPhase(self.tls_id)
        if current_phase not in self.control_phases:
            # Force the first control phase as starting phase
            traci.trafficlight.setPhase(self.tls_id, self.control_phases[0])
            self._time_since_switch = 0.0

        obs = self._get_state()
        return obs

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Advance the simulation for one RL step given an action.

        The action selects a desired green phase. A switch is only
        applied if:
        - the desired phase differs from the current phase, and
        - the minimum green time has elapsed since the last switch.

        Then the SUMO simulation is advanced for ``rl_step`` seconds
        (possibly multiple SUMO steps), and the next observation,
        reward, and done flag are returned.
        """
        if not self._connected:
            raise RuntimeError("Call reset() before step().")

        self._episode_steps += 1

        desired_phase = self.control_phases[action]
        current_phase = traci.trafficlight.getPhase(self.tls_id)

        switched = False
        if desired_phase != current_phase and self._time_since_switch >= self.min_green:
            traci.trafficlight.setPhase(self.tls_id, desired_phase)
            self._time_since_switch = 0.0
            switched = True

        # Step SUMO for rl_step seconds, updating phase time
        delta_t = traci.simulation.getDeltaT()
        # Fall back to configured step_length if SUMO hasn't stepped yet
        if delta_t <= 0.0:
            delta_t = self.step_length

        num_steps = int(max(1, round(self.rl_step / delta_t)))
        for _ in range(num_steps):
            traci.simulationStep()
            self._time_since_switch += delta_t

        obs = self._get_state()
        reward = self._compute_reward(switched)
        done = self._is_done()

        return obs, reward, done, {"switched": switched}

    def close(self):
        if self._connected:
            traci.close()
            self._connected = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _build_sumo_cmd(self) -> List[str]:
        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        cmd = [
            sumo_binary,
            "-c",
            self.sumo_cfg,
            "--step-length",
            str(self.step_length),
            "--no-warnings",
            "true",
        ]
        if self.seed is not None:
            cmd += ["--seed", str(self.seed)]
        return cmd

    def _start_sumo(self):
        traci.start(self.sumo_cmd)
        self._connected = True

    def _init_tls_metadata(self):
        assert self.tls_id is not None

        # Lanes controlled by this TLS
        lanes = traci.trafficlight.getControlledLanes(self.tls_id)
        self.lanes = sorted(set(lanes))
        self.num_lanes = len(self.lanes)

        # Phases from TLS logic
        logic = traci.trafficlight.getCompleteRedYellowGreenDefinition(self.tls_id)[0]
        phases = logic.getPhases()
        self.num_phases = len(phases)

        # Control phases = those that actually contain a green signal
        self.control_phases = [
            i for i, p in enumerate(phases) if "G" in p.state or "g" in p.state
        ]
        if not self.control_phases:
            raise RuntimeError("No green phases detected in TLS program.")

        self._n_actions = len(self.control_phases)

        # Initialize observation dimension from a dummy state
        obs = self._get_state()
        self._obs_dim = int(obs.shape[0])

    def _get_state(self) -> np.ndarray:
        # Per-lane features: queue length and waiting time
        lane_queues: List[float] = []
        lane_waits: List[float] = []

        for lane_id in self.lanes:
            q = traci.lane.getLastStepHaltingNumber(lane_id)
            w = traci.lane.getWaitingTime(lane_id)
            lane_queues.append(float(q))
            lane_waits.append(float(w))

        lane_queues = np.array(lane_queues, dtype=np.float32)
        lane_waits = np.array(lane_waits, dtype=np.float32)

        # One-hot encoding of current phase (over all phases)
        current_phase = traci.trafficlight.getPhase(self.tls_id)
        phase_one_hot = np.zeros(self.num_phases, dtype=np.float32)
        if 0 <= current_phase < self.num_phases:
            phase_one_hot[current_phase] = 1.0

        # Normalized time since last switch (cap at 2 * min_green)
        max_time = max(self.min_green, 1.0) * 2.0
        phase_time_norm = np.clip(self._time_since_switch / max_time, 0.0, 1.0)
        phase_time_arr = np.array([phase_time_norm], dtype=np.float32)

        obs = np.concatenate(
            [lane_queues, lane_waits, phase_one_hot, phase_time_arr],
            axis=0,
        )
        return obs.astype(np.float32)

    def _compute_reward(self, switched: bool) -> float:
        # Total queue and waiting time over all lanes
        total_q = 0.0
        total_w = 0.0
        for lane_id in self.lanes:
            total_q += float(traci.lane.getLastStepHaltingNumber(lane_id))
            total_w += float(traci.lane.getWaitingTime(lane_id))

        r = (
            -self.reward_cfg["queue_weight"] * total_q
            - self.reward_cfg["wait_weight"] * total_w
        )
        if switched:
            r -= self.reward_cfg["switch_penalty"]

        # Clip extreme negatives to keep values in a sane range
        return float(np.clip(r, -1000.0, 0.0))

    def _is_done(self) -> bool:
        if self._episode_steps >= self.max_steps:
            return True
        # No more vehicles expected in the network
        if traci.simulation.getMinExpectedNumber() <= 0:
            return True
        return False
