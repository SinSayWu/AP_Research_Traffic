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
    SUMO traffic light RL environment with a stable API for DQN training.
    - Single TLS
    - Discrete action space (select green phases)
    - Observation: queue + waiting per lane + one-hot current phase
    - Reward: negative congestion + switch penalty
    """

    def __init__(
        self,
        sumo_cfg: str,
        max_steps: int = 3600,
        step_length: float = 1.0,
        use_gui: bool = False,
        tls_id: Optional[str] = None,
        reward_config: Optional[Dict] = None,
        seed: int = 1,
    ):
        self.sumo_cfg = sumo_cfg
        self.max_steps = max_steps
        self.step_length = step_length
        self.use_gui = use_gui
        self.seed = seed

        # Connection state
        self._connected = False
        self._episode_steps = 0

        # TLS metadata populated after connect
        self.tls_id: Optional[str] = tls_id
        self.lanes: List[str] = []
        self.num_lanes = 0
        self.num_phases = 0
        self.control_phases: List[int] = []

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
        """Start or reload simulation, return initial state."""
        if self._connected:
            traci.load(["-c", self.sumo_cfg])
        else:
            self._start_sumo()

        self._episode_steps = 0

        # Detect TLS and metadata on first reset
        if self.tls_id is None:
            tls_ids = traci.trafficlight.getIDList()
            if not tls_ids:
                raise RuntimeError("No TLS in network.")
            self.tls_id = tls_ids[0]

        if not self.lanes:
            self._init_tls_metadata()

        # Advance once so data exists
        traci.simulationStep()

        return self._get_state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        if not self._connected:
            raise RuntimeError("Call reset() before step().")

        self._episode_steps += 1

        desired_phase = self.control_phases[action]
        current_phase = traci.trafficlight.getPhase(self.tls_id)

        switched = desired_phase != current_phase
        if switched:
            traci.trafficlight.setPhase(self.tls_id, desired_phase)

        # Step SUMO for this timestep
        steps = int(max(1, round(self.step_length / traci.simulation.getDeltaT())))
        for _ in range(steps):
            traci.simulationStep()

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
        sumo_home = os.environ.get("SUMO_HOME")
        if sumo_home is None:
            raise EnvironmentError("SUMO_HOME not set.")

        bin_name = "sumo-gui" if self.use_gui else "sumo"
        sumo_binary = os.path.join(sumo_home, "bin", bin_name)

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

        # Lanes
        lanes = traci.trafficlight.getControlledLanes(self.tls_id)
        self.lanes = sorted(set(lanes))
        self.num_lanes = len(self.lanes)

        # Phases
        logic = traci.trafficlight.getCompleteRedYellowGreenDefinition(self.tls_id)[0]
        phases = logic.getPhases()
        self.num_phases = len(phases)

        # Valid actions = phases with green anywhere
        greens = []
        for i, ph in enumerate(phases):
            if "G" in ph.state:
                greens.append(i)

        if not greens:
            greens = list(range(self.num_phases))

        self.control_phases = greens

        # Observation = queue + wait per lane + one-hot phase
        self._obs_dim = self.num_lanes * 2 + self.num_phases
        self._n_actions = len(self.control_phases)

    def _get_state(self) -> np.ndarray:
        queues = []
        waits = []

        for lane in self.lanes:
            queues.append(traci.lane.getLastStepHaltingNumber(lane))
            waits.append(traci.lane.getWaitingTime(lane))

        phase = traci.trafficlight.getPhase(self.tls_id)
        phase_oh = np.zeros(self.num_phases, dtype=np.float32)
        if 0 <= phase < self.num_phases:
            phase_oh[phase] = 1.0

        return np.array(queues + waits + phase_oh.tolist(), dtype=np.float32)

    def _compute_reward(self, switched: bool) -> float:
        total_q = sum(traci.lane.getLastStepHaltingNumber(l) for l in self.lanes)
        total_w = sum(traci.lane.getWaitingTime(l) for l in self.lanes)

        r = (
            -self.reward_cfg["queue_weight"] * total_q
            - self.reward_cfg["wait_weight"] * total_w
        )

        if switched:
            r -= self.reward_cfg["switch_penalty"]

        return float(np.clip(r, -1000.0, 0.0))

    def _is_done(self) -> bool:
        if self._episode_steps >= self.max_steps:
            return True
        if traci.simulation.getMinExpectedNumber() <= 0:
            return True
        return False
