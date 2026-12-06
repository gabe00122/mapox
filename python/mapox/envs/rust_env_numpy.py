"""The rust env behind numpy buffers.

Owns the pyo3 env and the host buffers it fills in place: reset/step are plain
host calls that mutate those buffers and hand them back as a TimeStep, no JAX
involved. `rust_env_jax.RustEnvJax` wraps this with io_callbacks for jit.
"""

import json
from functools import cached_property
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from mapox._core import Env as _CoreEnv
from mapox.envs.common import make_obs_spec
from mapox.renderer import GridRenderSettings, GridRenderState
from mapox.specs import DiscreteActionSpec, ObservationSpec
from mapox.timestep import TimeStep
from mapox.vocab import Vocabulary


class RustFindReturnConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_find_return"] = "rust_find_return"

    num_agents: int = 8
    num_flags: int = 1

    width: int = 80
    height: int = 70
    view_width: int = 15
    view_height: int = 15

    mapgen_threshold: float = 0.07
    water_threshold: float = -0.45
    digging_timeout: int = 5
    treasure_reward: float = 1.0


class RustScoutsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_scouts"] = "rust_scouts"

    num_scouts: int = 1
    num_harvesters: int = 1
    num_treasures: int = 12

    width: int = 80
    height: int = 70
    view_width: int = 15
    view_height: int = 15

    mapgen_threshold: float = 0.07
    water_threshold: float = -0.45
    harvesters_move_timeout: int = 5
    digging_timeout: int = 10

    scout_reward: float = 1.0
    harvester_reward: float = 1.0


class RustVideoConfig(BaseModel):
    """Records the wrapped env's render view to mp4 clips with ffmpeg.

    Wraps outside a vector/multi env so there is one encoder per training run,
    not per instance. One post-step frame per recorded step; fps controls
    playback, not training speed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_video"] = "rust_video"

    env: RustEnvConfig = Field(discriminator="env_type")
    # a separate directory per run/worker; existing videos are never overwritten
    output_dir: str = "videos"
    # number of step calls (frames) in each clip
    record_steps: int = 256
    # start-to-start spacing, at least record_steps; None records only one clip
    interval_steps: int | None = 10_000
    # zero-based step index of the first frame: 0 records immediately after
    # the first step
    start_step: int = 0
    fps: int = 30
    # output pixels; both dimensions must be positive and even for
    # H.264/yuv420p
    width: int = 640
    height: int = 480
    # x264 CRF quality: 0 (lossless) to 51; higher compresses more
    crf: int = 23


class RustPacmanConfig(BaseModel):
    """Pac-Man on the classic maze. The maze is fixed, so there are no size
    keys; the view wraps through the side tunnel the way Pac-Man does."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_pacman"] = "rust_pacman"

    view_width: int = 15
    view_height: int = 15

    # start each round on a random pellet instead of the classic spawn
    randomize_starting_position: bool = False
    # each ghost waits uniform [min, max) steps before its first move
    min_start_timeout: int = 0
    max_start_timeout: int = 49
    # steps a power pellet keeps the ghosts frightened
    frightened_time: int = 35
    # scatter/chase flips before the ghosts chase for good
    max_mode_changes: int = 6
    scatter_mode_length: int = 70
    chase_mode_length: int = 140

    pellet_reward: float = 1.0
    ghost_reward: float = 1.0
    death_reward: float = 0.0
    # paid on top of the last pellet's reward when the maze is cleared
    clear_reward: float = 0.0


class RustSurvivalConfig(BaseModel):
    """A generated survival map, rewarding survival and new items."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_survival"] = "rust_survival"

    num_agents: int = 8

    width: int = 40
    height: int = 40
    view_width: int = 15
    view_height: int = 15
    # how far an agent sees around itself in the dark; past it, only lit
    # ground shows
    night_vision_radius: int = 1
    # share of the map that is water (lowest ground) and rock (highest)
    water_fraction: float = 0.10
    rock_fraction: float = 0.15
    # share of the rock that is iron ore, in seams through it
    iron_ore_fraction: float = 0.1
    # share of the land between that is forest (wettest) and scrub (driest);
    # the rest is meadow
    forest_fraction: float = 0.25
    scrub_fraction: float = 0.25

    # scales the reward for staying fed and healthy and the penalty for
    # dying; 0 turns it off
    survival_reward: float = 1.0
    # paid the first time each item enters a survivor's inventory in a life;
    # 0 turns it off, and the metrics count achievements either way
    achievement_reward: float = 1.0


class RustMazeConfig(BaseModel):
    """A generated perfect maze with the spawn where carving started and the
    goal at the end of its deepest branch, the furthest walk from the spawn.
    Agents pass through each other, and reaching the goal sends an agent back
    to the spawn."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_maze"] = "rust_maze"

    num_agents: int = 8

    # maze cells sit on even interior coordinates, so odd sizes use every
    # row and column
    width: int = 15
    height: int = 15
    view_width: int = 15
    view_height: int = 15

    goal_reward: float = 1.0


class RustHideSeekConfig(BaseModel):
    """Hide and seek on a generated map. The seekers start frozen and blind
    while the hiders build walls; a hider in a seeker's sight is spotted,
    paying the seeker and penalising the hider, which then respawns as a new
    agent out of every seeker's sight."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_hide_seek"] = "rust_hide_seek"

    # agent ids run hiders first, then seekers
    num_hiders: int = 2
    num_seekers: int = 2

    width: int = 40
    height: int = 40
    view_width: int = 15
    view_height: int = 15

    mapgen_threshold: float = 0.07
    water_threshold: float = -0.45

    # steps the seekers stand frozen and blind at the start of an episode
    preparation_steps: int = 64
    # walls each hider may build in a life, and each seeker dig in an episode
    hider_walls: int = 8
    seeker_digs: int = 8

    # paid to a seeker for each hider in its sight, and to a hider when spotted
    spot_reward: float = 1.0
    spotted_reward: float = -1.0


class RustMutinyConfig(BaseModel):
    """A social deduction game on a ship. Most of the crew are loyal and win
    by finishing their chores, which are buttons to walk into; a few are
    traitors, who look the same and win by killing the crew down to their own
    number. Only traitors can walk on hiding tiles, which cover them in other
    agents' views. Anyone can call a vote to kick a crew member, at the meeting
    button or by finding a corpse. Colors and roles are dealt afresh each
    game, and an agent's role shows only in its own UI band."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_mutiny"] = "rust_mutiny"

    # everyone aboard, traitors included; at most 10, one for each color
    num_agents: int = 8
    num_traitors: int = 2
    # the ship each game is played on; "random" picks one per game
    map: Literal["random", "frigate", "hauler", "station"] = "random"

    view_width: int = 15
    view_height: int = 15

    # chores each crew member starts with, and the button presses each takes
    chores_per_agent: int = 3
    presses_per_chore: int = 4

    # how far a traitor's attack reaches, diagonals included, and the steps
    # from one attack to its next
    attack_radius: int = 1
    attack_cooldown: int = 30

    # votes each crew member may call with the meeting button, and the steps
    # the button stays off after a game starts or a vote ends
    meetings_per_agent: int = 1
    meeting_cooldown: int = 20
    # steps a vote lasts unless everyone living votes sooner
    vote_steps: int = 30

    # the schedule: the most presses the crew may still owe, all of them for
    # the first schedule_delay steps of play and then fewer at an even pace,
    # down to none schedule_steps later. The crew lose once they owe more.
    # Steps spent in a vote do not count; schedule_steps 0 turns it off.
    schedule_delay: int = 100
    schedule_steps: int = 1000

    # paid to everyone on the winning side of a game, and on the losing side;
    # an agent's rewards over a game sum to one of the two
    win_reward: float = 5.0
    loss_reward: float = -5.0

    # potential-based shaping, paid to the agent that earns it and taken back
    # from it when the game ends: to a crew member over the chores it is
    # dealt, an even share a press; to a traitor per kill; and to everyone
    # who voted for whoever a vote kicks, for kicking one of the other side
    # or (a penalty) one of their own
    chore_reward: float = 3.0
    kill_reward: float = 1.0
    opponent_kicked_reward: float = 1.0
    ally_kicked_reward: float = -1.0


class RustVecConfig(BaseModel):
    """Vectorized copies of one rust env; the rust side steps them in parallel."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_vec"] = "rust_vec"

    num: int = 1
    env: RustEnvConfig = Field(discriminator="env_type")


class RustMultiEnvSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    num: int = 1
    env: RustEnvConfig = Field(discriminator="env_type")


class RustMultiConfig(BaseModel):
    """A batch of rust envs; the rust MultitaskWrapper is the vectorizer."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    env_type: Literal["rust_multi"] = "rust_multi"

    envs: tuple[RustMultiEnvSpec, ...]

    @field_validator("envs", mode="before")
    @classmethod
    def coerce_envs(cls, v):
        # JSON gives list; accept list and turn into tuple
        return tuple(v) if isinstance(v, list) else v


type RustEnvConfig = (
    RustFindReturnConfig
    | RustScoutsConfig
    | RustPacmanConfig
    | RustSurvivalConfig
    | RustMazeConfig
    | RustHideSeekConfig
    | RustMutinyConfig
    | RustVideoConfig
    | RustVecConfig
    | RustMultiConfig
)

# the wrapper configs refer to RustEnvConfig, which includes them: the
# alias above is what makes the forward references resolvable
RustVecConfig.model_rebuild()
RustMultiEnvSpec.model_rebuild()
RustMultiConfig.model_rebuild()


class RustEnvNumpy:
    def __init__(self, config: RustEnvConfig, length: int):
        self._inner = _CoreEnv(config.model_dump_json(), length)

        _, view_width, view_height, channels = self._inner.observation_shape
        self._view_width = view_width
        self._view_height = view_height
        self._obs_shape = (view_width, view_height, channels)

        self._obs_vocab = Vocabulary(self._inner.obs_symbols).freeze()
        self._action_vocab = Vocabulary(self._inner.action_symbols).freeze()
        self._render_settings = self._read_render_settings()

        self._bind_buffers()

    def _read_render_settings(self) -> GridRenderSettings:
        """The current env's map and window layout.

        Read on every mode switch: a multitask wrapper lends its selected
        task's map, not the first task's.
        """
        tile_width, tile_height, view_width, view_height, ui_height = (
            self._inner.render_settings
        )
        return GridRenderSettings(
            obs_vocab=self._obs_vocab,
            tile_width=tile_width,
            tile_height=tile_height,
            view_width=view_width,
            view_height=view_height,
            ui_height=ui_height,
        )

    def _bind_buffers(self) -> None:
        """Size the shared buffers for the env's current agent count.

        Rust reads and writes exactly `num_agents` rows, and `set_enjoy_mode`
        narrows that to one copy of one task, so the buffers are rebound along
        with the mode — the same order the rust `RenderApp` allocates in.
        Whole-batch buffers under a mode are read past the end of the shorter
        array (the vocab wrapper's mask fill is where it trips).
        """
        num_agents = self._inner.num_agents
        num_actions = self._inner.num_actions

        self._obs = np.zeros((num_agents, *self._obs_shape), np.uint16)
        self._time = np.zeros((num_agents,), np.int32)
        self._terminated = np.zeros((num_agents,), np.bool_)
        self._last_action = np.zeros((num_agents,), np.uint16)
        self._reward = np.zeros((num_agents,), np.float32)
        self._action_mask = np.zeros((num_agents, num_actions), np.bool_)
        self._task_ids = np.zeros((num_agents,), np.int32)

        # rust writes into these buffers in place and they never change
        # identity, so the timestep viewing them is built once
        self._timestep = TimeStep(
            # Rust and JAX share uint16 buffers for observations and actions.
            obs=self._obs,
            time=self._time,
            terminated=self._terminated,
            last_action=self._last_action,
            reward=self._reward,
            action_mask=self._action_mask,
            task_ids=self._task_ids,
        )

    @property
    def inner(self) -> _CoreEnv:
        """The raw pyo3 env, for host-side drivers like `mapox._core.enjoy`."""
        return self._inner

    @property
    def buffers(self) -> TimeStep:
        """The shared numpy buffers: the same arrays on every call."""
        return self._timestep

    def reset(self, seed: int) -> TimeStep:
        self._inner.reset(
            int(seed),
            self._obs,
            self._time,
            self._terminated,
            self._last_action,
            self._reward,
            self._action_mask,
            self._task_ids,
        )
        return self._timestep

    def step(self, action: np.ndarray) -> TimeStep:
        self._inner.step(
            np.ascontiguousarray(action, dtype=np.uint16),
            self._obs,
            self._time,
            self._terminated,
            self._last_action,
            self._reward,
            self._action_mask,
            self._task_ids,
        )
        return self._timestep

    @cached_property
    def observation_spec(self) -> ObservationSpec:
        # rust emits the leading OBS_CHANNELS of the canonical 4-channel
        # layout (currently just tile ids), so truncate the canonical spec
        # to the channel count the env actually produces
        full = make_obs_spec(self._view_width, self._view_height, len(self._obs_vocab))
        channels = self._obs.shape[-1]
        if channels > full.shape[-1]:
            raise ValueError(
                f"rust env produces {channels} obs channels, more than the "
                f"{full.shape[-1]} the canonical layout defines"
            )
        assert isinstance(full.max_value, tuple)
        return full._replace(
            shape=(*full.shape[:-1], channels),
            max_value=full.max_value[:channels],
        )

    @cached_property
    def action_spec(self) -> DiscreteActionSpec:
        return DiscreteActionSpec(n=self._inner.num_actions)

    def get_render_settings(self) -> GridRenderSettings:
        return self._render_settings

    def get_render_state(self, state: None = None) -> GridRenderState:
        """The full tile map and agent positions, straight from the rust env.

        The rust env owns its state, so `state` exists for interface symmetry
        with the Python envs and is ignored. Unlike the Python envs' states,
        the map is the unpadded interior, and it already includes the agents.
        """
        tilemap, agent_positions = self._inner.render_state()
        return GridRenderState(tilemap=tilemap, agent_positions=agent_positions)

    @property
    def num_agents(self) -> int:
        return self._inner.num_agents

    @property
    def num_tasks(self) -> int:
        return self._inner.num_tasks

    @property
    def task_names(self) -> list[str]:
        return self._inner.task_names

    @property
    def obs_vocab(self) -> Vocabulary:
        return self._obs_vocab

    @property
    def action_vocab(self) -> Vocabulary:
        return self._action_vocab

    def set_enjoy_mode(self, task_id: int | None) -> None:
        """Restrict stepping to one task, rebinding the buffers to its agents.

        Nothing else changes: the vocabularies are the wrapper's union ones
        either way, and `None` restores the whole batch. Everything the mode
        selects — agent count, map and window layout — is re-read here rather
        than kept from construction.
        """
        self._inner.set_enjoy_mode(task_id)
        self._bind_buffers()
        self._render_settings = self._read_render_settings()

    def consume_metrics(self) -> dict[str, Any]:
        return json.loads(self._inner.consume_metrics())
