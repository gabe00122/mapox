//! Mutiny: a social deduction game on a ship. Most of the crew are loyal and
//! have chores to do; a few are traitors, who look the same and are out to
//! kill them.
//!
//! Each game is dealt afresh: a ship from [`maps`], a color for every crew
//! member, and who the traitors are. Color is all that tells the crew apart,
//! so it is shuffled every game, and an agent's role is shown to it alone, in
//! its UI band.
//!
//! Agents interact with fittings by walking into them:
//!
//! - **Chores.** Every loyal crew member has a queue of chores, each a room
//!   and a number of button presses. The button its chore wants next shows
//!   lit, to it alone; pressing it lights another button in the same room,
//!   and so on until the chore is done and the next one starts in another
//!   room. A pressed button shows as pressed to everyone for a step.
//!   Traitors have no chores and are shown no lit button, but any chore
//!   button a traitor walks into shows as pressed all the same, and counts
//!   for nothing: looking busy is theirs to work out.
//! - **The meeting button** calls a vote. A crew member can call only so
//!   many a game, and no one can for a while after a game starts or a vote
//!   ends; the button shows off to whoever cannot use it.
//! - **A corpse** calls a vote when anyone living walks into it.
//!
//! *Attack* lets a traitor kill every loyal crew member in sight within
//! `attack_radius` cells, in all directions at once, and then has to cool down.
//! A traitor can walk onto hiding tiles, which cover its sprite in every
//! agent's view, its own included. Adjacent hiding tiles can form a passage.
//! Traitors can still act normally from these tiles and block other
//! traitors' movement.
//!
//! The dead leave a corpse where they fell and are out of the game: off the
//! map, shown a blank observation, and able to do nothing. A dead crew
//! member's unfinished chores pass to the living.
//!
//! A vote takes everyone to the vote room, where no one can attack and the
//! living walk through each other. Each living crew member has a button
//! there in its color, and walking into one casts a vote to kick its owner,
//! shown at once in the count beside the button; there is a skip button too.
//! Whoever called the vote, with the meeting button or by walking into a
//! corpse, is marked behind its count for as long as the vote lasts.
//! The vote ends when everyone living has voted or its time runs out.
//! Whoever has the most votes is kicked, unless that is a tie or no more
//! than the skips, and dies without leaving a corpse. Then everyone goes
//! back to where they started the game, the corpses are cleared away, and
//! the attack and meeting cooldowns start over.
//!
//! The crew win when the chores are done or, if any traitors were dealt,
//! when no traitor is left; the traitors win when they are as many as the
//! loyal crew still alive, or when the crew fall behind schedule. The
//! schedule is the most presses the crew may still owe: all they were dealt
//! until `schedule_delay` steps into a game, and from then one fewer at an
//! even pace, down to none `schedule_steps` later. Owing more than it allows loses the game, so
//! waiting loses it for the crew. A press made early stays made, so being
//! ahead of schedule costs nothing and is time in hand. Steps spent in a
//! vote do not count against it, and a kill does not move it: the dead
//! crew's chores still have to be done on time by whoever is left.
//! Everyone is flagged terminated, and the next game starts at once; the
//! episode itself runs until `length`, like every env here.
//!
//! The only reward a game is worth is its result, shared by a side: the win
//! reward to everyone on the side that wins, dead or alive, and the loss
//! reward to everyone on the other. On the way there an agent is paid for
//! what it does itself, as potential-based shaping: for pressing a lit
//! button, for each crew member its attack kills, and when a vote kicks
//! whoever it voted for, which pays if that was someone on the other side
//! and costs if it was one of its own. The env keeps count of the shaping
//! each agent has been paid and takes it all back on the game's last step,
//! so that over a game an agent's rewards sum to exactly the win reward or
//! the loss reward, whatever it did, or to nothing if the episode cut the
//! game short. The shaping changes how soon a way of winning is found, and
//! not which is worth finding.
//!
//! The UI band's top row is the agent's role, then for a traitor its fellow
//! traitors as they look (as corpses once dead), and at the right the count
//! of loyal crew dead and of traitors dead. The row beneath is the button
//! presses the crew still owe, then the most the schedule lets them owe by
//! now, then a traitor's attack cooldown or, for a loyal crew member outside
//! a vote, an arrow pointing the way to the button its chore wants next,
//! however far off, to the nearest eighth of a turn. At the right, while a
//! vote is on, are the steps it has left.
//!
//! Beside the vote room the bird's-eye view shows the manifest, a board that
//! is on no map an agent sees: the button presses the crew still owe, the
//! most the schedule lets them owe, and under those everyone aboard in order
//! of agent id, down one column and then the next. Each is drawn as it looks, or as its corpse once dead, with the
//! traitor's mark beside it if it is one, and then the meeting button: on
//! while it has a vote left to call, and off once it has called them all.

mod maps;

use std::collections::VecDeque;

use ndarray::{Array2, ArrayViewMut2, s};
use rand::{RngExt, SeedableRng, rngs::SmallRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};

pub use maps::MutinyMap;
use maps::{MAX_ROOMS, SHIPS, Ship};

use crate::{
    env::Environment,
    envs::common::{
        Direction, Position, UI_HEIGHT,
        fov::{self, ViewTile},
        ui::write_number,
        vocab_enum::VocabEnum,
    },
    render::env::{GridRenderSettings, GridRenderState},
    spec::{ActionSpec, ObservationSpec},
    symbols::{
        AGENT_CREW, MOVE_DOWN, MOVE_LEFT, MOVE_RIGHT, MOVE_UP, NOOP, PRIMARY_ACTION,
        TILE_CHORE_BUTTON, TILE_CHORE_BUTTON_LIT, TILE_CHORE_BUTTON_PRESSED, TILE_CORPSES,
        TILE_EMPTY, TILE_HIDING_SPOT, TILE_MASK, TILE_MEETING_BUTTON, TILE_MEETING_BUTTON_OFF,
        TILE_SKIP_BUTTON, TILE_UI, TILE_VOTE_BUTTONS, TILE_WALL, UI_ARROWS, UI_ATTACK, UI_CALLER,
        UI_CHORES, UI_DEAD_CREW, UI_DEAD_TRAITORS, UI_DIGITS, UI_ROLE_CREW, UI_ROLE_TRAITOR,
        UI_VOTE,
    },
    timestep::TimeStepMut,
    vocab::{VocabId, Vocabulary},
    vocab_enum,
};

/// Most agents a game takes: one for each color.
pub const MAX_CREW: usize = AGENT_CREW.len();

/// Where the dead are: on no cell of the map, in its coordinates or the
/// bird's-eye view's.
const OFF_MAP: Position = Position { x: -1, y: -1 };

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MutinyConfig {
    /// Everyone aboard, traitors included; at most [`MAX_CREW`].
    pub num_agents: usize,
    /// How many of them are dealt the traitor's role each game. With 0, the
    /// game plays out on the chores and schedule alone.
    pub num_traitors: usize,
    pub map: MutinyMap,

    pub view_width: i32,
    pub view_height: i32,

    /// Chores each crew member starts a game with, each in a different room
    /// while the ship has rooms to spare.
    pub chores_per_agent: u32,
    /// Button presses a chore takes.
    pub presses_per_chore: u32,

    /// How far an attack reaches, in cells, diagonals included.
    pub attack_radius: i32,
    /// Steps from one attack to the traitor's next, and from the start of a
    /// game or the end of a vote to its first.
    pub attack_cooldown: u32,

    /// Votes each crew member may call with the meeting button in a game.
    /// Walking into a corpse calls one regardless.
    pub meetings_per_agent: u32,
    /// Steps the meeting button stays off after a game starts or a vote ends.
    pub meeting_cooldown: u32,
    /// Steps a vote lasts, unless everyone living votes sooner.
    pub vote_steps: u32,

    /// Steps of play before the schedule starts to tighten: time to walk to
    /// a first chore. Steps spent in a vote are not steps of play.
    pub schedule_delay: u32,
    /// Steps of play over which the schedule then runs down, at an even
    /// pace, from every press the crew were dealt to none. The crew lose
    /// the game once they owe more presses than it allows. 0 for no
    /// schedule, and a game that waiting wins for no one.
    pub schedule_steps: u32,

    /// Paid to everyone on the side that wins a game, dead or alive, and
    /// [`loss_reward`](Self::loss_reward) to everyone on the other. An
    /// agent's rewards over a game sum to one of the two.
    pub win_reward: f32,
    pub loss_reward: f32,

    // The rest are potential-based shaping, paid to the agent that earns
    // them and taken back from it when the game ends.
    /// Paid to a crew member over the chores it is dealt: each press of its
    /// lit button pays it an even share. Chores it inherits from the dead
    /// pay the same a press, on top.
    pub chore_reward: f32,
    /// Paid to a traitor for each crew member its attack kills.
    pub kill_reward: f32,
    /// Paid to everyone who voted for whoever a vote kicks, if that was
    /// someone on the other side.
    pub opponent_kicked_reward: f32,
    /// Paid to everyone who voted for whoever a vote kicks, if that was
    /// someone on their own side: a penalty, so negative.
    pub ally_kicked_reward: f32,
}

impl Default for MutinyConfig {
    fn default() -> Self {
        Self {
            num_agents: 8,
            num_traitors: 2,
            map: MutinyMap::Random,
            view_width: 15,
            view_height: 15,
            chores_per_agent: 3,
            presses_per_chore: 4,
            attack_radius: 1,
            attack_cooldown: 30,
            meetings_per_agent: 1,
            meeting_cooldown: 20,
            vote_steps: 30,
            schedule_delay: 100,
            schedule_steps: 1000,
            win_reward: 5.0,
            loss_reward: -5.0,
            chore_reward: 3.0,
            kill_reward: 1.0,
            opponent_kicked_reward: 1.0,
            ally_kicked_reward: -1.0,
        }
    }
}

vocab_enum!(MutinyObs {
    UI => TILE_UI,
    Mask => TILE_MASK,
    TileEmpty => TILE_EMPTY,
    TileWall => TILE_WALL,
    ChoreButton => TILE_CHORE_BUTTON,
    ChoreButtonLit => TILE_CHORE_BUTTON_LIT,
    ChoreButtonPressed => TILE_CHORE_BUTTON_PRESSED,
    MeetingButton => TILE_MEETING_BUTTON,
    MeetingButtonOff => TILE_MEETING_BUTTON_OFF,
    HidingSpot => TILE_HIDING_SPOT,
    SkipButton => TILE_SKIP_BUTTON,
    Crew0 => AGENT_CREW[0],
    Crew1 => AGENT_CREW[1],
    Crew2 => AGENT_CREW[2],
    Crew3 => AGENT_CREW[3],
    Crew4 => AGENT_CREW[4],
    Crew5 => AGENT_CREW[5],
    Crew6 => AGENT_CREW[6],
    Crew7 => AGENT_CREW[7],
    Crew8 => AGENT_CREW[8],
    Crew9 => AGENT_CREW[9],
    Corpse0 => TILE_CORPSES[0],
    Corpse1 => TILE_CORPSES[1],
    Corpse2 => TILE_CORPSES[2],
    Corpse3 => TILE_CORPSES[3],
    Corpse4 => TILE_CORPSES[4],
    Corpse5 => TILE_CORPSES[5],
    Corpse6 => TILE_CORPSES[6],
    Corpse7 => TILE_CORPSES[7],
    Corpse8 => TILE_CORPSES[8],
    Corpse9 => TILE_CORPSES[9],
    VoteButton0 => TILE_VOTE_BUTTONS[0],
    VoteButton1 => TILE_VOTE_BUTTONS[1],
    VoteButton2 => TILE_VOTE_BUTTONS[2],
    VoteButton3 => TILE_VOTE_BUTTONS[3],
    VoteButton4 => TILE_VOTE_BUTTONS[4],
    VoteButton5 => TILE_VOTE_BUTTONS[5],
    VoteButton6 => TILE_VOTE_BUTTONS[6],
    VoteButton7 => TILE_VOTE_BUTTONS[7],
    VoteButton8 => TILE_VOTE_BUTTONS[8],
    VoteButton9 => TILE_VOTE_BUTTONS[9],
    Digit0 => UI_DIGITS[0],
    Digit1 => UI_DIGITS[1],
    Digit2 => UI_DIGITS[2],
    Digit3 => UI_DIGITS[3],
    Digit4 => UI_DIGITS[4],
    Digit5 => UI_DIGITS[5],
    Digit6 => UI_DIGITS[6],
    Digit7 => UI_DIGITS[7],
    Digit8 => UI_DIGITS[8],
    Digit9 => UI_DIGITS[9],
    UiRoleCrew => UI_ROLE_CREW,
    UiRoleTraitor => UI_ROLE_TRAITOR,
    UiDeadCrew => UI_DEAD_CREW,
    UiDeadTraitors => UI_DEAD_TRAITORS,
    UiChores => UI_CHORES,
    UiAttack => UI_ATTACK,
    UiVote => UI_VOTE,
    UiCaller => UI_CALLER,
    ArrowUp => UI_ARROWS[0],
    ArrowUpRight => UI_ARROWS[1],
    ArrowRight => UI_ARROWS[2],
    ArrowDownRight => UI_ARROWS[3],
    ArrowDown => UI_ARROWS[4],
    ArrowDownLeft => UI_ARROWS[5],
    ArrowLeft => UI_ARROWS[6],
    ArrowUpLeft => UI_ARROWS[7],
});

const DIGIT_TILES: [MutinyObs; 10] = [
    MutinyObs::Digit0,
    MutinyObs::Digit1,
    MutinyObs::Digit2,
    MutinyObs::Digit3,
    MutinyObs::Digit4,
    MutinyObs::Digit5,
    MutinyObs::Digit6,
    MutinyObs::Digit7,
    MutinyObs::Digit8,
    MutinyObs::Digit9,
];

impl MutinyObs {
    /// The tile `offset` places on from `first`, for the runs the vocab
    /// keeps in order: ten by color, and the eight arrows.
    fn nth(first: MutinyObs, offset: u8) -> MutinyObs {
        MutinyObs::TABLE[first as usize + usize::from(offset)]
    }

    fn crew(color: u8) -> MutinyObs {
        Self::nth(MutinyObs::Crew0, color)
    }

    fn corpse(color: u8) -> MutinyObs {
        Self::nth(MutinyObs::Corpse0, color)
    }

    fn vote_button(color: u8) -> MutinyObs {
        Self::nth(MutinyObs::VoteButton0, color)
    }

    /// The arrow pointing along `offset`, to the nearest eighth of a turn.
    fn arrow(offset: Position) -> MutinyObs {
        // eighths of a turn clockwise from up; no offset between two cells
        // falls on the line between two arrows
        let turn = f64::from(offset.x).atan2(f64::from(offset.y)) / std::f64::consts::FRAC_PI_4;
        Self::nth(MutinyObs::ArrowUp, turn.round().rem_euclid(8.0) as u8)
    }

    fn is_crew(self) -> bool {
        (MutinyObs::Crew0 as u16..=MutinyObs::Crew9 as u16).contains(&(self as u16))
    }

    fn is_corpse(self) -> bool {
        (MutinyObs::Corpse0 as u16..=MutinyObs::Corpse9 as u16).contains(&(self as u16))
    }
}

impl ViewTile for MutinyObs {
    const MASK: Self = MutinyObs::Mask;

    /// Only the hull blocks sight: the fittings, the dead and the vote
    /// room's boards are seen over.
    fn opaque(self) -> bool {
        self == MutinyObs::TileWall
    }
}

vocab_enum!(MutinyAction {
    MoveUp => MOVE_UP,
    MoveRight => MOVE_RIGHT,
    MoveDown => MOVE_DOWN,
    MoveLeft => MOVE_LEFT,
    Noop => NOOP,
    Attack => PRIMARY_ACTION,
});

const STEPS: [Direction; 4] = [
    Direction::Up,
    Direction::Right,
    Direction::Down,
    Direction::Left,
];

impl MutinyAction {
    /// The cell-to-cell step a move action takes.
    fn step(self) -> Option<Position> {
        use MutinyAction::*;
        match self {
            MoveUp | MoveRight | MoveDown | MoveLeft => Some(STEPS[self as usize].to_pos()),
            Noop | Attack => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Crew,
    Traitor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Alive,
    Dead,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ballot {
    Skip,
    /// A vote to kick the agent with this id.
    Kick(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Play,
    Vote { steps_left: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Chore {
    room: usize,
    presses_left: u32,
}

#[derive(Debug, Clone)]
struct Member {
    role: Role,
    color: u8,
    status: Status,
    /// [`OFF_MAP`] once it is dead.
    position: Position,
    /// Where it starts the game, and comes back to after every vote.
    spawn: Position,
    /// The front chore is the one it is on.
    chores: VecDeque<Chore>,
    /// The button its chore wants pressed next.
    lit: Option<Position>,
    /// The button it pressed last, which the next one lit is never.
    pressed: Option<Position>,
    attack_cooldown: u32,
    meetings_left: u32,
    /// What it has voted in the vote that is on.
    ballot: Option<Ballot>,
    /// The shaping it has been paid this game, to take back at the end.
    shaped: f32,
}

impl Member {
    fn alive(&self) -> bool {
        self.status != Status::Dead
    }
}

/// The vote room, drawn top row first. `0`-`9` are the vote buttons by color,
/// `s` the skip button, `t` the count of votes for the button beside it, `c`
/// the mark of whoever called the vote, behind its count, and `_` a blank.
/// Those make up a board along each side of the room, none of which blocks
/// sight, so every cell of the floor sees every button, count and mark.
const VOTE_ROOM: [&str; 12] = [
    "########", "#cccccc#", "#tttttt#", "#012345#", "#......#", "#......#", "#......#", "#......#",
    "#6789_s#", "#tttt_t#", "#cccc__#", "########",
];
const VOTE_WIDTH: i32 = VOTE_ROOM[0].len() as i32;
const VOTE_HEIGHT: i32 = VOTE_ROOM.len() as i32;
/// Rows of [`VOTE_ROOM`] the two banks of buttons are in, counted from its
/// bottom as map y is. Each bank's counts are the row behind it, and its
/// caller marks the row behind that.
const VOTE_TOP_BANK: i32 = 8;
const VOTE_BOTTOM_BANK: i32 = 3;
/// Colors with a button in the top bank; the rest are in the bottom one.
const VOTE_TOP_COLORS: u8 = 6;
const VOTE_SKIP_X: i32 = 6;
const VOTE_FLOOR: std::ops::RangeInclusive<i32> = 4..=7;
/// Rows of the two boards, each a bank with the counts and the caller marks
/// behind it.
const VOTE_BOARDS: [i32; 6] = [1, 2, 3, 8, 9, 10];

/// Size of the manifest, the board the bird's-eye view shows left of the vote
/// room: the presses the crew still owe along its top, the most the schedule
/// lets them owe under that, then [`MANIFEST_ROWS`] rows of agents in each
/// of two columns.
const MANIFEST_WIDTH: i32 = 7;
const MANIFEST_HEIGHT: i32 = 2 + MANIFEST_ROWS;
const MANIFEST_ROWS: i32 = MAX_CREW.div_ceil(2) as i32;
/// Cells from one column of agents to the next: the agent, its role, its
/// meeting button, and a gap.
const MANIFEST_COLUMN: i32 = 4;

/// Where things are on the padded grid: the ship above, the vote room below.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    /// Hull around the interior, half a view each way, so a view window
    /// never leaves the grid.
    pad: Position,
    /// Size of the interior: the largest ship the config can deal, on top of
    /// the vote room.
    inner: Position,
    /// Tallest ship the config can deal.
    ship_height: i32,
    /// Bottom-left corner of the vote room.
    vote_origin: Position,
}

impl Geometry {
    fn new(config: &MutinyConfig) -> Self {
        let ships = config.map.ship().map_or(&SHIPS[..], std::slice::from_ref);
        let ship_width = ships.iter().map(Ship::width).max().unwrap();
        let ship_height = ships.iter().map(Ship::height).max().unwrap();

        let pad = Position::new(config.view_width / 2, config.view_height / 2);
        let inner = Position::new(ship_width.max(VOTE_WIDTH), ship_height + VOTE_HEIGHT);
        Self {
            pad,
            inner,
            ship_height,
            vote_origin: pad + Position::new((inner.x - VOTE_WIDTH) / 2, 0),
        }
    }

    fn grid(&self) -> (usize, usize) {
        let size = self.inner + self.pad * 2;
        (size.x as usize, size.y as usize)
    }

    /// The grid cell of column `x` of row `row` of `ship`'s drawing. The
    /// ship is centred in the space the largest one fills.
    fn ship_cell(&self, ship: &Ship, x: i32, row: i32) -> Position {
        let left = (self.inner.x - ship.width()) / 2;
        let bottom = VOTE_HEIGHT + (self.ship_height - ship.height()) / 2;
        self.pad + Position::new(left + x, bottom + ship.height() - 1 - row)
    }

    fn vote_button(&self, color: u8) -> Position {
        let (x, y) = if color < VOTE_TOP_COLORS {
            (1 + i32::from(color), VOTE_TOP_BANK)
        } else {
            (1 + i32::from(color - VOTE_TOP_COLORS), VOTE_BOTTOM_BANK)
        };
        self.vote_origin + Position::new(x, y)
    }

    fn skip_button(&self) -> Position {
        self.vote_origin + Position::new(VOTE_SKIP_X, VOTE_BOTTOM_BANK)
    }

    /// The step from a vote or skip `button` to the cell behind it, away
    /// from the floor.
    fn behind(&self, button: Position) -> Position {
        if button.y - self.vote_origin.y == VOTE_TOP_BANK {
            Position::new(0, 1)
        } else {
            Position::new(0, -1)
        }
    }

    /// The count for a vote or skip `button`: the cell behind it.
    fn tally(&self, button: Position) -> Position {
        button + self.behind(button)
    }

    /// Where the owner of a vote `button` is marked as having called the
    /// vote: the cell behind its count.
    fn caller_mark(&self, button: Position) -> Position {
        button + self.behind(button) * 2
    }

    /// The cell of the bird's-eye view, which leaves off the padding, at
    /// column `x` of row `row` of the manifest, rows counted from its top.
    /// The manifest backs onto the vote room's left wall, its top row level
    /// with the top of the vote room's boards.
    fn manifest_cell(&self, x: i32, row: i32) -> Position {
        let vote_room = self.vote_origin - self.pad;
        vote_room + Position::new(x - MANIFEST_WIDTH, VOTE_HEIGHT - 2 - row)
    }

    /// The `index`th cell of the vote room's floor, filling it row by row.
    fn vote_floor(&self, index: usize) -> Position {
        let width = VOTE_WIDTH - 2;
        let index = index as i32;
        self.vote_origin + Position::new(1 + index % width, VOTE_FLOOR.start() + index / width)
    }
}

#[derive(Debug, Clone)]
struct MutinyState {
    rng: SmallRng,
    members: Vec<Member>,
    order: Vec<usize>, // agent turn order
    time: usize,       // steps into the episode
    game_time: u32,    // steps into the game
    play_time: u32,    // those of them spent outside a vote
    phase: Phase,

    base_map: Array2<MutinyObs>, // the ship and its fittings
    /// The base map with living agents, corpses, recent chore presses, and
    /// the vote room's buttons, counts and caller marks. Hiding tiles cover
    /// their occupants when drawing observations.
    map: Array2<MutinyObs>,

    rooms: Vec<Vec<Position>>, // chore buttons by room; the ship's rooms come first
    num_rooms: usize,
    meeting_button: Position,
    spawns: Vec<Position>,
    by_color: [Option<usize>; MAX_CREW], // who wears each color this game

    corpses: Vec<Position>,
    pressed: Vec<Position>, // chore buttons pressed on the last step
    slain: Vec<usize>,      // killed so far this step
    /// Who called a vote this step, and then through the vote they called.
    callers: Vec<usize>,
    meeting_cooldown: u32,
    /// Presses the loyal crew were dealt between them, and those they
    /// still owe.
    chores_dealt: u32,
    chores_left: u32,
    dead_crew: u32,
    dead_traitors: u32,
}

#[derive(Debug, Default, Clone)]
struct MutinyMetrics {
    games: f64,
    crew_reward: f64,
    traitor_reward: f64,
    /// Shaping the games that ended had paid each side before taking it back.
    crew_shaping: f64,
    traitor_shaping: f64,
    wins_by_chores: f64,
    wins_by_vote: f64,
    traitor_wins: f64,
    /// Those of the traitors' wins that the schedule handed them.
    behind_schedule: f64,
    game_steps: f64,
    presses: f64,
    kills: f64,
    meetings: f64,
    kicked_crew: f64,
    kicked_traitors: f64,
}

/// How a game ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ending {
    /// The crew pressed every button they owed.
    ChoresDone,
    /// No traitor is left, in a game that dealt any.
    TraitorsGone,
    /// The traitors are as many as the loyal crew alive.
    Overrun,
    /// The crew owe more presses than the schedule allows.
    BehindSchedule,
}

impl Ending {
    fn winner(self) -> Role {
        match self {
            Ending::ChoresDone | Ending::TraitorsGone => Role::Crew,
            Ending::Overrun | Ending::BehindSchedule => Role::Traitor,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Mutiny {
    pub config: MutinyConfig,
    state: MutinyState,
    metrics: MutinyMetrics,

    // max steps for a single episode
    length: usize,
    geometry: Geometry,

    obs_spec: ObservationSpec,
    action_spec: ActionSpec,

    obs_vocab: Vocabulary,
    action_vocab: Vocabulary,
}

/// Overwrites the cell of `view` showing `position`, if the viewer can see
/// it. `origin` is the map position of the view's first cell.
fn overlay(
    view: &mut ArrayViewMut2<'_, VocabId>,
    origin: Position,
    position: Position,
    tile: MutinyObs,
) {
    let cell = position - origin;
    let (width, height) = view.dim();
    if (0..width as i32).contains(&cell.x)
        && (0..height as i32).contains(&cell.y)
        && view[cell.idx()] != VocabId::from(MutinyObs::Mask)
    {
        view[cell.idx()] = tile.into();
    }
}

impl Mutiny {
    pub fn new(config: &MutinyConfig, length: usize) -> Self {
        assert!(
            (1..=MAX_CREW).contains(&config.num_agents),
            "mutiny takes 1 to {MAX_CREW} agents, one for each color"
        );
        assert!(
            config.num_traitors <= config.num_agents,
            "there are more traitors than agents"
        );
        assert!(
            config.chores_per_agent > 0 && config.presses_per_chore > 0,
            "a crew member needs a chore to do"
        );
        // the band's rows: role, fellow traitors, then the two death counts;
        // and chores, schedule, attack cooldown, then a vote's steps left
        let band = (6 + config.num_traitors as i32).max(15);
        assert!(
            config.view_width >= band,
            "the UI band needs a view at least {band} wide"
        );
        let geometry = Geometry::new(config);
        assert!(
            (0..=geometry.pad.x.min(geometry.pad.y)).contains(&config.attack_radius),
            "an attack reaches no further than half a view"
        );

        let action_vocab = MutinyAction::vocab();
        let obs_vocab = MutinyObs::vocab();
        let view_height = config.view_height + UI_HEIGHT as i32;
        let obs_spec = ObservationSpec::new(config.view_width, view_height, obs_vocab.len());
        let action_spec = ActionSpec::new(action_vocab.len());

        Self {
            config: config.clone(),
            state: MutinyState {
                rng: SmallRng::seed_from_u64(0),
                members: Vec::with_capacity(config.num_agents),
                order: (0..config.num_agents).collect(),
                time: 0,
                game_time: 0,
                play_time: 0,
                phase: Phase::Play,
                base_map: Array2::from_elem(geometry.grid(), MutinyObs::TileWall),
                map: Array2::from_elem(geometry.grid(), MutinyObs::TileWall),
                rooms: vec![Vec::new(); MAX_ROOMS],
                num_rooms: 0,
                meeting_button: Position::default(),
                spawns: Vec::new(),
                by_color: [None; MAX_CREW],
                corpses: Vec::new(),
                pressed: Vec::new(),
                slain: Vec::new(),
                callers: Vec::new(),
                meeting_cooldown: 0,
                chores_dealt: 0,
                chores_left: 0,
                dead_crew: 0,
                dead_traitors: 0,
            },
            metrics: MutinyMetrics::default(),
            length,
            geometry,
            obs_spec,
            action_spec,
            obs_vocab,
            action_vocab,
        }
    }

    /// Deals a new game: a ship, and everyone's color, role, start cell and
    /// chores.
    fn new_game(&mut self) {
        let ship = match self.config.map.ship() {
            Some(ship) => ship,
            None => &SHIPS[self.state.rng.random_range(0..SHIPS.len())],
        };
        self.lay_out(ship);

        let state = &mut self.state;
        let num_agents = self.config.num_agents;

        let mut colors: [u8; MAX_CREW] = std::array::from_fn(|color| color as u8);
        colors.shuffle(&mut state.rng);
        // the first few of a shuffle of the crew are the traitors
        let mut dealt: Vec<usize> = (0..num_agents).collect();
        dealt.shuffle(&mut state.rng);
        let traitors = &dealt[..self.config.num_traitors];
        state.spawns.shuffle(&mut state.rng);

        state.by_color = [None; MAX_CREW];
        state.members.clear();
        for id in 0..num_agents {
            let spawn = state.spawns[id];
            state.by_color[usize::from(colors[id])] = Some(id);
            state.members.push(Member {
                role: if traitors.contains(&id) {
                    Role::Traitor
                } else {
                    Role::Crew
                },
                color: colors[id],
                status: Status::Alive,
                position: spawn,
                spawn,
                chores: VecDeque::new(),
                lit: None,
                pressed: None,
                attack_cooldown: self.config.attack_cooldown,
                meetings_left: self.config.meetings_per_agent,
                ballot: None,
                shaped: 0.0,
            });
        }

        // each crew member's chores are in different rooms, until the ship
        // runs out of rooms and the list goes round again
        let mut rooms: Vec<usize> = (0..state.num_rooms).collect();
        state.chores_left = 0;
        for member in &mut state.members {
            if member.role != Role::Crew {
                continue;
            }
            rooms.shuffle(&mut state.rng);
            for chore in 0..self.config.chores_per_agent as usize {
                member.chores.push_back(Chore {
                    room: rooms[chore % rooms.len()],
                    presses_left: self.config.presses_per_chore,
                });
            }
            state.chores_left += self.config.chores_per_agent * self.config.presses_per_chore;
        }
        state.chores_dealt = state.chores_left;

        state.game_time = 0;
        state.play_time = 0;
        state.phase = Phase::Play;
        state.corpses.clear();
        state.pressed.clear();
        state.slain.clear();
        state.callers.clear();
        state.meeting_cooldown = self.config.meeting_cooldown;
        state.dead_crew = 0;
        state.dead_traitors = 0;

        for id in 0..num_agents {
            self.light_next(id);
        }
        self.paint_members();
        self.paint_vote_panel();
    }

    /// Draws `ship` and the vote room's floor onto the base map, and notes
    /// where the ship's fittings are.
    fn lay_out(&mut self, ship: &Ship) {
        let state = &mut self.state;
        state.base_map.fill(MutinyObs::TileWall);
        state.spawns.clear();
        for room in &mut state.rooms {
            room.clear();
        }

        for (row, line) in ship.rows.iter().enumerate() {
            for (x, tile) in line.bytes().enumerate() {
                let position = self.geometry.ship_cell(ship, x as i32, row as i32);
                state.base_map[position.idx()] = match tile {
                    b'.' => MutinyObs::TileEmpty,
                    b'S' => {
                        state.spawns.push(position);
                        MutinyObs::TileEmpty
                    }
                    b'M' => {
                        state.meeting_button = position;
                        MutinyObs::MeetingButton
                    }
                    b'H' => MutinyObs::HidingSpot,
                    b'a'..=b'h' => {
                        state.rooms[usize::from(tile - b'a')].push(position);
                        MutinyObs::ChoreButton
                    }
                    _ => MutinyObs::TileWall,
                };
            }
        }
        state.num_rooms = state.rooms.iter().filter(|room| !room.is_empty()).count();

        for index in 0..((VOTE_WIDTH - 2) * VOTE_FLOOR.count() as i32) as usize {
            state.base_map[self.geometry.vote_floor(index).idx()] = MutinyObs::TileEmpty;
        }
        // the boards are blank until a vote sets them out
        for y in VOTE_BOARDS {
            for x in 1..VOTE_WIDTH - 1 {
                let cell = self.geometry.vote_origin + Position::new(x, y);
                state.base_map[cell.idx()] = MutinyObs::UI;
            }
        }
        state.map.assign(&state.base_map);
    }

    /// Draws every living agent onto the map.
    fn paint_members(&mut self) {
        let state = &mut self.state;
        for member in &state.members {
            if member.status == Status::Alive {
                state.map[member.position.idx()] = MutinyObs::crew(member.color);
            }
        }
    }

    /// Lifts every living agent off the map.
    fn erase_members(&mut self) {
        let state = &mut self.state;
        for member in &state.members {
            if member.status == Status::Alive {
                state.map[member.position.idx()] = state.base_map[member.position.idx()];
            }
        }
    }

    /// Sets out the vote room's buttons with their counts at zero: a button
    /// for each living crew member, the corpse of each dead one where its
    /// button was, and a blank for the colors no one wears. Whoever called
    /// the vote is marked behind its count, even if it died on the step it
    /// called it.
    fn paint_vote_panel(&mut self) {
        let state = &mut self.state;
        for color in 0..MAX_CREW as u8 {
            let button = self.geometry.vote_button(color);
            let wearer = state.by_color[usize::from(color)];
            let (tile, count) = match wearer {
                Some(id) if state.members[id].alive() => {
                    (MutinyObs::vote_button(color), MutinyObs::Digit0)
                }
                Some(_) => (MutinyObs::corpse(color), MutinyObs::UI),
                None => (MutinyObs::UI, MutinyObs::UI),
            };
            let mark = match wearer {
                Some(id) if state.callers.contains(&id) => MutinyObs::UiCaller,
                _ => MutinyObs::UI,
            };
            state.map[button.idx()] = tile;
            state.map[self.geometry.tally(button).idx()] = count;
            state.map[self.geometry.caller_mark(button).idx()] = mark;
        }
        let skip = self.geometry.skip_button();
        state.map[skip.idx()] = MutinyObs::SkipButton;
        state.map[self.geometry.tally(skip).idx()] = MutinyObs::Digit0;
    }

    /// Lights the button `id`'s front chore wants next: any button in the
    /// chore's room but the one it just pressed.
    fn light_next(&mut self, id: usize) {
        let state = &mut self.state;
        let member = &mut state.members[id];
        member.lit = member.chores.front().map(|chore| {
            let pressed = member.pressed;
            let mut buttons = state.rooms[chore.room]
                .iter()
                .filter(|&&button| Some(button) != pressed);
            let pick = state.rng.random_range(0..buttons.clone().count());
            *buttons.nth(pick).expect("a room has a second button")
        });
    }

    /// Whether `id` could call a vote with the meeting button.
    fn can_call(&self, id: usize) -> bool {
        let member = &self.state.members[id];
        self.state.phase == Phase::Play
            && self.state.meeting_cooldown == 0
            && member.status == Status::Alive
            && member.meetings_left > 0
    }

    /// Calls `strike` with every loyal crew member an attack by `id` would
    /// kill: those in the open within `attack_radius` cells that `id` has a
    /// line of sight to. No one, unless `id` is a traitor able to attack.
    fn for_each_victim(&self, id: usize, mut strike: impl FnMut(usize)) {
        let state = &self.state;
        let attacker = &state.members[id];
        if state.phase != Phase::Play
            || attacker.role != Role::Traitor
            || attacker.status != Status::Alive
            || attacker.attack_cooldown > 0
        {
            return;
        }

        let radius = self.config.attack_radius;
        let reach = (2 * radius + 1) as usize;
        let center = Position::new(radius, radius);
        let origin = attacker.position - center;
        fov::shadowcast(
            center,
            (reach, reach),
            |cell| !state.map[(origin + cell).idx()].opaque(),
            |cell| {
                let position = origin + cell;
                if !state.map[position.idx()].is_crew() {
                    return;
                }
                let victim = state.members.iter().position(|member| {
                    member.status == Status::Alive
                        && member.role == Role::Crew
                        && member.position == position
                });
                if let Some(victim) = victim {
                    strike(victim);
                }
            },
        );
    }

    /// Passes a dead crew member's unfinished chores to the living, each to
    /// whoever then owes the fewest presses.
    fn hand_on_chores(&mut self, id: usize) {
        let chores = std::mem::take(&mut self.state.members[id].chores);
        self.state.members[id].lit = None;
        for chore in chores {
            let heir = self
                .state
                .members
                .iter()
                .enumerate()
                .filter(|(_, member)| member.role == Role::Crew && member.alive())
                .min_by_key(|(_, member)| {
                    member
                        .chores
                        .iter()
                        .map(|chore| chore.presses_left)
                        .sum::<u32>()
                })
                .map(|(heir, _)| heir);
            // with no one left to inherit, the game is over anyway
            let Some(heir) = heir else { break };

            self.state.members[heir].chores.push_back(chore);
            if self.state.members[heir].lit.is_none() {
                self.light_next(heir);
            }
        }
    }

    /// Kills `id` and takes it off the map; the cell it stood on is left to
    /// the caller.
    fn die(&mut self, id: usize) {
        let member = &mut self.state.members[id];
        member.status = Status::Dead;
        member.position = OFF_MAP;
        match member.role {
            Role::Crew => self.state.dead_crew += 1,
            Role::Traitor => self.state.dead_traitors += 1,
        }
        self.hand_on_chores(id);
    }

    /// A living agent's move into `target` outside a vote: a step onto open
    /// deck or an accessible hiding tile, or an interaction with a fitting.
    fn walk(&mut self, id: usize, target: Position, timestep: &mut TimeStepMut) {
        let state = &mut self.state;
        let member = &mut state.members[id];
        let tile = state.map[target.idx()];

        if tile == MutinyObs::TileEmpty
            || (tile == MutinyObs::HidingSpot && member.role == Role::Traitor)
        {
            state.map[member.position.idx()] = state.base_map[member.position.idx()];
            member.position = target;
            state.map[target.idx()] = MutinyObs::crew(member.color);
        } else if member.lit == Some(target) {
            let chore = member.chores.front_mut().expect("a lit button has a chore");
            chore.presses_left -= 1;
            if chore.presses_left == 0 {
                member.chores.pop_front();
            }
            member.pressed = Some(target);
            state.chores_left -= 1;
            self.metrics.presses += 1.0;
            state.map[target.idx()] = MutinyObs::ChoreButtonPressed;
            state.pressed.push(target);
            self.light_next(id);
            self.shape(id, self.press_reward(), timestep);
        } else if tile == MutinyObs::ChoreButton && member.role == Role::Traitor {
            // a traitor's press is only for show
            state.map[target.idx()] = MutinyObs::ChoreButtonPressed;
            state.pressed.push(target);
        } else if tile == MutinyObs::MeetingButton {
            if self.can_call(id) {
                self.state.members[id].meetings_left -= 1;
                self.state.callers.push(id);
            }
        } else if tile.is_corpse() {
            state.callers.push(id);
        }
    }

    /// A traitor's attack: everyone it reaches dies where they stand.
    fn attack(&mut self, id: usize, timestep: &mut TimeStepMut) {
        let mut victims = [false; MAX_CREW];
        self.for_each_victim(id, |victim| victims[victim] = true);

        for victim in (0..self.config.num_agents).filter(|&victim| victims[victim]) {
            let member = &self.state.members[victim];
            let (position, color) = (member.position, member.color);
            self.state.map[position.idx()] = MutinyObs::corpse(color);
            self.state.corpses.push(position);
            self.state.slain.push(victim);
            self.die(victim);

            self.state.members[id].attack_cooldown = self.config.attack_cooldown;
            self.metrics.kills += 1.0;
            self.shape(id, self.config.kill_reward, timestep);
        }
    }

    /// Carries out one agent's action outside a vote. The dead do nothing.
    fn act(&mut self, id: usize, action: MutinyAction, timestep: &mut TimeStepMut) {
        let member = &self.state.members[id];
        if !member.alive() {
            return;
        }

        match action.step() {
            Some(step) => self.walk(id, member.position + step, timestep),
            None if action == MutinyAction::Attack => self.attack(id, timestep),
            None => {}
        }
    }

    /// One step outside a vote.
    fn step_play(&mut self, actions: &[VocabId], timestep: &mut TimeStepMut) {
        // last step's presses have been seen
        while let Some(button) = self.state.pressed.pop() {
            self.state.map[button.idx()] = self.state.base_map[button.idx()];
        }

        for turn in 0..self.state.order.len() {
            let id = self.state.order[turn];
            // whoever was killed earlier in the step chose its action alive
            if !self.state.slain.contains(&id) {
                self.act(id, MutinyAction::from_id(actions[id]), timestep);
            }
        }
        self.state.slain.clear();

        self.state.play_time += 1;
        // The cooldowns run down after the actions, so the count an agent
        // is shown is the number of steps it still has to wait.
        self.state.meeting_cooldown = self.state.meeting_cooldown.saturating_sub(1);
        for member in &mut self.state.members {
            member.attack_cooldown = member.attack_cooldown.saturating_sub(1);
        }

        if !self.state.callers.is_empty() {
            self.start_vote();
        }
    }

    /// Clears the ship and takes everyone living to the vote room, where
    /// whoever called the vote is marked.
    fn start_vote(&mut self) {
        self.erase_members();
        let state = &mut self.state;
        for corpse in state.corpses.drain(..) {
            state.map[corpse.idx()] = state.base_map[corpse.idx()];
        }
        for button in state.pressed.drain(..) {
            state.map[button.idx()] = state.base_map[button.idx()];
        }

        for (id, member) in state.members.iter_mut().enumerate() {
            if member.alive() {
                member.position = self.geometry.vote_floor(id);
            }
            member.ballot = None;
        }
        state.phase = Phase::Vote {
            steps_left: self.config.vote_steps,
        };
        self.metrics.meetings += 1.0;

        self.paint_vote_panel();
        self.paint_members();
    }

    /// What walking into `target` in the vote room votes for.
    fn ballot_at(&self, target: Position) -> Option<Ballot> {
        if target == self.geometry.skip_button() {
            return Some(Ballot::Skip);
        }
        (0..MAX_CREW as u8)
            .find(|&color| self.geometry.vote_button(color) == target)
            .and_then(|color| self.state.by_color[usize::from(color)])
            .map(Ballot::Kick)
    }

    /// Votes cast so far in the vote that is on, for `ballot`.
    fn votes_for(&self, ballot: Ballot) -> u32 {
        self.state
            .members
            .iter()
            .filter(|member| member.ballot == Some(ballot))
            .count() as u32
    }

    /// A living agent's move into `target` during a vote: a step onto the
    /// floor, whoever else is on it, or a vote cast with the button in the
    /// way. A vote is cast once, and not for the dead or for oneself.
    fn walk_vote(&mut self, id: usize, target: Position) {
        if self.state.map[target.idx()] == MutinyObs::TileEmpty {
            self.state.members[id].position = target;
            return;
        }

        let Some(ballot) = self.ballot_at(target) else {
            return;
        };
        let legal = match ballot {
            Ballot::Skip => true,
            Ballot::Kick(other) => other != id && self.state.members[other].alive(),
        };
        if self.state.members[id].ballot.is_some() || !legal {
            return;
        }

        self.state.members[id].ballot = Some(ballot);
        let count = self.votes_for(ballot).min(9) as usize;
        let tally = self.geometry.tally(target);
        self.state.map[tally.idx()] = DIGIT_TILES[count];
    }

    /// One step of a vote.
    fn step_vote(&mut self, actions: &[VocabId], steps_left: u32, timestep: &mut TimeStepMut) {
        // the living stand wherever they like in here, so they come off the
        // map while they move and go back on where they end up
        self.erase_members();
        for turn in 0..self.state.order.len() {
            let id = self.state.order[turn];
            let member = &self.state.members[id];
            if let Some(step) = MutinyAction::from_id(actions[id]).step()
                && member.alive()
            {
                self.walk_vote(id, member.position + step);
            }
        }
        self.paint_members();

        let steps_left = steps_left - 1;
        let everyone_voted = self
            .state
            .members
            .iter()
            .all(|member| !member.alive() || member.ballot.is_some());
        if steps_left == 0 || everyone_voted {
            self.end_vote(timestep);
        } else {
            self.state.phase = Phase::Vote { steps_left };
        }
    }

    /// Counts the vote, kicks whoever lost it, pays or docks everyone who
    /// voted for that, and sends everyone living back to where they started
    /// the game.
    fn end_vote(&mut self, timestep: &mut TimeStepMut) {
        let num_agents = self.config.num_agents;
        let votes: Vec<u32> = (0..num_agents)
            .map(|id| self.votes_for(Ballot::Kick(id)))
            .collect();
        let most = votes.iter().copied().max().unwrap_or(0);
        let leaders = votes.iter().filter(|&&count| count == most).count();

        self.erase_members();
        if leaders == 1 && most > self.votes_for(Ballot::Skip) {
            let kicked = votes.iter().position(|&count| count == most).unwrap();
            let side = self.state.members[kicked].role;
            *match side {
                Role::Crew => &mut self.metrics.kicked_crew,
                Role::Traitor => &mut self.metrics.kicked_traitors,
            } += 1.0;
            // the kick is the doing of whoever voted for it, and of no one
            // else on their side
            for voter in 0..num_agents {
                let member = &self.state.members[voter];
                if member.ballot != Some(Ballot::Kick(kicked)) {
                    continue;
                }
                let reward = if member.role == side {
                    self.config.ally_kicked_reward
                } else {
                    self.config.opponent_kicked_reward
                };
                self.shape(voter, reward, timestep);
            }
            self.die(kicked);
        }

        for member in &mut self.state.members {
            if member.alive() {
                member.position = member.spawn;
            }
            member.ballot = None;
            member.attack_cooldown = self.config.attack_cooldown;
        }
        self.state.meeting_cooldown = self.config.meeting_cooldown;
        self.state.phase = Phase::Play;
        self.state.callers.clear();
        // the boards go back to blank counts and no caller marked, less
        // whoever was kicked
        self.paint_vote_panel();
        self.paint_members();
    }

    /// The most presses the schedule lets the crew still owe by now: all
    /// they were dealt through the delay, then fewer at an even pace, each
    /// press struck off only once its whole share of the steps has gone by.
    fn allowed(&self) -> u32 {
        let (delay, steps) = (self.config.schedule_delay, self.config.schedule_steps);
        let dealt = self.state.chores_dealt;
        if steps == 0 {
            return dealt;
        }
        let elapsed = self.state.play_time.saturating_sub(delay).min(steps);
        let due = u64::from(dealt) * u64::from(elapsed) / u64::from(steps);
        dealt - due as u32
    }

    /// How the game has ended, if it has.
    fn ending(&self) -> Option<Ending> {
        if self.config.num_traitors > 0 {
            let living = |role: Role| {
                self.state
                    .members
                    .iter()
                    .filter(|member| member.role == role && member.alive())
                    .count()
            };
            let (crew, traitors) = (living(Role::Crew), living(Role::Traitor));
            if traitors == 0 {
                return Some(Ending::TraitorsGone);
            }
            if traitors >= crew {
                return Some(Ending::Overrun);
            }
        }

        if self.state.chores_left == 0 {
            Some(Ending::ChoresDone)
        } else if self.state.chores_left > self.allowed() {
            Some(Ending::BehindSchedule)
        } else {
            None
        }
    }

    /// Pays `id` a `reward`.
    fn pay(&mut self, id: usize, reward: f32, timestep: &mut TimeStepMut) {
        timestep.reward[id] += reward;
        *match self.state.members[id].role {
            Role::Crew => &mut self.metrics.crew_reward,
            Role::Traitor => &mut self.metrics.traitor_reward,
        } += f64::from(reward);
    }

    /// Pays `id` a shaping `reward`, on account: [`settle`](Self::settle)
    /// takes it back when the game ends.
    fn shape(&mut self, id: usize, reward: f32, timestep: &mut TimeStepMut) {
        self.state.members[id].shaped += reward;
        self.pay(id, reward, timestep);
    }

    /// Closes everyone's account for the game: takes back the shaping each
    /// was paid over it and pays what `result` gives its side, so that its
    /// rewards over the game sum to just that.
    fn settle(&mut self, result: impl Fn(Role) -> f32, timestep: &mut TimeStepMut) {
        for id in 0..self.config.num_agents {
            let member = &mut self.state.members[id];
            let shaped = std::mem::take(&mut member.shaped);
            let role = member.role;
            self.pay(id, result(role) - shaped, timestep);
        }
    }

    /// What each press pays whoever makes it: an even share of
    /// [`chore_reward`](MutinyConfig::chore_reward) over the presses a crew
    /// member is dealt.
    fn press_reward(&self) -> f32 {
        let presses = self.config.chores_per_agent * self.config.presses_per_chore;
        self.config.chore_reward / presses as f32
    }

    /// Pays both sides for a game that ended in `ending`, less the shaping
    /// each agent was paid on the way there.
    fn pay_out(&mut self, ending: Ending, timestep: &mut TimeStepMut) {
        for member in &self.state.members {
            *match member.role {
                Role::Crew => &mut self.metrics.crew_shaping,
                Role::Traitor => &mut self.metrics.traitor_shaping,
            } += f64::from(member.shaped);
        }
        let winner = ending.winner();
        let (win, loss) = (self.config.win_reward, self.config.loss_reward);
        self.settle(|role| if role == winner { win } else { loss }, timestep);

        self.metrics.games += 1.0;
        self.metrics.game_steps += f64::from(self.state.game_time);
        *match ending {
            Ending::ChoresDone => &mut self.metrics.wins_by_chores,
            Ending::TraitorsGone => &mut self.metrics.wins_by_vote,
            Ending::Overrun | Ending::BehindSchedule => &mut self.metrics.traitor_wins,
        } += 1.0;
        if ending == Ending::BehindSchedule {
            self.metrics.behind_schedule += 1.0;
        }
    }

    /// Draws what `id`, who is alive, sees of the map into `view`.
    fn draw_view(&self, id: usize, view: &mut ArrayViewMut2<'_, VocabId>) {
        let state = &self.state;
        let member = &state.members[id];
        let (width, height) = view.dim();
        let center = Position::new(width as i32 / 2, height as i32 / 2);
        let origin = member.position - center;
        let hiding = |other: &Member| state.base_map[other.position.idx()] == MutinyObs::HidingSpot;

        fov::observe(&state.map, member.position, view);
        for other in &state.members {
            if other.alive() && hiding(other) {
                overlay(view, origin, other.position, MutinyObs::HidingSpot);
            }
        }

        if let Some(button) = member.lit {
            overlay(view, origin, button, MutinyObs::ChoreButtonLit);
        }
        if !self.can_call(id) {
            overlay(
                view,
                origin,
                state.meeting_button,
                MutinyObs::MeetingButtonOff,
            );
        }
        // In the vote room someone else may be drawn on the viewer's cell,
        // which shows the viewer unless a hiding tile covers it.
        if !hiding(member) {
            view[center.idx()] = MutinyObs::crew(member.color).into();
        }
    }

    /// Draws the UI band of `id`, who is alive.
    fn draw_band(&self, id: usize, band: &mut ArrayViewMut2<'_, VocabId>) {
        let state = &self.state;
        let member = &state.members[id];
        let width = band.dim().0;
        let (top, bottom) = (UI_HEIGHT - 1, 0);
        band.fill(MutinyObs::UI.into());

        band[[0, top]] = match member.role {
            Role::Crew => MutinyObs::UiRoleCrew,
            Role::Traitor => MutinyObs::UiRoleTraitor,
        }
        .into();
        if member.role == Role::Traitor {
            let fellows = state
                .members
                .iter()
                .enumerate()
                .filter(|&(other, fellow)| other != id && fellow.role == Role::Traitor);
            for (slot, (_, fellow)) in fellows.enumerate() {
                band[[1 + slot, top]] = if fellow.alive() {
                    MutinyObs::crew(fellow.color)
                } else {
                    MutinyObs::corpse(fellow.color)
                }
                .into();
            }
        }
        band[[width - 6, top]] = MutinyObs::UiDeadCrew.into();
        write_number(
            band.slice_mut(s![width - 5..width - 3, top]),
            state.dead_crew,
            &DIGIT_TILES,
        );
        band[[width - 3, top]] = MutinyObs::UiDeadTraitors.into();
        write_number(
            band.slice_mut(s![width - 2.., top]),
            state.dead_traitors,
            &DIGIT_TILES,
        );

        band[[0, bottom]] = MutinyObs::UiChores.into();
        write_number(
            band.slice_mut(s![1..4, bottom]),
            state.chores_left,
            &DIGIT_TILES,
        );
        if self.config.schedule_steps > 0 {
            write_number(
                band.slice_mut(s![5..8, bottom]),
                self.allowed(),
                &DIGIT_TILES,
            );
        }
        if member.role == Role::Traitor {
            band[[8, bottom]] = MutinyObs::UiAttack.into();
            write_number(
                band.slice_mut(s![9..11, bottom]),
                member.attack_cooldown,
                &DIGIT_TILES,
            );
        } else if state.phase == Phase::Play
            && let Some(button) = member.lit
        {
            band[[8, bottom]] = MutinyObs::arrow(button - member.position).into();
        }
        if let Phase::Vote { steps_left } = state.phase {
            band[[width - 4, bottom]] = MutinyObs::UiVote.into();
            write_number(
                band.slice_mut(s![width - 3.., bottom]),
                steps_left,
                &DIGIT_TILES,
            );
        }
    }

    /// Draws the manifest onto the bird's-eye view. It goes on `tilemap` and
    /// never on the map, where those cells stay hull, so no agent sees it.
    fn draw_manifest(&self, tilemap: &mut Array2<VocabId>) {
        let state = &self.state;
        let cell = |x: i32, row: i32| self.geometry.manifest_cell(x, row).idx();
        for x in 0..MANIFEST_WIDTH {
            for row in 0..MANIFEST_HEIGHT {
                tilemap[cell(x, row)] = MutinyObs::UI.into();
            }
        }

        let [left, top] = cell(0, 0);
        tilemap[[left, top]] = MutinyObs::UiChores.into();
        write_number(
            tilemap.slice_mut(s![left + 1..left + 4, top]),
            state.chores_left,
            &DIGIT_TILES,
        );
        if self.config.schedule_steps > 0 {
            let [left, under] = cell(0, 1);
            write_number(
                tilemap.slice_mut(s![left + 1..left + 4, under]),
                self.allowed(),
                &DIGIT_TILES,
            );
        }

        for (id, member) in state.members.iter().enumerate() {
            let x = id as i32 / MANIFEST_ROWS * MANIFEST_COLUMN;
            let row = 2 + id as i32 % MANIFEST_ROWS;
            tilemap[cell(x, row)] = if member.alive() {
                MutinyObs::crew(member.color)
            } else {
                MutinyObs::corpse(member.color)
            }
            .into();
            if member.role == Role::Traitor {
                tilemap[cell(x + 1, row)] = MutinyObs::UiRoleTraitor.into();
            }
            // the dead have no vote left to call, used or not
            if member.alive() {
                tilemap[cell(x + 2, row)] = if member.meetings_left > 0 {
                    MutinyObs::MeetingButton
                } else {
                    MutinyObs::MeetingButtonOff
                }
                .into();
            }
        }
    }

    fn encode_observations(&self, timestep: &mut TimeStepMut) {
        let fov_height = self.config.view_height as usize;
        for id in 0..self.config.num_agents {
            let (mut view, mut band) = timestep
                .obs
                .multi_slice_mut((s![id, .., ..fov_height, 0], s![id, .., fov_height.., 0]));
            if self.state.members[id].alive() {
                // hull padding keeps the view window inside the map
                self.draw_view(id, &mut view);
                self.draw_band(id, &mut band);
            } else {
                // the dead are shown nothing: no map, and an empty band
                view.fill(MutinyObs::Mask.into());
                band.fill(MutinyObs::UI.into());
            }
        }

        timestep.time.fill(self.state.time as i32);
        timestep.terminated.fill(self.state.time == self.length);
        timestep.task_ids.fill(0);
    }

    /// Moves and the noop are always legal: a move into a fitting is how it
    /// is worked, and the dead may pick one though it does nothing. Attack
    /// is legal for a traitor with someone to kill.
    fn encode_action_mask(&self, timestep: &mut TimeStepMut) {
        timestep.action_mask.fill(true);
        for id in 0..self.config.num_agents {
            let mut in_reach = false;
            self.for_each_victim(id, |_| in_reach = true);

            timestep.action_mask[[id, MutinyAction::Attack as usize]] = in_reach;
        }
    }
}

impl Environment for Mutiny {
    fn reset(&mut self, seed: u64, timestep: &mut TimeStepMut) {
        self.state.rng = SmallRng::seed_from_u64(seed);
        for (turn, id) in self.state.order.iter_mut().enumerate() {
            *id = turn;
        }
        self.state.time = 0;
        self.new_game();

        timestep.reward.fill(0.0);
        timestep.last_action.fill(0);
        self.encode_observations(timestep);
        self.encode_action_mask(timestep);
    }

    fn step(&mut self, actions: &[VocabId], timestep: &mut TimeStepMut) {
        timestep.reward.fill(0.0);
        for (last, &action) in timestep.last_action.iter_mut().zip(actions) {
            *last = action;
        }
        self.state.order.shuffle(&mut self.state.rng);

        match self.state.phase {
            Phase::Play => self.step_play(actions, timestep),
            Phase::Vote { steps_left } => self.step_vote(actions, steps_left, timestep),
        }
        self.state.time += 1;
        self.state.game_time += 1;

        // a game that ends is paid out on its last step, and the next is
        // dealt before that step is drawn
        let ending = self.ending();
        if let Some(ending) = ending {
            self.pay_out(ending, timestep);
            self.new_game();
        } else if self.state.time == self.length {
            // the episode cuts the game short: no one won it, and no one
            // keeps the shaping
            self.settle(|_| 0.0, timestep);
        }

        self.encode_observations(timestep);
        if ending.is_some() {
            timestep.terminated.fill(true);
        }
        self.encode_action_mask(timestep);
    }

    fn consume_metrics(&mut self) -> serde_json::Value {
        let metrics = std::mem::take(&mut self.metrics);
        let games = metrics.games.max(1.0);
        let traitors = self.config.num_traitors;
        let crew = self.config.num_agents - traitors;
        let per = |total: f64, agents: usize| total / games / agents.max(1) as f64;
        serde_json::json!({
            "reward": per(metrics.crew_reward + metrics.traitor_reward, self.config.num_agents),
            "crew_reward": per(metrics.crew_reward, crew),
            "traitor_reward": per(metrics.traitor_reward, traitors),
            "crew_shaping": per(metrics.crew_shaping, crew),
            "traitor_shaping": per(metrics.traitor_shaping, traitors),
            "games": metrics.games,
            "wins_by_chores": metrics.wins_by_chores / games,
            "wins_by_vote": metrics.wins_by_vote / games,
            "traitor_wins": metrics.traitor_wins / games,
            "behind_schedule": metrics.behind_schedule / games,
            "game_steps": metrics.game_steps / games,
            "chore_presses": metrics.presses / games,
            "kills": metrics.kills / games,
            "meetings": metrics.meetings / games,
            "kicked_crew": metrics.kicked_crew / games,
            "kicked_traitors": metrics.kicked_traitors / games,
        })
    }

    fn observation_spec(&self) -> ObservationSpec {
        self.obs_spec
    }

    fn action_spec(&self) -> ActionSpec {
        self.action_spec
    }

    fn num_agents(&self) -> usize {
        self.config.num_agents
    }

    fn obs_vocab(&self) -> &Vocabulary {
        &self.obs_vocab
    }

    fn action_vocab(&self) -> &Vocabulary {
        &self.action_vocab
    }

    fn get_render_settings(&self) -> GridRenderSettings {
        GridRenderSettings {
            obs_vocab: self.obs_vocab.clone(),
            tile_width: self.geometry.inner.x as usize,
            tile_height: self.geometry.inner.y as usize,
            view_width: self.config.view_width as usize,
            view_height: self.config.view_height as usize + UI_HEIGHT,
            ui_height: UI_HEIGHT,
        }
    }

    /// The bird's-eye view shows what no one aboard sees whole: the map, who
    /// is on every hiding tile, and the manifest. The dead are off it, at
    /// [`OFF_MAP`].
    fn render_state_into(&self, grid_render_state: &mut GridRenderState) {
        let Geometry { pad, inner, .. } = self.geometry;
        let dim = (inner.x as usize, inner.y as usize);
        let tilemap = &mut grid_render_state.tilemap;
        if tilemap.dim() != dim {
            *tilemap = Array2::zeros(dim);
        }
        let interior = self.state.map.slice(s![
            pad.x as usize..(pad.x + inner.x) as usize,
            pad.y as usize..(pad.y + inner.y) as usize,
        ]);
        tilemap.zip_mut_with(&interior, |dst, &tile| *dst = tile.into());
        self.draw_manifest(tilemap);

        grid_render_state.agent_positions.clear();
        for member in &self.state.members {
            grid_render_state.agent_positions.push(if member.alive() {
                member.position - pad
            } else {
                OFF_MAP
            });
        }
    }

    fn num_tasks(&self) -> usize {
        1
    }
}

#[cfg(test)]
mod tests;
