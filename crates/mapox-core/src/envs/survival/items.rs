use hecs::Entity;
use rand::RngExt;
use strum::{EnumCount, EnumIter, IntoStaticStr};

use crate::envs::{
    common::{Direction, Position},
    survival::{
        Slot, Survival, SurvivalObs, SurvivalState,
        fire::{Active, Fueled},
        needs::Hunger,
        plants::{Choppable, ItemProducer},
        prototypes::Prototype,
        refine::RefineType,
    },
};

// the snake_case names are the metric keys
#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumCount, EnumIter, IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(super) enum ItemType {
    Rock,
    Stick,
    Wood,
    CutGrass,
    IronOre,
    IronBar,
    StoneAxe,
    StonePickaxe,
    CampfireKit,
    FurnaceKit,
    Berry,
    CookedBerry,
    Apple,
}

pub(super) struct ItemDrop {
    drop: ItemType,
    prob: f64,
}

impl SurvivalObs {
    fn is_minable(&self) -> bool {
        matches!(
            self,
            SurvivalObs::TileDestructibleWall | SurvivalObs::TileIronOre
        )
    }

    fn mine_drop(&self) -> Option<ItemDrop> {
        match self {
            SurvivalObs::TileDestructibleWall => Some(ItemDrop {
                drop: ItemType::Rock,
                prob: 0.1,
            }),
            SurvivalObs::TileIronOre => Some(ItemDrop {
                drop: ItemType::IronOre,
                prob: 0.5,
            }),
            _ => None,
        }
    }
}

// requirement, requirement, product
const RECIPES: &[(ItemType, ItemType, ItemType)] = &[
    (ItemType::Rock, ItemType::Stick, ItemType::StoneAxe),
    (ItemType::Wood, ItemType::CutGrass, ItemType::CampfireKit),
    (ItemType::StoneAxe, ItemType::Rock, ItemType::StonePickaxe),
    (ItemType::Rock, ItemType::Rock, ItemType::FurnaceKit),
];

impl ItemType {
    pub(super) fn obs(&self) -> SurvivalObs {
        match self {
            ItemType::Rock => SurvivalObs::ItemRock,
            ItemType::Stick => SurvivalObs::ItemStick,
            ItemType::Wood => SurvivalObs::ItemWood,
            ItemType::CutGrass => SurvivalObs::ItemCutGrass,
            ItemType::IronOre => SurvivalObs::ItemIronOre,
            ItemType::IronBar => SurvivalObs::ItemIronBar,
            ItemType::StoneAxe => SurvivalObs::ItemStoneAxe,
            ItemType::StonePickaxe => SurvivalObs::ItemStonePickaxe,
            ItemType::CampfireKit => SurvivalObs::ItemCampfireKit,
            ItemType::FurnaceKit => SurvivalObs::ItemFurnaceKit,
            ItemType::Berry => SurvivalObs::ItemBerry,
            ItemType::CookedBerry => SurvivalObs::ItemCookedBerry,
            ItemType::Apple => SurvivalObs::ItemApple,
        }
    }

    fn hunger_restore(&self) -> Option<i32> {
        match self {
            ItemType::Berry => Some(10),
            ItemType::CookedBerry => Some(40),
            ItemType::Apple => Some(20),
            _ => None,
        }
    }

    fn fuel_value(&self) -> Option<i32> {
        match self {
            ItemType::Stick | ItemType::CutGrass => Some(50),
            ItemType::Wood => Some(200),
            _ => None,
        }
    }
}

pub(super) const INVENTORY_SLOTS: usize = 5;

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Inventory {
    pub slots: [Option<ItemType>; INVENTORY_SLOTS],
}

impl Inventory {
    pub(super) fn hand(&self) -> Option<ItemType> {
        self.slots[0]
    }

    pub(super) fn secondary(&self) -> Option<ItemType> {
        self.slots[1]
    }

    pub(super) fn is_full(&self) -> bool {
        self.slots.last().is_some_and(|s| s.is_some())
    }

    pub(super) fn push(&mut self, item: ItemType) {
        for slot in self.slots.iter_mut() {
            if slot.is_none() {
                *slot = Some(item);
                return;
            }
        }
    }

    pub(super) fn pop(&mut self) -> Option<ItemType> {
        let output = self.slots[0].take();

        for i in 0..self.slots.len() - 1 {
            self.slots[i] = self.slots[i + 1];
        }

        self.slots[self.slots.len() - 1] = None;

        output
    }
}

// where the items of a dead survivor land, nearest first: its own cell, then
// the sides, then the corners
const SPILL_OFFSETS: [(i32, i32); 9] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 0),
    (1, 1),
    (1, -1),
    (-1, -1),
    (-1, 1),
];

pub(super) enum UsePlan {
    Eat(i32),
    Place(Prototype, Position),
    Chop {
        target: Entity,
        at: Position,
        drop: Option<ItemType>,
    },
    Dig {
        at: Position,
        drop: Option<ItemDrop>,
    },
}

pub(super) enum PutPlan {
    // putting fuel into a fueled thing (e.g. a fire) burns it up, relighting it if burnt out
    Fuel { target: Entity, fuel: i32 },
    Drop { item: ItemType, at: Position },
}

pub(super) enum TakePlan {
    Pick(Entity, ItemType),
    // producers stay put and are deactivated until they regrow
    Harvest(Entity, ItemType),
}

impl SurvivalState {
    /// The tile `id` faces and what it holds, where every item action starts.
    /// `None` for a dead agent, whose entity is stale.
    fn item_context(&mut self, id: Entity) -> Option<(Position, Inventory)> {
        let (&position, direction, &inventory) = self
            .world
            .query_one_mut::<(&Position, &Direction, &Inventory)>(id)
            .ok()?;
        Some((position + direction.to_pos(), inventory))
    }

    /// Empties the inventory of `id` onto the ground on and around its cell,
    /// the hand first and each item on the nearest cell an item can be put
    /// down on. Items left over once those cells run out are lost.
    pub(super) fn spill_inventory(&mut self, id: Entity) {
        let Ok((&position, inventory)) =
            self.world.query_one_mut::<(&Position, &mut Inventory)>(id)
        else {
            return;
        };
        let inventory = std::mem::take(inventory);

        let mut cells = SPILL_OFFSETS
            .iter()
            .map(|&(x, y)| position + Position::new(x, y));
        for item in inventory.slots.into_iter().flatten() {
            let Some(at) = cells.find(|&at| !self.is_blocked(at, Slot::Lower)) else {
                break;
            };
            self.spawn_prototype(Prototype::Item(item), at);
        }
    }

    pub(super) fn plan_refine(&mut self, id: Entity) -> Option<ItemType> {
        let (target_pos, inventory) = self.item_context(id)?;
        let hand = inventory.hand()?;

        let target = self.spatial_index[target_pos.idx()][0]?; // lower slot
        let (active, refine_type) = self
            .world
            .query_one_mut::<(Option<&Active>, &RefineType)>(target)
            .ok()?;
        if !Active::is_on(active) {
            return None;
        }
        refine_type.refine(hand)
    }

    pub(super) fn plan_use(&mut self, id: Entity) -> Option<UsePlan> {
        let (target_pos, inventory) = self.item_context(id)?;
        let item = inventory.hand()?;

        if let Some(hunger_restore) = item.hunger_restore() {
            return self
                .world
                .satisfies::<&Hunger>(id)
                .then_some(UsePlan::Eat(hunger_restore));
        }

        match item {
            ItemType::CampfireKit => (!self.is_blocked(target_pos, Slot::Lower))
                .then_some(UsePlan::Place(Prototype::Fire, target_pos)),
            // a furnace fills its cell, so it cannot go down on top of anyone
            ItemType::FurnaceKit => (!self.is_blocked(target_pos, Slot::Both))
                .then_some(UsePlan::Place(Prototype::Furnace, target_pos)),
            ItemType::StoneAxe => {
                // the lower slot also holds Slot::Both entities like trees
                let target = self.spatial_index[target_pos.idx()][0]?;
                let choppable = self.world.query_one_mut::<&Choppable>(target).ok()?;
                Some(UsePlan::Chop {
                    target,
                    at: target_pos,
                    drop: choppable.item,
                })
            }
            ItemType::StonePickaxe if self.tiles[target_pos.idx()].is_minable() => {
                Some(UsePlan::Dig {
                    at: target_pos,
                    drop: self.tiles[target_pos.idx()].mine_drop(),
                })
            }
            _ => None,
        }
    }

    pub(super) fn plan_craft(&mut self, id: Entity) -> Option<ItemType> {
        let &inventory = self.world.query_one_mut::<&Inventory>(id).ok()?;
        let (Some(hand), Some(back)) = (inventory.hand(), inventory.secondary()) else {
            return None;
        };

        RECIPES
            .iter()
            .find(|&&(a, b, _)| (a == hand && b == back) || (a == back && b == hand))
            .map(|&(_, _, product)| product)
    }

    /// Only occupied slots can be swapped, keeping the inventory packed.
    pub(super) fn can_swap(&mut self, id: Entity, slot_id: usize) -> bool {
        self.world
            .query_one_mut::<&Inventory>(id)
            .is_ok_and(|inventory| inventory.slots[slot_id].is_some())
    }

    pub(super) fn plan_put(&mut self, id: Entity) -> Option<PutPlan> {
        let (target_pos, inventory) = self.item_context(id)?;
        let item = inventory.hand()?;

        if let Some(fuel) = item.fuel_value()
            && let Some(target) = self.spatial_index[target_pos.idx()][0] // lower slot
            && self.world.satisfies::<(&Active, &Fueled)>(target)
        {
            return Some(PutPlan::Fuel { target, fuel });
        }

        (!self.is_blocked(target_pos, Slot::Lower)).then_some(PutPlan::Drop {
            item,
            at: target_pos,
        })
    }

    pub(super) fn plan_take(&mut self, id: Entity) -> Option<TakePlan> {
        let (target_pos, inventory) = self.item_context(id)?;
        if inventory.is_full() {
            return None;
        }

        let target = self.spatial_index[target_pos.idx()][0]?; // lower slot
        if let Ok(&item) = self.world.query_one_mut::<&ItemType>(target) {
            return Some(TakePlan::Pick(target, item));
        }

        let (active, producer) = self
            .world
            .query_one_mut::<(&Active, &ItemProducer)>(target)
            .ok()?;
        active
            .is_active
            .then_some(TakePlan::Harvest(target, producer.item))
    }
}

impl Survival {
    pub(super) fn item_refine(&mut self, id: Entity) {
        let Some(output) = self.state.plan_refine(id) else {
            return;
        };

        if let Ok(inventory) = self.state.world.query_one_mut::<&mut Inventory>(id) {
            inventory.slots[0] = Some(output);
        }
        self.unlock_achievement(id, output);
    }

    pub(crate) fn item_use(&mut self, id: Entity) {
        let Some(plan) = self.state.plan_use(id) else {
            return;
        };

        match plan {
            UsePlan::Eat(hunger_restore) => {
                if let Ok((inventory, hunger)) = self
                    .state
                    .world
                    .query_one_mut::<(&mut Inventory, &mut Hunger)>(id)
                {
                    hunger.update(hunger_restore);
                    inventory.pop();
                }
            }
            UsePlan::Place(prototype, at) => {
                if let Ok(inventory) = self.state.world.query_one_mut::<&mut Inventory>(id) {
                    inventory.pop();
                }
                self.state.spawn_prototype(prototype, at);
            }
            UsePlan::Chop { target, at, drop } => {
                self.state.despawn(target);
                if let Some(drop) = drop {
                    self.state.spawn_prototype(Prototype::Item(drop), at);
                }
            }
            UsePlan::Dig { at, drop } => {
                self.state.tiles[at.idx()] = SurvivalObs::TileEmpty;
                if let Some(drop) = drop
                    && self.state.rngs.random_bool(drop.prob)
                {
                    self.state.spawn_prototype(Prototype::Item(drop.drop), at);
                }
            }
        }
    }

    pub(crate) fn item_craft(&mut self, id: Entity) {
        let Some(product) = self.state.plan_craft(id) else {
            return;
        };

        if let Ok(inventory) = self.state.world.query_one_mut::<&mut Inventory>(id) {
            inventory.pop();
            inventory.slots[0] = Some(product);
        }
        self.unlock_achievement(id, product);
    }

    pub(super) fn item_swap(&mut self, id: Entity, slot_index: usize) {
        if let Ok(inventory) = self.state.world.query_one_mut::<&mut Inventory>(id)
            && inventory.slots[slot_index].is_some()
        {
            inventory.slots.swap(0, slot_index);
        }
    }

    pub(super) fn item_put(&mut self, id: Entity) {
        let Some(plan) = self.state.plan_put(id) else {
            return;
        };

        match plan {
            PutPlan::Fuel { target, fuel } => {
                if let Ok((active, fueled)) = self
                    .state
                    .world
                    .query_one_mut::<(&mut Active, &mut Fueled)>(target)
                {
                    fueled.fuel = (fueled.fuel + fuel).min(fueled.max_fuel);
                    active.is_active = true;
                }
            }
            PutPlan::Drop { item, at } => {
                self.state.spawn_prototype(Prototype::Item(item), at);
            }
        }

        if let Ok(inventory) = self.state.world.query_one_mut::<&mut Inventory>(id) {
            inventory.pop();
        }
    }

    pub(super) fn item_take(&mut self, id: Entity) {
        let Some(plan) = self.state.plan_take(id) else {
            return;
        };

        let item = match plan {
            TakePlan::Pick(target, item) => {
                self.state.despawn(target);
                item
            }
            TakePlan::Harvest(target, item) => {
                if let Ok(active) = self.state.world.query_one_mut::<&mut Active>(target) {
                    active.is_active = false;
                }
                item
            }
        };

        if let Ok(inventory) = self.state.world.query_one_mut::<&mut Inventory>(id) {
            inventory.push(item);
        }
        self.unlock_achievement(id, item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::survival::{config::SurvivalConfig, fire::DamageToAbove, needs::Health};

    const FULL: [Option<ItemType>; INVENTORY_SLOTS] = [
        Some(ItemType::StoneAxe),
        Some(ItemType::Rock),
        Some(ItemType::Stick),
        Some(ItemType::Wood),
        Some(ItemType::Berry),
    ];

    /// A survivor at `position` with a full inventory and no health left.
    fn dying_survivor(env: &mut Survival, position: Position) -> Entity {
        let id = env
            .state
            .spawn_prototype(Prototype::Survivor { agent_index: 0 }, position);
        let (inventory, health) = env
            .state
            .world
            .query_one_mut::<(&mut Inventory, &mut Health)>(id)
            .unwrap();
        inventory.slots = FULL;
        health.amount = 0;
        id
    }

    /// The item lying on the ground at `position`, if any.
    fn item_at(env: &mut Survival, position: Position) -> Option<ItemType> {
        let id = env.state.spatial_index[position.idx()][0]?;
        env.state.world.query_one_mut::<&ItemType>(id).ok().copied()
    }

    #[test]
    fn dying_spills_the_inventory_around_the_body() {
        let mut env = Survival::new(&SurvivalConfig::default(), 512);
        let position = Position::new(5, 5);
        let id = dying_survivor(&mut env, position);

        env.tick_death();

        assert!(!env.state.world.contains(id));
        assert_eq!(env.state.spatial_index[position.idx()][1], None);
        // the hand lands where the survivor stood, the rest on its sides
        for (&(x, y), item) in SPILL_OFFSETS.iter().zip(FULL) {
            assert_eq!(item_at(&mut env, position + Position::new(x, y)), item);
        }
        assert_eq!(
            env.state.world.query_mut::<&ItemType>().into_iter().count(),
            5
        );
    }

    #[test]
    fn spilled_items_with_nowhere_to_land_are_lost() {
        let mut env = Survival::new(&SurvivalConfig::default(), 512);
        let position = Position::new(5, 5);
        // standing in a fire, with a rock already lying on one side and
        // walls everywhere else but two corners
        env.state.spawn_prototype(Prototype::Fire, position);
        let taken = position + Position::new(1, 0);
        env.state
            .spawn_prototype(Prototype::Item(ItemType::IronOre), taken);
        let open = [Position::new(1, 1), Position::new(-1, -1)].map(|offset| position + offset);
        for &(x, y) in &SPILL_OFFSETS[1..] {
            let at = position + Position::new(x, y);
            if at != taken && !open.contains(&at) {
                env.state.tiles[at.idx()] = SurvivalObs::TileWall;
            }
        }
        dying_survivor(&mut env, position);

        env.tick_death();

        assert_eq!(item_at(&mut env, open[0]), FULL[0]);
        assert_eq!(item_at(&mut env, open[1]), FULL[1]);
        assert_eq!(item_at(&mut env, taken), Some(ItemType::IronOre));
        assert_eq!(item_at(&mut env, position), None);
        assert_eq!(
            env.state.world.query_mut::<&ItemType>().into_iter().count(),
            3
        );
    }

    /// A survivor at `position` in an empty world, and the tile it faces.
    fn lone_survivor(env: &mut Survival, position: Position) -> (Entity, Position) {
        let id = env
            .state
            .spawn_prototype(Prototype::Survivor { agent_index: 0 }, position);
        let direction = *env.state.world.query_one_mut::<&Direction>(id).unwrap();
        (id, position + direction.to_pos())
    }

    fn set_items(env: &mut Survival, id: Entity, items: &[ItemType]) {
        let inventory = env.state.world.query_one_mut::<&mut Inventory>(id).unwrap();
        *inventory = Inventory::default();
        for &item in items {
            inventory.push(item);
        }
    }

    fn hand(env: &mut Survival, id: Entity) -> Option<ItemType> {
        env.state
            .world
            .query_one_mut::<&Inventory>(id)
            .unwrap()
            .hand()
    }

    #[test]
    fn swapping_preserves_a_packed_inventory() {
        let mut env = Survival::new(&SurvivalConfig::default(), 512);
        let id = env.state.spawn((Inventory::default(),));

        for occupied in 0..=INVENTORY_SLOTS {
            let mut slots = [None; INVENTORY_SLOTS];
            slots[..occupied].fill(Some(ItemType::Rock));
            if occupied > 0 {
                slots[0] = Some(ItemType::Stick);
            }

            for target in 1..INVENTORY_SLOTS {
                env.state
                    .world
                    .query_one_mut::<&mut Inventory>(id)
                    .unwrap()
                    .slots = slots;
                assert_eq!(env.state.can_swap(id, target), target < occupied);
                env.item_swap(id, target);

                let mut expected = slots;
                if target < occupied {
                    expected.swap(0, target);
                }
                assert_eq!(
                    env.state
                        .world
                        .query_one_mut::<&Inventory>(id)
                        .unwrap()
                        .slots,
                    expected,
                    "swapping slot {target} with {occupied} occupied slots"
                );
            }
        }
    }

    #[test]
    fn refining_replaces_the_ingredient_even_when_inventory_is_full() {
        let mut env = Survival::new(&SurvivalConfig::default(), 512);
        let (id, front) = lone_survivor(&mut env, Position::new(5, 5));
        env.state.spawn_prototype(Prototype::Fire, front);

        for occupied in 1..=INVENTORY_SLOTS {
            let mut slots = [None; INVENTORY_SLOTS];
            slots[..occupied].fill(Some(ItemType::Rock));
            slots[0] = Some(ItemType::Berry);
            env.state
                .world
                .query_one_mut::<&mut Inventory>(id)
                .unwrap()
                .slots = slots;

            env.item_refine(id);

            slots[0] = Some(ItemType::CookedBerry);
            assert_eq!(
                env.state
                    .world
                    .query_one_mut::<&Inventory>(id)
                    .unwrap()
                    .slots,
                slots,
                "refining with {occupied} occupied slots"
            );

            // The ingredient is gone, so repeating the action cannot duplicate it.
            env.item_refine(id);
            assert_eq!(
                env.state
                    .world
                    .query_one_mut::<&Inventory>(id)
                    .unwrap()
                    .slots,
                slots
            );
        }
    }

    #[test]
    fn a_furnace_is_built_cold_from_two_rocks_and_smelts_once_fuelled() {
        let mut env = Survival::new(&SurvivalConfig::default(), 512);
        let (id, front) = lone_survivor(&mut env, Position::new(5, 5));

        set_items(&mut env, id, &[ItemType::Rock, ItemType::Rock]);
        env.item_craft(id);
        assert_eq!(
            env.state
                .world
                .query_one_mut::<&Inventory>(id)
                .unwrap()
                .slots,
            [Some(ItemType::FurnaceKit), None, None, None, None]
        );

        env.item_use(id);
        assert_eq!(hand(&mut env, id), None);
        let furnace = env.state.spatial_index[front.idx()][0].expect("a furnace in front");
        let obs = |env: &mut Survival| {
            *env.state
                .world
                .query_one_mut::<&SurvivalObs>(furnace)
                .unwrap()
        };
        assert_eq!(obs(&mut env), SurvivalObs::TileFurnaceOut);

        // cold, it smelts nothing
        set_items(&mut env, id, &[ItemType::IronOre]);
        assert!(env.state.plan_refine(id).is_none());
        env.item_refine(id);
        assert_eq!(hand(&mut env, id), Some(ItemType::IronOre));

        // fuel goes into it rather than onto the ground, and lights it
        set_items(&mut env, id, &[ItemType::Stick]);
        env.item_put(id);
        assert_eq!(hand(&mut env, id), None);
        env.tick_active_obs();
        assert_eq!(obs(&mut env), SurvivalObs::TileFurnace);

        set_items(&mut env, id, &[ItemType::IronOre]);
        env.item_refine(id);
        assert_eq!(hand(&mut env, id), Some(ItemType::IronBar));

        // it is not a fire: food does not cook in it
        set_items(&mut env, id, &[ItemType::Berry]);
        assert!(env.state.plan_refine(id).is_none());

        // and it goes cold again once the stick has burnt through
        for _ in 0..25 {
            env.tick_fueled();
        }
        env.tick_active_obs();
        assert_eq!(obs(&mut env), SurvivalObs::TileFurnaceOut);
        set_items(&mut env, id, &[ItemType::IronOre]);
        assert!(env.state.plan_refine(id).is_none());
    }

    #[test]
    fn a_fire_does_not_smelt() {
        let mut env = Survival::new(&SurvivalConfig::default(), 512);
        let (id, front) = lone_survivor(&mut env, Position::new(5, 5));
        env.state.spawn_prototype(Prototype::Fire, front);

        set_items(&mut env, id, &[ItemType::IronOre]);
        assert!(env.state.plan_refine(id).is_none());
    }

    #[test]
    fn a_furnace_blocks_movement_and_does_not_burn() {
        let mut env = Survival::new(&SurvivalConfig::default(), 512);
        let (id, front) = lone_survivor(&mut env, Position::new(5, 5));
        let furnace = env.state.spawn_prototype(Prototype::Furnace, front);

        assert!(env.state.is_blocked(front, Slot::Upper));
        assert!(!env.state.world.satisfies::<&DamageToAbove>(furnace));

        // nor can one be set down where someone is standing, or on another
        set_items(&mut env, id, &[ItemType::FurnaceKit]);
        assert!(env.state.plan_use(id).is_none());
        env.state.despawn(furnace);
        assert!(env.state.plan_use(id).is_some());
        env.state
            .spawn_prototype(Prototype::Survivor { agent_index: 1 }, front);
        assert!(env.state.plan_use(id).is_none());
    }
}
