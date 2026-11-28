use crate::envs::survival::ItemType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RefineType {
    Cook = 0,
    Smelt = 1,
}

impl RefineType {
    pub(super) fn refine(&self, input: ItemType) -> Option<ItemType> {
        REFINE_RECIPES[*self as usize]
            .iter()
            .find(|(req, _)| *req == input)
            .map(|(_, out)| *out)
    }
}

pub(super) const REFINE_RECIPES: &[&[(ItemType, ItemType)]] = &[
    &[(ItemType::Berry, ItemType::CookedBerry)], // cooking
    &[(ItemType::IronOre, ItemType::IronBar)],   // smelting
];
