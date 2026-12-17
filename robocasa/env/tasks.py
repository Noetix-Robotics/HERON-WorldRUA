"""RoboCasa 365 official Target50 benchmark tasks, groups, seeds, and protocol guards (environment side only).

From the official RoboCasa 365 Target50 matrix (50 tasks, 340 episodes on ``split="target"``):
* ``atomic``: 18 tasks x seeds 1..10 = 180 episodes
* ``composite_seen``: 16 tasks x seeds 1..5 = 80 episodes
* ``composite_unseen``: 16 tasks x seeds 1..5 = 80 episodes
Overall leaderboard metric: equal-weighted mean across all 50 tasks.
"""
from __future__ import annotations

ATOMIC_TASKS = (
    "CloseBlenderLid",
    "CloseFridge",
    "CloseToasterOvenDoor",
    "CoffeeSetupMug",
    "NavigateKitchen",
    "OpenCabinet",
    "OpenDrawer",
    "OpenStandMixerHead",
    "PickPlaceCounterToCabinet",
    "PickPlaceCounterToStove",
    "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter",
    "PickPlaceToasterToCounter",
    "SlideDishwasherRack",
    "TurnOffStove",
    "TurnOnElectricKettle",
    "TurnOnMicrowave",
    "TurnOnSinkFaucet",
)

COMPOSITE_SEEN_TASKS = (
    "ScrubCuttingBoard",
    "StackBowlsCabinet",
    "WashLettuce",
    "RinseSinkBasin",
    "PreSoakPan",
    "StirVegetables",
    "LoadDishwasher",
    "SteamInMicrowave",
    "SetUpCuttingStation",
    "GetToastedBread",
    "DeliverStraw",
    "KettleBoiling",
    "PrepareCoffee",
    "StoreLeftoversInBowl",
    "SearingMeat",
    "PackIdenticalLunches",
)

COMPOSITE_UNSEEN_TASKS = (
    "ArrangeBreadBasket",
    "ArrangeTea",
    "BreadSelection",
    "CategorizeCondiments",
    "CuttingToolSelection",
    "GarnishPancake",
    "GatherTableware",
    "HeatKebabSandwich",
    "MakeIceLemonade",
    "PanTransfer",
    "PortionHotDogs",
    "RecycleBottlesByType",
    "SeparateFreezerRack",
    "WaffleReheat",
    "WashFruitColander",
    "WeighIngredients",
)

TARGET50_GROUPS = {
    "atomic": (ATOMIC_TASKS, tuple(range(1, 11))),
    "composite_seen": (COMPOSITE_SEEN_TASKS, tuple(range(1, 6))),
    "composite_unseen": (COMPOSITE_UNSEEN_TASKS, tuple(range(1, 6))),
}
TARGET50_TASKS = ATOMIC_TASKS + COMPOSITE_SEEN_TASKS + COMPOSITE_UNSEEN_TASKS
TASK_TO_GROUP = {
    **{t: "atomic" for t in ATOMIC_TASKS},
    **{t: "composite_seen" for t in COMPOSITE_SEEN_TASKS},
    **{t: "composite_unseen" for t in COMPOSITE_UNSEEN_TASKS},
}
SPLITS = ("target", "pretrain", "all")
MODES = ("dev", "evaluation")


class Refused(RuntimeError):
    """Refused task/split/seed/mode combination before simulator launch."""


def target50_cells(interleave_seeds: bool = True) -> list[tuple[str, str, int]]:
    """All 340 official Target50 cells ``(task_name, 'target', seed)``."""
    cells: list[tuple[str, str, int]] = []
    if interleave_seeds:
        for seed in range(1, 11):
            for group_name in ("atomic", "composite_seen", "composite_unseen"):
                group_tasks, group_seeds = TARGET50_GROUPS[group_name]
                if seed in group_seeds:
                    for task_name in group_tasks:
                        cells.append((task_name, "target", seed))
    else:
        for group_name in ("atomic", "composite_seen", "composite_unseen"):
            group_tasks, group_seeds = TARGET50_GROUPS[group_name]
            for task_name in group_tasks:
                for seed in group_seeds:
                    cells.append((task_name, "target", seed))
    return cells


def group_of(task_name: str) -> str:
    return TASK_TO_GROUP.get(task_name, "other")


def guard(task_name: str, split: str, seed: int, mode: str = "dev", *, scripted: bool = False) -> tuple[str, str]:
    """Validate task, split, seed, and mode. Target50 cells on ``split='target'`` require ``evaluation`` unless scripted."""
    if mode not in MODES:
        raise Refused(f"unknown mode {mode!r} (expected one of {MODES})")
    clean_task = (task_name or "").strip()
    if not clean_task or not clean_task[0].isupper() or not clean_task.isalnum():
        raise Refused(f"invalid RoboCasa task name {task_name!r}")
    clean_split = (split or "").strip().lower()
    if clean_split not in SPLITS:
        raise Refused(f"unknown split {split!r} (expected one of {SPLITS})")
    if int(seed) < 0:
        raise Refused(f"seed must be non-negative, got {seed}")
    is_official_target_cell = (
        clean_split == "target"
        and clean_task in TASK_TO_GROUP
        and int(seed) in TARGET50_GROUPS[TASK_TO_GROUP[clean_task]][1]
    )
    if is_official_target_cell and mode != "evaluation" and not scripted:
        raise Refused(
            f"{clean_task} (split=target, seed={seed}) is an official Target50 evaluation cell: pass --mode evaluation "
            "(or --codex-script for zero-token smoke checks); use --split pretrain or --seed 0 for dev checks"
        )
    return clean_task, clean_split
