"""合成数据按用途登记。隐藏集留给独立评测，训练入口只接收奖励快照。"""
from dataclasses import dataclass
from enum import Enum

from .sales import CASES, ORDERS


@dataclass(frozen=True)
class Fixture:
    db_id: str
    orders: tuple
    refunds: tuple


class Purpose(str, Enum):
    REWARD = "reward"
    AUDIT = "audit"
    HIDDEN = "hidden"


def register(groups):
    ids, contents = set(), set()
    registry = {role: {} for role in Purpose}
    for role, fixtures in groups.items():
        for item in fixtures:
            signature = (tuple(sorted(item.orders)), tuple(sorted(item.refunds)))
            if item.db_id in ids or signature in contents:
                raise ValueError("快照编号或数据重复")
            ids.add(item.db_id)
            contents.add(signature)
            registry[role][item.db_id] = item
    return registry


TRAIN_IDS = ("double", "single", "both")
REGISTRY = register({
    Purpose.REWARD: tuple(Fixture(key, tuple(ORDERS), tuple(refunds))
                          for key, (_, refunds, _) in zip(TRAIN_IDS, CASES, strict=True)),
    Purpose.AUDIT: (
        Fixture("fanout", ((1, "2025-03-05", 8000),), ((1, 100), (1, 200))),
        Fixture("lost_row", ((1, "2025-03-10", 4200),), ()),
        Fixture("month_end", ((1, "2025-03-31", 600), (2, "2025-04-01", 700)), ()),
        Fixture("equal_paid", ((1, "2025-03-16", 900), (2, "2025-03-17", 900)), ()),
    ),
    Purpose.HIDDEN: (),  # D2 冻结题库时另行登记，禁止复用开发数据。
})
