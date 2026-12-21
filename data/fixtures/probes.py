"""仅依赖公开模式的探针，不导入评测题、标准 SQL 或答案。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Fixture:
    db_id: str
    orders: tuple
    refunds: tuple


# 探针只使用公开字段和订单、退款约束，不带参考答案。
PROBES = (Fixture("probe_split", ((901, "2025-03-15", 4000),),
                  ((901, 300), (901, 200))),)
