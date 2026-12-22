from .dataset import SCHEMA, RULES


VERSION = "d2-v1"


def prompt(question):
    return "\n".join(["只输出一条完整的 SQLite 查询，不加说明或代码围栏。",
                      *SCHEMA, "order_id 对应 orders.id，product_id 对应 products.id。",
                      "日期为北京时间，快照截至 2025-04-30，日期范围包括起始日。", *RULES, "问题：" + question])
