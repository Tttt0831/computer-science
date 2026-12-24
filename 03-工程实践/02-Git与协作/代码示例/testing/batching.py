"""把数据切成小批（mini-batch）。第 3 章“测试”一节的被测代码。"""


def batches(items, size, drop_last=False):
    """把 items 按顺序切成每批 size 个；drop_last=True 时丢掉最后不满一批的。"""
    if size <= 0:
        raise ValueError("size 必须是正整数")
    out = []
    for start in range(0, len(items), size):
        batch = items[start:start + size]
        if drop_last and len(batch) < size:
            break
        out.append(batch)
    return out


def num_batches(n, size, drop_last=False):
    """n 个样本能切出几批，不用真的去切。"""
    if drop_last:
        return n // size
    return (n + size - 1) // size
