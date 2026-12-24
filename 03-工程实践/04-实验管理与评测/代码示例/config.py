"""从零写的配置管理：默认值 → 配置文件 → 命令行，后面的覆盖前面的。
每个值记下它从哪一层来；键名拼错、类型不对、超出范围都在开跑之前报错。
"""
import copy
import difflib
import json

DEFAULTS = {
    "data": {"min_len": 0, "drop_kinds": []},
    "features": {"ngram": [1, 2], "words": False},
    "model": {"alpha": 0.1, "prior": True},
    "eval": {"folds": 5, "seed": 0},
}
RULES = {                      # 键 → (类型, 检查, 说明)
    "data.min_len": (int, lambda v: v >= 0, "≥ 0"),
    "data.drop_kinds": (list, lambda v: True, ""),
    "features.ngram": (list, lambda v: v and all(1 <= n <= 4 for n in v),
                       "1 到 4 之间的整数"),
    "features.words": (bool, lambda v: True, ""),
    "model.alpha": (float, lambda v: v > 0, "> 0"),
    "model.prior": (bool, lambda v: True, ""),
    "eval.folds": (int, lambda v: v >= 2, "≥ 2"),
    "eval.seed": (int, lambda v: True, ""),
}


class ConfigError(ValueError):
    pass


def _set(cfg, src, key, value, where):
    if key not in RULES:
        near = difflib.get_close_matches(key, RULES, n=1)
        hint = f"，是不是 {near[0]}？" if near else ""
        raise ConfigError(f"{where}：没有 {key} 这一项{hint}")
    typ, ok, rule = RULES[key]
    if typ is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if not isinstance(value, typ) or (typ is int and isinstance(value, bool)):
        raise ConfigError(f"{where}：{key} 应该是 {typ.__name__}，"
                          f"得到的是 {value!r}")
    if not ok(value):
        raise ConfigError(f"{where}：{key} = {value!r} 不合法，要求 {rule}")
    sec, name = key.split(".")
    cfg[sec][name] = value
    src[key] = where


def load(file=None, overrides=()):
    """返回 (配置, 每一项的来源)。overrides 形如 "model.alpha=0.03"。"""
    cfg = copy.deepcopy(DEFAULTS)
    src = {f"{s}.{k}": "默认" for s in cfg for k in cfg[s]}
    if file:
        with open(file, encoding="utf-8") as f:
            for sec, items in json.load(f).items():
                for k, v in items.items():
                    _set(cfg, src, f"{sec}.{k}", v, "文件")
    for o in overrides:
        key, _, text = o.partition("=")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text                    # 不是 JSON，就当字符串
        _set(cfg, src, key, value, "命令行")
    return cfg, src
