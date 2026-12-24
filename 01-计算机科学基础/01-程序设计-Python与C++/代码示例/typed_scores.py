from dataclasses import dataclass

@dataclass(frozen=True)
class Score:
    name: str
    value: int

    def __post_init__(self):
        if not 0 <= self.value <= 100:
            raise ValueError("score out of range")

def find_score(scores: list[Score], name: str) -> int | None:
    """Return the first matching score, or None if absent."""
    for score in scores:
        if score.name == name:
            return score.value
    return None

scores = [Score("Lin", 80)]
print(find_score(scores, "Lin"), find_score(scores, "Bo"))
