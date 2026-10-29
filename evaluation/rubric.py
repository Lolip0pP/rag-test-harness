"""3c. Рубрика: агрегация exact (3a) + judge (3b) в единый composite-скор."""

OBJECTIVE_TYPES = {"numeric", "factual"}
W_EXACT, W_JUDGE = 0.5, 0.5


def judge_avg(j: dict) -> float:
    return (j.get("accuracy", 0) + j.get("completeness", 0)
            + j.get("no_halluc", 0)) / 3


def composite(q_type: str, exact, j: dict) -> float:
    """exact: 0/1/None; j: результат llm_judge (может быть None)."""
    j = j or {}
    if j.get("verdict") == "error":
        j_score = None
    else:
        j_score = judge_avg(j)
    if q_type in OBJECTIVE_TYPES and exact is not None:
        if j_score is not None:
            return W_EXACT * exact + W_JUDGE * j_score
        return float(exact)  # judge недоступен — только объективная
    if j_score is not None:
        return j_score
    if exact is not None:
        return float(exact)
    return 0.0


def verdict(c: float, status: str, j: dict) -> str:
    if status in ("error",):
        return "error"
    if status == "out_of_context":
        return "out_of_context"
    if c >= 0.75:
        return "pass"
    if c >= 0.4:
        return "partial"
    return "fail"
