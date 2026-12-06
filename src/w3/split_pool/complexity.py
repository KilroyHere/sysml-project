"""Frozen pilot rule, evaluated only on the incoming natural-language question."""
import re

FEATURES = {
    "ranking": r"\b(rank(?:ed|ing)?|top|bottom|percentile|quartile|decile|ties)\b",
    "comparison": r"\b(versus|vs|ratio|proportion|percentage|percent|share|compared|difference|relative)\b",
    "temporal": r"\b(consecutive|preceding|previous|prior|rolling|cumulative|moving average|year.over.year|quarter.over.quarter)\b",
    "nested": r"\b(above average|below average|exceeds? the average|greater than the average|more than once|at least twice|never|no orders|not exists|except|anti.join)\b",
    "relational": r"\b(self.join|intersect|union|cross.channel|both|across channels)\b",
}

def estimate(question):
    cues = [name for name, pattern in FEATURES.items() if re.search(pattern,question,re.I)]
    score = len(cues) + int(len(question.split()) >= 80)
    return score, cues, "granite" if score >= 2 else "qwen"

