"""
fuzzy_system.py
----------------
Fuzzy Logic engine for the "Restaurant Customer Satisfaction Using Fuzzy Logic"
project.

This module contains everything that is NOT related to the user interface:

    * Input / output universes
    * Membership functions (Triangular, Trapezoidal, Gaussian)
    * Fuzzy rule base (Mamdani style)
    * A small Mamdani inference engine (fuzzification -> rule evaluation ->
      aggregation -> centroid defuzzification)
    * Helper functions used by the Streamlit app for explanation,
      sensitivity analysis and membership-function comparison.

The manual (low level) skfuzzy API is used instead of the ``skfuzzy.control``
API so that every intermediate step of the inference process (membership
degrees, rule firing strengths, aggregated fuzzy set) can be inspected and
displayed to the user -- this is important for a Soft Computing project
where the internal working of the system has to be explained in a viva.

This file is a refactored / organised version of the experiments contained
in the original notebook (``notebooks/original_notebook.ipynb``), which
tried three different membership-function families (Triangular, Trapezoidal
and Gaussian) for a similar rule base. All three are kept here so that the
comparison the notebook started can still be produced, instead of being
thrown away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import skfuzzy as fuzz

# --------------------------------------------------------------------------- #
# 1. UNIVERSES
# --------------------------------------------------------------------------- #

# All 7 inputs are rated on a 0-10 scale.
INPUT_UNIVERSE = np.arange(0, 10.01, 0.1)

# Final satisfaction score is reported on a 0-100 scale.
OUTPUT_UNIVERSE = np.arange(0, 100.01, 1)

# The 7 input categories used by the project.
# "reverse" = True means a LOW raw value is GOOD (only Waiting Time).
INPUT_VARIABLES = {
    "food_quality":       {"label": "Food Quality",          "reverse": False},
    "service_quality":    {"label": "Service Quality",       "reverse": False},
    "ambience":            {"label": "Ambience",              "reverse": False},
    "cleanliness":         {"label": "Cleanliness",            "reverse": False},
    "price_value":         {"label": "Price / Value for Money", "reverse": False},
    "waiting_time":        {"label": "Waiting Time",           "reverse": True},
    "staff_friendliness":  {"label": "Staff Friendliness",     "reverse": False},
}

# Linguistic labels used for the "normal" inputs (higher raw value = better)
QUALITY_LABELS = ["poor", "average", "good"]

# Linguistic labels used for Waiting Time (higher raw value = worse)
WAITING_LABELS = ["short", "moderate", "long"]

OUTPUT_LABELS = ["very low", "low", "medium", "high", "very high"]

# Nice display names for the UI / explanations.
QUALITY_LABEL_DISPLAY = {"poor": "Poor", "average": "Average", "good": "Good"}
WAITING_LABEL_DISPLAY = {"short": "Short", "moderate": "Moderate", "long": "Long"}
OUTPUT_LABEL_DISPLAY = {
    "very low": "Very Low", "low": "Low", "medium": "Medium",
    "high": "High", "very high": "Very High",
}


def input_labels(var_name: str) -> List[str]:
    """Return the linguistic labels used by a given input variable."""
    return WAITING_LABELS if INPUT_VARIABLES[var_name]["reverse"] else QUALITY_LABELS


# --------------------------------------------------------------------------- #
# 2. MEMBERSHIP FUNCTION BUILDERS (Triangular / Trapezoidal / Gaussian)
# --------------------------------------------------------------------------- #
# Three membership-function families are provided, matching the comparison
# already present in the original notebook. The Streamlit app lets the user
# view all three; the live calculator uses Gaussian membership functions by
# default because they gave the smoothest, most realistic behaviour during
# testing (no hard "cliffs" between adjacent linguistic terms).

MF_TYPES = ["gaussian", "triangular", "trapezoidal"]
MF_TYPE_DISPLAY = {
    "gaussian": "Gaussian",
    "triangular": "Triangular",
    "trapezoidal": "Trapezoidal",
}

DEFAULT_MF_TYPE = "gaussian"


def _three_level_mfs(x: np.ndarray, mf_type: str) -> Dict[str, np.ndarray]:
    """3-level (poor / average / good) membership functions over a 0-10 universe."""
    if mf_type == "triangular":
        return {
            "poor":    fuzz.trimf(x, [0, 0, 5]),
            "average": fuzz.trimf(x, [0, 5, 10]),
            "good":    fuzz.trimf(x, [5, 10, 10]),
        }
    if mf_type == "trapezoidal":
        return {
            "poor":    fuzz.trapmf(x, [0, 0, 2, 5]),
            "average": fuzz.trapmf(x, [2, 4.5, 5.5, 8]),
            "good":    fuzz.trapmf(x, [5, 8, 10, 10]),
        }
    if mf_type == "gaussian":
        return {
            "poor":    fuzz.gaussmf(x, 1.3, 1.35),
            "average": fuzz.gaussmf(x, 5.0, 1.15),
            "good":    fuzz.gaussmf(x, 8.7, 1.35),
        }
    raise ValueError(f"Unknown mf_type: {mf_type}")


def _waiting_time_mfs(x: np.ndarray, mf_type: str) -> Dict[str, np.ndarray]:
    """
    3-level (short / moderate / long) membership functions for Waiting Time.

    Waiting Time is the one input where a LOW raw value is GOOD. The shapes
    below simply use the "short" label for the region near 0 and the "long"
    label for the region near 10, so a low waiting time is fuzzified as
    'short' (good) and a high waiting time is fuzzified as 'long' (bad) --
    exactly the behaviour required by the project spec.
    """
    generic = _three_level_mfs(x, mf_type)
    return {
        "short": generic["poor"],       # low raw value region
        "moderate": generic["average"],
        "long": generic["good"],        # high raw value region
    }


def _output_mfs(x: np.ndarray, mf_type: str) -> Dict[str, np.ndarray]:
    """5-level (very low..very high) membership functions over the 0-100 output."""
    if mf_type == "triangular":
        return {
            "very low":  fuzz.trimf(x, [0, 0, 25]),
            "low":       fuzz.trimf(x, [0, 25, 50]),
            "medium":    fuzz.trimf(x, [25, 50, 75]),
            "high":      fuzz.trimf(x, [50, 75, 100]),
            "very high": fuzz.trimf(x, [75, 100, 100]),
        }
    if mf_type == "trapezoidal":
        return {
            "very low":  fuzz.trapmf(x, [0, 0, 10, 25]),
            "low":       fuzz.trapmf(x, [10, 25, 35, 50]),
            "medium":    fuzz.trapmf(x, [35, 45, 55, 65]),
            "high":      fuzz.trapmf(x, [50, 65, 75, 90]),
            "very high": fuzz.trapmf(x, [75, 90, 100, 100]),
        }
    if mf_type == "gaussian":
        return {
            "very low":  fuzz.gaussmf(x, 10, 8),
            "low":       fuzz.gaussmf(x, 30, 8),
            "medium":    fuzz.gaussmf(x, 50, 8),
            "high":      fuzz.gaussmf(x, 70, 8),
            "very high": fuzz.gaussmf(x, 90, 8),
        }
    raise ValueError(f"Unknown mf_type: {mf_type}")


def build_input_mf_set(var_name: str, mf_type: str = DEFAULT_MF_TYPE) -> Dict[str, np.ndarray]:
    """Return {label: membership_array} for a given input variable."""
    if INPUT_VARIABLES[var_name]["reverse"]:
        return _waiting_time_mfs(INPUT_UNIVERSE, mf_type)
    return _three_level_mfs(INPUT_UNIVERSE, mf_type)


def build_output_mf_set(mf_type: str = DEFAULT_MF_TYPE) -> Dict[str, np.ndarray]:
    """Return {label: membership_array} for the satisfaction output."""
    return _output_mfs(OUTPUT_UNIVERSE, mf_type)


def build_all_input_mfs(mf_type: str = DEFAULT_MF_TYPE) -> Dict[str, Dict[str, np.ndarray]]:
    """Return {var_name: {label: membership_array}} for all 7 inputs."""
    return {name: build_input_mf_set(name, mf_type) for name in INPUT_VARIABLES}


# --------------------------------------------------------------------------- #
# 3. RULE BASE
# --------------------------------------------------------------------------- #
# Each rule is expressed as a plain, readable AND-combination of
# (variable, label) pairs -> an output label. Using AND (min) only keeps the
# rule base simple, transparent and easy to explain in a viva, while still
# covering realistic restaurant customer behaviour (see project brief).


@dataclass
class Rule:
    id: int
    antecedents: List[Tuple[str, str]]   # [(var_name, label), ...]  (AND'ed)
    output_label: str
    description: str = ""

    def text(self) -> str:
        parts = []
        for var, label in self.antecedents:
            var_disp = INPUT_VARIABLES[var]["label"]
            lab_disp = (WAITING_LABEL_DISPLAY if INPUT_VARIABLES[var]["reverse"]
                        else QUALITY_LABEL_DISPLAY)[label]
            parts.append(f"{var_disp} is {lab_disp}")
        antecedent_text = " AND ".join(parts)
        return f"IF {antecedent_text} THEN Satisfaction is {OUTPUT_LABEL_DISPLAY[self.output_label]}"


def _r(rid, antecedents, output_label, description=""):
    return Rule(rid, antecedents, output_label, description)


RULES: List[Rule] = [
    # --- Food & Service core synergy -------------------------------------
    # NOTE: a plain "food good AND service good -> high" rule is deliberately
    # NOT included here. Whenever both are good it always overlaps with the
    # more specific Very-High rules below (e.g. rule 4, 29), which would
    # needlessly drag a genuinely excellent visit down towards "High". The
    # "food/service good but only average partner" rules (30, 31) and the
    # waiting-time-qualified rules (4, 5, 24) already give complete coverage.
    _r(2,  [("food_quality", "poor"), ("service_quality", "poor")], "very low",
       "Poor food and poor service is the worst combination."),
    _r(3,  [("food_quality", "average"), ("service_quality", "average")], "medium",
       "Average food and service gives an average experience."),
    _r(4,  [("food_quality", "good"), ("service_quality", "good"), ("waiting_time", "short")],
       "very high", "Good food, good service and a short wait is ideal."),
    _r(5,  [("food_quality", "good"), ("service_quality", "good"), ("waiting_time", "long")],
       "medium", "Good food/service, but a long wait pulls satisfaction down."),
    _r(6,  [("food_quality", "good"), ("service_quality", "poor")], "low",
       "Excellent food cannot fully compensate for poor service."),
    _r(7,  [("food_quality", "poor"), ("service_quality", "good")], "low",
       "Good service cannot fully compensate for poor food."),
    _r(8,  [("service_quality", "poor"), ("waiting_time", "long")], "very low",
       "Poor service combined with long waiting time is very frustrating."),

    # --- Ambience, Cleanliness, Staff --------------------------------------
    _r(9,  [("food_quality", "good"), ("ambience", "good"), ("staff_friendliness", "good")],
       "very high", "Good food, ambience and friendly staff together."),
    _r(10, [("food_quality", "good"), ("cleanliness", "good"), ("service_quality", "good")],
       "very high", "Good food, cleanliness and service together."),
    _r(11, [("cleanliness", "poor"), ("ambience", "poor")], "very low",
       "A dirty, unpleasant restaurant strongly hurts satisfaction."),
    _r(12, [("cleanliness", "poor"), ("food_quality", "average")], "low",
       "Poor cleanliness drags down even an average meal."),
    _r(13, [("ambience", "good"), ("staff_friendliness", "average")], "high",
       "Pleasant ambience with reasonably friendly staff improves the experience."),
    _r(14, [("cleanliness", "good"), ("ambience", "average"), ("staff_friendliness", "good")],
       "high", "A clean restaurant with friendly staff, even if the ambience is only average."),
    _r(15, [("ambience", "poor"), ("staff_friendliness", "poor")], "very low",
       "Poor ambience with unfriendly staff strongly hurts satisfaction."),

    # --- Price / Value ------------------------------------------------------
    _r(16, [("price_value", "poor"), ("food_quality", "good")], "medium",
       "Good food but poor value for money moderates satisfaction."),
    _r(18, [("price_value", "poor"), ("service_quality", "poor")], "very low",
       "Poor value combined with poor service is very unsatisfying."),
    _r(19, [("price_value", "good"), ("staff_friendliness", "average")], "high",
       "Good value for money makes up for only-average staff friendliness."),

    # --- Waiting Time --------------------------------------------------------
    _r(20, [("waiting_time", "short"), ("staff_friendliness", "average")], "high",
       "A short wait leaves a good impression even with average staff."),
    _r(21, [("waiting_time", "long"), ("food_quality", "good")], "medium",
       "Good food loses some of its impact after a long wait."),
    _r(22, [("waiting_time", "long"), ("service_quality", "average")], "low",
       "A long wait combined with only average service is disappointing."),
    _r(23, [("waiting_time", "short"), ("food_quality", "good"), ("staff_friendliness", "good")],
       "very high", "Good food, friendly staff and a short wait: an ideal visit."),
    _r(24, [("waiting_time", "moderate"), ("food_quality", "good"), ("service_quality", "good")],
       "high", "A moderate wait is easily tolerated when food and service are good."),

    # --- Mixed good/average combinations -> High ----------------------------
    # (kept separate from the pure "everything is good" combinations above,
    #  which are reserved for Very High, so a single average factor does not
    #  get diluted by / double up with the strongest Very-High rules.)
    _r(30, [("food_quality", "good"), ("service_quality", "average")], "high",
       "Good food carries the visit even if service is only average."),
    _r(31, [("service_quality", "good"), ("food_quality", "average")], "high",
       "Good service carries the visit even if food is only average."),
    _r(32, [("staff_friendliness", "good"), ("ambience", "average")], "high",
       "Friendly staff carries the visit even if ambience is only average."),
    _r(36, [("cleanliness", "good"), ("food_quality", "average")], "high",
       "A very clean restaurant lifts the experience even with average food."),
    _r(37, [("price_value", "good"), ("food_quality", "average")], "high",
       "Great value for money lifts the experience even with average food."),

    # --- Mixed poor/average combinations -> Low (covering the remaining
    #     factors symmetrically, the same way rules 25/26 cover food/service) --
    _r(33, [("staff_friendliness", "poor"), ("service_quality", "average")], "low",
       "Unfriendly staff is not offset by only average service."),
    _r(34, [("ambience", "poor"), ("food_quality", "average")], "low",
       "A poor ambience is not offset by only average food."),
    _r(35, [("price_value", "poor"), ("food_quality", "average")], "low",
       "Poor value for money is not offset by only average food."),

    # --- Mixed poor/average combinations -> Low ------------------------------
    # (mirrors rules 30/31: kept separate from the pure "everything is poor"
    #  combinations above -- reserved for Very Low -- so a single poor factor
    #  does not also drag a genuinely terrible visit only down to "Low".)
    _r(25, [("food_quality", "poor"), ("service_quality", "average")], "low",
       "Poor food is not fully offset by only average service."),
    _r(26, [("service_quality", "poor"), ("food_quality", "average")], "low",
       "Poor service is not fully offset by only average food."),
    _r(27, [("food_quality", "average"), ("service_quality", "average"), ("ambience", "average")],
       "medium", "A consistently average experience across the board."),
    _r(28, [("price_value", "poor"), ("service_quality", "poor"), ("food_quality", "poor")],
       "very low", "Poor food, service and value together: the worst case."),
    _r(29, [("food_quality", "good"), ("service_quality", "good"), ("cleanliness", "good"),
            ("staff_friendliness", "good"), ("waiting_time", "short")],
       "very high", "Every major factor is good: a truly excellent visit."),
]


def get_rules() -> List[Rule]:
    return RULES


# --------------------------------------------------------------------------- #
# 4. MAMDANI INFERENCE ENGINE
# --------------------------------------------------------------------------- #

@dataclass
class InferenceResult:
    score: float                                    # crisp satisfaction score 0-100
    category: str                                    # linguistic category of the score
    input_memberships: Dict[str, Dict[str, float]]    # var -> {label: degree}
    rule_firing: List[Tuple[Rule, float]]             # (rule, firing strength) for ALL rules
    aggregated_output: np.ndarray                     # aggregated fuzzy set over OUTPUT_UNIVERSE
    output_mfs: Dict[str, np.ndarray] = field(default_factory=dict)


def fuzzify_inputs(inputs: Dict[str, float], mf_type: str = DEFAULT_MF_TYPE
                    ) -> Dict[str, Dict[str, float]]:
    """Compute the membership degree of every label, for every input variable."""
    memberships: Dict[str, Dict[str, float]] = {}
    for var_name, value in inputs.items():
        mf_set = build_input_mf_set(var_name, mf_type)
        memberships[var_name] = {
            label: float(fuzz.interp_membership(INPUT_UNIVERSE, mf_arr, value))
            for label, mf_arr in mf_set.items()
        }
    return memberships


def evaluate_rules(memberships: Dict[str, Dict[str, float]]
                    ) -> List[Tuple[Rule, float]]:
    """Compute the firing strength (AND = min) of every rule."""
    results = []
    for rule in RULES:
        degrees = [memberships[var][label] for var, label in rule.antecedents]
        strength = min(degrees) if degrees else 0.0
        results.append((rule, strength))
    return results


def aggregate_and_defuzzify(rule_firing: List[Tuple[Rule, float]], mf_type: str = DEFAULT_MF_TYPE
                             ) -> Tuple[float, np.ndarray, Dict[str, np.ndarray]]:
    """Clip each fired rule's output MF, aggregate with max, then defuzzify (centroid)."""
    output_mfs = build_output_mf_set(mf_type)
    aggregated = np.zeros_like(OUTPUT_UNIVERSE)

    for rule, strength in rule_firing:
        if strength <= 0:
            continue
        clipped = np.fmin(strength, output_mfs[rule.output_label])
        aggregated = np.fmax(aggregated, clipped)

    if np.max(aggregated) <= 1e-9:
        # No rule fired meaningfully (should not normally happen because of
        # the fallback rules) -- fall back to a neutral, medium score.
        score = 50.0
    else:
        score = float(fuzz.defuzz(OUTPUT_UNIVERSE, aggregated, "centroid"))

    return score, aggregated, output_mfs


def score_to_category(score: float) -> str:
    if score <= 20:
        return "Very Low"
    if score <= 40:
        return "Low"
    if score <= 60:
        return "Medium"
    if score <= 80:
        return "High"
    return "Very High"


def run_inference(inputs: Dict[str, float], mf_type: str = DEFAULT_MF_TYPE) -> InferenceResult:
    """
    Full Mamdani pipeline:
    crisp inputs -> fuzzification -> rule evaluation -> aggregation -> centroid defuzzification
    """
    memberships = fuzzify_inputs(inputs, mf_type)
    rule_firing = evaluate_rules(memberships)
    score, aggregated, output_mfs = aggregate_and_defuzzify(rule_firing, mf_type)
    category = score_to_category(score)
    return InferenceResult(
        score=score,
        category=category,
        input_memberships=memberships,
        rule_firing=rule_firing,
        aggregated_output=aggregated,
        output_mfs=output_mfs,
    )


# --------------------------------------------------------------------------- #
# 5. EXPLANATION / RECOMMENDATION HELPERS
# --------------------------------------------------------------------------- #

RECOMMENDATIONS = {
    "food_quality": "Improve food quality and consistency.",
    "service_quality": "Improve service responsiveness and staff training.",
    "ambience": "Improve restaurant atmosphere and seating experience.",
    "cleanliness": "Increase cleaning frequency and hygiene monitoring.",
    "price_value": "Improve perceived value through pricing, portions, or offers.",
    "waiting_time": "Reduce order preparation and service waiting time.",
    "staff_friendliness": "Improve staff communication and customer-service training.",
}


def analyze_contributions(inputs: Dict[str, float]) -> Tuple[List[str], List[str]]:
    """
    Identify the strongest positive and negative contributing factors,
    based on the actual raw inputs (accounting for Waiting Time being
    reversed).

    Returns (positive_factors, negative_factors) as short text descriptions.
    """
    # Convert every input to a common "goodness" score (0-10, higher=better)
    goodness = {}
    for var, value in inputs.items():
        goodness[var] = (10 - value) if INPUT_VARIABLES[var]["reverse"] else value

    ranked = sorted(goodness.items(), key=lambda kv: kv[1], reverse=True)
    positives = [v for v, g in ranked if g >= 7]
    negatives = [v for v, g in ranked if g <= 4]

    # Always surface at least the single strongest / weakest factor.
    if not positives:
        positives = [ranked[0][0]]
    if not negatives:
        negatives = [ranked[-1][0]]

    def describe(var_name, value):
        label = INPUT_VARIABLES[var_name]["label"]
        return f"{label} ({value:g}/10)"

    positive_text = [describe(v, inputs[v]) for v in positives[:3]]
    negative_text = [describe(v, inputs[v]) for v in negatives[:3]]
    return positive_text, negative_text


def get_recommendations(inputs: Dict[str, float], max_recs: int = 3) -> List[str]:
    """Return up to `max_recs` recommendations for the weakest factors."""
    goodness = {}
    for var, value in inputs.items():
        goodness[var] = (10 - value) if INPUT_VARIABLES[var]["reverse"] else value

    ranked = sorted(goodness.items(), key=lambda kv: kv[1])  # weakest first
    weak = [var for var, g in ranked if g <= 5]
    if not weak:
        return []
    return [RECOMMENDATIONS[var] for var in weak[:max_recs]]


# --------------------------------------------------------------------------- #
# 6. SENSITIVITY ANALYSIS
# --------------------------------------------------------------------------- #

def sensitivity_curve(base_inputs: Dict[str, float], vary_var: str,
                       mf_type: str = DEFAULT_MF_TYPE, steps: int = 21
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vary `vary_var` from 0 to 10 (keeping all other inputs fixed) and return
    the resulting satisfaction scores, so the app can plot "X vs Satisfaction".
    """
    x_values = np.linspace(0, 10, steps)
    scores = []
    for x in x_values:
        trial_inputs = dict(base_inputs)
        trial_inputs[vary_var] = x
        result = run_inference(trial_inputs, mf_type)
        scores.append(result.score)
    return x_values, np.array(scores)
