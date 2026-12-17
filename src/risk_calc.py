"""Simple clinical risk score calculator for lung cancer screening support."""

from __future__ import annotations

from typing import Any


def calculate_patient_risk(
    age: int,
    is_smoker: bool,
    smoking_years: int,
    family_history: bool,
) -> dict[str, Any]:
    """Calculate an illustrative patient risk level, numeric score (0-100), and factors summary.

    Note: This is an educational decision-support heuristic and not a clinical diagnosis.
    """
    if age < 0 or age > 120:
        raise ValueError(f"Age must be between 0 and 120, got {age}.")
    if smoking_years < 0 or smoking_years > age:
        raise ValueError(
            f"smoking_years must be between 0 and age ({age}), got {smoking_years}."
        )

    score = 0
    factors: list[str] = []

    # Age contribution (max 35 points)
    if age < 40:
        score += 5
        factors.append(f"Age {age} (<40): +5 pts (low baseline age factor)")
    elif age < 55:
        score += 15
        factors.append(f"Age {age} (40-54): +15 pts (moderate age factor)")
    elif age < 70:
        score += 25
        factors.append(f"Age {age} (55-69): +25 pts (elevated age factor)")
    else:
        score += 35
        factors.append(f"Age {age} (70+): +35 pts (high age factor)")

    # Smoking history contribution (max 45 points)
    if is_smoker:
        smoking_pts = 15 + min(smoking_years, 30)
        score += smoking_pts
        factors.append(
            f"Current smoker ({smoking_years} yrs): +{smoking_pts} pts"
        )
    elif smoking_years > 0:
        former_pts = min(smoking_years, 20)
        score += former_pts
        factors.append(
            f"Former smoking history ({smoking_years} yrs): +{former_pts} pts"
        )
    else:
        factors.append("Non-smoker (0 yrs): +0 pts")

    # Family history contribution (max 20 points)
    if family_history:
        score += 20
        factors.append("Family history of lung cancer: +20 pts")
    else:
        factors.append("No reported family history: +0 pts")

    risk_score = min(100, max(0, score))
    if risk_score >= 60:
        risk_level = "High"
    elif risk_score >= 30:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "risk_level": risk_level,
        "risk_score": risk_score,
        "factors": factors,
        "factors_summary": "; ".join(factors),
    }


if __name__ == "__main__":
    sample_cases = [
        {"age": 28, "is_smoker": False, "smoking_years": 0, "family_history": False},
        {"age": 50, "is_smoker": False, "smoking_years": 0, "family_history": True},
        {"age": 62, "is_smoker": True, "smoking_years": 30, "family_history": True},
    ]

    expected_levels = ["Low", "Medium", "High"]
    print("Running risk_calc.py self-test...")
    for case, expected in zip(sample_cases, expected_levels):
        result = calculate_patient_risk(**case)
        assert result["risk_level"] == expected, f"Expected {expected}, got {result}"
        assert 0 <= result["risk_score"] <= 100
        print(
            f"  Input={case} -> Level={result['risk_level']} "
            f"(Score={result['risk_score']}/100) | {result['factors_summary']}"
        )
    print("risk_calc.py self-test passed!")
