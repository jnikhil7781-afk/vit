"""Bug-fixed epidemiological plant disease prediction models.

Implements all four weather-based agricultural models from the cloned
FERGUOUS-Wafa/PlantsDiseasesPredection-Identification repository:
  1. Tomato Late Blight (Integrated Pest Index / IPI model)
  2. Grapes Powdery Mildew (Gubler-Thomas conidial stage risk index)
  3. Potato Late Blight (temperature + high-humidity duration model)
  4. Leaf Wetness Duration (LWD from hourly relative humidity >= 85%)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# 1. Tomato Late Blight Model (IPI - Indice Potenziale Infettivo)
# ---------------------------------------------------------------------------

def calculate_fc(t_min: float) -> float:
    """Temperature correction factor Fc = 0.35 + 0.05 * Tmin."""
    return 0.35 + 0.05 * float(t_min)


def calculate_t_index(t_avg: float, t_min: float) -> float:
    """Daily temperature index TIndex."""
    t = float(t_avg)
    fc = calculate_fc(t_min)
    poly = -2.19247 + 0.259906 * t - 0.000139 * (t ** 3) - 6.095832e-6 * (t ** 4)
    return poly * fc


def calculate_rh_index(rh_avg: float) -> float:
    """Daily relative humidity index RHIndex."""
    rh = float(rh_avg)
    return -34.9972725 + 0.751 * rh - 0.003909 * (rh ** 2)


def calculate_r_index(rainfall_48h: float) -> float:
    """Daily rainfall index RIndex using 48-hour accumulated precipitation (mm)."""
    r = float(rainfall_48h)
    return 0.006667 + 0.194405 * r + 0.0002239 * (r ** 2)


def calculate_ipi(
    t_avg: float,
    t_min: float,
    rh_avg: float,
    rainfall_48h: float,
) -> Optional[float]:
    """Calculate daily Integrated Pest Index (IPI) if weather gates are satisfied.

    Weather conditions required (from TomatoLateBlightModel.md & Thesis Sec. 4.2.2):
      - Tmin > 7 C
      - 9 C <= Tav <= 25 C
      - RHav > 80 %
      - Rainfall (48h) > 0.2 mm
    """
    t = float(t_avg)
    tmin = float(t_min)
    rh = float(rh_avg)
    r = float(rainfall_48h)

    if tmin <= 7.0 or not (9.0 <= t <= 25.0) or rh <= 80.0 or r <= 0.2:
        return None

    t_index = calculate_t_index(t, tmin)
    rh_index = calculate_rh_index(rh)
    r_index = calculate_r_index(r)
    moisture_factor = max(rh_index, r_index)
    return max(0.0, t_index * moisture_factor)


def tomato_dri(ipi: Optional[float], threshold: float = 15.0) -> Optional[int]:
    """Disease Risk Indicator aligned with TomatoLateBlightModel.md specification.

    Returns:
      1 -> High risk of Tomato Late Blight (IPI >= threshold)
      0 -> No / low immediate disease risk (IPI < threshold)
      None -> Weather conditions outside infection window
    """
    if ipi is None:
        return None
    return 1 if ipi >= threshold else 0


def assess_tomato_late_blight(
    t_avg: float,
    t_min: float,
    rh_avg: float,
    rainfall_48h: float,
    threshold: float = 15.0,
) -> Dict[str, Any]:
    """Full structured assessment for Tomato Late Blight IPI model."""
    t = float(t_avg)
    tmin = float(t_min)
    rh = float(rh_avg)
    r = float(rainfall_48h)

    gates = {
        "tmin_above_7": tmin > 7.0,
        "tav_between_9_and_25": 9.0 <= t <= 25.0,
        "rh_above_80": rh > 80.0,
        "rainfall_above_0_2": r > 0.2,
    }
    conditions_met = all(gates.values())

    fc = calculate_fc(tmin)
    t_index = calculate_t_index(t, tmin)
    rh_index = calculate_rh_index(rh)
    r_index = calculate_r_index(r)
    dominant = "RHIndex" if rh_index >= r_index else "RIndex"

    ipi = calculate_ipi(t, tmin, rh, r)
    dri = tomato_dri(ipi, threshold=threshold)

    if not conditions_met or ipi is None:
        risk_level = "NONE"
        risk_label = "Not Conducive (Outside Infection Gate)"
        recommendation = (
            "Weather parameters fall outside Phytophthora infestans infection thresholds. "
            "Continue standard scouting without preventive spray escalation."
        )
    elif ipi >= threshold:
        risk_level = "HIGH"
        risk_label = "High Risk of Tomato Late Blight"
        recommendation = (
            "Daily IPI exceeded threshold (15.0). High blight infection pressure: "
            "inspect lower foliage immediately and apply protective fungicide per local label."
        )
    elif ipi >= threshold * 0.5:
        risk_level = "MODERATE"
        risk_label = "Moderate Risk (Approaching IPI Threshold)"
        recommendation = (
            "Conditions are conducive for sporulation and cumulative IPI is building rapidly. "
            "Monitor next 48h rainfall and avoid overhead irrigation."
        )
    else:
        risk_level = "LOW"
        risk_label = "Low Single-Day Risk (Conducive Window Active)"
        recommendation = (
            "Infection window is active (all 4 gates met) with modest daily IPI. "
            "Track cumulative multi-day IPI; consecutive humid days can cross the 15.0 threshold."
        )

    return {
        "inputs": {
            "t_avg": round(t, 2),
            "t_min": round(tmin, 2),
            "rh_avg": round(rh, 2),
            "rainfall_48h": round(r, 2),
        },
        "gates": gates,
        "conditions_met": conditions_met,
        "components": {
            "fc": round(fc, 4),
            "t_index": round(t_index, 4),
            "rh_index": round(rh_index, 4),
            "r_index": round(r_index, 4),
            "dominant_moisture_factor": dominant,
        },
        "ipi": round(ipi, 4) if ipi is not None else None,
        "threshold": threshold,
        "dri": dri,
        "risk_level": risk_level,
        "risk_label": risk_label,
        "recommendation": recommendation,
    }


def assess_tomato_late_blight_series(
    days: Sequence[Dict[str, Any]],
    threshold: float = 15.0,
) -> Dict[str, Any]:
    """Evaluate multi-day Tomato Late Blight daily and cumulative IPI trajectory."""
    cumulative_ipi = 0.0
    results: List[Dict[str, Any]] = []
    threshold_crossed_day: Optional[str] = None

    for idx, day in enumerate(days):
        label = str(day.get("date") or f"Day {idx + 1}")
        assessment = assess_tomato_late_blight(
            t_avg=float(day["t_avg"]),
            t_min=float(day["t_min"]),
            rh_avg=float(day["rh_avg"]),
            rainfall_48h=float(day["rainfall_48h"]),
            threshold=threshold,
        )
        daily_val = assessment["ipi"] or 0.0
        cumulative_ipi = round(cumulative_ipi + daily_val, 4)
        if cumulative_ipi >= threshold and threshold_crossed_day is None:
            threshold_crossed_day = label

        results.append({
            "date": label,
            "daily_ipi": round(daily_val, 4),
            "cumulative_ipi": cumulative_ipi,
            "conditions_met": assessment["conditions_met"],
            "risk_level": (
                "HIGH" if (daily_val >= threshold or cumulative_ipi >= threshold)
                else assessment["risk_level"]
            ),
            "details": assessment,
        })

    overall_level = "LOW"
    if cumulative_ipi >= threshold:
        overall_level = "HIGH"
    elif cumulative_ipi >= threshold * 0.5:
        overall_level = "MODERATE"
    elif all(not r["conditions_met"] for r in results):
        overall_level = "NONE"

    return {
        "threshold": threshold,
        "days_analyzed": len(results),
        "total_cumulative_ipi": round(cumulative_ipi, 4),
        "threshold_crossed_day": threshold_crossed_day,
        "overall_risk_level": overall_level,
        "daily_results": results,
    }


# ---------------------------------------------------------------------------
# 2. Grapes Powdery Mildew (Gubler-Thomas Conidial Stage Risk Index)
# ---------------------------------------------------------------------------

def _longest_conducive_streak(temps: Sequence[float], low: float = 21.1, high: float = 29.4) -> int:
    """Longest continuous sequence of hourly readings in [21.1, 29.4] C."""
    best = 0
    current = 0
    for t in temps:
        if low <= float(t) <= high:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def assess_grapes_powdery_mildew(
    daily_records: Sequence[Dict[str, Any]],
    initial_index: int = 0,
    already_triggered: bool = False,
) -> Dict[str, Any]:
    """Gubler-Thomas Conidial Stage Grapes Powdery Mildew Risk Index (0-100).

    Rules from GrapesPowdryMildew.py:
      - Conidial stage triggers after 3 consecutive days with >=6 continuous hours
        in [21.1 C, 29.4 C] (+20 points for each of those 3 days -> 60 on day 3).
      - Once triggered:
          * >=6 continuous hours in [21.1, 29.4] C -> +20 points
          * <6 continuous hours in [21.1, 29.4] C  -> -10 points
          * Temperature >= 35.0 C (>=15 min / reading) -> -10 points
          * Combined (>=6h conducive AND >=35.0 C) -> +10 points (+20 - 10)
          * Daily change bounded to [-10, +20]; total index clamped to [0, 100].
    """
    risk_index = max(0, min(100, int(initial_index)))
    triggered = bool(already_triggered)
    trigger_day: Optional[str] = None
    consecutive_conducive_days = 0
    pending_trigger_points = 0
    daily_results: List[Dict[str, Any]] = []

    for idx, day in enumerate(daily_records):
        label = str(day.get("date") or f"Day {idx + 1}")
        temps = [float(x) for x in day.get("temps", [])]
        if not temps:
            raise ValueError(f"Day '{label}' must include at least one hourly temperature reading.")

        streak = _longest_conducive_streak(temps)
        conducive = streak >= 6
        heat_spike = any(t >= 35.0 for t in temps)
        min_temp = min(temps)
        max_temp = max(temps)
        avg_temp = sum(temps) / len(temps)

        prev_index = risk_index
        note = ""

        if not triggered:
            if conducive:
                consecutive_conducive_days += 1
                pending_trigger_points += 20
                if consecutive_conducive_days >= 3:
                    triggered = True
                    trigger_day = label
                    risk_index = min(100, risk_index + pending_trigger_points)
                    if heat_spike:
                        risk_index = max(0, risk_index - 10)
                        note = (
                            "Conidial stage triggered (3 consecutive conducive days: +60), "
                            "adjusted -10 for >=35 C heat spike."
                        )
                    else:
                        note = "Conidial stage triggered (3 consecutive days with >=6h in 21.1-29.4 C)."
                else:
                    note = (
                        f"Pre-trigger conducive day {consecutive_conducive_days}/3 "
                        f"({streak}h continuous in 21.1-29.4 C)."
                    )
            else:
                consecutive_conducive_days = 0
                pending_trigger_points = 0
                note = f"Pre-trigger streak reset ({streak}h < 6h conducive threshold)."
            delta = risk_index - prev_index
        else:
            if conducive and heat_spike:
                raw_delta = 10
                note = ">=6h conducive (+20) offset by >=35 C heat suppression (-10) = +10."
            elif conducive:
                raw_delta = 20
                note = ">=6 continuous hours in 21.1-29.4 C (+20)."
            elif heat_spike:
                raw_delta = -10
                note = "<6h conducive and >=35 C heat spike (capped daily decline at -10)."
            else:
                raw_delta = -10
                note = "<6 continuous hours in 21.1-29.4 C (-10)."

            delta = max(-10, min(20, raw_delta))
            risk_index = max(0, min(100, risk_index + delta))

        if risk_index >= 60:
            day_level = "HIGH"
        elif risk_index >= 40:
            day_level = "MODERATE"
        else:
            day_level = "LOW"

        daily_results.append({
            "date": label,
            "min_temp": round(min_temp, 1),
            "avg_temp": round(avg_temp, 1),
            "max_temp": round(max_temp, 1),
            "max_conducive_streak_hours": streak,
            "conducive_day": conducive,
            "heat_spike_35c": heat_spike,
            "conidial_stage_active": triggered,
            "delta": delta,
            "risk_index": risk_index,
            "risk_level": day_level,
            "note": note,
        })

    final_index = daily_results[-1]["risk_index"] if daily_results else risk_index
    if final_index >= 60:
        overall_level = "HIGH"
        spray_guidance = (
            "High disease pressure (Index 60-100): shorten fungicide spray interval to 7-10 days "
            "(or 7 days for sulfur) and inspect canopy interior."
        )
    elif final_index >= 40:
        overall_level = "MODERATE"
        spray_guidance = (
            "Moderate disease pressure (Index 40-50): maintain standard fungicide interval (10-14 days) "
            "and watch temperature trends closely."
        )
    else:
        overall_level = "LOW"
        spray_guidance = (
            "Low disease pressure (Index 0-30): extended spray interval (14-21 days) is typically sufficient "
            "until conidial index builds above 40."
        )

    return {
        "days_analyzed": len(daily_results),
        "conidial_stage_triggered": triggered,
        "trigger_day": trigger_day,
        "final_risk_index": final_index,
        "peak_risk_index": max((d["risk_index"] for d in daily_results), default=final_index),
        "overall_risk_level": overall_level,
        "spray_guidance": spray_guidance,
        "daily_results": daily_results,
    }


# ---------------------------------------------------------------------------
# 3. Potato Late Blight Risk Model
# ---------------------------------------------------------------------------

def assess_potato_late_blight(daily_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Bug-fixed Potato Late Blight hourly weather risk model.

    Rules from PotatoLateBlight.py:
      - Daily average temperature in [10 C, 23 C]
      - Daily conducive hours (temperature > 10 C AND humidity > 90%) > 10 hours
      -> High disease risk (disease_risk = 1).
    """
    daily_results: List[Dict[str, Any]] = []
    high_risk_days = 0

    for idx, day in enumerate(daily_records):
        label = str(day.get("date") or f"Day {idx + 1}")
        hours = day.get("hours", [])
        if not hours:
            raise ValueError(f"Day '{label}' must include hourly temperature and humidity readings.")

        temps = [float(h["temperature"]) for h in hours]
        hums = [float(h["humidity"]) for h in hours]
        avg_temp = sum(temps) / len(temps)
        avg_hum = sum(hums) / len(hums)

        conducive_hours = sum(
            1 for t, rh in zip(temps, hums) if t > 10.0 and rh > 90.0
        )
        temp_in_range = 10.0 <= avg_temp <= 23.0
        is_high_risk = temp_in_range and conducive_hours > 10

        if is_high_risk:
            risk_level = "HIGH"
            disease_risk = 1
            high_risk_days += 1
        elif temp_in_range and conducive_hours >= 6:
            risk_level = "MODERATE"
            disease_risk = 0
        else:
            risk_level = "LOW"
            disease_risk = 0

        daily_results.append({
            "date": label,
            "hours_recorded": len(hours),
            "avg_temperature": round(avg_temp, 2),
            "avg_humidity": round(avg_hum, 2),
            "conducive_hours": conducive_hours,
            "temp_in_range_10_23": temp_in_range,
            "disease_risk": disease_risk,
            "risk_level": risk_level,
        })

    if high_risk_days > 0:
        overall_level = "HIGH"
        recommendation = (
            f"{high_risk_days} day(s) met Potato Late Blight epidemic criteria "
            "(Tav 10-23 C & >10h with T>10 C, RH>90%). Apply protectant/systemic blight control promptly."
        )
    elif any(d["risk_level"] == "MODERATE" for d in daily_results):
        overall_level = "MODERATE"
        recommendation = (
            "Elevated humidity hours within optimal blight temperature band (10-23 C). "
            "Continue daily weather monitoring and scout lower potato canopy."
        )
    else:
        overall_level = "LOW"
        recommendation = (
            "Weather conditions do not support rapid Phytophthora infestans outbreaks in potato crops."
        )

    return {
        "days_analyzed": len(daily_results),
        "high_risk_days": high_risk_days,
        "overall_risk_level": overall_level,
        "recommendation": recommendation,
        "daily_results": daily_results,
    }


# ---------------------------------------------------------------------------
# 4. Leaf Wetness Duration (LWD) Calculator
# ---------------------------------------------------------------------------

def calculate_leaf_wetness(
    daily_records: Sequence[Dict[str, Any]],
    rh_threshold: float = 85.0,
) -> Dict[str, Any]:
    """Calculate daily Leaf Wetness Duration (LWD) from hourly relative humidity.

    From LeafWetnessDuration.py:
      leaf_wetness = 1 if RH >= 85% else 0
      LWD = daily sum of leaf_wetness hours
    """
    daily_results: List[Dict[str, Any]] = []

    for idx, day in enumerate(daily_records):
        label = str(day.get("date") or f"Day {idx + 1}")
        hums = [float(x) for x in day.get("humidity", [])]
        if not hums:
            raise ValueError(f"Day '{label}' must include hourly relative humidity readings.")

        wet_flags = [1 if rh >= rh_threshold else 0 for rh in hums]
        lwd_hours = sum(wet_flags)

        max_streak = 0
        cur = 0
        for w in wet_flags:
            if w:
                cur += 1
                if cur > max_streak:
                    max_streak = cur
            else:
                cur = 0

        if lwd_hours >= 12:
            risk_level = "HIGH"
        elif lwd_hours >= 6:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"

        daily_results.append({
            "date": label,
            "hours_recorded": len(hums),
            "lwd_hours": lwd_hours,
            "max_continuous_wet_hours": max_streak,
            "avg_humidity": round(sum(hums) / len(hums), 2),
            "peak_humidity": round(max(hums), 2),
            "wet_flags": wet_flags,
            "risk_level": risk_level,
        })

    peak_lwd = max((d["lwd_hours"] for d in daily_results), default=0)
    avg_lwd = sum(d["lwd_hours"] for d in daily_results) / len(daily_results) if daily_results else 0.0

    if peak_lwd >= 12:
        overall_level = "HIGH"
        recommendation = (
            "Prolonged leaf wetness (>=12 hours/day) strongly favors fungal spore germination "
            "(Late Blight, Septoria, Leaf Mold). Improve canopy airflow and avoid evening irrigation."
        )
    elif peak_lwd >= 6:
        overall_level = "MODERATE"
        recommendation = (
            "Moderate leaf wetness window (6-11 hours/day). Monitor morning dew persistence "
            "and susceptible lower foliage."
        )
    else:
        overall_level = "LOW"
        recommendation = "Short leaf wetness duration (<6 hours/day) limits foliar fungal germination."

    return {
        "rh_threshold": rh_threshold,
        "days_analyzed": len(daily_results),
        "average_lwd_hours": round(avg_lwd, 2),
        "peak_lwd_hours": peak_lwd,
        "overall_risk_level": overall_level,
        "recommendation": recommendation,
        "daily_results": daily_results,
    }
