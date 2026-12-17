"""Unit tests for all four bug-fixed epidemiological weather models."""

import math
import pytest

from plant_disease.epidemiological import (
    assess_grapes_powdery_mildew,
    assess_potato_late_blight,
    assess_tomato_late_blight,
    assess_tomato_late_blight_series,
    calculate_fc,
    calculate_ipi,
    calculate_leaf_wetness,
    calculate_r_index,
    calculate_rh_index,
    calculate_t_index,
    tomato_dri,
)


class TestTomatoLateBlight:
    def test_component_formulas_match_thesis(self):
        # Thesis Section 4.2.2 equations
        assert math.isclose(calculate_fc(12.0), 0.95, rel_tol=1e-6)
        t_idx = calculate_t_index(18.0, 12.0)
        expected_t = (-2.19247 + 0.259906 * 18 - 0.000139 * (18 ** 3) - 6.095832e-6 * (18 ** 4)) * 0.95
        assert math.isclose(t_idx, expected_t, rel_tol=1e-6)

        rh_idx = calculate_rh_index(88.0)
        expected_rh = -34.9972725 + 0.751 * 88 - 0.003909 * (88 ** 2)
        assert math.isclose(rh_idx, expected_rh, rel_tol=1e-6)

        r_idx = calculate_r_index(10.0)
        expected_r = 0.006667 + 0.194405 * 10 + 0.0002239 * 100
        assert math.isclose(r_idx, expected_r, rel_tol=1e-6)

    def test_weather_gates_block_out_of_range_conditions(self):
        assert calculate_ipi(t_avg=18, t_min=7.0, rh_avg=90, rainfall_48h=10) is None  # Tmin <= 7
        assert calculate_ipi(t_avg=8.5, t_min=8.0, rh_avg=90, rainfall_48h=10) is None  # Tav < 9
        assert calculate_ipi(t_avg=26.0, t_min=15.0, rh_avg=90, rainfall_48h=10) is None  # Tav > 25
        assert calculate_ipi(t_avg=18.0, t_min=12.0, rh_avg=80.0, rainfall_48h=10) is None  # RH <= 80
        assert calculate_ipi(t_avg=18.0, t_min=12.0, rh_avg=90.0, rainfall_48h=0.2) is None  # R <= 0.2

    def test_high_risk_threshold_aligned_with_markdown_spec(self):
        # Heavy 48h rain in optimal temperature window crosses IPI >= 15
        res = assess_tomato_late_blight(t_avg=19.0, t_min=14.0, rh_avg=94.0, rainfall_48h=80.0)
        assert res["conditions_met"] is True
        assert res["ipi"] is not None and res["ipi"] >= 15.0
        assert res["dri"] == 1
        assert res["risk_level"] == "HIGH"
        assert tomato_dri(14.99) == 0
        assert tomato_dri(15.0) == 1
        assert tomato_dri(None) is None

    def test_multi_day_cumulative_ipi_series(self):
        days = [
            {"date": f"Day {i}", "t_avg": 18.5, "t_min": 13.0, "rh_avg": 92.0, "rainfall_48h": 22.0}
            for i in range(1, 6)
        ]
        series = assess_tomato_late_blight_series(days, threshold=15.0)
        assert series["days_analyzed"] == 5
        assert series["total_cumulative_ipi"] >= 15.0
        assert series["threshold_crossed_day"] is not None
        assert series["overall_risk_level"] == "HIGH"


class TestGrapesPowderyMildew:
    def test_three_consecutive_conducive_days_trigger_conidial_stage(self):
        conducive_day = [16] * 8 + [24.0] * 8 + [18] * 8  # 8 consecutive hrs in 21.1-29.4
        days = [{"date": f"D{i}", "temps": conducive_day} for i in range(1, 5)]
        res = assess_grapes_powdery_mildew(days)
        assert res["conidial_stage_triggered"] is True
        assert res["trigger_day"] == "D3"
        assert res["daily_results"][0]["risk_index"] == 0
        assert res["daily_results"][1]["risk_index"] == 0
        assert res["daily_results"][2]["risk_index"] == 60
        assert res["daily_results"][3]["risk_index"] == 80
        assert res["overall_risk_level"] == "HIGH"

    def test_heat_spike_35c_offsets_conducive_day_to_plus_10(self):
        # Already triggered at index 60; day with >=6h in [21.1,29.4] AND >=35 C spike -> +10
        mixed_hot = [18] * 4 + [25.0] * 7 + [31, 33, 36.0, 35.5, 32] + [20] * 8
        res = assess_grapes_powdery_mildew(
            [{"date": "HotDay", "temps": mixed_hot}],
            initial_index=60,
            already_triggered=True,
        )
        assert res["daily_results"][0]["delta"] == 10
        assert res["final_risk_index"] == 70

    def test_bounds_clamped_to_0_and_100(self):
        cool = [14.0] * 24
        res_low = assess_grapes_powdery_mildew(
            [{"date": "Cool1", "temps": cool}, {"date": "Cool2", "temps": cool}],
            initial_index=5,
            already_triggered=True,
        )
        assert res_low["final_risk_index"] == 0

        conducive = [25.0] * 12 + [18.0] * 12
        res_high = assess_grapes_powdery_mildew(
            [{"date": "Warm1", "temps": conducive}, {"date": "Warm2", "temps": conducive}],
            initial_index=90,
            already_triggered=True,
        )
        assert res_high["final_risk_index"] == 100

    def test_empty_day_raises(self):
        with pytest.raises(ValueError):
            assess_grapes_powdery_mildew([{"date": "Bad", "temps": []}])


class TestPotatoLateBlightAndLWD:
    def test_potato_high_risk_when_tav_in_10_23_and_over_10_conducive_hours(self):
        hours = [{"temperature": 16.0, "humidity": 94.0} for _ in range(14)] + [
            {"temperature": 20.0, "humidity": 75.0} for _ in range(10)
        ]
        res = assess_potato_late_blight([{"date": "2026-04-14", "hours": hours}])
        assert res["high_risk_days"] == 1
        assert res["overall_risk_level"] == "HIGH"
        assert res["daily_results"][0]["conducive_hours"] == 14
        assert res["daily_results"][0]["disease_risk"] == 1

    def test_potato_low_risk_when_too_hot(self):
        hours = [{"temperature": 27.0, "humidity": 95.0} for _ in range(24)]
        res = assess_potato_late_blight([{"date": "Hot", "hours": hours}])
        assert res["high_risk_days"] == 0
        assert res["daily_results"][0]["temp_in_range_10_23"] is False
        assert res["daily_results"][0]["disease_risk"] == 0

    def test_leaf_wetness_duration_counts_rh_ge_85(self):
        hums = [90] * 13 + [70] * 11
        res = calculate_leaf_wetness([{"date": "WetDay", "humidity": hums}], rh_threshold=85.0)
        assert res["peak_lwd_hours"] == 13
        assert res["daily_results"][0]["max_continuous_wet_hours"] == 13
        assert res["overall_risk_level"] == "HIGH"
