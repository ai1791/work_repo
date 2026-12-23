"""Проверка единицы наблюдения, плановых сравнений и неполных пар."""

from copy import deepcopy
import json
import math
import unittest

from scipy import stats

from object_concentration.research_statistics import compare


A, B, DELTA = "carriage.inside_A_pct", "carriage.inside_B_pct", "carriage.delta_pp"
VISUAL = "carriage.attention.visual_pct"


def _row(pid, features, visit=1, group="one", device="keyboard"):
    return dict(participant_id=str(pid), visit_id=str(visit), group=group,
                synthetic=True, profile={}, input=device, features=features)


def _get(rows, **values):
    matches = [r for r in rows if all(r[key] == value for key, value in values.items())]
    if len(matches) != 1:
        raise AssertionError((values, matches))
    return matches[0]


class ComparisonTests(unittest.TestCase):
    def test_each_participant_once_not_each_visit(self):
        records = [_row(1, {B: 10}), _row(1, {B: 20}, 2), _row(1, {B: 30}, 3),
                   _row(2, {B: 40}), _row(3, {B: None})]
        original = deepcopy(records)
        result = compare(records)
        self.assertEqual(original, records)
        row = _get(result["summary"], metric=B)
        self.assertEqual((row["participants"], row["n"], row["mean"]), (3, 2, 30))
        self.assertEqual((row["q1"], row["median"], row["q3"], row["iqr"]), (25, 30, 35, 10))
        self.assertAlmostEqual(row["sd"], math.sqrt(200))
        self.assertAlmostEqual(row["ci_high"], 30 + stats.t.ppf(.975, 1) * 10)
        within = _get(result["within"], metric=B, participant_id="1")
        self.assertEqual((within["n"], within["sd"]), (3, 10))

    def test_pair_before_averaging_no_cross_visit_pair(self):
        records = [_row(1, {A: 41, B: 40}), _row(1, {A: 80, B: 77}, 2),
                   _row(1, {A: 95}, 3), _row(2, {A: 20, B: 16}),
                   _row(3, {A: 70}), _row(3, {B: 5}, 2)]
        result = compare(records)
        row = _get(result["paired"], metric=DELTA)
        self.assertEqual((row["n"], row["difference"]), (2, 3))
        self.assertAlmostEqual(row["p"], stats.ttest_1samp([2, 4], 0).pvalue)
        self.assertAlmostEqual(row["effect"], 3 / math.sqrt(2))
        self.assertEqual(_get(result["summary"], metric=DELTA)["n"], 2)
        self.assertIsNone(_get(result["within"], metric=DELTA, participant_id="3")["mean"])

    def test_primary_orientation_welch_and_holm(self):
        # Одинаковый нейтральный набор для любой перестановки названий групп.
        records = [_row(i, {B: x, "other": x}, group=g)
                   for i, (g, x) in enumerate(zip(("pd", "et", "third") * 3,
                                                  [3, 2, 6, 5, 5, 8, 7, 4, 9]))]
        result = compare(records)
        main = _get(result["contrasts"], primary=True)
        self.assertEqual((main["metric"], main["group_a"], main["group_b"]), (B, "pd", "et"))
        expected = stats.ttest_ind([3, 5, 7], [2, 5, 4], equal_var=False)
        self.assertAlmostEqual(main["difference"], 5 - 11 / 3)
        self.assertAlmostEqual(main["ci_low"], expected.confidence_interval().low)
        self.assertAlmostEqual(main["p"], expected.pvalue)
        self.assertEqual(main["p"], main["p_adjusted"])
        self.assertGreater(main["effect"], 0)
        secondary = sorted((r for r in result["contrasts"] if not r["primary"]),
                           key=lambda r: r["p"])
        self.assertEqual(len(secondary), 5)
        expected = 0
        for i, row in enumerate(secondary):
            expected = min(1, max(expected, (5 - i) * row["p"]))
            self.assertAlmostEqual(row["p_adjusted"], expected)

    def test_repeats_with_irregular_counts(self):
        records = [_row(i, {"m": value}, j)
                   for i, seq in enumerate(((2, 4), (12, 14), (22, 24, 23), (90,)))
                   for j, value in enumerate(seq)]
        row = _get(compare(records)["repeatability"], metric="m")
        self.assertEqual((row["n"], row["visits"]), (3, 7))
        self.assertAlmostEqual(row["within_sd"], math.sqrt(6 / 4))
        self.assertAlmostEqual(row["repeatability_limit"], 1.96 * math.sqrt(3))
        self.assertGreater(row["icc"], .98)

    def test_predefined_correlations_only_and_required_joint_n(self):
        records = [_row(i, {B: i, VISUAL: 100 - i, "carriage.legacy.mean_score": i,
                            "carriage.legacy.inside_pct": i}) for i in range(5)]
        records += [_row(5, {B: 1}), _row(5, {VISUAL: 1}, 2)]
        rows = compare(records)["correlations"]
        self.assertEqual({r["method"] for r in rows}, {"pearson", "spearman"})
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["n"], 5)
            self.assertAlmostEqual(row["r"], -1)
            self.assertLessEqual(row["p"], row["p_adjusted"])
            self.assertFalse(any("legacy" in row[key] for key in ("metric_a", "metric_b")))
        self.assertTrue(all(r["r"] is None for r in compare(records[:4])["correlations"]))
        repeated = [_row(1, {B: i, VISUAL: i ** 2}, i) for i in range(5)]
        rows = compare(repeated)["correlations"]
        self.assertIsNone(_get(rows, level="between", method="pearson")["r"])
        self.assertAlmostEqual(_get(rows, level="within", method="spearman")["r"], 1)

    def test_devices_and_provenance(self):
        records = [_row(1, {"m": 2}), _row(1, {"m": 10}, 2, device="joystick")]
        result = compare(records)
        self.assertEqual(_get(result["summary"], input="keyboard")["mean"], 2)
        self.assertEqual(_get(result["summary"], input="joystick")["mean"], 10)
        self.assertEqual(result["repeatability"], [])
        with self.assertRaises(ValueError):
            compare(records + [dict(records[1], synthetic=False)])
        with self.assertRaises(ValueError):
            compare([dict(records[0], profile={"synthetic": False})])
        with self.assertRaises(ValueError):
            compare([records[0], records[0]])
        with self.assertRaises(ValueError):
            compare([records[0], dict(records[1], group="other")])

    def test_empty_constant_missing_values_are_json_safe(self):
        self.assertEqual(compare([])["summary"], [])
        records = [_row(i, {B: 30, VISUAL: 0, "m": float("nan"), "x": float("inf")},
                        group=str(i % 2)) for i in range(10)]
        result = compare(records)
        self.assertIsNone(_get(result["summary"], metric="m", group="1")["mean"])
        self.assertIsNone(_get(result["contrasts"], metric=B)["effect"])
        self.assertTrue(all(r["p"] is None for r in result["correlations"]))
        json.dumps(result, allow_nan=False)

    def test_mixed_condition_model_and_interaction(self):
        pairs = [(12, 15), (10, 10), (13, 12), (16, 14), (11, 9),
                 (17, 12), (15, 13), (18, 16), (18, 14), (21, 17)]
        records = [_row(i, {A: a, B: b}, group="one" if i < 5 else "two")
                   for i, (a, b) in enumerate(pairs)]
        model = compare(records)["models"][0]
        self.assertEqual(model["status"], "ok")
        self.assertAlmostEqual(_get(model["coefficients"], term="A-B")["estimate"], .4)
        self.assertAlmostEqual(_get(model["coefficients"], term="(A-B):two")["estimate"], 3)
        self.assertEqual(compare(records[:-1])["models"][0]["coefficients"], [])
        json.dumps(model, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
