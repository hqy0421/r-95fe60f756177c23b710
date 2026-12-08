"""Implicit multiplication for adjacent same-baseline factors.

Classroom shorthand ``2x`` must parse to the same multiplication meaning as
an explicitly drawn dot ``2·x``. The unwritten sign is a structural ``*``
node with no ink, so every factor keeps its original strokes; a drawn dot
stays an owned, selectable operator stroke. Saved boards round-trip through
SQLite with the dot provenance intact.
"""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from inkequate.expr import polynomial, walk
from inkequate.recognition.ink import read_strokes
from inkequate.recognition.suggest import OfflineSuggester, SuggestionError
from inkequate.review import Reviews
from inkequate.web import samples


# Hand-built pen coordinates in the 640x300 board space, matching the
# simplified template shapes used by the offline geometry adapter.
DIGIT_2 = [[150, 108], [156, 104], [166, 104], [170, 108],
           [168, 112], [150, 124], [170, 124]]
X_LEFT = [[196, 108], [222, 134]]
X_RIGHT = [[222, 108], [196, 134]]
DOT = [[185, 120], [187, 122], [185, 124]]
SUP_2 = [[228, 89.4], [231.6, 87], [237.6, 87], [240, 89.4],
         [238.8, 91.8], [228, 99], [240, 99]]
PLUS_H = [[250, 121], [268, 121]]
PLUS_V = [[259, 112], [259, 130]]
MINUS_H = [[246, 121], [264, 121]]
DIGIT_1 = [[280, 112], [280, 130]]
Y_STROKE = [[240, 110], [253, 123], [263.4, 110], [253, 125.6], [245.2, 136]]
HIGH_3 = [[200, 40], [220, 40], [210, 48], [218, 50], [220, 56], [212, 60], [200, 58]]

PRODUCT_2X = [DIGIT_2, X_LEFT, X_RIGHT]
PRODUCT_2DOTX = [DIGIT_2, DOT, X_LEFT, X_RIGHT]
PRODUCT_2X2 = [DIGIT_2, X_LEFT, X_RIGHT, SUP_2]
PRODUCT_2X_PLUS_1 = [DIGIT_2, X_LEFT, X_RIGHT, PLUS_H, PLUS_V, DIGIT_1]
PRODUCT_2DOTX_PLUS_1 = [DIGIT_2, DOT, X_LEFT, X_RIGHT, PLUS_H, PLUS_V, DIGIT_1]
PRODUCT_2X_MINUS_1 = [DIGIT_2, X_LEFT, X_RIGHT, MINUS_H, DIGIT_1]
PRODUCT_2XY = [DIGIT_2, X_LEFT, X_RIGHT, Y_STROKE]


class ImplicitProduct(TestCase):
    def setUp(self):
        self.suggester = OfflineSuggester()
        files = TemporaryDirectory()
        self.addCleanup(files.cleanup)
        self.db = Path(files.name) / "boards.sqlite3"
        self.reviews = Reviews(self.db)
        self.sample_records = samples()

    def suggest(self, rows):
        strokes = read_strokes(rows)
        tree = self.suggester.suggest(strokes)
        # suggest() already validates ownership; assert the invariant again
        # against the raw stroke ids the way the review store does.
        ids = {stroke.id for stroke in strokes}
        owned = [stroke for part in walk(tree) for stroke in part["ink"]]
        self.assertCountEqual(owned, list(ids))
        self.assertEqual(len(owned), len(set(owned)))
        return tree

    def multiplication_root(self, tree):
        self.assertEqual(tree["kind"], "binary")
        self.assertEqual(tree["value"], "*")
        return tree

    def test_adjacent_baseline_factors_group_without_operator_ink(self):
        tree = self.suggest(PRODUCT_2X)
        root = self.multiplication_root(tree)
        # The unwritten sign owns no stroke of either factor.
        self.assertEqual(root["ink"], [])
        left, right = root["children"]["left"], root["children"]["right"]
        self.assertEqual((left["kind"], left["value"], left["ink"]),
                         ("atom", "2", ["s1"]))
        self.assertEqual((right["kind"], right["value"]), ("atom", "x"))
        self.assertCountEqual(right["ink"], ["s2", "s3"])
        self.assertEqual(polynomial(tree), {("x",): Fraction(2)})

    def test_drawn_dot_remains_owned_and_selectable_operator(self):
        tree = self.suggest(PRODUCT_2DOTX)
        root = self.multiplication_root(tree)
        self.assertEqual(root["ink"], ["s2"])
        dot_owners = [part["id"] for part in walk(tree) if "s2" in part["ink"]]
        self.assertEqual(dot_owners, [root["id"]])
        self.assertEqual(polynomial(tree), {("x",): Fraction(2)})
        # The same stroke-to-owner lookup the browser uses for click-select.
        owner = next(part for part in walk(tree) if "s2" in part["ink"])
        self.assertEqual(owner["id"], root["id"])
        self.assertEqual(owner["kind"], "binary")
        self.assertEqual(owner["value"], "*")

    def test_two_writings_have_same_meaning_but_keep_dot_provenance(self):
        implicit = self.reviews.create(PRODUCT_2X, "2x")
        explicit = self.reviews.create(PRODUCT_2DOTX, "2·x")
        comparison = self.reviews.compare(implicit["id"], explicit["id"])
        self.assertEqual(comparison["result"], "same-structure")
        self.assertEqual(polynomial(implicit["tree"]), polynomial(explicit["tree"]))
        self.assertEqual(implicit["tree"]["ink"], [])
        self.assertEqual(explicit["tree"]["ink"], ["s2"])
        dot_record = next(stroke for stroke in explicit["strokes"] if stroke["id"] == "s2")
        self.assertEqual(dot_record["points"], DOT)

    def test_reopen_preserves_meaning_and_whether_a_dot_was_drawn(self):
        first = self.reviews.create(PRODUCT_2X_PLUS_1, "2x + 1")
        dotted = self.reviews.create(PRODUCT_2DOTX_PLUS_1, "2·x + 1")
        # A fresh store over the same database is exactly a restart/reopen.
        reopened_store = Reviews(self.db)
        reopened = reopened_store.get(first["id"])
        reopened_dotted = reopened_store.get(dotted["id"])
        self.assertEqual(reopened["tree"], first["tree"])
        self.assertEqual(reopened_dotted["tree"], dotted["tree"])
        self.assertEqual(reopened["tree"]["value"], "+")
        self.assertEqual(reopened["tree"]["children"]["right"]["value"], "1")
        product = reopened["tree"]["children"]["left"]
        self.assertEqual((product["kind"], product["value"], product["ink"]),
                         ("binary", "*", []))
        dotted_product = reopened_dotted["tree"]["children"]["left"]
        self.assertEqual(dotted_product["ink"], ["s2"])
        self.assertEqual(reopened_store.compare(first["id"], dotted["id"])["result"],
                         "same-structure")
        self.assertEqual(polynomial(reopened["tree"]),
                         {("x",): Fraction(2), (): Fraction(1)})

    def test_superscript_attaches_to_its_base_before_grouping(self):
        tree = self.suggest(PRODUCT_2X2)
        root = self.multiplication_root(tree)
        power = root["children"]["right"]
        self.assertEqual(power["kind"], "scripts")
        self.assertEqual(power["children"]["base"]["value"], "x")
        self.assertEqual(power["children"]["sup"]["value"], "2")
        # The superscript stroke belongs to the sup atom, not to the group.
        self.assertEqual(power["children"]["sup"]["ink"], ["s4"])
        self.assertEqual(polynomial(tree), {("x", "x"): Fraction(2)})

    def test_factor_group_participates_in_addition_and_subtraction(self):
        plus_tree = self.suggest(PRODUCT_2X_PLUS_1)
        self.assertEqual(plus_tree["kind"], "binary")
        self.assertEqual(plus_tree["value"], "+")
        group = plus_tree["children"]["left"]
        self.assertEqual((group["kind"], group["value"], group["ink"]),
                         ("binary", "*", []))
        self.assertEqual(plus_tree["children"]["right"]["value"], "1")
        self.assertEqual(polynomial(plus_tree),
                         {("x",): Fraction(2), (): Fraction(1)})

        minus_tree = self.suggest(PRODUCT_2X_MINUS_1)
        self.assertEqual(minus_tree["value"], "-")
        self.assertEqual(minus_tree["children"]["left"]["value"], "*")
        self.assertEqual(polynomial(minus_tree),
                         {("x",): Fraction(2), (): Fraction(-1)})

    def test_three_adjacent_factors_group_left_associatively(self):
        tree = self.suggest(PRODUCT_2XY)
        root = self.multiplication_root(tree)
        self.assertEqual(root["ink"], [])
        inner = root["children"]["left"]
        self.assertEqual((inner["kind"], inner["value"]), ("binary", "*"))
        self.assertEqual(inner["children"]["left"]["value"], "2")
        self.assertEqual(inner["children"]["right"]["value"], "x")
        self.assertEqual(root["children"]["right"]["value"], "y")
        self.assertEqual(polynomial(tree), {("x", "y"): Fraction(2)})

    def test_misaligned_adjacent_symbols_return_explanation(self):
        with self.assertRaises(SuggestionError) as caught:
            self.suggest([DIGIT_2, HIGH_3])
        self.assertIn("operator", str(caught.exception))

    def test_shipped_product_samples_round_trip_and_discriminate_dot(self):
        implicit_record = self.sample_records["product"]
        dotted_record = self.sample_records["dot-product"]
        self.assertEqual(implicit_record["title"], "2x")
        self.assertEqual(dotted_record["title"], "2·x")
        implicit = self.reviews.create(implicit_record["strokes"], implicit_record["title"])
        dotted = self.reviews.create(dotted_record["strokes"], dotted_record["title"])
        self.assertEqual(self.reviews.compare(implicit["id"], dotted["id"])["result"],
                         "same-structure")
        self.assertEqual(implicit["tree"]["ink"], [])
        dot_stroke_id = dotted["strokes"][1]["id"]
        self.assertIn(dot_stroke_id, dotted["tree"]["ink"])
        reopened = Reviews(self.db).get(dotted["id"])
        self.assertIn(dot_stroke_id, reopened["tree"]["ink"])
        # The richer sample keeps the script ordering and the additive join.
        summed = self.reviews.create(self.sample_records["product-sum"]["strokes"],
                                     "2x² + 1")
        self.assertEqual(polynomial(summed["tree"]),
                         {("x", "x"): Fraction(2), (): Fraction(1)})
