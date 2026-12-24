import unittest

import numpy as np
import pandas as pd

from src.preprocessing import DataPreprocessor


def dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def run(df, target="target"):
    preprocessor = DataPreprocessor(target)
    X, y = preprocessor.fit_transform(df)
    return preprocessor, dense(X), y


class NumericFeatureTests(unittest.TestCase):
    def test_numeric_columns_are_standardized(self):
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10, 20, 30], "target": [0, 1, 0]})

        _, X, _ = run(df)

        self.assertEqual(X.shape, (3, 2))
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(X.std(axis=0), 1)

    def test_missing_numeric_value_is_filled_with_mean(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "target": [0, 1, 0]})

        _, X, _ = run(df)

        self.assertFalse(np.isnan(X).any())
        self.assertAlmostEqual(X[1, 0], 0.0)

    def test_narrow_numeric_types_are_not_dropped(self):
        df = pd.DataFrame(
            {
                "i32": np.array([1, 2, 3], dtype="int32"),
                "f32": np.array([1.0, 2.0, 3.0], dtype="float32"),
                "u8": np.array([1, 2, 3], dtype="uint8"),
                "target": [0, 1, 0],
            }
        )

        _, X, _ = run(df)

        self.assertEqual(X.shape, (3, 3))


class CategoricalFeatureTests(unittest.TestCase):
    def test_text_column_is_one_hot_encoded(self):
        df = pd.DataFrame({"colour": ["red", "blue", "red"], "target": [0, 1, 0]})

        _, X, _ = run(df)

        np.testing.assert_array_equal(X, [[0, 1], [1, 0], [0, 1]])

    def test_missing_text_value_is_filled_with_most_frequent(self):
        df = pd.DataFrame({"colour": ["red", np.nan, "red", "blue"], "target": [0, 1, 0, 1]})

        _, X, _ = run(df)

        np.testing.assert_array_equal(X[1], X[0])

    def test_category_dtype_column_is_not_dropped(self):
        df = pd.DataFrame(
            {"colour": pd.Series(["red", "blue", "red"], dtype="category"), "target": [0, 1, 0]}
        )

        _, X, _ = run(df)

        self.assertEqual(X.shape, (3, 2))

    def test_bool_column_is_not_dropped(self):
        df = pd.DataFrame({"flag": [True, False, True], "target": [0, 1, 0]})

        _, X, _ = run(df)

        self.assertEqual(X.shape, (3, 2))

    def test_fitted_pipeline_transforms_new_bool_data(self):
        df = pd.DataFrame({"flag": [True, False], "target": [0, 1]})
        preprocessor, X, _ = run(df)

        X_new = preprocessor.pipeline.transform(df[["flag"]])

        np.testing.assert_array_equal(dense(X_new), X)

    def test_unseen_category_is_encoded_as_zeros(self):
        df = pd.DataFrame({"colour": ["red", "blue"], "target": [0, 1]})
        preprocessor, _, _ = run(df)

        X_new = preprocessor.pipeline.transform(pd.DataFrame({"colour": ["green"]}))

        np.testing.assert_array_equal(dense(X_new), [[0, 0]])


class TargetTests(unittest.TestCase):
    def test_text_target_is_label_encoded(self):
        df = pd.DataFrame({"a": [1, 2, 3], "target": ["yes", "no", "yes"]})

        preprocessor, _, y = run(df)

        np.testing.assert_array_equal(y, [1, 0, 1])
        np.testing.assert_array_equal(preprocessor.label_encoder.classes_, ["no", "yes"])

    def test_category_target_is_label_encoded(self):
        df = pd.DataFrame(
            {"a": [1, 2, 3], "target": pd.Series(["yes", "no", "yes"], dtype="category")}
        )

        _, _, y = run(df)

        np.testing.assert_array_equal(y, [1, 0, 1])

    def test_numeric_target_is_unchanged(self):
        df = pd.DataFrame({"a": [1, 2, 3], "target": [1.5, 2.5, 3.5]})

        preprocessor, _, y = run(df)

        self.assertIsNone(preprocessor.label_encoder)
        np.testing.assert_array_equal(y, [1.5, 2.5, 3.5])


class InputTests(unittest.TestCase):
    def test_target_is_excluded_from_features(self):
        df = pd.DataFrame({"a": [1, 2, 3], "target": [0, 1, 0]})

        _, X, _ = run(df)

        self.assertEqual(X.shape, (3, 1))

    def test_input_frame_is_not_modified(self):
        df = pd.DataFrame(
            {"flag": [True, False], "colour": ["red", "blue"], "target": ["yes", "no"]}
        )
        original = df.copy()

        run(df)

        pd.testing.assert_frame_equal(df, original)

    def test_missing_target_column_raises(self):
        df = pd.DataFrame({"a": [1, 2, 3]})

        with self.assertRaises(KeyError):
            DataPreprocessor("target").fit_transform(df)

    def test_missing_target_value_raises(self):
        for values in (["yes", None, "no"], [1.0, np.nan, 0.0]):
            with self.subTest(values=values):
                df = pd.DataFrame({"a": [1, 2, 3], "target": values})

                with self.assertRaisesRegex(ValueError, "missing values"):
                    DataPreprocessor("target").fit_transform(df)


if __name__ == "__main__":
    unittest.main()
