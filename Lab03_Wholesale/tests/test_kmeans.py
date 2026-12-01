import unittest

import numpy as np

from src.models.kmeans import KMeans
from src.predict import predict_customer
from src.preprocess import clean_data, detect_outliers, log_transform, standardize
from src.utils import adjusted_rand_index, davies_bouldin, calinski_harabasz, silhouette_score_sample
import pandas as pd


class TestKMeans(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[0., 0.], [0., 1.], [9., 9.], [9., 8.], [10., 9.]])

    def test_both_initializers_fit(self):
        for init in ("random", "k-means++"):
            m = KMeans(2, init=init, random_state=7).fit(self.X)
            self.assertEqual(m.centers_.shape, (2, 2))
            self.assertGreaterEqual(m.inertia_, 0)

    def test_reproducible(self):
        a = KMeans(2, init="k-means++", random_state=10).fit(self.X)
        b = KMeans(2, init="k-means++", random_state=10).fit(self.X)
        np.testing.assert_allclose(a.centers_, b.centers_)

    def test_reject_non_finite(self):
        with self.assertRaises(ValueError):
            KMeans(2).fit(np.array([[0., 0.], [np.nan, 1.]]))


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[0., 0.], [0., 1.], [9., 9.], [9., 8.], [10., 9.]])
        self.labels = np.array([0, 0, 1, 1, 1])

    def test_silhouette_high_for_separated(self):
        self.assertGreater(silhouette_score_sample(self.X, self.labels), 0.8)

    def test_ch_db(self):
        self.assertGreater(calinski_harabasz(self.X, self.labels), 0)
        self.assertLess(davies_bouldin(self.X, self.labels), 0.5)

    def test_ari(self):
        self.assertAlmostEqual(adjusted_rand_index([1, 1, 2, 2], [0, 0, 1, 1]), 1.0)
        self.assertLess(adjusted_rand_index([1, 1, 2, 2], [0, 1, 0, 1]), 0.1)


class TestPreprocess(unittest.TestCase):
    def test_standardize(self):
        df = pd.DataFrame({"a": [1., 2., 3.], "b": [10., 20., 40.]})
        X, _, _ = standardize(df, ["a", "b"])
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(X.std(axis=0), 1, atol=1e-12)

    def test_log_and_outliers(self):
        df = pd.DataFrame({"a": [1., 2., 3., 4., 5., 1000.]})
        flags, bounds = detect_outliers(df, ["a"])
        self.assertTrue(flags["a"].iloc[-1])
        np.testing.assert_allclose(log_transform(df, ["a"])["a"].iloc[0], 0.0)

    def test_clean_drops_non_positive(self):
        cfg = {"features": ["a"], "log_transform": True}
        out = clean_data(pd.DataFrame({"a": [1., 0., -3., 5.]}), cfg)
        self.assertEqual(len(out), 2)


class TestPredict(unittest.TestCase):
    def test_predict_validation(self):
        model = KMeans(2, random_state=1).fit(np.random.default_rng(0).normal(size=(20, 2)))
        scaler = {"features": ["a", "b"], "log_transform": True, "means": {"a": 0, "b": 0}, "stds": {"a": 1, "b": 1}}
        with self.assertRaises(ValueError):
            predict_customer({"a": -1, "b": 2}, model, scaler)
        self.assertIn(predict_customer({"a": 1, "b": 2}, model, scaler)["cluster"], (0, 1))


if __name__ == "__main__":
    unittest.main()
