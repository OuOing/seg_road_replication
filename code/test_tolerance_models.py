import unittest

import numpy as np

from tolerance_models import model_scores


class FixedProbabilities:
    classes_=np.array([2,0,1])
    def predict_proba(self,X):
        return np.tile([.2,.3,.5],(len(X),1))


class ToleranceModelTests(unittest.TestCase):
    def test_nested_probabilities_follow_class_ids_not_column_position(self):
        lower,upper,middle=model_scores(FixedProbabilities(),np.ones((2,6)),list(range(6)),True)
        np.testing.assert_allclose(lower,[.2,.2])
        np.testing.assert_allclose(upper,[.7,.7])
        np.testing.assert_allclose(middle,[.5,.5])
