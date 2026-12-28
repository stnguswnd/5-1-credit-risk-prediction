import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from src.data import check_features, check_split, FEATURES
from src.pipeline import build
from src.rules import rules, metrics
from src.regression import predict


class Models(unittest.TestCase):
    def test_thresholds(self):
        frame = pd.DataFrame(dict(overdue_count_6m=[0,1,3,1],debt_ratio=[.7,.5,.71,.7],
                                  annual_income=[3000,3000,2999,2999],credit_card_count=[7,7,8,7]))
        np.testing.assert_array_equal(rules(frame),[0,0,5,2])

    def test_leak(self):
        for name in ['credit_score','is_overdue']:
            with self.assertRaises(ValueError):
                check_features(FEATURES+[name])

    def test_split(self):
        with self.assertRaises(ValueError):
            check_split(np.arange(8),np.array([7,9]),10)

    def test_tied_auc(self):
        r = metrics([0,1,0,1],np.array([0,0,2,2]),2)
        self.assertEqual(r['auc'],.5)
        self.assertEqual(r['confusion'],[[1,1],[1,1]])

    def test_preprocessing(self):
        x = pd.DataFrame({'n':[1,2,3,np.nan], 'cat':['a','a','b',np.nan]})
        model = build(Ridge(), ['n'],['cat']).fit(x,[0,100,200,100])
        out = predict(model,pd.DataFrame({'n':[-1e8,1e8], 'cat':['z','z']}))
        np.testing.assert_array_equal(out,[0,1000])
        self.assertEqual(model[0].named_transformers_['num'][1].mean_[0],2)
