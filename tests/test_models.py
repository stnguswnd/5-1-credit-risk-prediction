import unittest
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from src.data import check_features, check_split, check_source, FEATURES
from main import write_predictions, verify_predictions
from src.pipeline import build
from src.rules import rules, metrics
from src.regression import predict


class Models(unittest.TestCase):
    def test_verify_rejects_reordered_test_rows(self):
        with TemporaryDirectory() as folder, patch('main.LOCAL', Path(folder)):
            write_predictions(Path(folder) / 'test_credit.csv', [4, 1],
                              {'Ridge': [300., 400.], 'Lasso': [301., 401.]}, 1000)
            with self.assertRaisesRegex(ValueError, 'split order'):
                verify_predictions(None, None, None, np.array([1, 4]))

    def test_source_before_first_split(self):
        expected = b'age,score\n34,900\n'
        with TemporaryDirectory() as folder, patch('src.data.SOURCE_LF_SHA256',
                                                 hashlib.sha256(expected).hexdigest()):
            path = Path(folder) / 'fixture.csv'
            for data in [expected, expected.replace(b'\n', b'\r\n')]:
                path.write_bytes(data)
                check_source(path)
                self.assertEqual(path.read_bytes(), data)
            path.write_bytes(expected.replace(b'900', b'901'))
            with self.assertRaises(ValueError):
                check_source(path)

    def test_indexed_predictions_and_invalid_scores(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'predictions.csv'
            write_predictions(path, [4, 1], {'rf': [0., 1.]}, 1)
            for values in ([0., 1.01], [-1., 0.], [np.nan, 1.]):
                with self.assertRaises(ValueError):
                    write_predictions(path, [4, 1], {'rf': values}, 1)
            with self.assertRaises(ValueError):
                write_predictions(path, [4, 4], {'rf': [0., 1.]}, 1)
            stored = pd.read_csv(path)
            self.assertEqual(stored.row_index.tolist(), [4, 1])
            self.assertEqual(stored.rf.tolist(), [0., 1.])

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
