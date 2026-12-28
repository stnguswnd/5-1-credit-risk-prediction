from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = 'age annual_income spending_score debt_ratio credit_card_count overdue_count_6m'.split()
TARGETS = ['credit_score', 'is_overdue']
LOCAL = Path('local')
REPORT = Path('reports')
RAW = Path('finance_data.csv')
# Reference output of the supplied seed-42 generator, with LF line endings.
SOURCE_LF_SHA256 = '4ddf83dd154ee23bb2374a2bbc1aa56d537ef7ad5114c2f162078756542fe1a2'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_source(path):
    canonical = Path(path).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(canonical).hexdigest() != SOURCE_LF_SHA256:
        raise ValueError('expected unmodified finance_data.csv from data_gen.py with seed 42')


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')


def check_features(x):
    if list(x) != FEATURES:
        raise ValueError('expected exactly the six input features')


def check_split(train, test, n):
    if (len(train) != n*4//5 or train.dtype.kind not in 'iu' or test.dtype.kind not in 'iu'
            or not np.array_equal(np.sort(np.r_[train, test]), np.arange(n))):
        raise ValueError('invalid split')


def load(create=False):
    check_source(RAW)
    df = pd.read_csv(RAW)
    if list(df) != FEATURES + TARGETS or df.shape != (10000,8) or df.isna().any().any():
        raise ValueError('source schema or missing value mismatch')
    x = df[FEATURES]
    check_features(x)
    y = df.is_overdue
    split = LOCAL/'split.npz'
    lock = LOCAL/'source.json'
    if not split.exists():
        if not create:
            raise ValueError('run baseline first')
        LOCAL.mkdir(exist_ok=True)
        train, test = train_test_split(np.arange(len(df)), test_size=.2, random_state=42, stratify=y)
        np.savez(split, train_idx=train, test_idx=test)
        dump(lock, dict(raw=digest(RAW), split=digest(split)))
    if json.loads(lock.read_text()) != dict(raw=digest(RAW), split=digest(split)):
        raise ValueError('source/split changed')
    with np.load(split, allow_pickle=False) as data:
        train, test = data['train_idx'], data['test_idx']
    check_split(train, test, len(df))
    return x, df.credit_score, y, train, test
