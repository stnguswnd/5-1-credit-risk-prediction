import argparse
from datetime import datetime, timezone
import json
import pickle
import platform
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import sklearn
from src import regression, classification
from src.data import RAW, REPORT, LOCAL, FEATURES, digest, dump, load
from src.rules import rules


def write_predictions(path, index, predictions, maximum):
    """Keep held-out prediction data local and preserve the split order."""
    table = pd.DataFrame(predictions, index=index)
    if table.empty or not table.index.is_unique or not ((table >= 0) & (table <= maximum)).all().all():
        raise ValueError('invalid prediction rows or scores')
    table.to_csv(path, index_label='row_index')


def export(x,train,test):
    meta = json.loads((LOCAL/'trained.json').read_text())
    for key,path in [('model',LOCAL/'forest.pkl'),('source',RAW),('split',LOCAL/'split.npz')]:
        if digest(path) != meta[key]:
            raise ValueError('training artifact changed')
    model = pickle.loads((LOCAL/'forest.pkl').read_bytes())
    best = json.loads((REPORT/'classification_lock.json').read_text())['best']
    if any(model.get_params()[key] != value for key, value in best.items()):
        raise ValueError('selected parameters differ from the trained model')
    p = classification.probability(model,x.iloc[test[:10]])
    np.testing.assert_allclose(p,meta['probabilities'],atol=1e-12,rtol=0)
    folder = LOCAL/'m23'
    folder.mkdir(exist_ok=True)
    for path,name in [(RAW,'finance_data.csv'),(LOCAL/'forest.pkl','rf_pipeline.pkl'),(LOCAL/'split.npz','split.npz')]:
        shutil.copyfile(path,folder/name)
    manifest = dict(generator='data_gen.py seed 42, income floor 1500, lower 15% and U > 0.2',
        sha256={name:digest(folder/name) for name in ('finance_data.csv','split.npz','rf_pipeline.pkl')},
        features=FEATURES, classes=model.classes_.tolist(), test_indices=test[:10].tolist(),
        probabilities=p.tolist(),versions=dict(python=platform.python_version(),numpy=np.__version__,
        pandas=pd.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__),
        best_params={k.split('__')[-1]:v for k,v in best.items()},
        settings=dict(random_state=42,class_weight='balanced',folds=5,scoring='f1',threshold=.5,
                      train=len(train),test=len(test),shuffle=True,preprocessing='median + StandardScaler'))
    dump(folder/'manifest.json',manifest)
    dump(REPORT/'model_recipe.json',manifest)
    print('10 probabilities verified', manifest['best_params'])


def verify_predictions(x, credit, y, test):
    """Recompute all test metrics from saved predictions without refitting."""
    from src.rules import metrics
    def read_table(filename, columns, limit):
        table = pd.read_csv(LOCAL / filename, index_col='row_index', float_precision='round_trip')
        if list(table) != columns or not np.array_equal(table.index, test):
            raise ValueError(f'{filename}: prediction schema or split order mismatch')
        if not ((table >= 0) & (table <= limit)).all().all():
            raise ValueError(f'{filename}: invalid prediction range')
        return table

    scores = read_table('test_credit.csv', ['Ridge', 'Lasso'], 1000)
    probs = read_table('test_probabilities.csv', ['logistic', 'rf'], 1)
    expected = json.loads((REPORT / 'regression.json').read_text())
    actual = credit.iloc[test].to_numpy()
    for name, values in scores.items():
        error = values.to_numpy() - actual
        recomputed = [np.sqrt(np.mean(error**2)), np.mean(np.abs(error)),
                      1 - np.sum(error**2) / np.sum((actual - actual.mean())**2)]
        np.testing.assert_allclose(recomputed, [expected[name][k] for k in ('rmse', 'mae', 'r2')],
                                   atol=1e-12, rtol=1e-12)
    expected = json.loads((REPORT / 'classification.json').read_text())
    predictions = dict(normal=np.zeros(len(test)), rules=rules(x.iloc[test]),
                       logistic=probs.logistic.to_numpy(), rf=probs.rf.to_numpy())
    for name, values in predictions.items():
        result = metrics(y.iloc[test], values, 2 if name == 'rules' else .5)
        for key, value in result.items():
            np.testing.assert_allclose(value, expected[name][key], atol=1e-12, rtol=1e-12)
    manifest = json.loads((LOCAL / 'm23/manifest.json').read_text())
    for filename in ('finance_data.csv', 'split.npz', 'rf_pipeline.pkl'):
        if digest(LOCAL / 'm23' / filename) != manifest['sha256'][filename]:
            raise ValueError(f'{filename}: bundle digest mismatch')
    if digest(RAW) != manifest['sha256']['finance_data.csv'] or digest(LOCAL / 'split.npz') != manifest['sha256']['split.npz']:
        raise ValueError('bundle source or split differs from the evaluation')
    np.testing.assert_array_equal(manifest['test_indices'], test[:10])
    np.testing.assert_allclose(manifest['probabilities'], probs.rf.iloc[:10], atol=1e-12, rtol=0)
    print(f'{len(test)} Test rows verified: regression, classification, bundle and 10 RF probes')


def run(stage):
    print(datetime.now(timezone.utc).isoformat(),stage,flush=True)
    x,credit,y,tr,te = load(stage=='baseline')
    if stage == 'verify':
        return verify_predictions(x, credit, y, te)
    Path('figures').mkdir(exist_ok=True)
    train = x.iloc[tr]
    if stage=='baseline':
        scores = rules(train)
        info = dict(rows=len(x),columns=8,missing=0,sha256=digest(RAW),positive=int(y.sum()),
                    fraction=y.mean(),quantile=credit.quantile(.15),threshold=2,
                    train_positive=int(y.iloc[tr].sum()),train_counts=np.bincount(scores).tolist())
        dump(REPORT/'baseline.json',info)
        print(info)
    elif stage=='regression':
        models = regression.train(train,credit.iloc[tr])
        print(regression.evaluate(models,x.iloc[te],credit.iloc[te]))
        write_predictions(LOCAL/'test_credit.csv', te,
                          {name:regression.predict(model,x.iloc[te]) for name,model in models.items()},1000)
    elif stage=='classification':
        lr,rf = classification.train(train,y.iloc[tr])
        for model in [lr,rf]:
            num = model[0].named_transformers_['num']
            np.testing.assert_allclose(num[0].statistics_,train.median())
            np.testing.assert_allclose(num[1].mean_,train.mean())
        print(classification.evaluate(lr,rf,x.iloc[te],y.iloc[te]))
        write_predictions(LOCAL/'test_probabilities.csv', te,
                          {name:classification.probability(model,x.iloc[te])
                           for name,model in [('logistic',lr),('rf',rf)]},1)
        path = LOCAL/'forest.pkl'
        path.write_bytes(pickle.dumps(rf))
        dump(LOCAL/'trained.json',dict(model=digest(path),source=digest(RAW),split=digest(LOCAL/'split.npz'),
            probabilities=classification.probability(rf,x.iloc[te[:10]]).tolist()))
    else:
        export(x,tr,te)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['baseline','regression','classification','export','verify'])
    run(parser.parse_args().stage)
