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


def export(x,train,test):
    meta = json.loads((LOCAL/'trained.json').read_text())
    for key,path in [('model',LOCAL/'forest.pkl'),('source',RAW),('split',LOCAL/'split.npz')]:
        if digest(path) != meta[key]:
            raise ValueError('training artifact changed')
    model = pickle.loads((LOCAL/'forest.pkl').read_bytes())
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
        best_params={k.split('__')[-1]:v for k,v in json.loads((REPORT/'classification_lock.json').read_text())['best'].items()},
        settings=dict(random_state=42,class_weight='balanced',folds=5,scoring='f1',threshold=.5,
                      train=len(train),test=len(test),shuffle=True,preprocessing='median + StandardScaler'))
    dump(folder/'manifest.json',manifest)
    dump(REPORT/'model_recipe.json',manifest)
    print('10 probabilities verified', manifest['best_params'])


def run(stage):
    print(datetime.now(timezone.utc).isoformat(),stage,flush=True)
    Path('figures').mkdir(exist_ok=True)
    x,credit,y,tr,te = load(stage=='baseline')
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
    elif stage=='classification':
        lr,rf = classification.train(train,y.iloc[tr])
        for model in [lr,rf]:
            num = model[0].named_transformers_['num']
            np.testing.assert_allclose(num[0].statistics_,train.median())
            np.testing.assert_allclose(num[1].mean_,train.mean())
        print(classification.evaluate(lr,rf,x.iloc[te],y.iloc[te]))
        path = LOCAL/'forest.pkl'
        path.write_bytes(pickle.dumps(rf))
        dump(LOCAL/'trained.json',dict(model=digest(path),source=digest(RAW),split=digest(LOCAL/'split.npz'),
            probabilities=classification.probability(rf,x.iloc[te[:10]]).tolist()))
    else:
        export(x,tr,te)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['baseline','regression','classification','export'])
    run(parser.parse_args().stage)
