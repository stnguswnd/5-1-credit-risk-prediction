import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from .pipeline import build
from .data import FEATURES, REPORT, dump

ALPHAS = [.01,.1,1,10,100]


def predict(model, x):
    return np.clip(model.predict(x),0,1000)


def neg_rmse(model,x,y):
    return -root_mean_squared_error(y,predict(model,x))


def train(x,y):
    candidates, rows = {}, {}
    for cls in (Ridge,Lasso):
        name = cls.__name__
        path = []
        for alpha in ALPHAS:
            model = build(cls(alpha=alpha, random_state=42))
            with warnings.catch_warnings(record=True) as logs:
                warnings.simplefilter('always')
                scores = -cross_val_score(model,x,y,cv=KFold(5,shuffle=True,random_state=42),
                                          scoring=neg_rmse, error_score='raise')
                model.fit(x,y)
            path.append(dict(alpha=alpha, folds=scores.tolist(), rmse=scores.mean(),
                             coefficients=model[-1].coef_.tolist(), warnings=[str(w.message) for w in logs]))
            candidates[name,alpha] = model
        rows[name] = dict(path=path, best=min(path,key=lambda r:r['rmse'])['alpha'])
        fig, ax = plt.subplots(figsize=(8,4.6))
        ax.semilogx(ALPHAS,[r['coefficients'] for r in path], marker='o')
        ax.legend(FEATURES,fontsize=8,ncol=2)
        ax.set(title=name+' | standardized coefficient paths', xlabel='alpha (log scale)',ylabel='Credit score per SD')
        fig.tight_layout()
        fig.savefig('figures/'+name.lower()+'_path.png')
        plt.close(fig)
    dump(REPORT/'regression_lock.json',rows)
    return {k:candidates[k,v['best']] for k,v in rows.items()}


def evaluate(models,x,y):
    rows = {}
    for name,model in models.items():
        p = predict(model,x)
        assert np.all((p>=0)&(p<=1000))
        rows[name] = dict(rmse=root_mean_squared_error(y,p),mae=mean_absolute_error(y,p),
                          r2=r2_score(y,p), first=float(p[0]))
    dump(REPORT/'regression.json',rows)
    return rows
