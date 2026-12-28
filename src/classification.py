import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_curve, ConfusionMatrixDisplay
from .pipeline import build
from .data import FEATURES, REPORT, dump
from .rules import metrics, rules

GRID = {'model__n_estimators':[100,200], 'model__max_depth':[6,12,None],
        'model__min_samples_leaf':[1,5,10]}


def probability(model,x):
    return model.predict_proba(x)[:,list(model.classes_).index(1)]


def train(x,y):
    cv = StratifiedKFold(5,shuffle=True,random_state=42)
    forest = build(RandomForestClassifier(random_state=42,class_weight='balanced'))
    search = GridSearchCV(forest, GRID, scoring='f1', cv=cv, refit=True, n_jobs=2,
                          pre_dispatch=2, error_score='raise', verbose=1).fit(x,y)
    lr = build(LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)).fit(x,y)
    records = [dict(params=params, mean_f1=float(search.cv_results_['mean_test_score'][i]),
                    folds=[float(search.cv_results_[f'split{k}_test_score'][i]) for k in range(5)])
               for i,params in enumerate(search.cv_results_['params'])]
    dump(REPORT/'classification_lock.json',dict(candidates=records,threshold=.5,score='f1',
                                                best=search.best_params_,cv_f1=search.best_score_))
    return lr, search.best_estimator_


def evaluate(lr,rf,x,y):
    scores = dict(normal=np.zeros(len(x)), rules=rules(x), logistic=probability(lr,x), rf=probability(rf,x))
    rows = {key:metrics(y,s,2 if key=='rules' else .5) for key,s in scores.items()}
    fig,axes = plt.subplots(2,2,figsize=(8,7),layout='constrained')
    fig2,ax = plt.subplots(figsize=(6,5),layout='constrained')
    for (key,s),a in zip(scores.items(),axes.flat):
        ConfusionMatrixDisplay(np.array(rows[key]['confusion'])).plot(ax=a,colorbar=False,cmap='Blues',values_format='d')
        a.set_title(key)
        fpr,tpr,_ = roc_curve(y,s)
        ax.plot(fpr,tpr,label=f"{key} AUC {rows[key]['auc']:.4f}")
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title='ROC on 2,000 Test rows')
    ax.legend()
    fig.savefig('figures/confusion.png')
    fig2.savefig('figures/roc.png')
    fig,ax = plt.subplots(figsize=(7,4),layout='constrained')
    importance = rf[-1].feature_importances_
    ax.barh(FEATURES,importance)
    ax.set(xlabel='Mean decrease in impurity (normalized)',title='Random Forest')
    fig.savefig('figures/importance.png')
    plt.close('all')
    dump(REPORT/'classification.json',rows)
    dump(REPORT/'evidence.json',dict(first_index=int(x.index[0]), first=x.iloc[0].to_dict(),
        first_scores={k:float(v[0]) for k,v in scores.items()}, importance=dict(zip(FEATURES,importance)),
        calibration=[dict(lower=i/10,n=int(mask.sum()),positive=int(np.asarray(y)[mask].sum()))
                     for i in range(10) for mask in [np.minimum((scores['rf']*10).astype(int),9)==i]]))
    return rows
