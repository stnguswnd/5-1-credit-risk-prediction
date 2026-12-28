import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


def score(row):
    n = 0
    if row.overdue_count_6m >= 3:
        n += 1
    if row.debt_ratio > .7:
        n += 1
    if row.annual_income < 3000:
        n += 1
    if row.credit_card_count > 7:
        n += 1
    if row.overdue_count_6m >= 1 and row.debt_ratio > .5:
        n += 1
    return n


def rules(x):
    return np.array([score(r) for r in x.itertuples()])


def metrics(y, scores, threshold=.5):
    pred = scores >= threshold
    matrix = confusion_matrix(y, pred, labels=[0,1])
    tn, fp, fn, tp = matrix.ravel()
    out = dict(accuracy=accuracy_score(y, pred), precision=precision_score(y,pred,zero_division=0),
               recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
               auc=roc_auc_score(y,scores), confusion=matrix.tolist())
    independent = [(tp+tn)/len(y), tp/max(1,tp+fp), tp/max(1,tp+fn), 2*tp/max(1,2*tp+fp+fn)]
    pos, neg = scores[np.asarray(y)==1], scores[np.asarray(y)==0]
    independent.append(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)))
    np.testing.assert_allclose(independent, list(out.values())[:5])
    return out
