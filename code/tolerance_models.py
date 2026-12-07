"""Standard logistic models for three tolerance states; no coverage claim."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_model(X,states,groups,kind):
    X,states,groups=np.asarray(X),np.asarray(states),np.asarray(groups)
    columns=list(range(3 if kind=='ternary_straight' else 6))
    retained=states!=1 if kind=='stable_only' else np.ones(len(states),dtype=bool)
    fit_groups=groups[retained]
    sources=np.unique(fit_groups)
    weights=np.array([len(fit_groups)/(len(sources)*np.sum(fit_groups==g)) for g in fit_groups])
    labels=(states[retained]==2).astype(int) if kind=='stable_only' else states[retained]
    estimator=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000))
    estimator.fit(X[retained][:,columns],labels,logisticregression__sample_weight=weights)
    return estimator,columns


def model_scores(estimator,X,columns,ternary):
    probabilities=estimator.predict_proba(np.asarray(X)[:,columns])
    classes=list(estimator.classes_)
    if ternary:
        lower=probabilities[:,classes.index(2)]
        middle=probabilities[:,classes.index(1)]
        upper=lower+middle
        if np.any(lower>upper+1e-12) or np.any(upper>1+1e-12):
            raise ValueError('Invalid nested state probabilities')
        return lower,upper,middle
    score=probabilities[:,classes.index(1)]
    return score,None,None
