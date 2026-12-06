"""Fixed-C window LR controls with train-only weighted preprocessing."""
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

from .data import FEATURES, KEYS


def calibrate(predictions, method, min_windows=20):
    frame = predictions.copy()
    p = np.clip(frame.probability.to_numpy(float), 1e-8, 1-1e-8)
    frame['logit'] = np.log(p/(1-p))
    if frame.groupby('subject').size().min() < min_windows:
        raise ValueError('Too few fixed test windows for calibration')
    if method == 'raw': frame['score'] = frame.logit
    elif method == 'center': frame['score'] = frame.logit-frame.groupby('subject').logit.transform('median')
    elif method == 'rank': frame['score'] = frame.groupby('subject').logit.rank(method='average', pct=True)
    else: raise ValueError('Unknown calibration')
    frame['calibration'] = method
    return frame


def aggregate(calibrated):
    result = calibrated.groupby(['subject', 'state', 'label'], as_index=False).agg(score=('score', 'mean'), n_windows=('score', 'size'))
    if not result.groupby('subject').size().eq(2).all(): raise ValueError('Exactly two subject states are required')
    return result


def sample_weights(frame):
    counts = frame.groupby(['subject', 'label']).label.transform('size').to_numpy(float)
    weights = 1/counts
    return weights/weights.mean()


def fit_controls(bundle, model_cfg):
    joined, deep = bundle['joined'], bundle['deep']
    predictions, records = [], []
    for fold in bundle['folds'].itertuples():
        train_ids = str(fold.train_subjects).split('|')
        train = joined[joined.subject.isin(train_ids) & joined.feature_available & (joined.label >= 0)].copy()
        validation = joined[joined.subject.eq(fold.validation_subject) & joined.feature_available & (joined.label >= 0)].copy()
        test_keys = deep[deep.subject.eq(fold.heldout_subject)][KEYS]
        test = test_keys.merge(joined, on=KEYS, how='left', validate='one_to_one')
        if set(train.subject) != set(train_ids) or train.label.nunique() != 2:
            raise ValueError(f'Empty or incomplete training fold {fold.fold}')
        if not train.groupby('subject').label.nunique().eq(2).all(): raise ValueError('LR training person lacks one state')
        if fold.heldout_subject in train.subject.values or fold.validation_subject in train.subject.values:
            raise ValueError('Subject leakage in LR fit')
        weights = sample_weights(train)
        scaler = StandardScaler().fit(train[FEATURES], sample_weight=weights)
        z_train, z_test = scaler.transform(train[FEATURES]), scaler.transform(test[FEATURES])
        global_score = lambda z: .5*((z[:,0]-z[:,1]-z[:,2]-z[:,3])/4 + (z[:,4]+z[:,5])/2)
        inputs = {'six_lr': (z_train, z_test), 'global_lr': (global_score(z_train)[:,None], global_score(z_test)[:,None])}
        for name,(x_train,x_test) in inputs.items():
            # Standardize global scalar using training data only as well.
            scalar_scaler = None
            if name == 'global_lr':
                scalar_scaler = StandardScaler().fit(x_train, sample_weight=weights)
                x_train, x_test = scalar_scaler.transform(x_train), scalar_scaler.transform(x_test)
            clf = LogisticRegression(C=model_cfg['regularization_c'], max_iter=model_cfg['max_iter'],
                                     solver='lbfgs', random_state=model_cfg['seed'])
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always', ConvergenceWarning)
                clf.fit(x_train, train.label, sample_weight=weights)
            if any(issubclass(w.category, ConvergenceWarning) for w in captured):
                raise ValueError(f'LR did not converge for fold {fold.fold}, {name}')
            output = test[KEYS+['kss','label','state']].copy()
            output['probability'] = clf.predict_proba(x_test)[:,1]
            output['model'], output['fold'] = name, fold.fold
            predictions.append(output)
            records.append({'fold': fold.fold, 'model': name, 'heldout_subject': fold.heldout_subject,
                            'validation_subject': fold.validation_subject, 'train_subjects': train_ids,
                            'n_train_rows': len(train), 'n_validation_rows_not_used_in_fit': len(validation),
                            'n_test_rows': len(test), 'C': model_cfg['regularization_c'],
                            'feature_scaler_mean': scaler.mean_.tolist(), 'feature_scaler_scale': scaler.scale_.tolist(),
                            'coefficients': clf.coef_.tolist(), 'intercept': clf.intercept_.tolist(),
                            'n_iter': clf.n_iter_.tolist(), 'C_selection': 'fixed_before_control_results; validation not used for tuning'})
    return pd.concat(predictions, ignore_index=True), records
