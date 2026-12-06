"""Independent numerical and data-leakage checks for the server controls."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from dual_factor.run_manifest import file_hash
from eog_controls.data import load_inputs, FEATURES
from eog_controls.models import calibrate, fit_controls
from eog_controls.runner import validate_config, run_controls, run_power
from eog_controls.statistics import (comparison_matrix, weighted_auc, paired_bootstrap,
                                    finite_expected_auc, gaussian_gap, simulate_design, template_covariance)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def setup_inputs(tmp_path):
    cfg = yaml.safe_load((ROOT/'configs/eog_matched_controls.yaml').read_text())
    ids = [str(i) for i in range(1,6)]
    meta_rows, feature_rows, deep_rows = [], [], []
    rng = np.random.default_rng(711)
    for subject in ids:
        for label,test in enumerate(['1','2']):
            for index in [0,3,6]:
                kss = 3 if label == 0 else 7
                nfix = 20+int(subject)+2*label
                row = {'subject':subject,'test':test,'window_idx':index,'kss':kss,'label':label,
                       'state':'alert' if label==0 else 'drowsy', 'start_sec':index*10,'end_sec':index*10+30,
                       'n_fixations':nfix,'n_saccades':12}
                meta_rows.append(row)
                features = {c:10*label+i+int(subject)*.15+rng.normal(scale=.05) for i,c in enumerate(FEATURES)}
                features['FN']=nfix/30
                feature_rows.append({**{k:row[k] for k in ['subject','test','window_idx','kss','start_sec','end_sec']},'valid':True,**features})
                deep_rows.append({**{k:row[k] for k in ['subject','test','window_idx','kss','label','state']},
                                  'probability':.15+.65*label+int(subject)*.01+index*.001,'n_seeds':3})
    # One person's window ranks overlap; constant perfect ranks cannot supply
    # any between-person covariance for a meaningful power-template test.
    deep_rows[0]['probability']=.97
    meta,features,deep = pd.DataFrame(meta_rows),pd.DataFrame(feature_rows),pd.DataFrame(deep_rows)
    run=tmp_path/'deep';run.mkdir()
    meta.to_csv(tmp_path/'meta.csv',index=False);features.to_csv(tmp_path/'features.csv',index=False)
    deep.to_csv(run/'window_predictions.csv',index=False)
    folds=[]
    for i,subject in enumerate(ids):
        val=ids[(i+1)%len(ids)]
        folds.append({'fold':i,'heldout_subject':subject,'validation_subject':val,
                      'train_subjects':'|'.join(x for x in ids if x not in [subject,val]),'status':'ok'})
    pd.DataFrame(folds).to_csv(run/'folds.csv',index=False)
    (run/'config_used.yaml').write_text(yaml.safe_dump({'data':{'alert_max':4,'drowsy_min':6,'window_sec':30.,'stride_sec':10.,'primary_phase':0},
                                                       'training':{'replicate_seeds':[11,12,13]}}))
    (tmp_path/'cache.json').write_text(json.dumps({'metadata_sha256':file_hash(tmp_path/'meta.csv')}))
    cfg['inputs'].update(deep_run=str(run),feature_matrix=str(tmp_path/'features.csv'),metadata=str(tmp_path/'meta.csv'),cache_manifest=str(tmp_path/'cache.json'))
    cfg['data']['min_calibration_windows']=2
    cfg['evaluation']['bootstrap_iterations']=50
    cfg['output']['root']=str(tmp_path/'results')
    cfg['power'].update(simulations=8,bootstrap_iterations=20,sample_sizes=[5],baseline_aucs=[.7],target_deltas=[0,.05],correlation_scales=[1.])
    return cfg,tmp_path


def test_auc_with_ties_and_duplicate_whole_people_matches_sklearn():
    scores=np.array([[0.,1.],[1.,1.],[-2.,3.],[2.,2.]])
    counts=np.array([2,0,1,1])
    repeated=np.repeat(scores,counts,axis=0)
    actual=roc_auc_score(np.tile([0,1],len(repeated)),repeated.ravel())
    assert weighted_auc(comparison_matrix(scores),counts)[0] == pytest.approx(actual)


def test_bootstrap_preserves_pairing_and_same_draws_for_identical_methods():
    scores=np.array([[0.,1.],[.3,.8],[.7,.6],[.1,.9]])
    draws,counts=paired_bootstrap({'a':scores,'b':scores.copy()},40,12)
    assert np.array_equal(draws.a,draws.b)
    assert np.all(counts.sum(axis=1)==len(scores))
    repeat=np.repeat(scores,counts[0],axis=0)
    assert draws.a.iloc[0] == pytest.approx(roc_auc_score(np.tile([0,1],len(repeat)),repeat.ravel()))


def test_calibration_does_not_read_test_labels_and_center_uses_subject_median():
    frame=pd.DataFrame({'subject':['1']*4,'state':['alert']*2+['drowsy']*2,'label':[0,0,1,1],'probability':[.1,.3,.7,.9]})
    for method in ['raw','rank','center']:
        a=calibrate(frame,method,2)
        changed=frame.copy();changed['label']=1-frame.label;changed['state']='changed'
        b=calibrate(changed,method,2)
        assert np.array_equal(a.score,b.score)
    result=calibrate(frame,'center',2)
    assert np.median(result.score)==pytest.approx(0)


@pytest.mark.parametrize('change', ['missing_test','duplicate','wrong_label','leaking_fold','changed_metadata_hash','wrong_timestamp'])
def test_input_integrity_errors_do_not_silently_change_test_set(setup_inputs,change):
    cfg,root=setup_inputs
    run=Path(cfg['inputs']['deep_run'])
    if change in ['missing_test','duplicate','wrong_label']:
        frame=pd.read_csv(run/'window_predictions.csv')
        if change=='missing_test':frame=frame.iloc[1:]
        elif change=='duplicate':frame=pd.concat([frame,frame.iloc[[0]]])
        else:frame.loc[0,'label']=1
        frame.to_csv(run/'window_predictions.csv',index=False)
    elif change=='leaking_fold':
        frame=pd.read_csv(run/'folds.csv');frame.loc[0,'train_subjects']=str(frame.loc[0,'heldout_subject'])+'|3|4';frame.to_csv(run/'folds.csv',index=False)
    elif change=='changed_metadata_hash':
        p=Path(cfg['inputs']['metadata']);p.write_text(p.read_text()+'\n')
    else:
        p=Path(cfg['inputs']['feature_matrix']);frame=pd.read_csv(p);frame.loc[0,'start_sec']=1.;frame.to_csv(p,index=False)
    with pytest.raises(ValueError):load_inputs(cfg,root)


def test_matched_mode_requires_real_manifest_anchors(setup_inputs):
    cfg,root=setup_inputs
    cfg['data']['feature_mode']='matched_exploratory'
    with pytest.raises(ValueError,match='manifest'):load_inputs(cfg,root)
    fake=root/'fake.json';fake.write_text(json.dumps({'event_counts_match':True}))
    cfg['inputs']['feature_manifest']=str(fake)
    with pytest.raises(ValueError,match='anchors'):load_inputs(cfg,root)


def test_test_and_validation_features_never_fit_the_training_scaler(setup_inputs):
    cfg,root=setup_inputs
    bundle=load_inputs(cfg,root)
    _,a=fit_controls(bundle,cfg['models'])
    changed=deepcopy(bundle)
    mask=changed['joined'].subject.isin(['1','2'])
    changed['joined'].loc[mask,FEATURES]+=10000
    _,b=fit_controls(changed,cfg['models'])
    aa=next(row for row in a if row['fold']==0 and row['model']=='six_lr')
    bb=next(row for row in b if row['fold']==0 and row['model']=='six_lr')
    assert aa['feature_scaler_mean']==bb['feature_scaler_mean']
    assert aa['coefficients']==bb['coefficients']
    assert set(aa['train_subjects'])=={'3','4','5'}


def test_closed_protocol_rejects_changed_primary_or_effect_gate(setup_inputs):
    cfg,_=setup_inputs
    validate_config(cfg)
    for key,value in [('primary_calibration','center'),('min_delta_auc',.01)]:
        changed=deepcopy(cfg);changed['evaluation'][key]=value
        with pytest.raises(ValueError):validate_config(changed)


def test_finite_pair_auc_target_includes_correlated_same_person_comparisons():
    covariance=np.array([[1.,.8],[.8,1.]])
    n=5;gap=gaussian_gap(.75,covariance,n)
    assert finite_expected_auc(gap,covariance,n)==pytest.approx(.75,abs=1e-10)
    rng=np.random.default_rng(62)
    # Independent Monte Carlo samples validate the finite-cohort target formula.
    x=rng.multivariate_normal([-gap/2,gap/2],covariance,size=(15000,n))
    empirical=(x[:,:,1,None]>x[:,None,:,0]).mean()
    assert empirical==pytest.approx(.75,abs=.01)


def test_power_reports_distinct_gate_probabilities_and_mc_uncertainty():
    covariance=np.eye(4);covariance[0,2]=covariance[2,0]=.6;covariance[1,3]=covariance[3,1]=.6
    result=simulate_design(covariance,8,.7,.05,30,40,711)
    assert result['expected_finite_delta']==pytest.approx(.05,abs=1e-9)
    assert 0<=result['combined_gate_probability']<=result['positive_detection_probability']<=1
    assert len(result['combined_gate_mc_ci'])==2
    assert result==simulate_design(covariance,8,.7,.05,30,40,711)


def test_degenerate_between_person_power_template_is_rejected():
    identical_people=np.tile([0.,1.],(5,1))
    with pytest.raises(ValueError,match='covariance'):template_covariance(identical_people,identical_people)


def test_end_to_end_outputs_and_reproducible_results(setup_inputs):
    cfg,root=setup_inputs
    first=run_controls(cfg,root);second=run_controls(cfg,root)
    for name in ['report.md','primary_bootstrap.csv','state_predictions.csv','window_feature_audit.csv','lr_folds.json','paired_comparisons.csv','figures/control_comparison.png']:
        assert (first/name).is_file()
    assert pd.read_csv(first/'state_predictions.csv').shape[0]==5*2*3*3
    assert json.loads((first/'protocol_lock.json').read_text())['status']=='complete'
    assert json.loads((first/'result.json').read_text())['primary']==json.loads((second/'result.json').read_text())['primary']
    output=run_power(cfg,root,first,smoke=True)
    assert json.loads((output/'result.json').read_text())['smoke_test'] is True
    assert (output/'template.json').is_file() and (output/'scenarios.csv').is_file()


def test_smoke_controls_cannot_become_power_evidence(setup_inputs):
    cfg,root=setup_inputs
    output=run_controls(cfg,root,smoke=True)
    with pytest.raises(ValueError,match='non-smoke'):run_power(cfg,root,output)


def test_power_rejects_modified_control_states(setup_inputs):
    cfg,root=setup_inputs
    output=run_controls(cfg,root)
    p=output/'state_predictions.csv';p.write_text(p.read_text()+'\n')
    with pytest.raises(ValueError,match='fingerprint'):run_power(cfg,root,output,smoke=True)


@pytest.mark.parametrize('mismatch', [False,True])
def test_raw_feature_rebuild_checks_counts_and_binds_manifest(setup_inputs,monkeypatch,mismatch):
    import sys
    from types import ModuleType,SimpleNamespace
    from eog_controls.features import prepare_features
    cfg,tmp=setup_inputs
    run=Path(cfg['inputs']['deep_run'])
    dc=yaml.safe_load((run/'config_used.yaml').read_text())
    dc['data'].update(subjects=list(range(1,6)),exclude_tests=[],channels=['EOG-H','EOG-V'],kss_file='KSS.txt',
        preprocess={'highpass':.5,'lowpass':30.,'filter_order':4,'hampel_window':51,'hampel_threshold':3.},
        event_detection={'velocity_threshold':'auto','velocity_percentile':70.,'min_fixation_ms':100.,'min_saccade_ms':20.})
    (run/'config_used.yaml').write_text(yaml.safe_dump(dc))
    raw=tmp/'raw';(raw/'psg').mkdir(parents=True);(raw/'KSS.txt').write_text('test KSS fixture')
    meta=pd.read_csv(cfg['inputs']['metadata'],dtype={'subject':str,'test':str})
    records=[];hashes={}
    for (subject,test),group in meta.groupby(['subject','test']):
        f=raw/'psg'/f'{subject}-{test}.edf';f.write_text('stub EDF fixture');hashes[f'psg/{f.name}']=file_hash(f)
        records.append(SimpleNamespace(subject=subject,test=test,kss=int(group.kss.iloc[0]),sampling_rate=10.,
                                       eog_h=np.full(900,float(group.n_fixations.iloc[0])),eog_v=np.ones(900)))
    cache=json.loads(Path(cfg['inputs']['cache_manifest']).read_text())
    cache.update(source_files=hashes,kss_sha256=file_hash(raw/'KSS.txt'))
    Path(cfg['inputs']['cache_manifest']).write_text(json.dumps(cache))
    loader=ModuleType('dual_factor.data.drozy_loader');loader.load_all_records=lambda *a,**kw:records
    monkeypatch.setitem(sys.modules,'dual_factor.data.drozy_loader',loader)
    monkeypatch.setattr('dual_factor.data.preprocess.preprocess_eog',lambda h,v,*a,**kw:(h,v))
    def detector(h,v,*a,**kw):
        return SimpleNamespace(fixations=[None]*(int(h[0])+(1 if mismatch else 0)),saccades=[None]*12,velocity_threshold_used=1.)
    monkeypatch.setattr('dual_factor.features.event_detection.detect_events_ivt',detector)
    monkeypatch.setattr('dual_factor.features.indicators.compute_all_indicators',lambda events,*a,**kw:
        {**{c:1. for c in FEATURES},'FN':len(events.fixations)/30})
    if mismatch:
        with pytest.raises(ValueError,match='Event counts changed'):prepare_features(cfg,ROOT,raw)
        failure=list((tmp/'results/features').glob('*/failure.json'))
        assert len(failure)==1
        return
    out=prepare_features(cfg,ROOT,raw)
    cfg['data']['feature_mode']='matched_exploratory'
    cfg['inputs'].update(feature_matrix=str(out/'indicator_matrix.csv'),feature_manifest=str(out/'manifest.json'))
    bundle=load_inputs(cfg,ROOT)
    assert bundle['audit']['event_count_mismatches']==0
    assert bundle['audit']['cached_feature_rejections']==0
