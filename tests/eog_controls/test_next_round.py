from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import yaml

from dual_factor.run_manifest import save_json
from eog_controls.next_round import (load_next, start_run, finish_run, train_raw_controls,
                                    diagnostic_gate, evaluate_raw_predictions)
from eog_controls.raw_signal_controls import inject_raw, reverse_blocks
from eog_si_mset.data import _record_features, file_sha256, paired_loso_folds

ROOT = Path(__file__).resolve().parents[2]


def test_protocol_rejects_posthoc_strength_changes(tmp_path):
    cfg = yaml.safe_load((ROOT/'configs/eog_next_round_1221.yaml').read_text())
    cfg['raw_controls']['amplitude_mad'] = 5.
    filename = tmp_path/'changed.yaml'; filename.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='frozen'): load_next(filename)


@dataclass
class FakeRaw:
    subject: str
    test: str
    eog_h: np.ndarray
    eog_v: np.ndarray
    sampling_rate: float
    kss: int


def test_preprocessing_null_pairs_equal_and_injection_does_not_mutate_source():
    dc = yaml.safe_load((ROOT/'configs/eog_si_mset_v1_2.yaml').read_text())['data']
    rc = load_next(ROOT/'configs/eog_next_round_1221.yaml')['raw_controls']
    time = np.arange(60*128)/128
    h = 10*np.sin(2*np.pi*2*time)+np.random.default_rng(23).normal(size=len(time))
    record = FakeRaw('1', '1', h, 8*np.cos(2*np.pi*2*time), 128., 4)
    original = record.eog_h.copy()
    a = inject_raw(record, 'null', 0, rc, dc); b = inject_raw(record, 'null', 1, rc, dc)
    assert a.kss == 3 and b.kss == 7 and record.kss == 4
    assert np.array_equal(_record_features(a, dc)[2], _record_features(b, dc)[2])
    injected = inject_raw(record, 'distribution', 1, rc, dc)
    values = _record_features(injected, dc)[2]
    assert values.shape == (3, len(time)) and np.isfinite(values).all()
    assert not np.allclose(values, _record_features(record, dc)[2])
    assert np.array_equal(record.eog_h, original)
    temporal = inject_raw(record, 'temporal', 0, rc, dc)
    reversed_temporal = inject_raw(record, 'temporal', 1, rc, dc)
    assert np.array_equal(reversed_temporal.eog_h, reverse_blocks(temporal.eog_h, 30*128))


def test_null_precision_guard_and_gate_do_not_assert_temporal_pointwise_chance():
    cfg = load_next(ROOT/'configs/eog_next_round_1221.yaml')
    rows = []
    for case in cfg['raw_controls']['cases']:
        for model in cfg['raw_controls']['models']:
            rows.append({'case': case, 'model': model, 'window_auc_precision_guarded': .5 if case == 'null' else 1.,
                         'max_pair_probability_difference': 1e-8 if case == 'null' else .8})
    passed, details = diagnostic_gate(rows, cfg)
    assert passed
    assert next(r for r in details if r['case'] == 'temporal' and r['model'] == 'pointwise')['pass']
    rows[0]['max_pair_probability_difference'] = .01
    assert not diagnostic_gate(rows, cfg)[0]
    meta = pd.DataFrame({'subject': ['1']*4, 'test': ['a0','a0','a1','a1'], 'window_idx': [0,3,0,3],
                         'source_test': ['a']*4, 'source_window_idx': [0,3,0,3]})
    pred = meta[['subject','test','window_idx']].copy();pred['label'] = [0,0,1,1];pred['probability'] = [.3,.7,.30000001,.70000001]
    metric = evaluate_raw_predictions(pred, meta, 'null')
    assert metric['window_auc_precision_guarded'] == .5


def fake_prepared(tmp_path, cfg):
    rows = []
    for subject in ['1','2','3','4','5']:
        for index in [0,3,6]:
            for label in [0,1]:
                rows.append({'subject': subject, 'test': f'1_shadow_{label}', 'source_test': '1',
                    'source_window_idx': index, 'window_idx': index, 'kss': 3 if label == 0 else 7,
                    'label': label, 'state': 'alert' if label == 0 else 'drowsy'})
    metadata = pd.DataFrame(rows)
    folds = []
    for i, subject in enumerate(sorted(metadata.subject.unique())):
        split = paired_loso_folds(metadata, subject, i+1)
        folds.append({'fold': i, 'heldout_subject': subject, 'validation_subject': split['validation'][0],
                      'train_subjects': '|'.join(split['train'])})
    prepared = start_run(cfg, tmp_path, 'prepare', {})
    rng = np.random.default_rng(29); signals = rng.normal(size=(len(metadata)//2,3,64)).astype(np.float32)
    signals = np.repeat(signals,2,axis=0); specs = {}
    for case in cfg['raw_controls']['cases']:
        folder = prepared/case; folder.mkdir()
        metadata.to_csv(folder/'metadata.csv',index=False); np.save(folder/'windows.npy',signals)
        specs[case]={'tensor_sha256':file_sha256(folder/'windows.npy'),'metadata_sha256':file_sha256(folder/'metadata.csv')}
    save_json(prepared/'datasets.json',specs);finish_run(prepared,{'stage':'prepare'})
    base=yaml.safe_load((ROOT/'configs/eog_si_mset_v1_2.yaml').read_text())
    base['model'].update(d_model=16,transformer_layers=1,attention_heads=2,ffn_dim=32,sequence_tokens=4)
    base['training']['amp']=False
    return prepared,{'folds':pd.DataFrame(folds)},base


def test_shadow_smoke_resume_and_checkpoint_tamper_rejection(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    from eog_controls import next_round
    from eog_si_mset import train
    cfg=load_next(ROOT/'configs/eog_next_round_1221.yaml');cfg['device']='cpu'
    prepared,bundle,base=fake_prepared(tmp_path,cfg)
    monkeypatch.setattr(next_round,'historical_inputs',lambda *args:(bundle,deepcopy(base)))
    out=train_raw_controls(cfg,tmp_path,prepared,tier='smoke')
    result=json.loads((out/'result.json').read_text())
    assert result['n_fits']==6 and result['smoke_only'] and not result['diagnostic_gate_pass']
    monkeypatch.setattr(train,'train_fold',lambda *args,**kwargs:pytest.fail('Completed shadow task retrained'))
    assert train_raw_controls(cfg,tmp_path,prepared,tier='smoke',resume=out)==out
    checkpoint=next(out.rglob('*.pt'));checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError,match='modified'):train_raw_controls(cfg,tmp_path,prepared,tier='smoke',resume=out)
    with pytest.raises(ValueError,match='Diagnostic gate'):train_raw_controls(cfg,tmp_path,prepared,tier='formal',diagnostic_run=out)


def test_gradient_components_reconstruct_total_and_zero_aux_is_reported():
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    from eog_controls.gradient_audit import gradient_probe
    from eog_si_mset.model import SIMSET
    cfg=yaml.safe_load((ROOT/'configs/eog_si_mset_v1_2.yaml').read_text())
    cfg['model'].update(d_model=16,transformer_layers=1,attention_heads=2,ffn_dim=32,sequence_tokens=4,dropout=0.)
    model=SIMSET(n_subjects=3,**cfg['model'])
    x=torch.randn(6,3,64)
    batch={'binary':torch.tensor([0.,1.]*3),'kss':torch.tensor([.25,.75]*3),'subject_code':torch.tensor([0,0,1,1,2,2])}
    row=gradient_probe(model,x,batch,cfg,.1)
    assert row['gradient_sum_relative_error'] < 1e-4
    assert -1 <= row['cosine_adversarial'] <= 1
    cfg['training'].update(ordinal_weight=0.,pair_weight=0.,adversarial_weight=0.)
    row=gradient_probe(model,x,batch,cfg,0.)
    assert row['gradient_norm_ordinal']==0 and row['gradient_norm_pair']==0 and row['gradient_norm_adversarial']==0
    assert row['cosine_adversarial'] is None


def test_raw_preparation_preserves_old_cache_and_source_pair_keys(tmp_path,monkeypatch):
    from types import SimpleNamespace,ModuleType
    import sys
    from eog_controls import raw_signal_controls
    cfg=load_next(ROOT/'configs/eog_next_round_1221.yaml')
    dc=yaml.safe_load((ROOT/'configs/eog_si_mset_v1_2.yaml').read_text())['data']
    dc.update(cache_dir='old_cache',window_sec=1.,stride_sec=1.,subjects=[1,2,3,4,5])
    raw=tmp_path/'raw';(raw/'psg').mkdir(parents=True)
    (raw/'KSS.txt').write_text('fixture source labels')
    records=[];rows=[];old=[];hashes={}
    for subject in ['1','2','3','4','5']:
        t=np.arange(20*128)/128
        r=FakeRaw(subject,'1',10*np.sin(2*np.pi*1.3*t),8*np.cos(2*np.pi*1.3*t),128.,4)
        records.append(r);processed=_record_features(r,dc)[2]
        file=raw/'psg'/f'{subject}-1.edf';file.write_bytes(b'fixture decoded via injected loader')
        hashes[f'psg/{subject}-1.edf']=file_sha256(file)
        for i in range(20):
            old.append(processed[:,i*128:(i+1)*128])
            rows.append({'subject':subject,'test':'1','window_idx':i,'start_sec':float(i),'end_sec':float(i+1),
                         'label':0,'state':'alert','kss':4,'n_fixations':5,'n_saccades':3})
    cache=tmp_path/'old_cache';cache.mkdir();np.save(cache/'windows.npy',np.asarray(old))
    original_hash=file_sha256(cache/'windows.npy')
    stub=ModuleType('dual_factor.data.drozy_loader');stub.load_all_records=lambda *args,**kwargs:records
    monkeypatch.setitem(sys.modules,'dual_factor.data.drozy_loader',stub)
    monkeypatch.setattr(raw_signal_controls,'detect_events_ivt',lambda *args,**kwargs:SimpleNamespace(fixations=[0]*5,saccades=[0]*3))
    bundle={'metadata':pd.DataFrame(rows),'subjects':['1','2','3','4','5'],'deep_config':{'data':dc},
            'cache_manifest':{'windows_sha256':original_hash,'source_files':hashes,'kss_sha256':file_sha256(raw/'KSS.txt')}}
    out=raw_signal_controls.prepare_raw_controls(cfg,tmp_path,bundle,raw)
    result=json.loads((out/'result.json').read_text())
    assert result['historical_parity_max_abs']==0 and result['n_baseline_windows_compared']==100
    assert result['n_paired_quality_rejections']==0
    assert file_sha256(cache/'windows.npy')==original_hash
    assert pd.read_csv(out/'paired_quality_rejections.csv').empty
    for case in cfg['raw_controls']['cases']:
        meta=pd.read_csv(out/case/'metadata.csv')
        assert len(meta)==200 and meta.groupby(['subject','label']).size().eq(20).all()
        assert meta.source_kss.eq(4).all() and set(meta.kss)=={3,7}
        if case=='null':
            values=np.load(out/case/'windows.npy');assert np.array_equal(values[::2],values[1::2])
