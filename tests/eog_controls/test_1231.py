from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eog_controls import reference_1231 as ref
from eog_controls.calibration_sensitivity import reference_scores

ROOT = Path(__file__).resolve().parents[2]


def test_references_and_pair_estimands():
    frame = pd.read_csv(ROOT/ref.SOURCE).query("model=='full'").sort_values(ref.KEYS).reset_index(drop=True)
    for subject, ev, refs in ref.plan(frame,12):
        for arm, draws in refs.items():
            assert not np.intersect1d(draws,ev.index).size
            assert (frame.subject.to_numpy()[draws]==subject).all()
            assert all(len(set(v))==10 for v in draws)
            if arm=='A':
                assert (frame.test.to_numpy()[draws]==ev.test.min()).all()
            if arm in ('C','D'):
                assert (frame.label.to_numpy()[draws].sum(1)==(5 if arm=='D' else 0)).all()
        for method in ['center','rank']:
            x = np.array([1,2,3,3])
            pool = np.array([[1,2,2,3],[3,3,4,5]])
            np.testing.assert_allclose(ref.scores(x,pool,method),
                                       [reference_scores(p,x,method) for p in pool])
    with pytest.raises(ValueError):
        list(ref.plan(frame.iloc[:-1]))
    grid = np.array([[1.,1.,0.],[0.,1.,1.],[0.,0.,1.]])
    draws = ref.bootstrap(grid,np.array([[2,1,0],[3,0,0]]))
    np.testing.assert_allclose(draws[0],[1,.5,7/9])
    assert np.isnan(draws[1,1])


def test_bridge_metadata_and_known_offsets(tmp_path):
    pytest.importorskip('torch')
    from eog_controls import bridge_1231 as b
    cfg, rows, tasks, _ = b.audit(ROOT,tmp_path,True)
    assert len(tasks)==30 and len(rows)==160
    with pytest.raises(ValueError):
        b.bridge_rows(rows.iloc[:-1])
    frames = []
    for fold,held,seed,*_ in tasks:
        frames.append(rows[b.KEYS].assign(fold=fold,held=held,seed=seed,
                      logit=fold-4.5+rows.subject.astype(float)*2+rows.test.astype(float)))
    pred = pd.concat(frames,ignore_index=True)
    baseline = b.read_frame(ROOT/b.PRIOR/'full/window_predictions.csv')
    b.summarize(pred,baseline,tmp_path)
    bias = pd.read_csv(tmp_path/'bias.csv')
    for col in ['all','drop_3','drop_9','drop_12','drop_14']:
        np.testing.assert_allclose(bias[col],np.arange(10)-4.5)
    assert pd.read_csv(tmp_path/'metrics.csv').within.eq(.8).all()
    with pytest.raises(ValueError):
        b.summarize(pred.iloc[:-1],baseline,tmp_path)


def test_inference_replay_rejects_mismatch(tmp_path):
    torch = pytest.importorskip('torch')
    from eog_controls import bridge_1231 as b
    torch.set_num_threads(1)
    model = b.SIMSET(n_subjects=8,d_model=16,transformer_layers=1,attention_heads=2,
                     ffn_dim=32,sequence_tokens=4)
    windows = np.random.default_rng(4).normal(size=(5,3,64)).astype('float32')
    indices = np.arange(5)
    device = torch.device('cpu')
    logits = b.infer(model,windows,indices,device)
    torch.save(model.state_dict(),tmp_path/'test.pt')
    model.load_state_dict(torch.load(tmp_path/'test.pt',map_location=device,weights_only=True))
    p = 1/(1+np.exp(-logits))
    assert b.infer(model,windows,indices,device,p)<1e-6
    with pytest.raises(ValueError,match='replay mismatch'):
        b.infer(model,windows,indices,device,p+.01)
