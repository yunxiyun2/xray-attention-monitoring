from copy import deepcopy
from pathlib import Path
import importlib.util
import pytest
from eog_controls.report_evidence import evidence_narrative


def fixtures():
    training = {'checks': [{'test': 'overfit_real_'+kind, 'pass': True} for kind in ['full', 'six_mlp', 'pointwise']]}
    archive = {'missing_checkpoints': 0, 'present_artifact_hash_mismatches': [],
               'tensor_hash_matches': True, 'checkpoint_references': 90}
    return training, archive


def test_server_success_does_not_claim_large_files_are_on_current_node(tmp_path):
    training, archive = fixtures()
    result = evidence_narrative(training, {'synthetic_length': 3840}, archive, tmp_path)
    assert result['execution_node_archive_verified'] is True
    assert result['local_checkpoint_count'] == 0 and result['local_tensor_present'] is False
    assert len(result['real_passed']) == 3
    assert '3840点' in result['training_text']
    assert '默认序列256' not in result['training_text']
    assert '均已执行并通过' in result['training_text']
    assert '当前Mac' in result['archive_text'] and '执行节点' in result['archive_text']
    assert '尚未执行' not in result['real_text']


def test_missing_or_failed_real_check_remains_pending(tmp_path):
    training, archive = fixtures()
    training['checks'][0]['pass'] = False
    training['checks'].pop()
    archive['missing_checkpoints'] = 90; archive['tensor_hash_matches'] = None
    result = evidence_narrative(training, {'synthetic_length': 256}, archive, tmp_path)
    assert result['execution_node_archive_verified'] is False
    assert len(result['real_passed']) == 1
    assert 'overfit_real_full已执行但未通过' in result['real_text']
    assert 'overfit_real_pointwise尚无通过记录' in result['real_text']
    assert '缺失90' in result['archive_text']
    assert '补齐' in result['next_action']


def test_local_file_presence_is_independent_of_server_audit(tmp_path):
    training, archive = fixtures()
    weights = tmp_path/'results/eog_followup/run/full'; weights.mkdir(parents=True)
    (weights/'best.pt').write_bytes(b'local test artifact')
    cache = tmp_path/'results/eog_si_mset/cache_v1'; cache.mkdir(parents=True)
    (cache/'windows.npy').write_bytes(b'presence test only')
    result = evidence_narrative(training, {}, archive, tmp_path)
    assert result['local_checkpoint_count'] == 1 and result['local_tensor_present'] is True
    assert '没有记录合成序列长度' in result['training_text']


def test_document_builder_uses_selected_server_runs(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2]/'scripts/build_feedback_1216_report.py'
    spec = importlib.util.spec_from_file_location('feedback_report_test', script)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    source_root = module.ROOT
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'markdown_docx', lambda md, target: (target.write_bytes(b'word-test') or {}))
    # Use real immutable inputs but isolate all generated outputs.
    for folder in ['docs/biweekly_report', 'docs/paper', 'results/feedback_1216']:
        (tmp_path/folder).mkdir(parents=True)
    from types import SimpleNamespace
    args = SimpleNamespace(**{name+'_run': str(source_root/'results/feedback_1216'/stage/run) for name, stage, run in [
        ('controls', 'controls', '20261218T072646Z-0f19395b'), ('power', 'power', '20261218T072655Z-1befc2ea'),
        ('efa', 'efa', '20261218T072645Z-3abcd96e'), ('provenance', 'provenance', '20261218T072645Z-2e7e008e'),
        ('training', 'training_checks', '20261218T072646Z-749d224f'), ('c5', 'efa_c5_diagnostic', '20261218T072645Z-bf090e57')]})
    # External inputs are valid; generated index must support paths outside output root.
    original_hash = module.file_hash
    monkeypatch.setattr(module, 'file_hash', lambda p: original_hash(p) if Path(p).is_file() else 'isolated-source')
    module.main(args)
    report = (tmp_path/'docs/biweekly_report/1216反馈整改结果-12-18.md').read_text()
    paper = (tmp_path/'docs/paper/paper_draft_1218.md').read_text()
    assert '0.5635' in report and '缺失0个' in report
    assert '3840点' in report and '三个模型的真实' in report
    assert 'C5恢复率为0.0%' in report
    for text in [report, paper]:
        assert '恢复率为0.5%' not in text
        assert '缺90个.pt' not in text
        assert '过拟合尚未执行' not in text
