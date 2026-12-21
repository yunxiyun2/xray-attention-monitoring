"""Render observed training/artifact states without assuming execution-node files exist locally."""
from pathlib import Path


def evidence_narrative(training, training_lock, provenance, root):
    checks = {r['test']: r for r in training['checks']}
    real = ['overfit_real_full', 'overfit_real_six_mlp', 'overfit_real_pointwise']
    passed = [name for name in real if checks.get(name, {}).get('pass') is True]
    length = training_lock.get('synthetic_length')
    length_text = f'本次合成序列为{length}点' if length is not None else '该运行没有记录合成序列长度'
    if len(passed) == 3:
        real_text = '三个模型的真实训练折16样本过拟合均已执行并通过（BCE<.01、准确率100%）。'
        pipeline_text = '真实full/six_mlp/pointwise过拟合与合成编码器阳性已执行；完整原始信号管线仍待验证'
        pending = '下一步开展完整原始信号注入与独立数据可行性核验；不重复把已完成的真实单批过拟合列为待执行。'
    else:
        real_text = f'真实训练折16样本过拟合已通过{len(passed)}/3模型。'
        for name in real:
            if name in passed: continue
            check = checks.get(name, {})
            if check.get('pass') is False:
                real_text += f'{name}已执行但未通过，需检查其损失与收敛记录。'
            else:
                real_text += f'{name}尚无通过记录，不能计为已完成。'
        pipeline_text = '真实单批过拟合按各模型记录报告；完整原始信号管线仍待验证'
        pending = '下一步补齐未通过或未执行的真实单批过拟合，再开展完整原始信号注入与独立数据核验。'
    training_text = (real_text + '测试使用第一折训练被试的固定16样本，关闭dropout/weight decay/噪声和辅助损失，复用生产compute_loss中的BCE。'
        + length_text + '；合成分布/时序任务使用独立生成测试样本、固定单seed和预算。输入长度一致不等于经过真实原始EOG完整预处理。'
        + 'pointwise对同多集反转样本的近似chance行为符合预期。')
    missing = provenance['missing_checkpoints']
    verified = missing == 0 and not provenance['present_artifact_hash_mismatches'] and provenance.get('tensor_hash_matches') is True
    if verified:
        archive = (f'执行节点归档审计确认：{provenance["checkpoint_references"]}个历史.pt均存在且匹配保存哈希，真实张量哈希也通过。'
                   '该结论来自指定运行的审计，不等于文件已复制到当前Mac。')
        archive_pending = '服务器历史权重与张量已由审计核验；如需在Mac权重级复现，另同步Git忽略的大文件。'
        paper_archive = f'实验服务器上的{provenance["checkpoint_references"]}个历史权重与真实张量已通过保存哈希核验，复现材料具有文件级完整性证据。'
    else:
        archive = f'执行节点归档审计记录缺失{missing}个历史.pt；张量哈希通过={provenance.get("tensor_hash_matches")}，不能计为完整归档。'
        archive_pending = '补齐执行节点审计中缺失或哈希不匹配的历史文件，再验收权重级复现。'
        paper_archive = f'当前归档审计仍有{missing}个历史权重缺失；张量哈希通过={provenance.get("tensor_hash_matches")}，权重级复现材料尚需补齐。'
    root = Path(root)
    count = len(list((root/'results/eog_followup').rglob('*.pt')))
    tensor = (root/'results/eog_si_mset/cache_v1/windows.npy').is_file()
    archive += f'当前Mac文件检查：本地.pt数量={count}，windows.npy存在={tensor}。'
    common_pending = '原始EOG经过预处理后的标签绑定信号注入、完整辅助目标和真实独立被试验证尚未完成；合成阳性对照不替代这些证据。'
    return {'training_text': training_text, 'real_text': real_text, 'archive_text': archive,
            'archive_pending': archive_pending, 'pipeline_text': pipeline_text,
            'paper_archive_text': paper_archive,
            'next_action': pending, 'common_pending': common_pending,
            'real_passed': passed, 'execution_node_archive_verified': verified,
            'local_checkpoint_count': count, 'local_tensor_present': tensor}
