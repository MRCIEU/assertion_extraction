"""Explicit opt-in integration of validated training repairs; no execution authority."""
from schema_study.execution.resource_contract import require


def install_training_repairs(model, configuration, output):
    runtime=configuration['runtime'];group=configuration['scientific']['group']
    attention=runtime.get('attention_policy');storage=runtime.get('activation_policy')
    require(attention in (None,'e5-fp32-efficient-sdpa-v1'), 'Unknown attention policy')
    require(storage in (None,'e5-checkpoint-input-cpu-v1'), 'Unknown activation policy')
    require(not (attention or storage) or group=='B', 'QLoRA repairs cannot affect another model')
    require(not storage or attention, 'CPU staging requires the accepted attention path')
    restorers=[]
    try:
        if attention:
            from schema_study.execution.attention_memory import install
            restorers.append(install(model,output))
        if storage:
            from schema_study.execution.checkpoint_input_storage import install
            # Storage wrappers belong to this model only; release with the model.
            model._accepted_checkpoint_input_storage=install(model,output)
        return restorers
    except BaseException:
        for restore in reversed(restorers):restore()
        raise


def partition_rows(rows, partition):
    """Hash partitions preserve the full fixed population and request identities."""
    from schema_study.design.joint_contract import identity
    if partition is None:
        yield from rows;return
    require(partition.get('method')=='candidate-sha256-mod-v1','Unknown partition method')
    count=partition['count'];index=partition['index']
    require(type(count) is int and type(index) is int and count>0 and 0<=index<count,'Invalid partition')
    seen=[]
    for row in rows:
        if int(identity(row['candidate_id']),16)%count==index:
            seen.append(row['example_id']);yield row
    require(len(seen)==partition['expected_records'] and identity(seen)==partition['expected_ids_sha256'],'Partition correspondence differs')


def merge_partition_records(paths, expected_ids):
    """CPU acceptance input; missing and duplicated executions cannot disappear."""
    from schema_study.extraction_evaluation.joint_scoring import read_predictions
    expected=set(expected_ids);require(len(expected)==len(expected_ids),'Repeated reference IDs')
    seen=set();rows=[]
    for path in paths:
        for row in read_predictions(path):
            key=row['example_id'];require(key in expected and key not in seen,'Extra or repeated prediction')
            seen.add(key);rows.append(row)
    require(seen==expected,'Incomplete partition union')
    return rows


def segment_rows(rows, segment):
    """Select exact pending IDs within the original verified scientific partition."""
    if segment is None:
        yield from rows;return
    from schema_study.execution.runtime_binding import read_bound
    from schema_study.design.joint_contract import identity
    selected=read_bound(segment['request_ids']);require(isinstance(selected,list) and len(selected)==len(set(selected))>0,'Invalid segment population')
    require(identity(selected)==segment['expected_ids_sha256'] and len(selected)==segment['expected_records'],'Segment identity differs')
    wanted=set(selected);found=[]
    for row in rows:
        if row['example_id'] in wanted:found.append(row)
    require([x['example_id'] for x in found]==selected,'Segment is outside original partition or order differs')
    yield from found
