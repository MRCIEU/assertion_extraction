"""Immutable, checksum-bound checkpoint acceptance; not a resource ledger.

Artifact directories are published atomically and never overwrite accepted
steps. An interrupted pending directory is evidence, not resumable progress.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import uuid

from schema_study.execution.bp1_execution import digest as file_digest
from schema_study.execution.ledger_lock import ledger_lock
from schema_study.models.schedule import learning_rate_at_step
from schema_study.execution.resource_contract import digest, require

IDENTITY_FIELDS=("base_model","base_revision","base_files_sha256","tokenizer","environment","dataset","schema","prompt","training_manifest","training_token_manifest","ordered_presentations","configuration","repository_commit","policy")


def validate_identity(identity):
    require(set(identity)==set(IDENTITY_FIELDS),"Incomplete checkpoint identity")
    require(all(identity[k] is not None and identity[k]!="" for k in IDENTITY_FIELDS),"Unknown checkpoint identity")
    require(identity["policy"]=="A" and re.fullmatch(r"[a-f0-9]{40}",identity["repository_commit"]),"Policy or source commit invalid")


def state_header(package,identity,*,synthetic=False):
    validate_identity(identity)
    step=package["step"]; position=package["position"]; cfg=package["configuration"]
    require(type(step) is int and 0<step<=1171,"Invalid global completed step")
    require(type(position) is int and position==step*16,"Cursor is not a complete microbatch-1 optimiser boundary")
    require(cfg["micro_batch_size"]==1 and cfg["effective_batch_size"]==16 and cfg["world_size"]==1,"Changed loss weighting or distributed layout")
    require(digest(cfg)==identity["configuration"],"Training configuration mismatch")
    require(package.get("base_revision")==identity["base_revision"] and package.get("tokenizer_revision")==identity["base_revision"],"Actual base/tokenizer revision missing or changed")
    require(package["full_base_weights_saved"] is False,"Unexpected full-base checkpoint")
    require(package["adapter"] and all("lora_" in k for k in package["adapter"]),"Adapter tensors absent or mixed with base")
    require(package["optimizer"] and package["optimizer"].get("state") and package["optimizer"].get("param_groups"),"Optimizer state incomplete")
    for group in package["optimizer"]["param_groups"]:
        require(group.get("params") and tuple(group.get("betas",()))==(.9,.999) and group.get("eps")==1e-8 and group.get("weight_decay")==.01,"Optimizer group configuration incomplete or changed")
        require(group.get("lr")==learning_rate_at_step(step-1,1171,1e-4,.1),"Optimizer LR does not match completed global step")
    require(all(k in package["rng"] for k in ("python","numpy","torch","cuda")),"RNG states incomplete")
    scheduler=package["scheduler"]
    require(scheduler=={"name":"linear_decay_after_warmup","step":step,"total_steps":1171,"warmup_ratio":0.1,"base_learning_rate":1e-4},"Scheduler state mismatch")
    require(package["fingerprints"].get("formal_identity")==digest(identity),"Checkpoint identity not bound by producer")
    precision=package["precision_state"]
    require(precision=={"base":"bfloat16","adapter":"float32","grad_scaler":None,"autocast":False,"quantization":"none"},"Precision state unverified or changed")
    return {"version":"formal-checkpoint-v1","synthetic":synthetic,"identity":identity,"identity_sha256":digest(identity),
            "completed_steps":step,"presentation_cursor":position,"microbatch_cursor":position,
            "scheduler":scheduler,"next_learning_rate":None if step==1171 else learning_rate_at_step(step,1171,1e-4,0.1),
            "precision_state":precision,"components":["adapter","optimizer","scheduler","rng","configuration","fingerprints","precision_state"],
            "stage":"formal_training","primary_checkpoint":step==1171,"neural_resume_verified":False}


def _fsync_dir(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def inspect_checkpoint(directory,expected_identity,*,allow_synthetic=False):
    directory=Path(directory);validate_identity(expected_identity)
    require(not directory.is_symlink() and directory.name.startswith("step-"),"Not a published checkpoint directory")
    manifest=json.loads((directory/"manifest.json").read_text())
    require((directory/"COMPLETE").read_text().strip()==digest(manifest),"Incomplete or altered checkpoint receipt")
    require(manifest["identity"]==expected_identity and manifest["identity_sha256"]==digest(expected_identity),"Checkpoint belongs to another experiment")
    require(manifest["version"]=="formal-checkpoint-v1" and manifest["stage"]=="formal_training","Not a formal checkpoint")
    require(allow_synthetic or manifest["synthetic"] is False,"Synthetic checkpoint forbidden")
    require(manifest["components"]==["adapter","optimizer","scheduler","rng","configuration","fingerprints","precision_state"],"Missing resume components")
    step=manifest["completed_steps"]
    require(directory.name==f"step-{step:06d}" and 0<step<=1171 and manifest["presentation_cursor"]==step*16 and manifest["microbatch_cursor"]==step*16,"Cursor mismatch")
    require(manifest["scheduler"]["step"]==step and manifest["scheduler"]["total_steps"]==1171,"Scheduler mismatch")
    require(manifest["next_learning_rate"]==(None if step==1171 else learning_rate_at_step(step,1171,1e-4,.1)),"Next learning rate mismatch")
    require(set(manifest["artifacts"])=={"resume_state"},"Unknown or missing checkpoint artifact")
    for ref in manifest["artifacts"].values():
        require(Path(ref["file"]).name==ref["file"] and ref["file"] not in (".",".."),"Unsafe artifact path")
        path=directory/ref["file"]
        require(path.is_file() and not path.is_symlink() and path.stat().st_size==ref["size"] and file_digest(path)==ref["sha256"],"Corrupted checkpoint artifact")
    return manifest


def publish_checkpoint(root,package,identity,writer,*,previous_step,synthetic=False):
    """writer(path, package) serialises the actual complete state; no model loading.

    Production writer is torch.save; fixtures use JSON. Failure preserves the
    prior published step and leaves .pending-* for explicit forensic cleanup.
    """
    root=Path(root);header=state_header(package,identity,synthetic=synthetic)
    root.mkdir(parents=True,exist_ok=True)
    with ledger_lock(root/".checkpoint-publication.lock"):
        accepted=sorted(root.glob("step-*"))
        actual=0
        for p in accepted:
            record=inspect_checkpoint(p,identity,allow_synthetic=synthetic)
            actual=max(actual,record["completed_steps"])
        require(actual==previous_step and header["completed_steps"]>actual,"Stale publication or duplicate/regressing step")
        pending=root/(".pending-"+uuid.uuid4().hex);pending.mkdir()
        payload=pending/"resume_state.pt";writer(payload,package)
        require(payload.is_file() and payload.stat().st_size>0,"Incomplete checkpoint write")
        with payload.open("rb") as handle:os.fsync(handle.fileno())
        header["previous_step"]=previous_step
        header["artifacts"]={"resume_state":{"file":payload.name,"size":payload.stat().st_size,"sha256":file_digest(payload)}}
        for name,text in (("manifest.json",json.dumps(header,sort_keys=True)),("COMPLETE",digest(header)+"\n")):
            with (pending/name).open("x") as handle:handle.write(text);handle.flush();os.fsync(handle.fileno())
        _fsync_dir(pending)
        destination=root/f"step-{header['completed_steps']:06d}"
        require(not destination.exists(),"Step already published")
        os.rename(pending,destination);_fsync_dir(root)
        return destination/"resume_state.pt"


def resume_spec(root,identity,*,end_step,allow_synthetic=False):
    root=Path(root);accepted=sorted(root.glob("step-*"));require(accepted,"No accepted resume state")
    latest=accepted[-1];record=inspect_checkpoint(latest,identity,allow_synthetic=allow_synthetic)
    step=record["completed_steps"]
    require(type(end_step) is int and step<end_step<=1171,"Duplicate or invalid continuation step")
    return {"checkpoint":str(latest/record["artifacts"]["resume_state"]["file"]),"start_step":step,"end_step":end_step,
            "fit_steps_argument":end_step,"fit_total_steps_argument":1171,"presentation_start":step*16,"presentation_stop":end_step*16,
            "microbatch_cursor":step*16,"next_learning_rate":record["next_learning_rate"],
            "batches_argument":"full_original_schedule_with_cursor_skip_not_resliced_batches","automatic_resume":False,
            "requires_fresh_process_gpu_resume_validation":True,"requires_new_stage4d_approval_and_reservation":True}
