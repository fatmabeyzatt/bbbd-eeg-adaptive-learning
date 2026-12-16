from copy import deepcopy
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from bbbd_eeg.config import load_config
import bbbd_eeg.uncertainty_audit as m

def frame(p=(0.0,.5,1.0), y=(0,1,1)):
    n=len(p)
    return pd.DataFrame({"window_id":[f"w{i}" for i in range(n)],"participant_key":["exp2_sub-01"]*n,"experiment":[2]*n,"y_true":y,"p_lr":p,"p_svm":np.resize([.1,.4,.9],n),"p_rf":np.resize([.2,.6,.8],n)})

def test_primary_identity_and_positive_semantics_are_fixed():
    s=load_config()["uncertainty_audit"]
    assert s["primary_model"]=="calibrated_logistic_regression"
    assert s["positive_class"]=="distracted_dual_task" and s["classification_threshold"]==.5

def test_entropy_endpoints_midpoint_and_margin():
    x=m.derive_fields(frame())
    assert x.lr_normalized_entropy.iloc[0] < 1e-9 and x.lr_normalized_entropy.iloc[2] < 1e-9
    assert x.lr_normalized_entropy.iloc[1]==pytest.approx(1)
    assert x.lr_margin_uncertainty.tolist()==pytest.approx([0,1,0])

def test_population_std_range_uniform_and_vote_patterns():
    x=m.derive_fields(frame())
    probs=frame()[["p_lr","p_svm","p_rf"]].to_numpy()
    assert np.allclose(x.model_probability_std,probs.std(1,ddof=0))
    assert np.allclose(x.model_probability_range,np.ptp(probs,axis=1))
    assert np.allclose(x.p_uniform,probs.mean(1))
    assert x.vote_pattern.tolist()==["000","101","111"]
    assert x.majority_vote.tolist()==[0,1,1]

@pytest.mark.parametrize("value", [np.nan,np.inf,-.1,1.1])
def test_nan_inf_and_range_are_rejected(value):
    x=frame();x.loc[0,"p_lr"]=value
    with pytest.raises(ValueError,match="Probability"):m.derive_fields(x)

def test_error_detection_auc_and_single_class_status():
    x=m.derive_fields(frame((.1,.4,.6,.9),(0,1,0,1)))
    defined=m.participant_metrics(x)
    assert set(defined.roc_auc_status)=={"DEFINED"}
    single=m.derive_fields(frame((.1,.2,.3),(0,0,0)))
    result=m.participant_metrics(single)
    assert set(result.roc_auc_status)=={"UNDEFINED_SINGLE_CLASS"}
    assert result.error_detection_roc_auc.isna().all()

def test_coverage_sort_ceil_tie_key_and_full_coverage():
    x=m.derive_fields(frame((.1,.1,.2),(0,1,0)));x["window_id"]=["w2","w1","w3"]
    result=m.coverage_risk(x,[.5,1.0])
    assert set(result[result.target_coverage==.5].retained_count)=={2}
    assert set(result[result.target_coverage==1].retained_count)=={3}
    assert set(result[result.target_coverage==1].rejected_count)=={0}

def test_disagreement_and_all_eight_patterns_are_reported():
    x=m.derive_fields(frame())
    result=m.disagreement_stats(x)
    assert result["vote_pattern_counts"]["000"]==1
    assert list(result["vote_pattern_counts"])==list(m.PATTERNS)
    assert result["unanimous_rate"]==pytest.approx(2/3)

def test_bins_are_left_closed_last_right_closed_and_keep_empty():
    x=m.derive_fields(frame((0,.5,1),(0,1,1)))
    settings=deepcopy(load_config()["uncertainty_audit"])
    result=m.bin_metrics(x,settings)
    overall=result[(result.scope=="overall")&(result.signal=="lr_margin_uncertainty")]
    assert len(overall)==10 and overall["count"].sum()==3
    assert overall.loc[overall.bin_index==9,"count"].iloc[0]==1
    assert (overall["count"]==0).any()

def test_signature_is_deterministic_and_protocol_bound():
    s=deepcopy(load_config()["uncertainty_audit"]); first=m.audit_run_signature(s)
    assert first==m.audit_run_signature(s);s["classification_threshold"]=.6
    assert first!=m.audit_run_signature(s)

def test_atomic_dataframe_flushes_then_replaces(tmp_path,monkeypatch):
    calls=[];rf=m.os.fsync;rr=m.os.replace
    def fsync(fd):calls.append("fsync");rf(fd)
    def replace(a,b):assert calls[-1]=="fsync";calls.append("replace");rr(a,b)
    monkeypatch.setattr(m.os,"fsync",fsync);monkeypatch.setattr(m.os,"replace",replace)
    path=tmp_path/"x.csv";m._atomic_df(path,pd.DataFrame({"a":[1]}))
    assert calls==["fsync","replace"] and not Path(str(path)+".partial").exists()

def test_markerless_cleanup_preserves_unrelated(tmp_path,monkeypatch):
    paths={k:tmp_path/v.name for k,v in m._paths().items()};monkeypatch.setattr(m,"_paths",lambda:paths)
    keep=tmp_path/"other.partial";keep.write_text("keep")
    for k,p in paths.items():
        if k!="complete":p.write_text("stale")
    assert len(m.cleanup_markerless())==8 and keep.read_text()=="keep"

@pytest.mark.requires_outputs("outputs/predictions/full_soft_voting_predictions.csv")
def test_real_plan_alignment_counts_and_no_fit():
    result=m.validate_plan(load_config())
    assert result["source_predictions"]==81152 and result["participants"]==58
    assert result["participant_signal_rows"]==232 and result["participant_coverage_rows"]==1392
    assert result["model_fit_count"]==result["threshold_selection_count"]==0

def test_module_has_no_fit_or_threshold_optimization_path():
    source=Path(m.__file__).read_text(encoding="utf-8")
    assert ".fit(" not in source and "GridSearch" not in source and "optimize" not in source

@pytest.mark.requires_outputs("outputs/predictions/full_soft_voting_predictions.csv")
def test_source_hashes_are_read_only():
    s=load_config()["uncertainty_audit"]
    paths=[Path(s["prediction_source"]),Path(s["feature_source"]),Path(s["full_calibration_predictions"]),*m.SOURCE_PATHS.values()]
    before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths};m._source_hashes(s)
    assert before=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

@pytest.mark.requires_outputs("outputs/predictions/full_soft_voting_predictions.csv")
def test_source_hash_mismatch_is_rejected():
    s=deepcopy(load_config()["uncertainty_audit"]);s["prediction_source_sha256"]="0"*64
    with pytest.raises(Exception,match="SOURCE_HASH_MISMATCH"):m._source_hashes(s)

@pytest.mark.requires_outputs("outputs/predictions/full_soft_voting_predictions.csv")
def test_corrupt_checkpoint_signature_is_rejected(tmp_path,monkeypatch):
    paths={k:tmp_path/v.name for k,v in m._paths().items()};monkeypatch.setattr(m,"_paths",lambda:paths)
    paths["complete"].write_text('{"run_signature":"wrong"}',encoding="utf-8")
    with pytest.raises(Exception,match="SIGNATURE_MISMATCH"):m.verify_complete(load_config(),{})

@pytest.mark.requires_outputs("outputs/predictions/full_soft_voting_predictions.csv")
def test_valid_checkpoint_returns_without_recomputation(monkeypatch):
    monkeypatch.setattr(m,"participant_metrics",lambda *_:pytest.fail("must not recompute"))
    result=m.run_audit(load_config(),True)
    assert result["status"]=="VERIFIED_COMPLETE" and result["recomputation_count"]==0

def test_completion_marker_is_written_last():
    source=Path(m.__file__).read_text(encoding="utf-8")
    assert source.rfind('atomic_json(p["complete"],marker)') > source.rfind('_atomic_figure(p["disagreement_figure"]')
