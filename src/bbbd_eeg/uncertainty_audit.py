"""Read-only uncertainty and disagreement audit for calibrated outer predictions."""
from __future__ import annotations

import hashlib, json, math, os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from bbbd_eeg.evaluation_checkpoint import CorruptCheckpointError, SignatureMismatchError, atomic_json, file_sha256

EXPECTED_ROWS = 81_152
SIGNALS = ("lr_normalized_entropy", "lr_margin_uncertainty", "model_probability_std", "model_probability_range")
PATTERNS = tuple(f"{value:03b}" for value in range(8))
SOURCE_PATHS = {
    "full_soft_voting_complete": Path("outputs/checkpoints/full_soft_voting_complete.json"),
    "full_soft_voting_summary": Path("outputs/metrics/full_soft_voting_summary.json"),
    "full_calibration_complete": Path("outputs/checkpoints/full_calibration_complete.json"),
    "bootstrap_summary": Path("outputs/metrics/soft_voting_bootstrap_summary.json"),
    "bootstrap_complete": Path("outputs/checkpoints/soft_voting_bootstrap_complete.json"),
}


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def audit_config_sha256(settings: dict[str, Any]) -> str:
    return _hash(settings)


def audit_run_signature(settings: dict[str, Any]) -> str:
    return _hash({
        "protocol_version": settings["protocol_version"], "schema_version": settings["schema_version"],
        "prediction_source_sha256": settings["prediction_source_sha256"],
        "full_soft_voting_complete_sha256": settings["full_soft_voting_complete_sha256"],
        "primary_model": settings["primary_model"], "threshold": settings["classification_threshold"],
        "epsilon": settings["entropy_epsilon"], "signals": settings["uncertainty_signals"],
        "coverage_levels": settings["coverage_levels"], "bin_count": settings["bin_count"],
        "bin_ranges": settings["bin_ranges"], "bin_closure": settings["bin_closure"],
        "audit_config_sha256": audit_config_sha256(settings),
    })


def _paths() -> dict[str, Path]:
    return {
        "predictions": Path("outputs/predictions/uncertainty_audit_predictions.csv"),
        "participant_metrics": Path("outputs/metrics/uncertainty_audit_participant_metrics.csv"),
        "coverage": Path("outputs/metrics/uncertainty_audit_coverage_risk.csv"),
        "disagreement": Path("outputs/metrics/uncertainty_audit_disagreement.csv"),
        "bins": Path("outputs/metrics/uncertainty_audit_bins.csv"),
        "summary": Path("outputs/metrics/uncertainty_audit_summary.json"),
        "coverage_figure": Path("outputs/figures/uncertainty_coverage_risk.png"),
        "disagreement_figure": Path("outputs/figures/uncertainty_disagreement.png"),
        "complete": Path("outputs/checkpoints/uncertainty_audit_complete.json"),
    }


def _source_hashes(settings: dict[str, Any]) -> dict[str, str]:
    paths = {
        "prediction_source": Path(settings["prediction_source"]),
        "feature_source": Path(settings["feature_source"]),
        "full_calibration_predictions": Path(settings["full_calibration_predictions"]), **SOURCE_PATHS,
    }
    actual = {name: file_sha256(path) for name, path in paths.items()}
    expected = {
        "prediction_source": settings["prediction_source_sha256"], "feature_source": settings["feature_source_sha256"],
        "full_calibration_predictions": settings["full_calibration_predictions_sha256"],
        "full_calibration_complete": settings["full_calibration_complete_sha256"],
        "full_soft_voting_complete": settings["full_soft_voting_complete_sha256"],
        "full_soft_voting_summary": settings["full_soft_voting_summary_sha256"],
        "bootstrap_summary": settings["bootstrap_summary_sha256"], "bootstrap_complete": settings["bootstrap_complete_sha256"],
    }
    bad = [name for name in expected if actual[name] != expected[name]]
    if bad: raise CorruptCheckpointError("SOURCE_HASH_MISMATCH: " + ", ".join(bad))
    return actual


def derive_fields(frame: pd.DataFrame, threshold: float = .5, epsilon: float = 1e-12) -> pd.DataFrame:
    result = frame.copy(); probs = result[["p_lr", "p_svm", "p_rf"]].to_numpy(float)
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)): raise ValueError("Probability NaN/Inf/range violation")
    p = result["p_lr"].to_numpy(float); y = result["y_true"].to_numpy(int); clipped = np.clip(p, epsilon, 1-epsilon)
    result["lr_prediction"] = (p >= threshold).astype(np.int8); result["lr_correct"] = (result["lr_prediction"].to_numpy()==y).astype(np.int8)
    result["lr_error"] = 1-result["lr_correct"]; result["lr_brier_contribution"]=(p-y)**2
    result["lr_log_loss_contribution"] = -(y*np.log(clipped)+(1-y)*np.log1p(-clipped))
    result["lr_confidence"] = np.maximum(p,1-p); result["lr_margin_uncertainty"] = 1-np.abs(2*p-1)
    result["lr_normalized_entropy"] = -(clipped*np.log(clipped)+(1-clipped)*np.log1p(-clipped))/np.log(2)
    result["p_uniform"] = probs.mean(1); result["model_probability_mean"] = probs.mean(1)
    result["model_probability_std"] = probs.std(1,ddof=0); result["model_probability_range"] = probs.max(1)-probs.min(1)
    result["lr_svm_abs_difference"] = np.abs(probs[:,0]-probs[:,1]); result["lr_rf_abs_difference"] = np.abs(probs[:,0]-probs[:,2]); result["svm_rf_abs_difference"] = np.abs(probs[:,1]-probs[:,2])
    votes=(probs>=threshold).astype(np.int8)
    for idx,name in enumerate(("lr_vote","svm_vote","rf_vote")): result[name]=votes[:,idx]
    result["positive_vote_count"]=votes.sum(1); result["unanimous_vote"]=(np.ptp(votes,axis=1)==0).astype(np.int8)
    result["vote_disagreement"]=1-result["unanimous_vote"]; result["majority_vote"]=(votes.sum(1)>=2).astype(np.int8)
    result["vote_pattern"]=[f"{a}{b}{c}" for a,b,c in votes]
    return result


def load_validated_source(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str,str]]:
    s=config["uncertainty_audit"]; hashes=_source_hashes(s); x=pd.read_csv(s["prediction_source"])
    if len(x)!=EXPECTED_ROWS or x["window_id"].nunique()!=EXPECTED_ROWS or x.duplicated("window_id").any(): raise CorruptCheckpointError("Prediction key count/duplicate")
    if x["participant_key"].nunique()!=58 or x.groupby("experiment").size().to_dict()!={2:33946,3:47206}: raise CorruptCheckpointError("Prediction participant/experiment scope")
    if not set(x["y_true"].unique()).issubset({0,1}) or x["y_true"].value_counts().to_dict()!={0:40576,1:40576}: raise CorruptCheckpointError("Positive-class label scope")
    meta_cols=["window_id","recording_key","participant_key","experiment","subject_id","session","condition","task","window_index","start_sample","stop_sample","start_seconds","stop_seconds"]
    meta=pd.read_csv(s["feature_source"],usecols=meta_cols)
    if len(meta)!=EXPECTED_ROWS or meta.duplicated("window_id").any(): raise CorruptCheckpointError("Feature metadata keys")
    merged=x.merge(meta,on=["window_id","recording_key","participant_key","experiment"],how="left",validate="one_to_one")
    if merged["condition"].isna().any() or not ((merged["condition"]=="distracted_dual_task")==merged["y_true"].eq(1)).all(): raise CorruptCheckpointError("Metadata/positive-class mismatch")
    long=pd.read_csv(s["full_calibration_predictions"],usecols=["outer_fold","participant_key","experiment","recording_key","window_id","y_true","model_name","calibrated_probability"])
    pivot=long.pivot(index=["outer_fold","participant_key","experiment","recording_key","window_id","y_true"],columns="model_name",values="calibrated_probability").reset_index()
    pivot=pivot.rename(columns={"logistic_regression":"p_lr_check","linear_svm":"p_svm_check","random_forest":"p_rf_check"})
    check=x.merge(pivot,on=["outer_fold","participant_key","experiment","recording_key","window_id","y_true"],validate="one_to_one")
    if len(check)!=EXPECTED_ROWS or not np.allclose(check[["p_lr","p_svm","p_rf"]],check[["p_lr_check","p_svm_check","p_rf_check"]],rtol=0,atol=1e-15): raise CorruptCheckpointError("Canonical calibrated probability alignment")
    recalculated=(x[["p_lr","p_svm","p_rf"]].to_numpy()*x[["w_lr","w_svm","w_rf"]].to_numpy()).sum(1)
    if not np.allclose(recalculated,x["ensemble_probability"],rtol=0,atol=1e-14): raise CorruptCheckpointError("Selected probability reconstruction")
    return derive_fields(merged,float(s["classification_threshold"]),float(s["entropy_epsilon"])),hashes


def participant_metrics(x: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for participant,g in x.groupby("participant_key",sort=True):
        error=g["lr_error"].to_numpy(int)
        for signal in SIGNALS:
            u=g[signal].to_numpy(float); defined=len(np.unique(error))==2
            auc=float(roc_auc_score(error,u)) if defined else None
            corr_defined=defined and np.ptp(u)>0
            rows.append({"participant_key":participant,"experiment":int(g["experiment"].iloc[0]),"signal":signal,"window_count":len(g),"error_count":int(error.sum()),"roc_auc_status":"DEFINED" if defined else "UNDEFINED_SINGLE_CLASS","error_detection_roc_auc":auc,"mean_uncertainty":float(u.mean()),"correct_mean_uncertainty":float(u[error==0].mean()) if np.any(error==0) else None,"incorrect_mean_uncertainty":float(u[error==1].mean()) if np.any(error==1) else None,"incorrect_minus_correct":float(u[error==1].mean()-u[error==0].mean()) if defined else None,"spearman_status":"DEFINED" if corr_defined else "UNDEFINED_CONSTANT_OR_SINGLE_CLASS","spearman_uncertainty_error":float(spearmanr(u,error).statistic) if corr_defined else None})
    return pd.DataFrame(rows)


def coverage_risk(x: pd.DataFrame, levels: list[float]) -> pd.DataFrame:
    rows=[]
    for participant,g in x.groupby("participant_key",sort=True):
        n=len(g)
        for signal in SIGNALS:
            ordered=g.sort_values([signal,"window_id"],kind="mergesort")
            for coverage in levels:
                count=max(1,math.ceil(coverage*n)); r=ordered.iloc[:count]; y=r.y_true.to_numpy(int); pred=r.lr_prediction.to_numpy(int)
                rows.append({"participant_key":participant,"experiment":int(g.experiment.iloc[0]),"signal":signal,"target_coverage":coverage,"coverage_achieved":count/n,"retained_count":count,"rejected_count":n-count,"attentive_count":int((y==0).sum()),"distracted_count":int((y==1).sum()),"error_rate":float(r.lr_error.mean()),"brier":float(r.lr_brier_contribution.mean()),"log_loss":float(r.lr_log_loss_contribution.mean()),"balanced_accuracy":float(balanced_accuracy_score(y,pred)) if len(np.unique(y))==2 else None})
    return pd.DataFrame(rows)


def disagreement_stats(g: pd.DataFrame) -> dict[str,Any]:
    d=g.vote_disagreement.astype(bool); u=~d
    safe=lambda values: None if len(values)==0 else float(values.mean())
    patterns=g.vote_pattern.value_counts().reindex(PATTERNS,fill_value=0)
    return {"window_count":len(g),"unanimous_rate":float(u.mean()),"vote_disagreement_rate":float(d.mean()),"lr_error_rate_unanimous":safe(g.loc[u,"lr_error"]),"lr_error_rate_disagreement":safe(g.loc[d,"lr_error"]),"brier_unanimous":safe(g.loc[u,"lr_brier_contribution"]),"brier_disagreement":safe(g.loc[d,"lr_brier_contribution"]),"disagreement_minus_unanimous_error":safe(g.loc[d,"lr_error"])-safe(g.loc[u,"lr_error"]),"disagreement_minus_unanimous_brier":safe(g.loc[d,"lr_brier_contribution"])-safe(g.loc[u,"lr_brier_contribution"]),"lr_wrong_other_two_agree_count":int(((g.lr_error==1)&(g.svm_vote==g.rf_vote)&(g.lr_vote!=g.svm_vote)).sum()),"lr_right_other_two_disagree_count":int(((g.lr_error==0)&(g.svm_vote!=g.rf_vote)).sum()),"vote_pattern_counts":{k:int(v) for k,v in patterns.items()}}


def participant_disagreement(x: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for participant,g in x.groupby("participant_key",sort=True): rows.append({"participant_key":participant,"experiment":int(g.experiment.iloc[0]),**disagreement_stats(g)})
    frame=pd.DataFrame(rows); frame["vote_pattern_counts"]=frame["vote_pattern_counts"].map(lambda v:json.dumps(v,sort_keys=True,separators=(",",":")))
    return frame


def bin_metrics(x: pd.DataFrame, settings: dict[str,Any]) -> pd.DataFrame:
    rows=[]
    scopes=[("overall",x),("experiment_2",x[x.experiment==2]),("experiment_3",x[x.experiment==3])]
    for scope,g in scopes:
        for signal in SIGNALS:
            lo,hi=map(float,settings["bin_ranges"][signal]); width=(hi-lo)/int(settings["bin_count"]); values=g[signal].to_numpy(float)
            if np.any((values<lo-1e-12)|(values>hi+1e-12)): raise ValueError("Bin range violation")
            index=np.clip(np.floor((values-lo)/width).astype(int),0,int(settings["bin_count"])-1)
            for b in range(int(settings["bin_count"])):
                part=g.loc[index==b]; participant_rates=part.groupby("participant_key").lr_error.mean()
                rows.append({"scope":scope,"signal":signal,"bin_index":b,"bin_lower":lo+b*width,"bin_upper":lo+(b+1)*width,"right_inclusive":b==settings["bin_count"]-1,"count":len(part),"participant_count":part.participant_key.nunique(),"pooled_lr_error_rate":float(part.lr_error.mean()) if len(part) else None,"participant_macro_lr_error_rate":float(participant_rates.mean()) if len(participant_rates) else None,"mean_brier":float(part.lr_brier_contribution.mean()) if len(part) else None,"mean_lr_confidence":float(part.lr_confidence.mean()) if len(part) else None})
    return pd.DataFrame(rows)


def _atomic_df(path: Path, frame: pd.DataFrame) -> None:
    tmp=Path(str(path)+".partial"); path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with tmp.open("w",encoding="utf-8",newline="") as stream: frame.to_csv(stream,index=False,lineterminator="\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(tmp,path)
    except BaseException:
        if tmp.exists(): tmp.unlink()
        raise


def _atomic_figure(path: Path, draw) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5)); draw(ax); fig.tight_layout(); tmp=Path(str(path)+".partial"); path.parent.mkdir(parents=True,exist_ok=True)
    try:
        fig.savefig(tmp,format="png",dpi=150,metadata={"Software":"bbbd_eeg"}); plt.close(fig)
        with tmp.open("ab") as f:f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    except BaseException:
        plt.close(fig)
        if tmp.exists():tmp.unlink()
        raise


def cleanup_markerless() -> list[str]:
    p=_paths(); removed=[]
    if p["complete"].exists(): return removed
    for name,path in p.items():
        if name=="complete":continue
        for candidate in (path,Path(str(path)+".partial"),Path(str(path)+".finalizing")):
            if candidate.is_file():candidate.unlink();removed.append(candidate.as_posix())
    return removed


def verify_complete(config: dict[str,Any], hashes: dict[str,str]|None=None) -> dict[str,Any]|None:
    p=_paths(); s=config["uncertainty_audit"]
    if not p["complete"].is_file():return None
    marker=json.loads(p["complete"].read_text(encoding="utf-8")); hashes=hashes or _source_hashes(s)
    if marker.get("run_signature")!=audit_run_signature(s):raise SignatureMismatchError("SIGNATURE_MISMATCH: uncertainty audit")
    if marker.get("source_hashes")!=hashes:raise CorruptCheckpointError("CORRUPT_CHECKPOINT: audit sources")
    for name,path in p.items():
        if name!="complete" and (not path.is_file() or marker.get("file_sha256",{}).get(name)!=file_sha256(path)):raise CorruptCheckpointError("CORRUPT_CHECKPOINT: "+name)
    if marker.get("counts")!={"predictions":81152,"participant_metrics":232,"coverage":1392,"disagreement":58,"bins":120}:raise CorruptCheckpointError("CORRUPT_CHECKPOINT: counts")
    return marker


def validate_plan(config: dict[str,Any]) -> dict[str,Any]:
    x,_=load_validated_source(config); s=config["uncertainty_audit"]
    return {"status":"PLAN_VALID","source_predictions":len(x),"participants":x.participant_key.nunique(),"signals":4,"coverage_levels":6,"participant_signal_rows":232,"participant_coverage_rows":1392,"model_fit_count":0,"calibrator_fit_count":0,"ensemble_fit_count":0,"threshold_selection_count":0,"temporal_rule_selection_count":0,"writes_performed":0,"audit_config_sha256":audit_config_sha256(s),"run_signature":audit_run_signature(s)}


def run_audit(config: dict[str,Any],confirmed: bool) -> dict[str,Any]:
    if not confirmed:raise ValueError("--confirm-analysis gerekli")
    s=config["uncertainty_audit"]; x,hashes=load_validated_source(config); existing=verify_complete(config,hashes)
    if existing:return {"status":"VERIFIED_COMPLETE","recomputation_count":0,"model_fit_count":0,"calibrator_fit_count":0,"ensemble_fit_count":0,"run_signature":existing["run_signature"]}
    cleanup_markerless(); pm=participant_metrics(x); cov=coverage_risk(x,list(s["coverage_levels"])); dis=participant_disagreement(x); bins=bin_metrics(x,s); p=_paths()
    pred_cols=[c for c in x.columns if c not in {"w_lr","w_svm","w_rf"}]; _atomic_df(p["predictions"],x[pred_cols]);_atomic_df(p["participant_metrics"],pm);_atomic_df(p["coverage"],cov);_atomic_df(p["disagreement"],dis);_atomic_df(p["bins"],bins)
    cov_macro=cov.groupby(["signal","target_coverage"],sort=True).agg(error_rate=("error_rate","mean"),brier=("brier","mean"),log_loss=("log_loss","mean"),balanced_accuracy=("balanced_accuracy","mean"),defined_balanced_accuracy=("balanced_accuracy","count")).reset_index()
    signal_summary=pm.groupby("signal",sort=True).agg(error_detection_roc_auc=("error_detection_roc_auc","mean"),defined_auc=("error_detection_roc_auc","count"),mean_uncertainty=("mean_uncertainty","mean"),incorrect_minus_correct=("incorrect_minus_correct","mean"),spearman=("spearman_uncertainty_error","mean"),defined_spearman=("spearman_uncertainty_error","count")).reset_index()
    pooled=[]
    for signal in SIGNALS:
        for level in s["coverage_levels"]:
            parts=[]
            for _,g in x.groupby("participant_key",sort=True): parts.append(g.sort_values([signal,"window_id"],kind="mergesort").iloc[:max(1,math.ceil(level*len(g)))])
            r=pd.concat(parts); pooled.append({"signal":signal,"target_coverage":level,"error_rate":float(r.lr_error.mean()),"brier":float(r.lr_brier_contribution.mean()),"log_loss":float(r.lr_log_loss_contribution.mean()),"role":"secondary_descriptive"})
    disagreement={"overall":disagreement_stats(x),"experiment_2":disagreement_stats(x[x.experiment==2]),"experiment_3":disagreement_stats(x[x.experiment==3])}
    summary={"completion_status":"COMPLETE","primary_model":s["primary_model"],"positive_class":s["positive_class"],"threshold_selection_count":0,"temporal_rule_selection_count":0,"participant_count":58,"prediction_count":len(x),"participant_macro_signal_summary":signal_summary.to_dict("records"),"participant_macro_coverage_risk":cov_macro.to_dict("records"),"pooled_coverage_risk_secondary":pooled,"disagreement":disagreement,"undefined_auc_count":int((pm.roc_auc_status!="DEFINED").sum()),"undefined_spearman_count":int((pm.spearman_status!="DEFINED").sum()),"audit_config_sha256":audit_config_sha256(s),"run_signature":audit_run_signature(s),"source_hashes":hashes,"model_fit_count":0,"calibrator_fit_count":0,"ensemble_fit_count":0}
    atomic_json(p["summary"],summary)
    _atomic_figure(p["coverage_figure"],lambda ax:[ax.plot(g.target_coverage,g.error_rate,marker="o",label=k) for k,g in cov_macro.groupby("signal")]);
    def draw_dis(ax):
        labels=list(disagreement); ax.bar(np.arange(3)-.18,[disagreement[k]["lr_error_rate_unanimous"] for k in labels],.36,label="unanimous");ax.bar(np.arange(3)+.18,[disagreement[k]["lr_error_rate_disagreement"] for k in labels],.36,label="disagreement");ax.set_xticks(range(3),labels);ax.legend();ax.set_ylabel("LR error rate")
    _atomic_figure(p["disagreement_figure"],draw_dis)
    if hashes!=_source_hashes(s):raise RuntimeError("Audit sources changed")
    marker={"completion_status":"COMPLETE","protocol_version":s["protocol_version"],"run_signature":audit_run_signature(s),"audit_config_sha256":audit_config_sha256(s),"source_hashes":hashes,"counts":{"predictions":81152,"participant_metrics":232,"coverage":1392,"disagreement":58,"bins":120},"file_sha256":{name:file_sha256(path) for name,path in p.items() if name!="complete"},"model_fit_count":0,"calibrator_fit_count":0,"ensemble_fit_count":0}
    atomic_json(p["complete"],marker);verify_complete(config,hashes)
    return {"status":"COMPLETED","recomputation_count":1,"model_fit_count":0,"calibrator_fit_count":0,"ensemble_fit_count":0,"run_signature":marker["run_signature"]}
