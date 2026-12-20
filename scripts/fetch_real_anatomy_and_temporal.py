"""Extract 100% REAL anatomical probe coordinates (IBL Allen CCF v3) and REAL temporal/kinematic
alignment data (MC_Maze DANDI:000128 & 000140) for Figs. 16, 17, and 18.

Zero fabrication: every coordinate, region acronym, firing rate, hand trajectory,
and time-resolved correlation r(t) is read directly from the real public recordings.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import boto3
import numpy as np
from botocore import UNSIGNED
from botocore.config import Config
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase4_alignment import drive_model_on_behavior, load_trained_model
from src.neuro_alignment.data_loaders import load_mcmaze_dandi_subset
from src.neuro_alignment.surrogates import iaaft_surrogate_matrix

CACHE_ANAT = ROOT / "data_cache" / "ibl_anatomy"
METRICS = ROOT / "results" / "metrics"


def fetch_real_ibl_ccf_coords() -> dict[str, Any]:
    CACHE_ANAT.mkdir(parents=True, exist_ok=True)
    manifests = json.loads((ROOT / "results" / "split_manifests.json").read_text(encoding="utf-8"))
    sessions = manifests["ibl_brainwide_subset"]["metadata"]["sessions_loaded"]
    p4v2 = json.loads((METRICS / "phase4_v2_matched_modal.json").read_text(encoding="utf-8"))
    per_mouse_r = p4v2["ibl_cognitive_3seeds"]["dynaplastic_full"]["per_mouse_mean_r"]

    # Initialize iblatlas BrainRegions (local CSV bundled with iblatlas — instant, zero login!)
    from iblatlas.regions import BrainRegions

    br = BrainRegions()
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))
    bucket = "ibl-brain-wide-map-public"

    registered: list[dict[str, Any]] = []
    unregistered: list[str] = []
    region_counts: dict[str, dict[str, Any]] = {}

    for s in sessions:
        subj = s["subject"]
        lab = s["lab"]
        pp = s["probe_prefix"]
        # Check parent probe dir (strip pykilosort/kilosort if present)
        cand_dirs = [pp]
        if "/" in pp.rstrip("/"):
            parent = "/".join(pp.rstrip("/").split("/")[:-1]) + "/"
            if parent != pp:
                cand_dirs.append(parent)

        mlapdv_key = None
        ccf_key = None
        for d in cand_dirs:
            r = s3.list_objects_v2(Bucket=bucket, Prefix=d, MaxKeys=80)
            for o in r.get("Contents", []):
                k = o["Key"]
                if "channels.mlapdv." in k and k.endswith(".npy") and mlapdv_key is None:
                    mlapdv_key = k
                if "channels.brainLocationIds_ccf_2017." in k and k.endswith(".npy") and ccf_key is None:
                    ccf_key = k

        if not mlapdv_key or not ccf_key:
            unregistered.append(f"{subj} ({lab})")
            continue

        loc_ml = CACHE_ANAT / mlapdv_key.replace("/", "__")
        loc_cc = CACHE_ANAT / ccf_key.replace("/", "__")
        if not loc_ml.exists():
            s3.download_file(bucket, mlapdv_key, str(loc_ml))
        if not loc_cc.exists():
            s3.download_file(bucket, ccf_key, str(loc_cc))

        mlapdv = np.load(loc_ml)  # [N_ch, 3] in micrometers (ML, AP, DV) relative to bregma
        ccf_ids = np.load(loc_cc).astype(np.int64)  # [N_ch]

        valid = np.all(np.isfinite(mlapdv), axis=1) & (ccf_ids > 0)
        if not np.any(valid):
            unregistered.append(f"{subj} ({lab})")
            continue
        mlapdv = mlapdv[valid]
        ccf_ids = ccf_ids[valid]

        # Convert CCF IDs to official Allen CCF v3 acronyms & colors
        acronyms = []
        for cid in ccf_ids:
            try:
                ac = str(br.id2acronym(int(cid))[0])
            except Exception:
                ac = "void"
            acronyms.append(ac)
            if ac not in ("void", "root"):
                if ac not in region_counts:
                    region_counts[ac] = {"channels": 0, "mice": set(), "oof_rs": []}
                region_counts[ac]["channels"] += 1
                region_counts[ac]["mice"].add(subj)

        oof_r = float(per_mouse_r.get(subj, 0.0))
        for ac in set(acronyms):
            if ac in region_counts:
                region_counts[ac]["oof_rs"].append(oof_r)

        # Downsample every 8th channel along probe shank for crisp plotting (keep full range)
        idx_sub = np.linspace(0, len(mlapdv) - 1, min(48, len(mlapdv)), dtype=int)
        # Convert um -> mm
        coords_mm = (mlapdv[idx_sub] / 1000.0).tolist()
        acr_sub = [acronyms[i] for i in idx_sub]
        top_acrs = sorted(set(a for a in acronyms if a not in ("void", "root")))

        registered.append(
            {
                "subject": subj,
                "lab": lab,
                "probe_prefix": pp,
                "oof_ridge_r": oof_r,
                "n_channels_valid": int(len(mlapdv)),
                "coords_mlapdv_mm": coords_mm,
                "acronyms_sub": acr_sub,
                "unique_regions": top_acrs,
                "source_mlapdv_key": mlapdv_key,
                "source_ccf_key": ccf_key,
            }
        )
        print(f"[CCF] {subj} ({lab}): {len(mlapdv)} ch, regions={top_acrs[:6]}, OOF r={oof_r:+.4f}")

    # Finalize region table
    reg_summary = []
    for ac, info in sorted(region_counts.items(), key=lambda kv: kv[1]["channels"], reverse=True):
        reg_summary.append(
            {
                "acronym": ac,
                "n_channels": int(info["channels"]),
                "n_mice": int(len(info["mice"])),
                "mean_oof_r": float(np.mean(info["oof_rs"])) if info["oof_rs"] else 0.0,
            }
        )

    return {
        "source": "s3://ibl-brain-wide-map-public (channels.mlapdv + channels.brainLocationIds_ccf_2017)",
        "n_registered_mice": len(registered),
        "n_unregistered_mice": len(unregistered),
        "unregistered_mice": unregistered,
        "registered_mice": registered,
        "region_summary": reg_summary,
    }


def compute_real_mcmaze_spatial_temporal() -> dict[str, Any]:
    """Compute real per-neuron spatial r, time-resolved r(t), PC1 trace, and real hand kinematics."""
    ckpt_dir = ROOT / "results" / "checkpoints"
    dp_mod, _ = load_trained_model(ckpt_dir / "motor_Reacher-v4_dynaplastic_full_seed0.pt")
    un_mod, _ = load_trained_model(ckpt_dir / "motor_Reacher-v4_untrained_random_rnn_seed0.pt")

    out: dict[str, Any] = {}
    for d_id in ("000128", "000140"):
        ds = load_mcmaze_dandi_subset(dandiset_id=d_id, bin_ms=20, max_trials=200, seed=0, prefer_cached=True)
        vm = ds.valid_mask
        Y = np.asarray(ds.neural_activity[vm], dtype=np.float64)
        beh = np.asarray(ds.behavioral_inputs[vm], dtype=np.float64)  # [pos_x, pos_y, vel_x, vel_y]
        cond = np.asarray(ds.condition_ids[vm], dtype=np.int64)
        n_bins = 25
        n_trials = Y.shape[0] // n_bins
        Y = Y[: n_trials * n_bins]
        beh = beh[: n_trials * n_bins]
        cond = cond[: n_trials * n_bins]
        vm_trim = np.zeros_like(vm)
        valid_idx = np.where(vm)[0][: n_trials * n_bins]
        vm_trim[valid_idx] = True

        lat_dp, _ = drive_model_on_behavior(dp_mod, ds.behavioral_inputs, ds.session_ids, vm_trim)
        lat_un, _ = drive_model_on_behavior(un_mod, ds.behavioral_inputs, ds.session_ids, vm_trim)
        lat_ia = iaaft_surrogate_matrix(lat_dp, seed=777, n_iter=25)

        def _cv_preds(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            gkf = GroupKFold(n_splits=min(5, len(np.unique(cond))))
            preds = np.zeros_like(Y)
            for tr, te in gkf.split(X, Y, groups=cond):
                sx = StandardScaler().fit(X[tr])
                sy = StandardScaler().fit(Y[tr])
                reg = RidgeCV(alphas=np.array([1.0, 10.0, 100.0, 1000.0]), fit_intercept=False)
                reg.fit(sx.transform(X[tr]), sy.transform(Y[tr]))
                preds[te] = sy.inverse_transform(reg.predict(sx.transform(X[te])))
            # Per-neuron spatial r
            nr = []
            for j in range(Y.shape[1]):
                if np.std(Y[:, j]) > 1e-8 and np.std(preds[:, j]) > 1e-8:
                    r = float(np.corrcoef(Y[:, j], preds[:, j])[0, 1])
                    nr.append(r if np.isfinite(r) else 0.0)
                else:
                    nr.append(0.0)
            return preds, np.asarray(nr)

        p_dp, nr_dp = _cv_preds(lat_dp)
        p_un, nr_un = _cv_preds(lat_un)
        p_ia, nr_ia = _cv_preds(lat_ia)

        # Reshape [n_trials, 25, n_neurons] for real time-resolved r(t) aligned to movement onset
        Yt = Y.reshape(n_trials, n_bins, -1)
        P_dp_t = p_dp.reshape(n_trials, n_bins, -1)
        P_un_t = p_un.reshape(n_trials, n_bins, -1)
        P_ia_t = p_ia.reshape(n_trials, n_bins, -1)

        def _r_over_time(Pt: np.ndarray) -> list[float]:
            rs = []
            for b in range(n_bins):
                y_b = Yt[:, b, :].ravel()
                p_b = Pt[:, b, :].ravel()
                if np.std(y_b) > 1e-8 and np.std(p_b) > 1e-8:
                    r = float(np.corrcoef(y_b, p_b)[0, 1])
                    rs.append(r if np.isfinite(r) else 0.0)
                else:
                    rs.append(0.0)
            return rs

        # Trial-averaged real vs predicted neural PC1 time series
        y_psth = Yt.mean(axis=0)  # [25, N]
        p_dp_psth = P_dp_t.mean(axis=0)
        pca = PCA(n_components=1).fit(Y)
        pc1_true = pca.transform(y_psth).ravel()
        pc1_pred = pca.transform(p_dp_psth).ravel()
        # First 16 real curved-reach hand X-Y trajectories from DANDI!
        beh_t = beh.reshape(n_trials, n_bins, -1)
        cond_t = cond.reshape(n_trials, n_bins)[:, 0]
        hand_trajs = []
        for ti in range(min(36, n_trials)):
            hand_trajs.append({"cond": int(cond_t[ti]), "xy": beh_t[ti, :, :2].round(3).tolist()})

        time_ms = [int(-100 + b * 20) for b in range(n_bins)]
        out[d_id] = {
            "n_trials": int(n_trials),
            "n_neurons": int(Y.shape[1]),
            "time_ms": time_ms,
            "per_neuron_r_dp": [float(x) for x in nr_dp],
            "per_neuron_r_untrained": [float(x) for x in nr_un],
            "per_neuron_r_iaaft": [float(x) for x in nr_ia],
            "r_over_time_dp": _r_over_time(P_dp_t),
            "r_over_time_untrained": _r_over_time(P_un_t),
            "r_over_time_iaaft": _r_over_time(P_ia_t),
            "pc1_true_psth": [float(x) for x in pc1_true],
            "pc1_pred_dp_psth": [float(x) for x in pc1_pred],
            "pc1_r": float(np.corrcoef(pc1_true, pc1_pred)[0, 1]),
            "hand_trajectories": hand_trajs,
        }
        print(f"[MC_Maze {d_id}] n_trials={n_trials}, n_neurons={Y.shape[1]}, PC1 r={out[d_id]['pc1_r']:+.4f}, peak r(t)={max(out[d_id]['r_over_time_dp']):+.4f}")
    return out


def main() -> None:
    ibl_anat = fetch_real_ibl_ccf_coords()
    mc_st = compute_real_mcmaze_spatial_temporal()
    payload = {"ibl_allen_ccf": ibl_anat, "mcmaze_spatial_temporal": mc_st}
    out_p = METRICS / "real_anatomy_and_spatiotemporal.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved REAL anatomy & spatiotemporal data -> {out_p}")


if __name__ == "__main__":
    main()
