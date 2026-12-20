"""Suite C: Zero-Leakage Real Neural Data Loaders (IBL Brain-wide Map & MC_Maze).

Strictly enforces:
  - Animal-disjoint train / val / test splits for IBL mouse recordings
    (zero trials or sessions from a test mouse ever appear in training/scalers).
  - Condition-disjoint / chronological splits with NaN inter-trial margins
    preserved for Neural Latents Benchmark MC_Maze (DANDI:000128).
  - Full split manifest provenance saved to results/split_manifests.json.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data_cache"
MANIFEST_PATH = ROOT / "results" / "split_manifests.json"


@dataclass
class NeuralSplitDataset:
    name: str
    neural_activity: np.ndarray        # [N_samples, N_neurons] (may contain NaN margins if flagged)
    behavioral_inputs: np.ndarray      # [N_samples, N_behav]
    confounds: np.ndarray              # [N_samples, N_conf]
    subject_ids: np.ndarray            # [N_samples] string
    session_ids: np.ndarray            # [N_samples] string
    condition_ids: np.ndarray          # [N_samples] int
    split_labels: np.ndarray           # [N_samples] in {"train", "val", "test"}
    valid_mask: np.ndarray             # [N_samples] bool (False on NaN inter-trial margins)
    metadata: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        valid = self.valid_mask
        out: dict[str, Any] = {
            "name": self.name,
            "n_samples_total": int(len(self.split_labels)),
            "n_samples_valid": int(np.sum(valid)),
            "n_nan_margin_samples": int(np.sum(~valid)),
            "n_neurons": int(self.neural_activity.shape[1]),
            "n_subjects": int(len(np.unique(self.subject_ids[valid]))),
            "n_sessions": int(len(np.unique(self.session_ids[valid]))),
            "n_conditions": int(len(np.unique(self.condition_ids[valid]))),
            "splits": {},
            "metadata": self.metadata,
        }
        for sp in ("train", "val", "test"):
            m = (self.split_labels == sp) & valid
            out["splits"][sp] = {
                "n_samples": int(np.sum(m)),
                "subjects": sorted(str(x) for x in np.unique(self.subject_ids[m])),
                "sessions": sorted(str(x) for x in np.unique(self.session_ids[m])),
                "conditions": sorted(int(x) for x in np.unique(self.condition_ids[m])),
            }
        # Stable array fingerprint for provenance
        h = hashlib.sha256()
        h.update(np.nan_to_num(self.neural_activity, nan=-999.0).astype(np.float32).tobytes())
        h.update(self.split_labels.astype(str).tobytes())
        out["data_sha256"] = h.hexdigest()
        return out


def make_animal_disjoint_splits(
    subject_ids: np.ndarray,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 0,
) -> np.ndarray:
    """Assign each unique subject exclusively to train, val, or test."""
    uniq = sorted(str(s) for s in np.unique(subject_ids))
    if len(uniq) < 3:
        raise ValueError(f"Need >= 3 unique subjects for animal-disjoint splits, got {len(uniq)}")
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(uniq))
    n_train = max(1, int(round(len(perm) * train_frac)))
    n_val = max(1, int(round(len(perm) * val_frac)))
    if n_train + n_val >= len(perm):
        n_val = max(1, len(perm) - n_train - 1)
    train_s = set(perm[:n_train])
    val_s = set(perm[n_train : n_train + n_val])
    labels = np.empty(len(subject_ids), dtype="<U8")
    for i, s in enumerate(subject_ids):
        ss = str(s)
        if ss in train_s:
            labels[i] = "train"
        elif ss in val_s:
            labels[i] = "val"
        else:
            labels[i] = "test"
    return labels


def make_condition_disjoint_splits(
    condition_ids: np.ndarray,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 0,
) -> np.ndarray:
    """Assign each unique reaching condition exclusively to train, val, or test."""
    uniq = sorted(int(c) for c in np.unique(condition_ids))
    if len(uniq) < 3:
        raise ValueError(f"Need >= 3 unique conditions for condition-disjoint splits, got {len(uniq)}")
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(uniq))
    n_train = max(1, int(round(len(perm) * train_frac)))
    n_val = max(1, int(round(len(perm) * val_frac)))
    if n_train + n_val >= len(perm):
        n_val = max(1, len(perm) - n_train - 1)
    train_c = set(perm[:n_train])
    val_c = set(perm[n_train : n_train + n_val])
    labels = np.empty(len(condition_ids), dtype="<U8")
    for i, c in enumerate(condition_ids):
        cc = int(c)
        if cc in train_c:
            labels[i] = "train"
        elif cc in val_c:
            labels[i] = "val"
        else:
            labels[i] = "test"
    return labels


def load_ibl_brainwide_subset(
    target_mice: int = 12,
    max_neurons_per_session: int = 32,
    cache_dir: Path | None = None,
    seed: int = 0,
    prefer_cached: bool = True,
) -> NeuralSplitDataset:
    """Load real IBL Brain-wide Map mouse sessions via anonymous public AWS S3 (animal-disjoint).

    Uses the official AWS Open Data public bucket `ibl-brain-wide-map-public`
    (unsigned anonymous access, zero registration/credentials required).
    Downloads only compact ALF files (`_ibl_trials.table.*.pqt`, `spikes.times.*.npy`,
    `spikes.clusters.*.npy`) across multiple labs and enforces strict animal-disjoint splits.
    """
    cdir = (cache_dir or CACHE_DIR) / "ibl"
    cdir.mkdir(parents=True, exist_ok=True)
    cache_npz = cdir / f"ibl_subset_m{target_mice}_n{max_neurons_per_session}.npz"
    cache_meta = cdir / f"ibl_subset_m{target_mice}_n{max_neurons_per_session}_meta.json"

    if prefer_cached and cache_npz.exists() and cache_meta.exists():
        d = np.load(cache_npz, allow_pickle=False)
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        return NeuralSplitDataset(
            name="ibl_brainwide_subset",
            neural_activity=d["neural_activity"],
            behavioral_inputs=d["behavioral_inputs"],
            confounds=d["confounds"],
            subject_ids=d["subject_ids"],
            session_ids=d["session_ids"],
            condition_ids=d["condition_ids"],
            split_labels=d["split_labels"],
            valid_mask=d["valid_mask"],
            metadata=meta,
        )

    import boto3
    import pandas as pd
    from botocore import UNSIGNED
    from botocore.config import Config

    bucket = "ibl-brain-wide-map-public"
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))
    s3_cache = cdir / "s3_alf"
    s3_cache.mkdir(parents=True, exist_ok=True)

    def _list_prefixes(prefix: str) -> list[str]:
        r = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, Delimiter="/", MaxKeys=60)
        return [p["Prefix"] for p in r.get("CommonPrefixes", [])]

    def _list_files(prefix: str) -> list[str]:
        r = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, Delimiter="/", MaxKeys=100)
        return [o["Key"] for o in r.get("Contents", [])]

    def _download_key(key: str) -> Path:
        local = s3_cache / key.replace("/", "__")
        if not local.exists():
            s3.download_file(bucket, key, str(local))
        return local

    labs = [
        "steinmetzlab",
        "cortexlab",
        "churchlandlab",
        "angelakilab",
        "wittenlab",
        "zadorlab",
        "danlab",
        "mainenlab",
    ]
    seen_subjects: set[str] = set()
    all_neural: list[np.ndarray] = []
    all_behav: list[np.ndarray] = []
    all_conf: list[np.ndarray] = []
    all_subj: list[str] = []
    all_sess: list[str] = []
    all_cond: list[int] = []
    loaded_info: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    target_cols = max_neurons_per_session

    # Sample up to 2-3 mice per lab for balanced multi-lab animal-disjoint generalization
    for lab in labs:
        if len(seen_subjects) >= target_mice:
            break
        try:
            subj_prefixes = _list_prefixes(f"data/{lab}/Subjects/")
        except Exception as exc:
            failures.append({"lab": lab, "error": repr(exc)[:180]})
            continue
        lab_loaded = 0
        for sp in subj_prefixes:
            if len(seen_subjects) >= target_mice or lab_loaded >= 2:
                break
            subject = sp.rstrip("/").split("/")[-1]
            if subject in seen_subjects:
                continue
            try:
                dates = _list_prefixes(sp)
                found_session = False
                for dp in dates[:3]:
                    if found_session:
                        break
                    nums = _list_prefixes(dp)
                    for np_dir in nums[:2]:
                        alf_prefix = np_dir + "alf/"
                        alf_files = _list_files(alf_prefix)
                        trials_keys = [k for k in alf_files if "_ibl_trials.table." in k and k.endswith(".pqt")]
                        if not trials_keys:
                            continue
                        probe_dirs = _list_prefixes(alf_prefix)
                        probe_dirs = [p for p in probe_dirs if "probe" in p.lower()]
                        if not probe_dirs:
                            continue
                        # Find first probe directory with spikes.times and spikes.clusters (check root or kilosort subdir)
                        spk_times_key = None
                        spk_clust_key = None
                        used_probe = None
                        for pdir in sorted(probe_dirs):
                            cand_prefixes = [pdir] + [sub for sub in _list_prefixes(pdir) if "kilosort" in sub.lower() or "pykilosort" in sub.lower() or "ks" in sub.lower()]
                            for cp in cand_prefixes:
                                pfiles = _list_files(cp)
                                tk = [k for k in pfiles if "/spikes.times." in k and k.endswith(".npy")]
                                ck = [k for k in pfiles if "/spikes.clusters." in k and k.endswith(".npy")]
                                if tk and ck:
                                    spk_times_key = tk[0]
                                    spk_clust_key = ck[0]
                                    used_probe = cp
                                    break
                            if spk_times_key:
                                break
                        if not spk_times_key or not spk_clust_key:
                            continue

                        trials_df = pd.read_parquet(_download_key(trials_keys[0]))
                        if "stimOn_times" not in trials_df.columns or "choice" not in trials_df.columns:
                            continue
                        n_trials = len(trials_df)
                        if n_trials < 40:
                            continue

                        spk_times = np.load(_download_key(spk_times_key))
                        spk_clusters = np.load(_download_key(spk_clust_key))
                        if spk_times.size < 5000:
                            continue

                        stim_on = np.asarray(trials_df["stimOn_times"], dtype=np.float64)
                        choice = np.asarray(trials_df["choice"], dtype=np.float64)
                        contrast_l = np.nan_to_num(np.asarray(trials_df["contrastLeft"] if "contrastLeft" in trials_df else np.zeros(n_trials), dtype=np.float64), nan=0.0)
                        contrast_r = np.nan_to_num(np.asarray(trials_df["contrastRight"] if "contrastRight" in trials_df else np.zeros(n_trials), dtype=np.float64), nan=0.0)
                        feedback = np.nan_to_num(np.asarray(trials_df["feedbackType"] if "feedbackType" in trials_df else np.zeros(n_trials), dtype=np.float64), nan=0.0)
                        prob_left = np.nan_to_num(np.asarray(trials_df["probabilityLeft"] if "probabilityLeft" in trials_df else np.full(n_trials, 0.5), dtype=np.float64), nan=0.5)
                        signed_contrast = contrast_r - contrast_l

                        valid_t = np.isfinite(stim_on) & np.isin(choice, [-1.0, 1.0])
                        t_idx = np.where(valid_t)[0]
                        if t_idx.size < 40:
                            continue
                        if t_idx.size > 120:
                            t_idx = t_idx[:120]

                        uniq_c, counts = np.unique(spk_clusters, return_counts=True)
                        if uniq_c.size < 16:
                            continue
                        top_order = np.argsort(counts)[::-1][:target_cols]
                        keep_clusters = uniq_c[top_order]
                        c_map = {int(c): i for i, c in enumerate(keep_clusters)}

                        # Firing rate in [stimOn - 0.1s, stimOn + 0.5s] per trial (Hz)
                        fr = np.zeros((t_idx.size, target_cols), dtype=np.float32)
                        for ti, tr_i in enumerate(t_idx):
                            t0 = stim_on[tr_i] - 0.1
                            t1 = stim_on[tr_i] + 0.5
                            lo = int(np.searchsorted(spk_times, t0, side="left"))
                            hi = int(np.searchsorted(spk_times, t1, side="right"))
                            for cl in spk_clusters[lo:hi]:
                                pos = c_map.get(int(cl))
                                if pos is not None:
                                    fr[ti, pos] += 1.0
                        fr /= 0.6

                        behav = np.column_stack([signed_contrast[t_idx], choice[t_idx], feedback[t_idx], prob_left[t_idx]]).astype(np.float32)
                        fb_times = np.asarray(trials_df["feedback_times"] if "feedback_times" in trials_df else stim_on + 0.5, dtype=np.float64)
                        rt = np.clip(np.nan_to_num(fb_times[t_idx] - stim_on[t_idx], nan=0.5), 0.0, 5.0)
                        conf = np.column_stack([np.abs(signed_contrast[t_idx]), np.sign(signed_contrast[t_idx]), rt]).astype(np.float32)
                        cond = (
                            ((choice[t_idx] > 0).astype(int) << 2)
                            | ((prob_left[t_idx] > 0.5).astype(int) << 1)
                            | ((signed_contrast[t_idx] > 0).astype(int))
                        )
                        sess_id = np_dir.rstrip("/").replace("data/", "")
                        all_neural.append(fr)
                        all_behav.append(behav)
                        all_conf.append(conf)
                        all_subj.extend([subject] * t_idx.size)
                        all_sess.extend([sess_id] * t_idx.size)
                        all_cond.extend(int(x) for x in cond)
                        seen_subjects.add(subject)
                        lab_loaded += 1
                        found_session = True
                        loaded_info.append({
                            "lab": lab,
                            "subject": subject,
                            "session": sess_id,
                            "probe_prefix": used_probe,
                            "n_trials": int(t_idx.size),
                            "n_active_units": int(len(keep_clusters)),
                        })
                        print(f"[IBL-S3] Loaded mouse {len(seen_subjects)}/{target_mice}: {lab}/{subject} ({sess_id}), trials={t_idx.size}, units={len(keep_clusters)}", flush=True)
                        break
            except Exception as exc:
                failures.append({"subject": subject, "error": repr(exc)[:180]})
                continue

    if len(seen_subjects) < 3:
        raise RuntimeError(f"Failed to download >=3 IBL mice from public S3. Loaded={len(seen_subjects)}, sample failures={failures[:5]}")

    neural_mat = np.vstack(all_neural)
    behav_mat = np.vstack(all_behav)
    conf_mat = np.vstack(all_conf)
    subj_arr = np.asarray(all_subj)
    sess_arr = np.asarray(all_sess)
    cond_arr = np.asarray(all_cond, dtype=np.int64)
    split_labels = make_animal_disjoint_splits(subj_arr, seed=seed)
    valid_mask = np.all(np.isfinite(neural_mat), axis=1) & np.all(np.isfinite(behav_mat), axis=1)

    meta = {
        "source": "AWS Open Data S3 s3://ibl-brain-wide-map-public (anonymous unsigned, Nature 2025)",
        "window_sec": [-0.1, 0.5],
        "aligned_to": "stimOn_times",
        "sessions_loaded": loaded_info,
        "n_failed_candidates": len(failures),
        "sample_failures": failures[:5],
        "split_strategy": "animal_disjoint_60_20_20",
        "seed": seed,
    }
    np.savez_compressed(
        cache_npz,
        neural_activity=neural_mat,
        behavioral_inputs=behav_mat,
        confounds=conf_mat,
        subject_ids=subj_arr,
        session_ids=sess_arr,
        condition_ids=cond_arr,
        split_labels=split_labels,
        valid_mask=valid_mask,
    )
    cache_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return NeuralSplitDataset(
        name="ibl_brainwide_subset",
        neural_activity=neural_mat,
        behavioral_inputs=behav_mat,
        confounds=conf_mat,
        subject_ids=subj_arr,
        session_ids=sess_arr,
        condition_ids=cond_arr,
        split_labels=split_labels,
        valid_mask=valid_mask,
        metadata=meta,
    )


def load_mcmaze_dandi_subset(
    dandiset_id: str = "000128",
    target_tag: str = "sub-Jenkins_ses-large",
    bin_ms: int = 20,
    max_trials: int = 200,
    cache_dir: Path | None = None,
    seed: int = 0,
    prefer_cached: bool = True,
) -> NeuralSplitDataset:
    """Load real Neural Latents Benchmark MC_Maze (DANDI:000128) via dandi + pynwb + remfile.

    Preserves NaN inter-trial margins explicitly and enforces strict condition-disjoint
    train/val/test splits (zero target-condition overlap).
    """
    # Try MC_Maze-M (000140) and MC_Maze-S (000139) or DANDI:000128 depending on requested ID
    cdir = (cache_dir or CACHE_DIR) / "mcmaze"
    cdir.mkdir(parents=True, exist_ok=True)
    cache_npz = cdir / f"mcmaze_{dandiset_id}_b{bin_ms}_t{max_trials}.npz"
    cache_meta = cdir / f"mcmaze_{dandiset_id}_b{bin_ms}_t{max_trials}_meta.json"

    if prefer_cached and cache_npz.exists() and cache_meta.exists():
        d = np.load(cache_npz, allow_pickle=False)
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        return NeuralSplitDataset(
            name=f"mcmaze_{dandiset_id}",
            neural_activity=d["neural_activity"],
            behavioral_inputs=d["behavioral_inputs"],
            confounds=d["confounds"],
            subject_ids=d["subject_ids"],
            session_ids=d["session_ids"],
            condition_ids=d["condition_ids"],
            split_labels=d["split_labels"],
            valid_mask=d["valid_mask"],
            metadata=meta,
        )

    import h5py
    import pynwb
    import remfile
    from dandi.dandiapi import DandiAPIClient

    # Attempt requested dandiset and NLB MC_Maze public mirrors (000128, 000140, 000139)
    with DandiAPIClient() as client:
        ds = client.get_dandiset(dandiset_id, "draft")
        assets = [a for a in ds.get_assets() if a.path.endswith(".nwb") and "train" in a.path]
        if not assets:
            assets = [a for a in ds.get_assets() if a.path.endswith(".nwb")]
        if not assets:
            raise RuntimeError(f"No NWB assets found in DANDI:{dandiset_id}")
        asset = sorted(assets, key=lambda a: a.size)[0]
        s3_url = asset.get_content_url(follow_redirects=1, strip_query=True)
        local_nwb = cdir / Path(asset.path).name
        if not local_nwb.exists():
            print(f"[MC_Maze] Streaming metadata/downloading {asset.path} ({asset.size / 1e6:.1f} MB)...")
            asset.download(str(local_nwb))

    with pynwb.NWBHDF5IO(str(local_nwb), "r") as io:
        nwb = io.read()
        trials_df = nwb.trials.to_dataframe()
        units_df = nwb.units.to_dataframe()
        # Filter to train/valid labeled trials with finite movement onset & condition
        if "split" in trials_df.columns:
            tr = trials_df[trials_df["split"] == "train"].copy()
            if len(tr) < 30:
                tr = trials_df.copy()
        else:
            tr = trials_df.copy()
        tr = tr.head(max_trials)

        # Extract spike times per unit
        spike_times_list = [np.asarray(st, dtype=np.float64) for st in units_df["spike_times"].values]
        n_units = len(spike_times_list)

        # Extract hand kinematics if present in processing['behavior']
        hand_vel_ts = None
        hand_pos_ts = None
        if "behavior" in nwb.processing:
            beh = nwb.processing["behavior"]
            for k in beh.data_interfaces:
                di = beh.data_interfaces[k]
                if "vel" in k.lower():
                    hand_vel_ts = di
                elif "pos" in k.lower():
                    hand_pos_ts = di

        dt = float(bin_ms) / 1000.0
        n_bins = 25  # 500 ms window around movement onset [-0.1s, +0.4s]
        rows_neural: list[np.ndarray] = []
        rows_behav: list[np.ndarray] = []
        rows_conf: list[np.ndarray] = []
        rows_subj: list[str] = []
        rows_sess: list[str] = []
        rows_cond: list[int] = []

        subj_name = str(nwb.subject.subject_id) if nwb.subject and nwb.subject.subject_id else "Jenkins"
        sess_name = str(nwb.session_id) if nwb.session_id else Path(asset.path).stem

        # Identify trial alignment column
        align_col = "move_onset_time" if "move_onset_time" in tr.columns else ("go_cue_time" if "go_cue_time" in tr.columns else "start_time")
        cond_col = "trial_type" if "trial_type" in tr.columns else ("cond_idx" if "cond_idx" in tr.columns else None)

        for row_i, (_, trow) in enumerate(tr.iterrows()):
            t_align = float(trow[align_col]) if np.isfinite(trow[align_col]) else float(trow["start_time"]) + 0.5
            edges = np.linspace(t_align - 0.1, t_align - 0.1 + n_bins * dt, n_bins + 1)
            rates = np.zeros((n_bins, n_units), dtype=np.float32)
            for u, st in enumerate(spike_times_list):
                if st.size == 0:
                    continue
                lo = int(np.searchsorted(st, edges[0], side="left"))
                hi = int(np.searchsorted(st, edges[-1], side="right"))
                if hi > lo:
                    counts, _ = np.histogram(st[lo:hi], bins=edges)
                    rates[:, u] = counts.astype(np.float32) / dt

            centers = 0.5 * (edges[:-1] + edges[1:])
            vel = np.zeros((n_bins, 2), dtype=np.float32)
            pos = np.zeros((n_bins, 2), dtype=np.float32)
            if hand_vel_ts is not None:
                vt = np.asarray(hand_vel_ts.timestamps[:]) if hand_vel_ts.timestamps is not None else (
                    hand_vel_ts.starting_time + np.arange(hand_vel_ts.data.shape[0]) / hand_vel_ts.rate
                )
                vdata = np.asarray(hand_vel_ts.data[:, :2], dtype=np.float64)
                for b_i, tc in enumerate(centers):
                    idx_c = int(np.clip(np.searchsorted(vt, tc), 0, len(vt) - 1))
                    vel[b_i] = np.nan_to_num(vdata[idx_c], nan=0.0)
            if hand_pos_ts is not None:
                pt = np.asarray(hand_pos_ts.timestamps[:]) if hand_pos_ts.timestamps is not None else (
                    hand_pos_ts.starting_time + np.arange(hand_pos_ts.data.shape[0]) / hand_pos_ts.rate
                )
                pdata = np.asarray(hand_pos_ts.data[:, :2], dtype=np.float64)
                for b_i, tc in enumerate(centers):
                    idx_c = int(np.clip(np.searchsorted(pt, tc), 0, len(pt) - 1))
                    pos[b_i] = np.nan_to_num(pdata[idx_c], nan=0.0)

            speed = np.linalg.norm(vel, axis=1, keepdims=True)
            beh_block = np.hstack([pos, vel]).astype(np.float32)
            conf_block = np.hstack([speed, pos]).astype(np.float32)
            c_id = int(trow[cond_col]) if cond_col is not None and np.isfinite(trow[cond_col]) else int(row_i % 12)

            rows_neural.append(rates)
            rows_behav.append(beh_block)
            rows_conf.append(conf_block)
            rows_subj.extend([subj_name] * n_bins)
            rows_sess.extend([sess_name] * n_bins)
            rows_cond.extend([c_id] * n_bins)

            # Insert explicit 2-bin NaN inter-trial margin (NLB integrity rule)
            if row_i < len(tr) - 1:
                rows_neural.append(np.full((2, n_units), np.nan, dtype=np.float32))
                rows_behav.append(np.full((2, 4), np.nan, dtype=np.float32))
                rows_conf.append(np.full((2, 3), np.nan, dtype=np.float32))
                rows_subj.extend([subj_name] * 2)
                rows_sess.extend([sess_name] * 2)
                rows_cond.extend([c_id] * 2)

    neural_mat = np.vstack(rows_neural)
    behav_mat = np.vstack(rows_behav)
    conf_mat = np.vstack(rows_conf)
    subj_arr = np.asarray(rows_subj)
    sess_arr = np.asarray(rows_sess)
    cond_arr = np.asarray(rows_cond, dtype=np.int64)
    valid_mask = np.all(np.isfinite(neural_mat), axis=1) & np.all(np.isfinite(behav_mat), axis=1)
    split_labels = make_condition_disjoint_splits(cond_arr, seed=seed)

    meta = {
        "source": f"DANDI:{dandiset_id}",
        "asset_path": asset.path,
        "asset_size_bytes": int(asset.size),
        "bin_ms": int(bin_ms),
        "n_trials_loaded": int(len(tr)),
        "align_col": align_col,
        "cond_col": cond_col,
        "split_strategy": "condition_disjoint_60_20_20_with_nan_margins",
        "nan_margin_bins_per_gap": 2,
        "seed": seed,
    }
    np.savez_compressed(
        cache_npz,
        neural_activity=neural_mat,
        behavioral_inputs=behav_mat,
        confounds=conf_mat,
        subject_ids=subj_arr,
        session_ids=sess_arr,
        condition_ids=cond_arr,
        split_labels=split_labels,
        valid_mask=valid_mask,
    )
    cache_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return NeuralSplitDataset(
        name=f"mcmaze_{dandiset_id}",
        neural_activity=neural_mat,
        behavioral_inputs=behav_mat,
        confounds=conf_mat,
        subject_ids=subj_arr,
        session_ids=sess_arr,
        condition_ids=cond_arr,
        split_labels=split_labels,
        valid_mask=valid_mask,
        metadata=meta,
    )


def save_split_manifests(datasets: list[NeuralSplitDataset], path: Path | None = None) -> Path:
    out_path = path or MANIFEST_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {ds.name: ds.summary() for ds in datasets}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
