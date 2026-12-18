"""Compute EEG features for every subject in both datasets.

One row per subject (results/features_<dataset>.csv) with three feature sets:
  - spectral:     log relative band power in 5 regions, theta/alpha and slowing
                  ratios, posterior peak and centroid frequency, aperiodic exponent
  - connectivity: weighted phase lag index (wPLI) per band, global and per region
  - complexity:   spectral entropy, permutation entropy, Hjorth mobility and
                  complexity per region

It also saves a few epoch-level spectral features (results/epochs_<dataset>.csv)
for the data-leakage demonstration in 04_leakage.py.

ds004504 (eyes closed rest): the whole preprocessed recording is used, except
stretches where all channels are exactly zero (padding).
ds006036 (photic stimulation session): every flash (+-1 s), every ASR
'boundary' (+-0.5 s), every annotated artefact (+-1 s) and any zero padding
is masked out, and only the remaining stretches are used.

Usage:  python code/02_features.py            (both datasets)
        python code/02_features.py ds004504   (one dataset)
"""
import sys
import warnings

import mne
import numpy as np
import pandas as pd
from fooof import FOOOF

from config import (APERIODIC_RANGE, BANDS, DATA, DATASETS, EPOCHS_PER_SUBJECT,
                    MAX_CONN_EPOCHS, POSTERIOR, REGIONS, RESULTS, TOTAL_RANGE)

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

ARTEFACT_LABELS = ("eye movement", "swallowing", "speech", "head movement",
                   "movement", "muscle", "blink")


def mask_photic_and_artefacts(raw):
    """Turn flashes, boundaries and artefact markers into BAD_ annotations."""
    ann = raw.annotations
    onsets, durs, descs = [], [], []
    for onset, desc in zip(ann.onset, ann.description):
        d = desc.strip().lower()
        if d == "photo/hv mark":
            onsets.append(onset - 1.0); durs.append(2.0); descs.append("BAD_photic")
        elif d == "boundary":
            onsets.append(onset - 0.5); durs.append(1.0); descs.append("BAD_boundary")
        elif any(a in d for a in ARTEFACT_LABELS):
            onsets.append(onset - 1.0); durs.append(2.0); descs.append("BAD_artefact")
    if onsets:
        onsets = np.clip(onsets, 0, None)
        raw.set_annotations(raw.annotations + mne.Annotations(onsets, durs, descs))
    return raw


def mask_flat(raw, min_s=0.1):
    """Mark stretches where every channel is exactly zero (padding) as BAD_flat."""
    flat = np.all(raw.get_data() == 0, axis=0).astype(int)
    edges = np.diff(np.r_[0, flat, 0])
    starts, stops = np.where(edges == 1)[0], np.where(edges == -1)[0]
    keep = (stops - starts) / raw.info["sfreq"] >= min_s
    if keep.any():
        sf = raw.info["sfreq"]
        raw.set_annotations(raw.annotations + mne.Annotations(
            starts[keep] / sf, (stops - starts)[keep] / sf, ["BAD_flat"] * keep.sum()))
    return raw


def clean_seconds(raw):
    good = np.ones(raw.n_times, bool)
    for a in raw.annotations:
        if a["description"].upper().startswith("BAD"):
            i0 = int(max(0, a["onset"]) * raw.info["sfreq"])
            i1 = int((a["onset"] + a["duration"]) * raw.info["sfreq"])
            good[i0:i1] = False
    return good.sum() / raw.info["sfreq"]


def band_power(freqs, psd, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    return np.trapezoid(psd[..., m], freqs[m], axis=-1)


def wpli(x, sfreq):
    """Debiased squared weighted phase lag index (Vinck et al., 2011).

    The debiased form does not depend on the number of windows, which differs
    between people. x: (epochs, channels, times).
    Returns dict band -> (channels, channels).
    """
    n_t = x.shape[-1]
    win = np.hanning(n_t)
    spec = np.fft.rfft((x - x.mean(-1, keepdims=True)) * win, axis=-1)
    freqs = np.fft.rfftfreq(n_t, 1 / sfreq)
    out = {}
    for b, (lo, hi) in BANDS.items():
        s = spec[..., (freqs >= lo) & (freqs < hi)]              # (e, c, f)
        im = np.imag(np.einsum("ecf,edf->ecdf", s, np.conj(s)))  # (e, c, c, f)
        s1, s2, sa = im.sum(0), (im ** 2).sum(0), np.abs(im).sum(0)
        den = sa ** 2 - s2
        w = np.divide(s1 ** 2 - s2, den, out=np.zeros_like(den), where=den > 0)
        out[b] = w.mean(-1)
    return out


def permutation_entropy(x, order=3):
    """Normalised permutation entropy (order 3, lag 1) along the last axis."""
    a, b, c = x[..., :-2], x[..., 1:-1], x[..., 2:]
    code = 4 * (a < b) + 2 * (b < c) + (a < c)
    pe = []
    for k in np.unique(code):
        p = (code == k).mean(-1)
        pe.append(-p * np.log(p, where=p > 0, out=np.zeros_like(p)))
    return np.sum(pe, axis=0) / np.log(6)


def hjorth(x):
    dx, ddx = np.diff(x, axis=-1), np.diff(x, n=2, axis=-1)
    v0, v1, v2 = x.var(-1), dx.var(-1), ddx.var(-1)
    mob = np.sqrt(v1 / v0)
    comp = np.sqrt(v2 / v1) / mob
    return mob, comp


def subject_features(path, photic, window_s):
    raw = mne.io.read_raw_eeglab(path, preload=True)
    if photic:
        raw = mask_photic_and_artefacts(raw)
    raw = mask_flat(raw)
    sf = raw.info["sfreq"]
    n = int(window_s * sf)
    # windows with 50% overlap; windows touching a BAD_ span are dropped
    epochs = mne.make_fixed_length_epochs(raw, duration=window_s,
                                          overlap=window_s / 2,
                                          reject_by_annotation=True, preload=True)
    chans = epochs.ch_names
    idx = {c: i for i, c in enumerate(chans)}
    spec = epochs.compute_psd(method="welch", fmin=0.5, fmax=TOTAL_RANGE[1] + 1,
                              n_fft=n, n_per_seg=n)
    psd_ep, freqs = spec.get_data(return_freqs=True)     # (epochs, channels, freqs)
    n_windows = psd_ep.shape[0]
    psd = np.median(psd_ep, axis=0)                      # robust average over windows

    f = {"clean_seconds": clean_seconds(raw), "n_windows": n_windows,
         "recording_seconds": raw.n_times / sf}

    # ---- spectral features -------------------------------------------------
    total = band_power(freqs, psd, *TOTAL_RANGE)
    rel = {b: band_power(freqs, psd, lo, hi) / total for b, (lo, hi) in BANDS.items()}
    for region, rch in REGIONS.items():
        ii = [idx[c] for c in rch if c in idx]
        for b in BANDS:
            f[f"relpow_{b}_{region}"] = np.log10(rel[b][ii].mean())
    for c, i in idx.items():                             # channel level (sensitivity)
        for b in BANDS:
            f[f"ch_{b}_{c}"] = np.log10(rel[b][i])
    g = {b: rel[b].mean() for b in BANDS}
    f["log_theta_alpha"] = np.log10(g["theta"] / g["alpha"])
    f["log_slowing_ratio"] = np.log10((g["delta"] + g["theta"]) / (g["alpha"] + g["beta"]))
    post = psd[[idx[c] for c in POSTERIOR if c in idx]].mean(0)
    m = (freqs >= 4) & (freqs <= 13)
    f["posterior_peak_freq"] = float(freqs[m][np.argmax(post[m])])
    f["posterior_centroid_freq"] = float((freqs[m] * post[m]).sum() / post[m].sum())
    for region, rch in REGIONS.items():
        ii = [idx[c] for c in rch if c in idx]
        fm = FOOOF(peak_width_limits=[1, 8], max_n_peaks=6, verbose=False)
        fm.fit(freqs, psd[ii].mean(0), list(APERIODIC_RANGE))
        off, exp = fm.get_params("aperiodic_params")
        f[f"aperiodic_exponent_{region}"] = exp
        f[f"aperiodic_offset_{region}"] = off
        f[f"fooof_r2_{region}"] = fm.r_squared_

    # ---- connectivity and complexity on non-overlapping windows -------------
    x = epochs.get_data()[::2][:MAX_CONN_EPOCHS]         # every 2nd window = no overlap
    w = wpli(x, sf)
    off_diag = ~np.eye(len(chans), dtype=bool)
    for b in BANDS:
        f[f"wpli_{b}_global"] = w[b][off_diag].mean()
        for region, rch in REGIONS.items():
            ii = [idx[c] for c in rch if c in idx]
            others = [j for j in range(len(chans)) if j not in ii]
            f[f"wpli_{b}_{region}"] = w[b][np.ix_(ii, others)].mean()
    m = (freqs >= TOTAL_RANGE[0]) & (freqs <= TOTAL_RANGE[1])
    p = psd[:, m] / psd[:, m].sum(1, keepdims=True)
    sen = -(p * np.log(p)).sum(1) / np.log(m.sum())
    pe = np.median(permutation_entropy(x[..., ::2]), axis=0)   # 250 Hz, lag 4 ms
    mob, comp = (np.median(v, axis=0) for v in hjorth(x))
    for region, rch in REGIONS.items():
        ii = [idx[c] for c in rch if c in idx]
        f[f"spec_entropy_{region}"] = sen[ii].mean()
        f[f"perm_entropy_{region}"] = pe[ii].mean()
        f[f"hjorth_mobility_{region}"] = mob[ii].mean()
        f[f"hjorth_complexity_{region}"] = comp[ii].mean()

    # ---- epoch-level spectral features for the leakage demo ------------------
    pe_ = psd_ep[::2][:EPOCHS_PER_SUBJECT]
    tot = band_power(freqs, pe_, *TOTAL_RANGE)
    ep = {}
    for region, rch in REGIONS.items():
        ii = [idx[c] for c in rch if c in idx]
        for b, (lo, hi) in BANDS.items():
            ep[f"relpow_{b}_{region}"] = np.log10(
                (band_power(freqs, pe_, lo, hi) / tot)[:, ii].mean(1))
    ep = pd.DataFrame(ep)
    ep.insert(0, "epoch", np.arange(len(ep)))
    return f, ep


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or list(DATASETS)
    for ds, cfg in DATASETS.items():
        if ds not in wanted:
            continue
        root = DATA / ds
        parts = pd.read_csv(root / "participants.tsv", sep="\t")
        rows, eps = [], []
        for p in sorted(root.glob(cfg["deriv_glob"])):
            sub = p.name.split("_")[0]
            f, ep = subject_features(p, photic=(ds == "ds006036"),
                                     window_s=cfg["window_s"])
            f["participant_id"] = sub
            ep.insert(0, "participant_id", sub)
            rows.append(f)
            eps.append(ep)
            print(ds, sub, f"clean={f['clean_seconds']:.0f}s windows={f['n_windows']}",
                  flush=True)
        feats = parts.merge(pd.DataFrame(rows), on="participant_id", how="inner")
        feats.to_csv(RESULTS / f"features_{ds}.csv", index=False)
        epochs = parts.merge(pd.concat(eps), on="participant_id", how="inner")
        epochs.to_csv(RESULTS / f"epochs_{ds}.csv", index=False)
        print(ds, "->", feats.shape, epochs.shape)


if __name__ == "__main__":
    main()
