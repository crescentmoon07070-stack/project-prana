import collections
import json
import math
import os
import threading
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request
from scipy.signal import butter, filtfilt, find_peaks, iirnotch

try:
    import neurokit2 as nk
    HAS_NK = True
except Exception:
    nk = None
    HAS_NK = False

try:
    import sklearn
    SKLEARN_VER = sklearn.__version__
except Exception:
    SKLEARN_VER = "unknown"

MODEL_PATH = os.environ.get("PRANA_MODEL_PATH", "prana_model.pkl")
DEFAULT_FEATURES = ["bpm", "mean_rr", "std_rr", "rmssd", "cv_rr"]
MAX_INPUT_SAMPLES = 20000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # 4 MB JSON cap

_model_bundle = None
_model_error = None


def load_prana_model():
    global _model_bundle, _model_error
    if _model_bundle is not None:
        return _model_bundle
    if not os.path.exists(MODEL_PATH):
        _model_error = f"Model file '{MODEL_PATH}' not found in Colab folder."
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = joblib.load(MODEL_PATH)
        if isinstance(raw, dict) and "model" in raw:
            _model_bundle = {
                "model": raw["model"],
                "features": list(raw.get("features", DEFAULT_FEATURES)),
            }
        else:
            _model_bundle = {"model": raw, "features": list(DEFAULT_FEATURES)}
        _model_error = None
        return _model_bundle
    except Exception as exc:
        _model_error = f"Failed to load '{MODEL_PATH}': {exc}"
        return None


load_prana_model()

# Thread-safe buffer for optional Windows PowerShell USB bridge fallback
_bridge_lock = threading.Lock()
_bridge_buf = collections.deque(maxlen=6000)
_bridge_seq = 0
_bridge_times = collections.deque(maxlen=400)


# -------------------- JSON / NUMERIC HELPERS --------------------
def safe_float(val, digits=2):
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def arr_to_clean_list(arr, digits=2):
    a = np.asarray(arr, dtype=float)
    rounded = np.round(a, digits)
    return [float(v) if math.isfinite(v) else None for v in rounded]


def json_ok(payload, status=200):
    clean = sanitize_json(payload)
    body = json.dumps(clean, allow_nan=False, separators=(",", ":"))
    resp = Response(body, status=status, mimetype="application/json")
    resp.headers["Cache-Control"] = "no-store"
    return resp


def to_float_array(seq):
    if seq is None:
        return None
    arr = np.array(
        [float(x) if x is not None else np.nan for x in seq],
        dtype=float,
    )
    return arr


def downsample_xy(x, y, max_pts=750):
    n = len(y)
    if n <= max_pts:
        return x, y
    step = int(math.ceil(n / max_pts))
    return x[::step], y[::step]


# -------------------- SIGNAL SANITIZATION & DSP --------------------
def sanitize_and_resample(timestamps, ecg, mic=None, leads=None, fallback_fs=250.0, target_fs=250.0):
    ecg = to_float_array(ecg)
    if ecg is None or len(ecg) == 0:
        return None
    if len(ecg) > MAX_INPUT_SAMPLES:
        ecg = ecg[-MAX_INPUT_SAMPLES:]
        if timestamps is not None:
            timestamps = timestamps[-MAX_INPUT_SAMPLES:]
        if mic is not None:
            mic = mic[-MAX_INPUT_SAMPLES:]
        if leads is not None:
            leads = leads[-MAX_INPUT_SAMPLES:]

    n = len(ecg)
    mic_arr = to_float_array(mic) if mic is not None and len(mic) == n else None
    lead_arr = to_float_array(leads) if leads is not None and len(leads) == n else None
    ts_arr = to_float_array(timestamps) if timestamps is not None and len(timestamps) == n else None

    fallback_fs = float(np.clip(fallback_fs or 250.0, 50.0, 1000.0))
    measured_fs = fallback_fs
    dup_removed = 0

    if ts_arr is not None:
        valid = np.isfinite(ts_arr) & np.isfinite(ecg)
        if mic_arr is not None:
            valid &= np.isfinite(mic_arr)
        if lead_arr is not None:
            valid &= np.isfinite(lead_arr)

        ts_arr, ecg = ts_arr[valid], ecg[valid]
        if mic_arr is not None:
            mic_arr = mic_arr[valid]
        if lead_arr is not None:
            lead_arr = lead_arr[valid]

        if len(ts_arr) < 15:
            return None

        # Arduino reboot detection: keep newest continuous segment
        resets = np.where(np.diff(ts_arr) < -2000.0)[0]
        if len(resets) > 0:
            cut = int(resets[-1]) + 1
            ts_arr, ecg = ts_arr[cut:], ecg[cut:]
            if mic_arr is not None:
                mic_arr = mic_arr[cut:]
            if lead_arr is not None:
                lead_arr = lead_arr[cut:]

        # Remove duplicate & small backward Serial jitter timestamps
        keep = np.zeros(len(ts_arr), dtype=bool)
        last = -np.inf
        for i, val in enumerate(ts_arr):
            if val > last:
                keep[i] = True
                last = val
        dup_removed = int(len(ts_arr) - np.sum(keep))
        ts_arr, ecg = ts_arr[keep], ecg[keep]
        if mic_arr is not None:
            mic_arr = mic_arr[keep]
        if lead_arr is not None:
            lead_arr = lead_arr[keep]

        if len(ts_arr) < 15:
            return None

        diffs = np.diff(ts_arr)
        diffs = diffs[(diffs > 0) & np.isfinite(diffs)]
        if len(diffs) >= 5:
            med = float(np.median(diffs))
            if 0.5 <= med <= 50.0:
                scale = 1e-3       # milliseconds
            elif 0.0005 <= med <= 0.05:
                scale = 1.0        # seconds
            elif 500.0 <= med <= 20000.0:
                scale = 1e-6       # microseconds
            else:
                scale = 1e-3
            t_sec = (ts_arr - ts_arr[0]) * scale
            dt_pos = np.diff(t_sec)
            dt_pos = dt_pos[(dt_pos >= 0.0005) & (dt_pos <= 0.05)]
            if len(dt_pos) >= 5:
                measured_fs = float(np.clip(1.0 / np.median(dt_pos), 50.0, 1000.0))
            else:
                t_sec = np.arange(len(ecg), dtype=float) / measured_fs
        else:
            t_sec = np.arange(len(ecg), dtype=float) / measured_fs
    else:
        valid = np.isfinite(ecg)
        if mic_arr is not None:
            valid &= np.isfinite(mic_arr)
        if lead_arr is not None:
            valid &= np.isfinite(lead_arr)
        ecg = ecg[valid]
        if mic_arr is not None:
            mic_arr = mic_arr[valid]
        if lead_arr is not None:
            lead_arr = lead_arr[valid]
        if len(ecg) < 15:
            return None
        t_sec = np.arange(len(ecg), dtype=float) / measured_fs

    duration = float(t_sec[-1] - t_sec[0])
    if duration < 0.4:
        return None

    t_uni = np.arange(0.0, duration, 1.0 / target_fs)
    if len(t_uni) < 20:
        return None

    ecg_u = np.interp(t_uni, t_sec, ecg)
    mic_u = np.interp(t_uni, t_sec, mic_arr) if mic_arr is not None else None
    if lead_arr is not None:
        idx = np.clip(np.searchsorted(t_sec, t_uni), 0, len(lead_arr) - 1)
        lead_u = lead_arr[idx]
    else:
        lead_u = None

    return {
        "t": t_uni,
        "ecg": ecg_u,
        "mic": mic_u,
        "leads": lead_u,
        "fs": float(target_fs),
        "measured_fs": round(measured_fs, 1),
        "dup_removed": dup_removed,
        "duration": round(duration, 2),
    }


def detect_adc_scale(vals):
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmin >= -5 and vmax <= 1028 and vmax > 20:
        return "adc10", 0.0, 1023.0
    if vmin >= -5 and vmax <= 4100 and vmax > 1028:
        return "adc12", 0.0, 4095.0
    return "mv", None, None


def compute_hum_ratio(ecg_raw, fs, mains_hz=50.0):
    if len(ecg_raw) < int(fs * 2) or fs <= mains_hz * 2 + 4:
        return 0.0
    sig = ecg_raw - float(np.mean(ecg_raw))
    win = np.hanning(len(sig))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    psd = np.abs(np.fft.rfft(sig * win)) ** 2
    hum_mask = (freqs >= mains_hz - 2.0) & (freqs <= mains_hz + 2.0)
    qrs_mask = (freqs >= 5.0) & (freqs <= 25.0)
    qrs_pow = float(np.sum(psd[qrs_mask]))
    if qrs_pow <= 1e-12:
        return 0.0
    return float(np.sum(psd[hum_mask]) / qrs_pow)


def filter_ecg(ecg_raw, fs, mains_hz=50.0):
    sig = np.asarray(ecg_raw, dtype=float) - float(np.mean(ecg_raw))
    if len(sig) < 40:
        return sig

    nyq = 0.5 * fs
    if 40.0 < mains_hz < nyq - 2.0:
        b_n, a_n = iirnotch(mains_hz / nyq, Q=25.0)
        if len(sig) > 3 * max(len(a_n), len(b_n)):
            sig = filtfilt(b_n, a_n, sig)

    low = 0.5 / nyq
    high = min(40.0, 0.45 * fs) / nyq
    if low < high:
        b_bp, a_bp = butter(3, [low, high], btype="band")
        if len(sig) > 3 * max(len(a_bp), len(b_bp)):
            sig = filtfilt(b_bp, a_bp, sig)

    return np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)


def detect_rpeaks_robust(cleaned, fs):
    if len(cleaned) < int(fs * 2):
        return np.array([], dtype=int), False, 0.0, "none"

    p1, p99 = np.percentile(cleaned, [1, 99])
    inverted = False
    work = cleaned.copy()
    if abs(p1) > 1.35 * max(abs(p99), 1e-6):
        work = -work
        inverted = True

    ref_amp = float(np.percentile(work, 98.5))
    noise_floor = float(np.median(np.abs(work - np.median(work))) * 1.4826)
    snr = ref_amp / max(noise_floor, 1e-6)

    if ref_amp <= 1e-6 or snr < 2.5:
        return np.array([], dtype=int), inverted, round(snr, 2), "none"

    # Try scipy robust peak detector (handles 50Hz residuals, motion spikes, T-wave spacing)
    height = max(0.45 * ref_amp, 3.2 * noise_floor)
    distance = max(1, int(0.30 * fs))  # >= 300 ms avoids T-wave double-counting (up to 200 BPM)
    peaks, _ = find_peaks(work, height=height, distance=distance, prominence=0.35 * ref_amp)
    detector = "scipy"

    if len(peaks) >= 4:
        p_heights = work[peaks]
        med_h = float(np.median(p_heights))
        peaks = peaks[p_heights <= 3.2 * max(med_h, 1e-6)]

    # Optional cross-check/fallback with neurokit2 if scipy finds too few beats
    if len(peaks) < 4 and HAS_NK:
        try:
            _, info = nk.ecg_peaks(work, sampling_rate=int(round(fs)))
            nk_peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
            nk_peaks = nk_peaks[(nk_peaks >= 0) & (nk_peaks < len(work))]
            if len(nk_peaks) >= 4:
                # Reject tiny phantom peaks below 25% of reference amplitude
                nk_peaks = nk_peaks[work[nk_peaks] >= 0.25 * ref_amp]
                if len(nk_peaks) >= 4:
                    peaks = nk_peaks
                    detector = "neurokit2"
        except Exception:
            pass

    return peaks.astype(int), inverted, round(snr, 2), detector


def extract_features_from_peaks(rpeaks, fs, snr):
    if len(rpeaks) < 4:
        return None, 1.0, "Too few heartbeats detected (< 4)"

    rr_all = np.diff(rpeaks) / fs * 1000.0
    # Strict physiological RR limits: 250 ms (240 BPM) to 2200 ms (27 BPM)
    phys_ok = (rr_all >= 250.0) & (rr_all <= 2200.0)
    rr_valid = rr_all[phys_ok]
    bad_phys_frac = 1.0 - (len(rr_valid) / len(rr_all))

    if len(rr_valid) < 3:
        return None, 1.0, "Detected beats outside physiological range (30–220 BPM)"

    # If SNR is weak and many intervals look erratic, treat as motion noise instead of AFib
    if snr < 3.5 or (bad_phys_frac > 0.25 and snr < 6.0):
        return None, round(bad_phys_frac, 3), f"Low signal quality (SNR {snr:.1f}) — hold still and check pad contact"

    # Reject rare single twitch glitch (<20% of beats) while preserving genuine irregular AFib
    med_rr = float(np.median(rr_valid))
    mild_mask = (rr_valid >= 0.40 * med_rr) & (rr_valid <= 2.30 * med_rr)
    glitch_frac = 1.0 - (np.sum(mild_mask) / len(rr_valid))
    if 0.0 < glitch_frac <= 0.18 and np.sum(mild_mask) >= 3 and snr < 12.0:
        rr_use = rr_valid[mild_mask]
    else:
        rr_use = rr_valid

    mean_rr = float(np.mean(rr_use))
    std_rr = float(np.std(rr_use))
    rmssd = float(np.sqrt(np.mean(np.diff(rr_use) ** 2))) if len(rr_use) >= 2 else 0.0
    bpm = 60000.0 / mean_rr
    cv_rr = std_rr / mean_rr

    if bpm < 30.0 or bpm > 220.0:
        return None, 1.0, f"Unrealistic heart rate ({bpm:.0f} BPM) — check electrode contact"

    feats = {
        "bpm": round(bpm, 2),
        "mean_rr": round(mean_rr, 2),
        "std_rr": round(std_rr, 2),
        "rmssd": round(rmssd, 2),
        "cv_rr": round(cv_rr, 4),
    }
    return feats, round(float(bad_phys_frac), 3), "ok"


def analyze_mic_bandpass(mic_raw, fs, use_mic=True):
    if not use_mic or mic_raw is None or len(mic_raw) < int(fs * 1.5):
        return None
    sig = np.asarray(mic_raw, dtype=float)
    sig = sig[np.isfinite(sig)]
    if len(sig) < int(fs * 1.5):
        return None

    sig_c = sig - float(np.mean(sig))
    nyq = 0.5 * fs
    low = 20.0 / nyq
    high = min(100.0, 0.42 * fs) / nyq
    if low >= high or len(sig_c) < 40:
        return None

    b, a = butter(3, [low, high], btype="band")
    filt = filtfilt(b, a, sig_c)

    rms = float(np.sqrt(np.mean(filt ** 2)))
    peak = float(np.max(np.abs(filt)))
    crest = peak / rms if rms > 1e-6 else 0.0

    # Scale thresholds gracefully for 10-bit (0-1023) vs 12-bit (0-4095)
    adc_scale = 4.0 if float(np.max(np.abs(sig))) > 1100.0 else 1.0
    env_peaks, _ = find_peaks(np.abs(filt), height=75.0 * adc_scale, distance=int(0.25 * fs))
    dur_s = len(sig) / fs
    big_bursts_10s = len(env_peaks) * (10.0 / max(dur_s, 1.0))

    room_loud = rms > (65.0 * adc_scale)
    erratic_spikes = False
    if len(env_peaks) >= 4:
        p_h = np.abs(filt)[env_peaks]
        h_cv = float(np.std(p_h) / max(np.mean(p_h), 1e-6))
        dt_p = np.diff(env_peaks) / fs
        t_cv = float(np.std(dt_p) / max(np.mean(dt_p), 1e-6))
        if big_bursts_10s >= 4.0 and (h_cv > 0.35 or t_cv > 0.45):
            erratic_spikes = True

    if room_loud:
        status = "High Ambient Noise (Move to Quieter Area)"
        abnormal = False
        noisy = True
    elif erratic_spikes:
        status = "Irregular High-Amplitude Spikes"
        abnormal = True
        noisy = False
    else:
        status = "Steady Baseline"
        abnormal = False
        noisy = False

    return {
        "rms": safe_float(rms, 1),
        "peak": safe_float(peak, 1),
        "crest_factor": safe_float(crest, 2),
        "big_bursts_10s": safe_float(big_bursts_10s, 1),
        "status": status,
        "abnormal": abnormal,
        "noisy": noisy,
        "filtered": filt,
    }


def compute_triage(ai_abnormal, ai_ran, mic_res, symptoms):
    symptoms = symptoms or {}
    red_flags = symptoms.get("red_flags") or []
    mild = symptoms.get("mild") or []
    history = symptoms.get("history") or []
    has_red = len(red_flags) > 0
    has_mild = len(mild) > 0
    has_hist = len(history) > 0
    mic_abn = bool(mic_res and mic_res.get("abnormal"))
    mic_noisy = bool(mic_res and mic_res.get("noisy"))

    mic_note = ""
    if mic_abn:
        mic_note = " Acoustic channel flagged irregular spikes—verify with a stethoscope."
    elif mic_noisy:
        mic_note = " Ambient room noise was high on the mic channel; repeat in a quiet room."

    if has_red:
        return {
            "title": "HIGH RISK — URGENT ESCALATION",
            "level": "red",
            "headline": (
                "Urgent Medical Officer referral recommended based on reported cardiac red-flag symptoms"
                + (" and irregular ECG screening." if (ai_ran and ai_abnormal) else " (single-lead ECG cannot rule out heart attack / NSTEMI).")
                + mic_note
            ),
            "tests": [
                "12-Lead ECG (to evaluate ischemia / ST-elevation)",
                "Doctor-ordered Troponin blood test",
                "Urgent clinical vitals & Medical Officer assessment",
            ],
            "note": "Screening prototype only—not a medical diagnosis.",
        }

    if not ai_ran:
        return {
            "title": "NO AI VERDICT — CHECK SENSOR SIGNAL",
            "level": "amber",
            "headline": "Fix the signal issue above and record again before relying on rhythm screening." + mic_note,
            "tests": [],
            "note": "Always seek medical care if chest discomfort or breathing symptoms occur.",
        }

    if ai_abnormal and (has_mild or has_hist):
        return {
            "title": "HIGH RISK — DOCTOR REFERRAL",
            "level": "red",
            "headline": (
                "Irregular single-lead rhythm combined with symptoms or cardiac risk history warrants prompt medical evaluation."
                + mic_note
            ),
            "tests": [
                "12-Lead ECG",
                "Doctor-ordered Troponin blood test (if clinically indicated)",
                "Medical Officer / Cardiologist review",
            ],
            "note": "Screening prototype only—not a medical diagnosis.",
        }

    if ai_abnormal:
        return {
            "title": "MODERATE RISK — REVIEW NEEDED",
            "level": "amber",
            "headline": (
                "Irregular rhythm pattern detected without cardiac red flags. "
                "Repeat a calm 10–30 second recording at rest and schedule ANM / CHO / Doctor review."
                + mic_note
            ),
            "tests": ["Repeat resting single-lead recording", "12-Lead ECG during doctor visit"],
            "note": "Screening prototype only—not a medical diagnosis.",
        }

    if (has_mild and has_hist) or mic_abn:
        return {
            "title": "MODERATE RISK — CLINICAL CHECK",
            "level": "amber",
            "headline": (
                "Regular ECG rhythm, but risk history with mild symptoms or acoustic spikes warrants routine Medical Officer review."
                + mic_note
            ),
            "tests": ["Doctor evaluation / auscultation with stethoscope"],
            "note": "Screening prototype only—not a medical diagnosis.",
        }

    if has_mild:
        return {
            "title": "LOW–MODERATE (LIKELY NON-CARDIAC)",
            "level": "soft",
            "headline": (
                "Regular rhythm with mild/non-specific discomfort is commonly non-cardiac (e.g., acidity, muscle strain, or stress). "
                "No automatic Troponin alarm triggered—see a doctor if symptoms persist or worsen."
                + mic_note
            ),
            "tests": [],
            "note": "Screening prototype only—not a medical diagnosis.",
        }

    return {
        "title": "LOW RISK — REGULAR RHYTHM",
        "level": "green",
        "headline": "ECG rhythm appears regular on single lead with no reported cardiac symptoms." + mic_note,
        "tests": [],
        "note": "Screening prototype only—not a medical diagnosis.",
    }


def predict_window(feats):
    bundle = load_prana_model()
    if bundle is None:
        return None, None, _model_error
    model = bundle["model"]
    cols = bundle["features"]
    X = pd.DataFrame([feats])[cols]
    pred = int(model.predict(X)[0])
    conf = 100.0
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        conf = float(proba[pred]) * 100.0
    return pred == 1, round(conf, 1), None


def run_analysis(payload):
    symptoms = payload.get("symptoms") or {}
    mains_hz = float(payload.get("mains_hz", 50.0))
    if mains_hz not in (50.0, 60.0):
        mains_hz = 50.0
    fallback_fs = float(payload.get("fallback_fs", 250.0))
    use_mic = bool(payload.get("use_mic", True))
    mode = payload.get("mode", "live")

    res = sanitize_and_resample(
        payload.get("timestamps"),
        payload.get("ecg"),
        payload.get("mic"),
        payload.get("leads"),
        fallback_fs=fallback_fs,
        target_fs=250.0,
    )
    if res is None:
        triage = compute_triage(False, False, None, symptoms)
        return {
            "status": "warming_up" if mode == "live" else "blocked",
            "sqi": "WARMING_UP" if mode == "live" else "POOR",
            "block_reason": "Waiting for valid sensor packets (at least 0.5 s needed).",
            "sqi_notes": [],
            "metrics": {},
            "ai": {"ran": False, "abnormal": False, "label": "--", "confidence": None, "windows_flagged": 0, "windows_total": 0},
            "mic": None,
            "triage": triage,
            "filtered_window": None,
        }

    fs = res["fs"]
    ecg_raw = res["ecg"]
    mic_raw = res["mic"]
    leads = res["leads"]
    dur = res["duration"]
    notes = []

    if res["dup_removed"] > 0:
        notes.append(f"Removed {res['dup_removed']} duplicate/backward timestamp rows")
    if abs(res["measured_fs"] - 250.0) > 15.0:
        notes.append(f"Actual rate {res['measured_fs']:.0f} Hz (resampled to 250 Hz)")
    if res["measured_fs"] < 100.0:
        notes.append(f"Low sample rate ({res['measured_fs']:.0f} Hz) — check Arduino loop timing")

    scale_name, adc_lo, adc_hi = detect_adc_scale(ecg_raw)
    leads_off_pct = float(np.mean(leads > 0)) * 100.0 if leads is not None and len(leads) > 0 else 0.0
    railed_pct = 0.0
    if adc_lo is not None:
        pad = 2.0 if scale_name == "adc10" else 8.0
        railed_pct = float(np.mean((ecg_raw <= adc_lo + pad) | (ecg_raw >= adc_hi - pad))) * 100.0

    # Filter signal for preview even if warming up or noisy
    filt_full = filter_ecg(ecg_raw, fs, mains_hz=mains_hz)
    hum_ratio = compute_hum_ratio(ecg_raw, fs, mains_hz=mains_hz)
    if hum_ratio > 1.5:
        notes.append(f"High {int(mains_hz)} Hz powerline hum (ratio {hum_ratio:.1f}) — unplug laptop charger!")

    # Mic analysis (filtered 20-100 Hz)
    mic_res = analyze_mic_bandpass(mic_raw, fs, use_mic=use_mic)
    mic_out = None
    mic_filt_plot = None
    if mic_res is not None:
        mic_filt_plot = mic_res.pop("filtered")
        mic_out = mic_res

    def build_plot(t_arr, y_arr, rpeaks_idx, m_arr=None):
        tx, ty = downsample_xy(t_arr, y_arr, max_pts=750)
        rp_t = [safe_float(t_arr[i], 3) for i in rpeaks_idx if 0 <= i < len(t_arr)]
        out = {
            "t": arr_to_clean_list(tx, 3),
            "ecg": arr_to_clean_list(ty, 2),
            "rpeaks_t": rp_t,
            "mic_t": [],
            "mic_y": [],
        }
        if m_arr is not None and len(m_arr) == len(t_arr):
            mtx, mty = downsample_xy(t_arr, m_arr, max_pts=600)
            out["mic_t"] = arr_to_clean_list(mtx, 3)
            out["mic_y"] = arr_to_clean_list(mty, 1)
        return out

    base_metrics = {
        "bpm": None,
        "mean_rr": None,
        "std_rr": None,
        "rmssd": None,
        "cv_rr": None,
        "snr": None,
        "hum50_ratio": safe_float(hum_ratio, 2),
        "railed_pct": safe_float(railed_pct, 1),
        "leads_off_pct": safe_float(leads_off_pct, 1),
        "measured_fs": safe_float(res["measured_fs"], 1),
        "dup_removed": int(res["dup_removed"]),
        "duration_s": safe_float(dur, 1),
        "artifact_frac": None,
        "adc_scale": scale_name,
    }

    # --- GATE 1: Disconnected Electrodes ---
    if leads_off_pct > 30.0:
        return {
            "status": "blocked",
            "sqi": "LEADS_OFF",
            "block_reason": f"Electrodes disconnected (leadsOff = {leads_off_pct:.1f}%). Press RA, LA, RL gel pads firmly onto clean skin and verify LO+/LO- wiring.",
            "sqi_notes": notes,
            "metrics": base_metrics,
            "ai": {"ran": False, "abnormal": False, "label": "Blocked", "confidence": None, "windows_flagged": 0, "windows_total": 0},
            "mic": mic_out,
            "triage": compute_triage(False, False, mic_out, symptoms),
            "filtered_window": build_plot(res["t"], ecg_raw - np.mean(ecg_raw), [], mic_filt_plot),
        }

    # --- GATE 2: Severe Rail Saturation ---
    if railed_pct > 25.0:
        return {
            "status": "blocked",
            "sqi": "RAILED",
            "block_reason": f"ECG sensor hitting ADC limit ({railed_pct:.1f}% clipped). Check loose wire, power (3.3 V), or skin contact.",
            "sqi_notes": notes,
            "metrics": base_metrics,
            "ai": {"ran": False, "abnormal": False, "label": "Blocked", "confidence": None, "windows_flagged": 0, "windows_total": 0},
            "mic": mic_out,
            "triage": compute_triage(False, False, mic_out, symptoms),
            "filtered_window": build_plot(res["t"], ecg_raw - np.mean(ecg_raw), [], mic_filt_plot),
        }
    elif railed_pct > 5.0:
        notes.append(f"Minor clipping ({railed_pct:.1f}% railed) — avoid moving wires")

    # --- GATE 3: Flatline / Offset Baseline Noise ---
    mean_abs = float(np.abs(np.mean(ecg_raw)))
    std_raw = float(np.std(ecg_raw))
    p_lo, p_hi = np.percentile(ecg_raw, [1, 99])
    if std_raw < 1e-6 or (mean_abs > 50.0 and std_raw < 3.0 and (p_hi - p_lo) < 15.0):
        return {
            "status": "blocked",
            "sqi": "FLATLINE",
            "block_reason": f"Flat / weak ECG baseline (mean {np.mean(ecg_raw):.1f}, std {std_raw:.2f}, range {np.min(ecg_raw):.0f}–{np.max(ecg_raw):.0f}). Check electrodes, power, and OUTPUT pin.",
            "sqi_notes": notes,
            "metrics": base_metrics,
            "ai": {"ran": False, "abnormal": False, "label": "Blocked", "confidence": None, "windows_flagged": 0, "windows_total": 0},
            "mic": mic_out,
            "triage": compute_triage(False, False, mic_out, symptoms),
            "filtered_window": build_plot(res["t"], ecg_raw - np.mean(ecg_raw), [], mic_filt_plot),
        }

    # --- GATE 4: Minimum Window Duration ---
    if dur < 4.0:
        return {
            "status": "warming_up",
            "sqi": "WARMING_UP",
            "block_reason": f"Collecting signal ({dur:.1f} / 4.0 s minimum; 10 s for full stability)...",
            "sqi_notes": notes,
            "metrics": base_metrics,
            "ai": {"ran": False, "abnormal": False, "label": "Warming up", "confidence": None, "windows_flagged": 0, "windows_total": 0},
            "mic": mic_out,
            "triage": compute_triage(False, False, mic_out, symptoms),
            "filtered_window": build_plot(res["t"], filt_full, [], mic_filt_plot),
        }

    # --- WINDOW SELECTION (10 s matching MIT-BIH training) ---
    win_len = int(10 * fs)
    if mode == "full" and len(ecg_raw) >= int(12 * fs):
        step = int(5 * fs)
        starts = list(range(0, len(ecg_raw) - win_len + 1, step))
        if not starts:
            starts = [0]
        win_results = []
        last_model_err = None
        last_plot_data = None
        for st_i in starts:
            en_i = st_i + win_len
            seg_filt = filt_full[st_i:en_i]
            rp, inv, snr, det = detect_rpeaks_robust(seg_filt, fs)
            feats, art, msg = extract_features_from_peaks(rp, fs, snr)
            seg_disp = -seg_filt if inv else seg_filt
            if feats is not None:
                abn, conf, merr = predict_window(feats)
                if merr is None:
                    win_results.append((feats, abn, conf, snr, art, inv, det, st_i, en_i, rp, seg_disp))
                else:
                    last_model_err = merr
            last_plot_data = (res["t"][st_i:en_i] - res["t"][st_i], seg_disp, rp, mic_filt_plot[st_i:en_i] if mic_filt_plot is not None else None)

        if not win_results:
            if last_model_err is not None:
                notes.append(last_model_err)
                return {
                    "status": "blocked",
                    "sqi": "POOR",
                    "block_reason": last_model_err,
                    "sqi_notes": notes,
                    "metrics": base_metrics,
                    "ai": {"ran": False, "abnormal": False, "label": "No Model", "confidence": None, "windows_flagged": 0, "windows_total": 0},
                    "mic": mic_out,
                    "triage": compute_triage(False, False, mic_out, symptoms),
                    "filtered_window": build_plot(*last_plot_data) if last_plot_data else None,
                }
            return {
                "status": "noisy",
                "sqi": "NOISY",
                "block_reason": "No clean 10 s heartbeat window found in recording. Hold still, check electrode pads, and unplug laptop charger.",
                "sqi_notes": notes,
                "metrics": base_metrics,
                "ai": {"ran": False, "abnormal": False, "label": "Noisy", "confidence": None, "windows_flagged": 0, "windows_total": len(starts)},
                "mic": mic_out,
                "triage": compute_triage(False, False, mic_out, symptoms),
                "filtered_window": build_plot(*last_plot_data) if last_plot_data else None,
            }

        n_flagged = sum(1 for w in win_results if w[1])
        n_total = len(win_results)
        ai_abnormal = n_flagged > (n_total / 2.0)
        med_bpm = float(np.median([w[0]["bpm"] for w in win_results]))
        med_rr = float(np.median([w[0]["mean_rr"] for w in win_results]))
        med_std = float(np.median([w[0]["std_rr"] for w in win_results]))
        med_rmssd = float(np.median([w[0]["rmssd"] for w in win_results]))
        med_cv = float(np.median([w[0]["cv_rr"] for w in win_results]))
        med_conf = float(np.median([w[2] for w in win_results]))
        med_snr = float(np.median([w[3] for w in win_results]))
        med_art = float(np.median([w[4] for w in win_results]))
        rep = win_results[-1]
        if rep[5]:
            notes.append("Polarity auto-inverted (check RA/LA electrode swap)")

        sqi = "GOOD" if (med_snr >= 6.0 and hum_ratio <= 1.5 and railed_pct <= 5.0) else "FAIR"
        base_metrics.update({
            "bpm": safe_float(med_bpm, 1),
            "mean_rr": safe_float(med_rr, 1),
            "std_rr": safe_float(med_std, 1),
            "rmssd": safe_float(med_rmssd, 1),
            "cv_rr": safe_float(med_cv, 4),
            "snr": safe_float(med_snr, 1),
            "artifact_frac": safe_float(med_art, 2),
        })
        t_seg = res["t"][rep[7]:rep[8]] - res["t"][rep[7]]
        m_seg = mic_filt_plot[rep[7]:rep[8]] if mic_filt_plot is not None else None
        return {
            "status": "ok",
            "sqi": sqi,
            "block_reason": None,
            "sqi_notes": notes,
            "metrics": base_metrics,
            "ai": {
                "ran": True,
                "abnormal": bool(ai_abnormal),
                "label": "Arrhythmia Risk" if ai_abnormal else "Regular Rhythm",
                "confidence": safe_float(med_conf, 1),
                "windows_flagged": int(n_flagged),
                "windows_total": int(n_total),
                "detector": rep[6],
            },
            "mic": mic_out,
            "triage": compute_triage(ai_abnormal, True, mic_out, symptoms),
            "filtered_window": build_plot(t_seg, rep[10], rep[9], m_seg),
        }

    # --- SINGLE LATEST WINDOW (Live Mode or CSV < 12 s) ---
    if len(filt_full) > win_len:
        st_i = len(filt_full) - win_len
    else:
        st_i = 0
    seg_filt = filt_full[st_i:]
    t_seg = res["t"][st_i:] - res["t"][st_i]
    m_seg = mic_filt_plot[st_i:] if mic_filt_plot is not None else None

    rp, inv, snr, det = detect_rpeaks_robust(seg_filt, fs)
    seg_disp = -seg_filt if inv else seg_filt
    if inv:
        notes.append("Polarity auto-inverted (check RA/LA electrode swap)")

    feats, art, msg = extract_features_from_peaks(rp, fs, snr)
    base_metrics["snr"] = safe_float(snr, 1)
    base_metrics["artifact_frac"] = safe_float(art, 2)

    if feats is None:
        return {
            "status": "noisy",
            "sqi": "NOISY",
            "block_reason": f"{msg}. Hold still and verify pad contact.",
            "sqi_notes": notes,
            "metrics": base_metrics,
            "ai": {"ran": False, "abnormal": False, "label": "Noisy", "confidence": None, "windows_flagged": 0, "windows_total": 1},
            "mic": mic_out,
            "triage": compute_triage(False, False, mic_out, symptoms),
            "filtered_window": build_plot(t_seg, seg_disp, rp, m_seg),
        }

    ai_abn, conf, merr = predict_window(feats)
    if merr is not None:
        notes.append(merr)
        return {
            "status": "blocked",
            "sqi": "POOR",
            "block_reason": merr,
            "sqi_notes": notes,
            "metrics": {**base_metrics, **feats},
            "ai": {"ran": False, "abnormal": False, "label": "No Model", "confidence": None, "windows_flagged": 0, "windows_total": 0},
            "mic": mic_out,
            "triage": compute_triage(False, False, mic_out, symptoms),
            "filtered_window": build_plot(t_seg, seg_disp, rp, m_seg),
        }

    if dur < 8.5:
        notes.append(f"Preliminary window ({dur:.1f} s / 10 s)")
    sqi = "GOOD" if (snr >= 6.0 and hum_ratio <= 1.5 and railed_pct <= 5.0 and art <= 0.10) else "FAIR"

    base_metrics.update(feats)
    return {
        "status": "ok",
        "sqi": sqi,
        "block_reason": None,
        "sqi_notes": notes,
        "metrics": base_metrics,
        "ai": {
            "ran": True,
            "abnormal": bool(ai_abn),
            "label": "Arrhythmia Risk" if ai_abn else "Regular Rhythm",
            "confidence": safe_float(conf, 1),
            "windows_flagged": 1 if ai_abn else 0,
            "windows_total": 1,
            "detector": det,
        },
        "mic": mic_out,
        "triage": compute_triage(ai_abn, True, mic_out, symptoms),
        "filtered_window": build_plot(t_seg, seg_disp, rp, m_seg),
    }


# -------------------- API ENDPOINTS --------------------
@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return resp


@app.route("/api/health", methods=["GET"])
def api_health():
    bundle = load_prana_model()
    return json_ok({
        "ok": True,
        "model_loaded": bundle is not None,
        "model_error": _model_error,
        "features": bundle["features"] if bundle else DEFAULT_FEATURES,
        "neurokit_available": HAS_NK,
        "sklearn_version": SKLEARN_VER,
    })


@app.route("/api/analyze", methods=["POST", "OPTIONS"])
def api_analyze():
    if request.method == "OPTIONS":
        return ("", 204)
    try:
        payload = request.get_json(force=True, silent=False)
        if not isinstance(payload, dict):
            return json_ok({"error": "Invalid JSON body"}, 400)
        t0 = time.perf_counter()
        result = run_analysis(payload)
        result["server_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return json_ok(result)
    except Exception as exc:
        return json_ok({"error": f"Server analysis error: {exc}"}, 500)


@app.route("/api/ingest", methods=["POST", "OPTIONS"])
def api_ingest():
    global _bridge_seq
    if request.method == "OPTIONS":
        return ("", 204)
    try:
        payload = request.get_json(force=True, silent=False) or {}
        added = 0
        now = time.time()
        with _bridge_lock:
            for ln in payload.get("lines", []):
                if not isinstance(ln, str):
                    continue
                s = ln.strip()
                if not s:
                    continue
                if s == "!":
                    _bridge_seq += 1
                    _bridge_buf.append([_bridge_seq, None, None, None, 1])
                    added += 1
                    continue
                parts = [p.strip() for p in s.split(",")]
                try:
                    vals = [float(p) for p in parts if p != ""]
                except ValueError:
                    continue
                if not vals or not all(math.isfinite(v) for v in vals):
                    continue
                ts = ecg = mic = None
                lo = 0
                if len(vals) >= 4:
                    ts, ecg, mic, lo = vals[0], vals[1], vals[2], 1 if vals[3] > 0 else 0
                elif len(vals) == 3:
                    ts, ecg, mic = vals[0], vals[1], vals[2]
                elif len(vals) == 2:
                    ts, ecg = vals[0], vals[1]
                else:
                    ecg = vals[0]
                _bridge_seq += 1
                _bridge_buf.append([_bridge_seq, ts, ecg, mic, lo])
                _bridge_times.append(now)
                added += 1
            for row in payload.get("rows", []):
                if not isinstance(row, (list, tuple)) or len(row) < 1:
                    continue
                _bridge_seq += 1
                ts = row[0] if len(row) >= 4 else None
                ecg = row[1] if len(row) >= 4 else row[0]
                mic = row[2] if len(row) >= 4 else (row[1] if len(row) >= 2 else None)
                lo = int(row[3]) if len(row) >= 4 and row[3] is not None else 0
                _bridge_buf.append([_bridge_seq, ts, ecg, mic, lo])
                _bridge_times.append(now)
                added += 1
        return json_ok({"ok": True, "added": added, "seq": _bridge_seq})
    except Exception as exc:
        return json_ok({"error": str(exc)}, 400)


@app.route("/api/bridge_pull", methods=["GET"])
def api_bridge_pull():
    since = int(request.args.get("since", "0"))
    now = time.time()
    with _bridge_lock:
        rows = [r for r in _bridge_buf if r[0] > since]
        recent = [t for t in _bridge_times if (now - t) <= 2.0]
        rate = len(recent) / 2.0 if recent else 0.0
        seq = _bridge_seq
    return json_ok({"seq": seq, "rows": rows[-1500:], "rate_hz": round(rate, 1)})


@app.route("/api/bridge_clear", methods=["POST", "OPTIONS"])
def api_bridge_clear():
    global _bridge_seq
    if request.method == "OPTIONS":
        return ("", 204)
    with _bridge_lock:
        _bridge_buf.clear()
        _bridge_times.clear()
        _bridge_seq = 0
    return json_ok({"ok": True})


@app.route("/api/bridge_script", methods=["GET"])
def api_bridge_script():
    proto = request.headers.get("X-Forwarded-Proto", "https")
    host = request.headers.get("X-Forwarded-Host", request.host)
    server_url = f"{proto}://{host}".rstrip("/")
    ps1 = f"""param(
  [string]$PortName = "COM3",
  [int]$BaudRate = 115200,
  [string]$ServerUrl = "{server_url}"
)
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Write-Host "PRANA USB Bridge: $PortName @ $BaudRate -> $ServerUrl" -ForegroundColor Cyan
Write-Host "Close Arduino IDE Serial Monitor before running! Press Ctrl+C to stop." -ForegroundColor Yellow
$port = New-Object System.IO.Ports.SerialPort $PortName, $BaudRate, None, 8, One
$port.ReadTimeout = 500
$port.NewLine = "`n"
$batch = New-Object System.Collections.Generic.List[string]
$sw = [System.Diagnostics.Stopwatch]::StartNew()
try {{
  $port.Open()
  Start-Sleep -Seconds 2
  Write-Host "Connected! Streaming live data..." -ForegroundColor Green
  while ($true) {{
    try {{
      $line = $port.ReadLine().Trim()
      if ($line.Length -gt 0) {{ $batch.Add($line) }}
    }} catch [System.TimeoutException] {{}}
    if ($batch.Count -ge 60 -or ($batch.Count -gt 0 -and $sw.ElapsedMilliseconds -ge 350)) {{
      $body = @{{ lines = $batch.ToArray() }} | ConvertTo-Json -Compress
      try {{
        Invoke-RestMethod -Method Post -Uri "$ServerUrl/api/ingest" -ContentType "application/json" -Body $body -TimeoutSec 5 | Out-Null
        Write-Host "." -NoNewline
      }} catch {{
        Write-Host "!" -NoNewline -ForegroundColor Red
      }}
      $batch.Clear()
      $sw.Restart()
    }}
  }}
}} finally {{
  if ($port.IsOpen) {{ $port.Close() }}
  Write-Host "`nPort closed safely." -ForegroundColor Yellow
}}
"""
    return Response(
        ps1,
        mimetype="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="prana_usb_bridge.ps1"'},
    )


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Project PRANA — Cardiac Triage</title>
<style>
  :root {
    --bg: #0b0f14; --panel: #131a23; --border: #233041; --text: #e6edf5; --muted: #93a4b8;
    --ecg: #38e58d; --mic: #4dabf7; --red: #ff5b5b; --amber: #ffb020; --soft: #f59f00; --green: #2ed573;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; overflow-x: hidden; }
  body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 14px 18px 28px; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding-bottom: 12px; border-bottom: 1px solid var(--border); }
  header h1 { margin: 0; font-size: 1.3rem; letter-spacing: 0.2px; }
  header .sub { color: var(--muted); font-size: 0.82rem; margin-top: 2px; }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .pill { font-size: 0.78rem; padding: 4px 10px; border-radius: 999px; background: #1a2432; border: 1px solid var(--border); color: var(--muted); white-space: nowrap; }
  .pill.good { color: #092114; background: var(--green); border-color: var(--green); font-weight: 600; }
  .pill.fair { color: #241903; background: var(--amber); border-color: var(--amber); font-weight: 600; }
  .pill.bad  { color: #fff; background: #c92a2a; border-color: #ff6b6b; font-weight: 600; }
  .grid-top { display: grid; grid-template-columns: 1.55fr 1fr; gap: 14px; margin-top: 14px; }
  @media (max-width: 960px) { .grid-top { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; min-width: 0; }
  .card h2 { margin: 0 0 8px; font-size: 0.92rem; color: #c7d4e5; display: flex; flex-wrap: wrap; gap: 6px; justify-content: space-between; align-items: center; }
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  button, select, input[type="number"], input[type="text"] {
    background: #1b2533; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 0.84rem;
  }
  button { cursor: pointer; transition: border-color 0.15s, opacity 0.15s; }
  button:hover:not(:disabled) { border-color: #4dabf7; }
  button:disabled { opacity: 0.55; cursor: wait; }
  button.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; font-weight: 600; }
  button.primary { background: #0f766e; border-color: #2dd4bf; color: #fff; font-weight: 600; }
  button.danger { background: #991b1b; border-color: #f87171; color: #fff; font-weight: 600; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; }
  .muted { color: var(--muted); font-size: 0.78rem; }
  .note-box { background: #1a2432; border-left: 3px solid var(--amber); padding: 7px 10px; border-radius: 4px; font-size: 0.8rem; color: #e2e8f0; margin-top: 6px; display: none; }
  .note-box.show { display: block; }
  .note-box.err { border-left-color: var(--red); background: #2d1619; }
  .triage { border-radius: 10px; padding: 12px 15px; margin-top: 14px; border: 1px solid var(--border); background: #151e29; }
  .triage.red { background: #361316; border-color: #ff5b5b; }
  .triage.amber { background: #33240d; border-color: #ffb020; }
  .triage.soft { background: #2d250f; border-color: #eab308; }
  .triage.green { background: #0f2c1f; border-color: #2ed573; }
  .triage h3 { margin: 0 0 5px; font-size: 1.05rem; }
  .triage ul { margin: 6px 0 4px 18px; padding: 0; font-size: 0.86rem; }
  .metrics { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-top: 12px; }
  @media (max-width: 960px) { .metrics { grid-template-columns: repeat(3, 1fr); } }
  .m { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; min-width: 0; }
  .m .lbl { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .m .val { font-size: 1.24rem; font-weight: 700; margin-top: 3px; word-break: break-word; }
  .canvas-card { margin-top: 12px; }

  /* Hard-locked fixed-height containers: canvases can NEVER grow downward */
  .plot-box {
    position: relative;
    width: 100%;
    overflow: hidden;
    border-radius: 6px;
    background: #070b0f;
    border: 1px solid #1d2a38;
    contain: strict;
  }
  .plot-ecg-live { height: 200px; min-height: 200px; max-height: 200px; }
  .plot-mic-live { height: 110px; min-height: 110px; max-height: 110px; }
  .plot-snap     { height: 185px; min-height: 185px; max-height: 185px; }
  .plot-box canvas {
    position: absolute;
    inset: 0;
    display: block;
    width: 100%;
    height: 100%;
    border: 0;
  }

  .scrub-row { display: flex; align-items: center; gap: 10px; margin-top: 6px; }
  .scrub-row input[type="range"] { flex: 1; accent-color: #2dd4bf; padding: 0; height: 6px; cursor: pointer; }
  .sym-group { margin-bottom: 8px; }
  .sym-group .gt { font-size: 0.77rem; font-weight: 700; color: #b8c7da; margin-bottom: 4px; text-transform: uppercase; }
  .chk { display: flex; gap: 6px; align-items: flex-start; font-size: 0.82rem; margin: 3px 0; cursor: pointer; }
  .chk input { margin-top: 2px; }
  .hidden { display: none !important; }
  .small-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; }
  @media (max-width: 960px) { .small-grid { grid-template-columns: 1fr; } }
  .spinner {
    display: inline-block; width: 12px; height: 12px; border: 2px solid rgba(255,255,255,0.25);
    border-top-color: #fff; border-radius: 50%; animation: spin 0.7s linear infinite; vertical-align: middle; margin-right: 5px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Project PRANA — Cardiac Triage</h1>
      <div class="sub">CSV + Live USB (Web Serial) + Laptop Bridge · 50 Hz Notch · AI Rhythm Screening + Symptom Triage (Prototype — not a diagnostic device)</div>
    </div>
    <div class="pills">
      <span class="pill" id="modelPill">Model: Checking...</span>
      <span class="pill" id="connPill">Disconnected</span>
      <span class="pill" id="sqiPill">SQI: Idle</span>
      <span class="pill" id="hzPill">Rate: -- Hz</span>
    </div>
  </header>

  <div class="grid-top">
    <div class="card">
      <h2>
        <span>1. Sensor Data Input</span>
        <span class="muted" id="fmtInfo">Format: waiting...</span>
      </h2>
      <div class="tabs">
        <button id="tabCsv" class="active" onclick="switchMode('csv')">Upload CSV</button>
        <button id="tabSim" onclick="switchMode('sim')">Demo / Stress Test</button>
        <button id="tabUsb" onclick="switchMode('usb')">Live USB (Arduino)</button>
        <button id="tabBridge" onclick="switchMode('bridge')">Laptop Bridge (Backup)</button>
      </div>

      <!-- CSV MODE -->
      <div id="paneCsv">
        <div class="row">
          <input type="file" id="csvFile" accept=".csv,.txt" onchange="handleCSVFile(this)" />
          <label class="muted">Hz:</label>
          <input type="number" id="csvFs" value="250" min="50" max="1000" style="width:74px" />
          <label class="muted">Speed:</label>
          <select id="csvSpeed">
            <option value="1">1×</option>
            <option value="2" selected>2×</option>
            <option value="5">5×</option>
            <option value="10">10×</option>
          </select>
        </div>
        <div class="row hidden" id="csvMapRow">
          <label class="muted">ECG:</label><select id="csvEcgCol"></select>
          <label class="muted">Mic:</label><select id="csvMicCol"></select>
          <label class="muted">LeadsOff:</label><select id="csvLeadCol"></select>
          <label class="muted">Time:</label><select id="csvTsCol"></select>
        </div>
        <div class="row">
          <button id="btnCsvPlay" class="primary" onclick="startCsvPlayback()">▶ Play Smoothly</button>
          <button id="btnCsvPause" class="hidden" onclick="toggleCsvPause()">⏸ Pause</button>
          <button onclick="stopPlayback()">■ Stop</button>
          <button id="btnCsvFull" onclick="analyzeFullCsv()">⚡ Analyze Full CSV Now</button>
        </div>
        <div class="scrub-row hidden" id="csvScrubRow">
          <span class="muted" id="csvPosLabel" style="min-width:80px;">0.0 / 0.0 s</span>
          <input type="range" id="csvScrubber" min="0" max="100" value="0" oninput="scrubCsv(this.value)" />
        </div>
        <div class="muted" id="csvInfo" style="margin-top:4px;">Upload headered or headerless Arduino CSV (e.g. <code>timestamp,ecgValue,micValue,leadsOff</code>).</div>
      </div>

      <!-- SIMULATOR / STRESS TEST -->
      <div id="paneSim" class="hidden">
        <div class="row">
          <select id="simType">
            <option value="normal">Normal Sinus (~74 BPM)</option>
            <option value="afib">Irregular Arrhythmia (AFib-like)</option>
            <option value="hum50">Normal + Heavy 50 Hz Mains Hum</option>
            <option value="inverted">Normal + Inverted Leads (RA/LA Swapped)</option>
            <option value="leadoff">Disconnected Electrodes (leadsOff=1)</option>
            <option value="twitch">Normal + Arm-Twitch Motion Spike</option>
          </select>
          <button id="btnSimStart" class="primary" onclick="startSim()">Start Live Sim</button>
          <button onclick="stopSim()">Stop</button>
          <button onclick="saveRecordedCSV()">Save CSV</button>
        </div>
        <div class="muted">Test mode for verifying filters, quality gates, and triage without hardware attached.</div>
      </div>

      <!-- USB MODE -->
      <div id="paneUsb" class="hidden">
        <div class="row">
          <label class="muted">Baud:</label>
          <select id="baudRate">
            <option value="115200" selected>115200</option>
            <option value="9600">9600</option>
            <option value="57600">57600</option>
            <option value="230400">230400</option>
          </select>
          <label class="muted">Cols:</label>
          <select id="serialFmt">
            <option value="auto" selected>Auto</option>
            <option value="ts_ecg_mic_lo">ts,ecg,mic,lo</option>
            <option value="ts_ecg_mic">ts,ecg,mic</option>
            <option value="ts_ecg">ts,ecg</option>
            <option value="ecg_mic_lo">ecg,mic,lo</option>
            <option value="ecg_mic">ecg,mic</option>
            <option value="ecg">ecg only</option>
          </select>
          <button id="btnConnectUsb" class="primary" onclick="connectUSB()">Connect Arduino (USB)</button>
          <button id="btnDisconnectUsb" class="danger hidden" onclick="disconnectUSB()">Disconnect</button>
          <button onclick="saveRecordedCSV()">Save CSV</button>
          <button onclick="clearBuffers()">Clear</button>
        </div>
        <div class="muted">Works natively in Chrome / Edge over HTTPS once your hardware is wired. <b>Close Arduino IDE Serial Monitor first.</b></div>
        <div id="usbWarn" class="note-box"></div>
      </div>

      <!-- LAPTOP BRIDGE FALLBACK -->
      <div id="paneBridge" class="hidden">
        <div class="row">
          <a href="/api/bridge_script" download="prana_usb_bridge.ps1"><button class="primary">Download prana_usb_bridge.ps1</button></a>
          <button id="btnBridgeToggle" onclick="toggleBridge()">Start Listening</button>
          <button onclick="saveRecordedCSV()">Save CSV</button>
        </div>
        <div class="muted">Backup if Web Serial isn't available. Run in Windows PowerShell: <code>powershell -ExecutionPolicy Bypass -File .\prana_usb_bridge.ps1 -PortName COM3</code></div>
      </div>

      <div class="row" style="margin-top:8px; padding-top:8px; border-top:1px solid var(--border); margin-bottom:0;">
        <label class="chk" style="margin:0"><input type="checkbox" id="optUseMic" checked /> Include MAX4466 mic in triage</label>
        <label class="muted" style="margin-left:8px;">Mains Filter:</label>
        <select id="optMains">
          <option value="50" selected>50 Hz (India)</option>
          <option value="60">60 Hz (US)</option>
        </select>
        <span class="muted" style="margin-left:auto" id="recCount">Saved: 0 rows</span>
      </div>
      <div id="sqiAlert" class="note-box"></div>
    </div>

    <div class="card">
      <h2><span>2. Patient Symptoms &amp; Risk History</span><span class="muted">Live updates</span></h2>
      <div class="sym-group">
        <div class="gt" style="color:#ff8787;">Cardiac Red Flags (Urgent)</div>
        <label class="chk"><input type="checkbox" class="rf" value="Chest pressure" />Crushing / heavy chest pressure or tightness</label>
        <label class="chk"><input type="checkbox" class="rf" value="Radiating pain" />Pain spreading to left arm, jaw, or back</label>
        <label class="chk"><input type="checkbox" class="rf" value="Shortness of breath" />Sudden shortness of breath</label>
        <label class="chk"><input type="checkbox" class="rf" value="Cold sweats/nausea" />Cold sweats or nausea</label>
        <label class="chk"><input type="checkbox" class="rf" value="Fainting/dizziness" />Dizziness, fainting, or blacking out</label>
      </div>
      <div class="sym-group">
        <div class="gt" style="color:#ffd43b;">Mild / Non-Specific Symptoms</div>
        <label class="chk"><input type="checkbox" class="ms" value="Mild chest discomfort" />Mild/brief chest discomfort (sharp / after eating)</label>
        <label class="chk"><input type="checkbox" class="ms" value="Fluttering" />Occasional fluttering / fast heartbeat feeling</label>
        <label class="chk"><input type="checkbox" class="ms" value="Fatigue" />Mild fatigue or weakness</label>
      </div>
      <div class="sym-group" style="margin-bottom:0;">
        <div class="gt">Risk History</div>
        <label class="chk"><input type="checkbox" class="rh" value="Age > 50" />Age over 50</label>
        <label class="chk"><input type="checkbox" class="rh" value="Cardiac history/BP/diabetes" />Diabetes / high BP / prior heart issue</label>
      </div>
    </div>
  </div>

  <div class="triage" id="triageBox">
    <h3 id="triageTitle">WAITING FOR SENSOR SIGNAL</h3>
    <div id="triageHead" class="muted">Upload a CSV, run a demo test, or connect Arduino via USB. Checking a red-flag symptom updates urgency immediately.</div>
    <ul id="triageTests"></ul>
    <div class="muted" id="triageNote" style="margin-top:4px;"></div>
  </div>

  <div class="metrics">
    <div class="m"><div class="lbl">Heart Rate</div><div class="val" id="mBpm">-- BPM</div></div>
    <div class="m"><div class="lbl">RMSSD (HRV)</div><div class="val" id="mRmssd">-- ms</div></div>
    <div class="m"><div class="lbl">AI ECG Screen</div><div class="val" id="mAi" style="font-size:1.02rem;">Waiting...</div></div>
    <div class="m"><div class="lbl">Confidence</div><div class="val" id="mConf">--%</div></div>
    <div class="m"><div class="lbl">ECG SNR / Hum</div><div class="val" id="mSnr" style="font-size:1.0rem;">--</div></div>
    <div class="m"><div class="lbl">Mic Status</div><div class="val" id="mMic" style="font-size:0.9rem;">--</div></div>
  </div>

  <div class="card canvas-card">
    <h2>
      <span>Live Monitor — Raw Centered ECG (Smooth 60 FPS, Last 6 s)</span>
      <span class="muted" id="liveMeta">Buffer: 0.0 s · Duplicates dropped: 0</span>
    </h2>
    <div class="plot-box plot-ecg-live">
      <canvas id="liveEcgCanvas"></canvas>
    </div>
    <h2 style="margin-top:10px;">
      <span>Live MAX4466 Acoustic Sensor (Last 6 s)</span>
      <span class="muted" id="liveMicMeta">Auto-centered</span>
    </h2>
    <div class="plot-box plot-mic-live">
      <canvas id="liveMicCanvas"></canvas>
    </div>
  </div>

  <div class="small-grid">
    <div class="card">
      <h2>
        <span>AI-Analyzed 10 s Filtered ECG (50 Hz Notch + 0.5–40 Hz BP)</span>
        <span class="muted" id="snapMeta">Red dots = R-peaks</span>
      </h2>
      <div class="plot-box plot-snap">
        <canvas id="snapEcgCanvas"></canvas>
      </div>
    </div>
    <div class="card">
      <h2>
        <span>Filtered Acoustic Band (20–100 Hz)</span>
        <span class="muted" id="snapMicMeta">--</span>
      </h2>
      <div class="plot-box plot-snap">
        <canvas id="snapMicCanvas"></canvas>
      </div>
    </div>
  </div>
</div>

<script>
// ----------------- STATE -----------------
const MAX_BUF = 4000;
const MAX_REC = 75000;
const LIVE_WIN_SEC = 6.0;

let mode = 'csv';
let rawBuf = [];             // { tsMs, ecg, mic, lo }
let recBuf = [];
let lastRawTs = null;
let lastArrivalTime = 0;
let dupDropped = 0;
let goodLines = 0, badLines = 0, lineWindowStart = performance.now();
let detectedFmt = 'waiting...';
let col2IsLeadsHint = null;
let liveRateHz = 0;
let packetTimes = [];
let analysisInFlight = false;
let pendingForceAnalyze = false;
let abnormalStreak = 0;
let lastResult = null;
let lastAnalyzeAt = 0;
let lastAnalyzeSource = 'live'; // 'live' or 'csv_full'
let liveDirty = true;
let smoothEcgScale = 120;
let smoothMicScale = 45;
let lastUnitScale = 1000;

// USB
let serialPort = null, serialReader = null, readableClosed = null, keepReading = false;
// Bridge
let bridgeTimer = null, bridgeSeq = 0, bridgeActive = false;
// Smooth RAF Simulator
let simActive = false, simT = 0, simNextBeat = 0.25, simBeatTs = [], simCarry = 0, simLastFrame = 0;
// Smooth RAF CSV Playback
let csvParsed = null, csvArrays = null, csvPlayActive = false, csvPlayPaused = false, csvPlayIdx = 0, csvCarry = 0, csvLastFrame = 0;

// Cached canvas sizes to guarantee zero reallocation unless container truly resizes
const canvasCache = new WeakMap();
const $ = id => document.getElementById(id);

function getSymptoms() {
  const red_flags = [...document.querySelectorAll('.rf:checked')].map(el => el.value);
  const mild = [...document.querySelectorAll('.ms:checked')].map(el => el.value);
  const history = [...document.querySelectorAll('.rh:checked')].map(el => el.value);
  return { red_flags, mild, history };
}

document.querySelectorAll('.rf,.ms,.rh,#optUseMic,#optMains').forEach(el => {
  el.addEventListener('change', () => {
    if (lastAnalyzeSource === 'csv_full' && csvParsed) {
      analyzeFullCsv(true);
    } else if (rawBuf.length >= 250) {
      triggerAnalyze(true, 'live');
    } else {
      updateSymptomOnlyBanner();
    }
  });
});

function updateSymptomOnlyBanner() {
  const s = getSymptoms();
  if (s.red_flags.length > 0) {
    renderTriage({
      title: 'HIGH RISK — URGENT ESCALATION',
      level: 'red',
      headline: 'Cardiac red-flag symptoms checked! Even before ECG finishes loading, seek immediate Medical Officer assessment.',
      tests: ['12-Lead ECG', 'Doctor-ordered Troponin blood test'],
      note: 'Screening prototype only—not a medical diagnosis.'
    });
  }
}

function setConnPill(text, cls) {
  const el = $('connPill');
  el.textContent = text;
  el.className = 'pill ' + (cls || '');
}

function showNote(id, text, isErr=false) {
  const el = $(id);
  if (!text) { el.className = 'note-box'; el.textContent = ''; return; }
  el.textContent = text;
  el.className = 'note-box show' + (isErr ? ' err' : '');
}

function switchMode(m) {
  stopSim(); stopPlayback(); if (bridgeActive) toggleBridge();
  mode = m;
  ['csv','sim','usb','bridge'].forEach(k => {
    $('tab' + k[0].toUpperCase() + k.slice(1)).classList.toggle('active', k === m);
    $('pane' + k[0].toUpperCase() + k.slice(1)).classList.toggle('hidden', k !== m);
  });
  liveDirty = true;
}

function clearBuffers(resetRec=true) {
  rawBuf = [];
  if (resetRec) recBuf = [];
  lastRawTs = null;
  dupDropped = 0;
  packetTimes = [];
  abnormalStreak = 0;
  lastResult = null;
  pendingForceAnalyze = false;
  smoothEcgScale = 120;
  smoothMicScale = 45;
  lastUnitScale = 1000;
  liveDirty = true;
  $('recCount').textContent = `Saved: ${recBuf.length} rows`;
  $('mBpm').textContent = '-- BPM'; $('mRmssd').textContent = '-- ms';
  $('mAi').textContent = 'Waiting...'; $('mConf').textContent = '--%';
  $('mSnr').textContent = '--'; $('mMic').textContent = '--';
  $('sqiPill').textContent = 'SQI: Idle'; $('sqiPill').className = 'pill';
  showNote('sqiAlert', '');
  drawEmptySnap();
}

// ----------------- HEALTH CHECK -----------------
async function checkHealth() {
  try {
    const r = await fetch('/api/health');
    const d = await r.json();
    if (d.model_loaded) {
      $('modelPill').textContent = 'Model: Ready';
      $('modelPill').className = 'pill good';
    } else {
      $('modelPill').textContent = 'Model: Missing!';
      $('modelPill').className = 'pill bad';
      showNote('sqiAlert', d.model_error || 'prana_model.pkl missing in Colab!', true);
    }
  } catch (e) {
    $('modelPill').textContent = 'Backend Offline';
    $('modelPill').className = 'pill bad';
  }
  if (!('serial' in navigator)) {
    showNote('usbWarn', 'Web Serial USB is not supported in this browser. Open this link in Chrome or Edge, or use the Laptop Bridge tab.', true);
  }
}

// ----------------- INGESTION & PACKET PARSER -----------------
function detectTsScale(buf) {
  if (buf.length < 2) return 1000;
  const span = buf[buf.length - 1].tsMs - buf[0].tsMs;
  if (span <= 0) return lastUnitScale;
  const step = span / Math.max(buf.length - 1, 1);
  if (step > 200) lastUnitScale = 1e6;
  else if (step < 0.2) lastUnitScale = 1;
  else lastUnitScale = 1000;
  return lastUnitScale;
}

function pushSample(tsMs, ecg, mic, lo, record=true) {
  if (!Number.isFinite(ecg)) return;
  const now = performance.now();
  const hasRealTs = Number.isFinite(tsMs);
  let tVal;
  if (hasRealTs) {
    tVal = tsMs;
    if (lastRawTs !== null) {
      if (tVal < lastRawTs - 2000) {
        rawBuf = [];
        abnormalStreak = 0;
        showNote('usbWarn', 'Arduino reboot detected — reset rolling buffer cleanly.');
      } else if (tVal <= lastRawTs) {
        dupDropped++;
        return;
      }
    }
  } else {
    tVal = lastRawTs !== null ? lastRawTs + 4 : now;
  }
  lastRawTs = tVal;
  lastArrivalTime = now;
  packetTimes.push(now);

  const item = { tsMs: tVal, ecg, mic: Number.isFinite(mic) ? mic : null, lo: lo ? 1 : 0 };
  rawBuf.push(item);
  if (rawBuf.length > MAX_BUF) rawBuf.shift();
  if (record && recBuf.length < MAX_REC) recBuf.push(item);
  liveDirty = true;
}

function parseSerialLine(line) {
  const s = line.trim();
  if (!s) return;
  if (s === '!') {
    goodLines++;
    detectedFmt = 'SparkFun leadsOff ("!")';
    const fallbackTs = lastRawTs !== null ? lastRawTs + 4 : performance.now();
    const lastEcg = rawBuf.length ? rawBuf[rawBuf.length - 1].ecg : 512;
    pushSample(fallbackTs, lastEcg, null, 1, true);
    return;
  }
  if (/[a-zA-Z]{2,}/.test(s) && !/^[\d\s,;\.\-\+eE]+$/.test(s)) return;

  const sep = s.includes(',') ? ',' : (s.includes(';') ? ';' : (s.includes('\t') ? '\t' : ','));
  const parts = s.split(sep).map(p => p.trim()).filter(p => p.length > 0);
  const nums = parts.map(p => (p === '!' ? NaN : Number(p)));
  if (nums.length === 0 || nums.some((n, i) => parts[i] !== '!' && !Number.isFinite(n))) {
    badLines++;
    return;
  }
  goodLines++;

  let ts = null, ecg = null, mic = null, lo = 0;
  const fmtMode = $('serialFmt') ? $('serialFmt').value : 'auto';
  if (fmtMode === 'ts_ecg_mic_lo' && nums.length >= 4) {
    ts = nums[0]; ecg = nums[1]; mic = nums[2]; lo = nums[3] > 0 ? 1 : 0; detectedFmt = '4-col (ts,ecg,mic,lo)';
  } else if (fmtMode === 'ts_ecg_mic' && nums.length >= 3) {
    ts = nums[0]; ecg = nums[1]; mic = nums[2]; detectedFmt = '3-col (ts,ecg,mic)';
  } else if (fmtMode === 'ts_ecg' && nums.length >= 2) {
    ts = nums[0]; ecg = nums[1]; detectedFmt = '2-col (ts,ecg)';
  } else if (fmtMode === 'ecg_mic_lo' && nums.length >= 3) {
    ecg = nums[0]; mic = nums[1]; lo = nums[2] > 0 ? 1 : 0; detectedFmt = '3-col (ecg,mic,lo)';
  } else if (fmtMode === 'ecg_mic' && nums.length >= 2) {
    ecg = nums[0]; mic = nums[1]; detectedFmt = '2-col (ecg,mic)';
  } else if (fmtMode === 'ecg') {
    ecg = nums[0]; detectedFmt = '1-col (ecg)';
  } else if (nums.length >= 4) {
    ts = nums[0]; ecg = nums[1]; mic = nums[2]; lo = nums[3] > 0 ? 1 : 0;
    detectedFmt = '4-col (ts,ecg,mic,leadsOff)';
  } else if (nums.length === 3) {
    if (col2IsLeadsHint === null) {
      col2IsLeadsHint = (nums[2] === 0 || nums[2] === 1) && (lastRawTs !== null ? nums[0] < lastRawTs : nums[0] < 1024 && nums[0] > 50);
    }
    if (col2IsLeadsHint) {
      ecg = nums[0]; mic = nums[1]; lo = nums[2] > 0 ? 1 : 0;
      detectedFmt = '3-col (ecg,mic,leadsOff)';
    } else {
      ts = nums[0]; ecg = nums[1]; mic = nums[2];
      detectedFmt = '3-col (ts,ecg,mic)';
    }
  } else if (nums.length === 2) {
    if (rawBuf.length >= 2 && nums[0] > rawBuf[rawBuf.length - 1].ecg + 300) {
      ts = nums[0]; ecg = nums[1]; detectedFmt = '2-col (ts,ecg)';
    } else if (nums[0] >= 0 && lastRawTs !== null && Math.abs(nums[0] - lastRawTs) <= 100 && nums[0] > 1024) {
      ts = nums[0]; ecg = nums[1]; detectedFmt = '2-col (ts,ecg)';
    } else {
      ts = null; ecg = nums[0]; mic = nums[1]; detectedFmt = '2-col (ecg,mic)';
    }
  } else {
    ecg = nums[0];
    detectedFmt = '1-col (ecg)';
  }
  if (parts[1] === '!') { lo = 1; ecg = rawBuf.length ? rawBuf[rawBuf.length - 1].ecg : 512; }
  pushSample(ts, ecg, mic, lo, true);
}

// ----------------- WEB SERIAL USB -----------------
async function connectUSB() {
  if (!('serial' in navigator)) {
    showNote('usbWarn', 'Web Serial not available. Please open this page in Chrome or Edge (desktop).', true);
    return;
  }
  try {
    showNote('usbWarn', 'Select your Arduino port (e.g. COM3) in the browser popup...');
    serialPort = await navigator.serial.requestPort();
    const baudRate = parseInt($('baudRate').value, 10) || 115200;
    await serialPort.open({ baudRate });
    clearBuffers(true);
    lastAnalyzeSource = 'live';
    col2IsLeadsHint = null;
    goodLines = 0; badLines = 0; lineWindowStart = performance.now();
    keepReading = true;
    $('btnConnectUsb').classList.add('hidden');
    $('btnDisconnectUsb').classList.remove('hidden');
    setConnPill('USB Connected', 'good');
    showNote('usbWarn', 'Waiting 2 s for Arduino reset/boot...');

    const decoder = new TextDecoderStream();
    readableClosed = serialPort.readable.pipeTo(decoder.writable);
    serialReader = decoder.readable.getReader();

    let lineBuf = '';
    const openAt = performance.now();
    try {
      while (keepReading) {
        const { value, done } = await serialReader.read();
        if (done) break;
        if (!value) continue;
        lineBuf += value;
        const lines = lineBuf.split(/\r?\n|\r/);
        lineBuf = lines.pop();
        for (const ln of lines) {
          if (performance.now() - openAt < 1800 && !/^\d+/.test(ln.trim())) continue;
          parseSerialLine(ln);
        }
        if (performance.now() - lineWindowStart > 2500) {
          const total = goodLines + badLines;
          if (badLines > 10 && badLines / Math.max(total, 1) > 0.35) {
            showNote('usbWarn', `Garbled serial packets (${Math.round(badLines / total * 100)}% bad). Check Baud Rate matches Serial.begin() on Arduino!`, true);
          } else if (goodLines > 20) {
            showNote('usbWarn', '');
          }
          goodLines = 0; badLines = 0; lineWindowStart = performance.now();
        }
      }
    } finally {
      try { serialReader.releaseLock(); } catch (_) {}
      serialReader = null;
    }
  } catch (err) {
    const msg = String(err && err.message ? err.message : err);
    if (/already in use|Failed to open/i.test(msg)) {
      showNote('usbWarn', 'COM port is busy! Close Arduino IDE Serial Monitor / Plotter and click Connect again.', true);
    } else if (/No port selected/i.test(msg)) {
      showNote('usbWarn', 'Port selection cancelled.');
    } else {
      showNote('usbWarn', 'USB Error: ' + msg, true);
    }
    setConnPill('USB Error', 'bad');
    $('btnConnectUsb').classList.remove('hidden');
    $('btnDisconnectUsb').classList.add('hidden');
  }
}

async function disconnectUSB() {
  keepReading = false;
  try { if (serialReader) await serialReader.cancel(); } catch (_) {}
  try { if (readableClosed) await readableClosed.catch(() => {}); } catch (_) {}
  try { if (serialPort) await serialPort.close(); } catch (_) {}
  serialPort = null; readableClosed = null;
  setConnPill('Disconnected', '');
  $('btnConnectUsb').classList.remove('hidden');
  $('btnDisconnectUsb').classList.add('hidden');
}

if ('serial' in navigator) {
  navigator.serial.addEventListener('disconnect', () => {
    keepReading = false;
    setConnPill('USB Disconnected!', 'bad');
    showNote('usbWarn', 'USB cable disconnected! Last waveform kept on screen—plug back in and reconnect.', true);
    $('btnConnectUsb').classList.remove('hidden');
    $('btnDisconnectUsb').classList.add('hidden');
  });
}

// ----------------- LAPTOP BRIDGE FALLBACK -----------------
async function toggleBridge() {
  const btn = $('btnBridgeToggle');
  if (bridgeActive) {
    bridgeActive = false;
    clearInterval(bridgeTimer);
    btn.textContent = 'Start Listening';
    setConnPill('Disconnected', '');
    return;
  }
  clearBuffers(true);
  lastAnalyzeSource = 'live';
  bridgeSeq = 0;
  try { await fetch('/api/bridge_clear', { method: 'POST' }); } catch (_) {}
  bridgeActive = true;
  btn.textContent = 'Stop Listening';
  setConnPill('Bridge Listening', 'fair');
  bridgeTimer = setInterval(async () => {
    if (!bridgeActive) return;
    try {
      const r = await fetch(`/api/bridge_pull?since=${bridgeSeq}`);
      const d = await r.json();
      if (d.rows && d.rows.length) {
        bridgeSeq = d.seq;
        detectedFmt = 'Laptop Bridge (COM)';
        setConnPill('Bridge Active', 'good');
        for (const row of d.rows) {
          pushSample(row[1], row[2], row[3], row[4], true);
        }
      }
    } catch (_) {}
  }, 250);
}

// ----------------- CSV UPLOAD, INSTANT PREVIEW & SMOOTH PLAYBACK -----------------
function handleCSVFile(input) {
  const file = input.files && input.files[0];
  if (!file) return;
  stopPlayback();
  $('csvInfo').innerHTML = '<span class="spinner"></span>Reading CSV...';
  const reader = new FileReader();
  reader.onload = () => {
    const text = String(reader.result || '').replace(/\x00/g, '');
    const rawLines = text.split(/\r?\n|\r/).map(l => l.trim()).filter(l => l.length > 0);
    if (!rawLines.length) { $('csvInfo').textContent = 'CSV is empty.'; return; }

    const delims = [',', ';', '\t'];
    let bestD = ',', bestC = 0;
    for (const d of delims) {
      const c = rawLines.slice(0, 80).reduce((acc, ln) => acc + (ln.split(d).length - 1), 0);
      if (c > bestC) { bestC = c; bestD = d; }
    }
    const split = rawLines.filter(ln => bestC === 0 || ln.includes(bestD)).map(ln => ln.split(bestD).map(x => x.trim()));
    const counts = {};
    split.slice(0, 200).forEach(p => { counts[p.length] = (counts[p.length] || 0) + 1; });
    const expected = parseInt(Object.entries(counts).sort((a,b) => b[1] - a[1])[0][0], 10);
    const clean = split.filter(p => p.length === expected);
    const dropped = rawLines.length - clean.length;

    const firstIsHeader = clean[0].some(v => v !== '' && !Number.isFinite(Number(v)));
    let headers = [], rows = [];
    if (firstIsHeader) {
      headers = clean[0].map((h, i) => h || `col_${i}`);
      rows = clean.slice(1);
    } else {
      rows = clean;
      if (expected === 4) {
        const c0Nums = rows.slice(0, 30).map(r => Number(r[0]));
        const c3Nums = rows.slice(0, 80).map(r => Number(r[3]));
        const isRamp = c0Nums.filter((v, i) => i === 0 || v >= c0Nums[i-1]).length / Math.max(c0Nums.length, 1) > 0.9;
        const isBin = c3Nums.every(v => v === 0 || v === 1);
        headers = (isRamp && isBin) ? ['timestamp', 'ecgValue', 'micValue', 'leadsOff'] : ['col_0','col_1','col_2','col_3'];
      } else if (expected === 3) {
        headers = ['timestamp', 'ecgValue', 'micValue'];
      } else if (expected === 2) {
        headers = ['timestamp', 'ecgValue'];
      } else {
        headers = Array.from({ length: expected }, (_, i) => i === 0 ? 'ecgValue' : `col_${i}`);
      }
    }

    const numRows = rows.map(r => r.map(v => v === '' ? NaN : Number(v))).filter(r => r.some(Number.isFinite));
    csvParsed = { headers, rows: numRows };

    const fillSel = (id, opts, idx) => {
      const el = $(id); el.innerHTML = '';
      opts.forEach((o, i) => {
        const op = document.createElement('option'); op.value = o.val; op.textContent = o.label;
        if (i === idx) op.selected = true;
        el.appendChild(op);
      });
    };
    const hOpts = headers.map((h, i) => ({ val: String(i), label: h }));
    const optNone = [{ val: '-1', label: 'None' }, ...hOpts];
    const findIdx = (fn, def) => { const i = headers.findIndex(fn); return i >= 0 ? i : def; };

    const tsI = findIdx(h => /time|ts|millis|^t$/i.test(h), -1);
    const loI = findIdx(h => /lead|^lo$/i.test(h), -1);
    const micI = findIdx(h => /mic|sound|audio/i.test(h), -1);
    const ecgI = findIdx(h => /ecg/i.test(h), headers.findIndex((_, i) => i !== tsI && i !== loI));

    fillSel('csvEcgCol', hOpts, Math.max(0, ecgI));
    fillSel('csvMicCol', optNone, micI >= 0 ? micI + 1 : 0);
    fillSel('csvLeadCol', optNone, loI >= 0 ? loI + 1 : 0);
    fillSel('csvTsCol', optNone, tsI >= 0 ? tsI + 1 : 0);
    $('csvMapRow').classList.remove('hidden');

    let estHz = 250;
    if (tsI >= 0 && numRows.length >= 15) {
      const diffs = [];
      for (let i = 1; i < Math.min(numRows.length, 400); i++) {
        const d = numRows[i][tsI] - numRows[i-1][tsI];
        if (d > 0 && Number.isFinite(d)) diffs.push(d);
      }
      diffs.sort((a,b) => a - b);
      if (diffs.length >= 5) {
        const med = diffs[Math.floor(diffs.length / 2)];
        if (med >= 0.5 && med <= 50) estHz = Math.round(1000 / med);
        else if (med >= 0.0005 && med <= 0.05) estHz = Math.round(1 / med);
        else if (med >= 500 && med <= 20000) estHz = Math.round(1e6 / med);
      }
    }
    $('csvFs').value = Math.min(1000, Math.max(50, estHz));
    const durEst = (numRows.length / Number($('csvFs').value)).toFixed(1);
    $('csvInfo').textContent = `Loaded ${numRows.length} rows (~${durEst} s, ${dropped} skipped) · Columns: ${headers.join(', ')} · ~${$('csvFs').value} Hz`;
    $('csvScrubRow').classList.remove('hidden');
    $('csvScrubber').max = Math.max(0, numRows.length - 1);
    $('csvScrubber').value = 0;
    $('csvPosLabel').textContent = `0.0 / ${durEst} s`;

    // Show immediate preview of first 6 s AND auto-run fast full analysis
    csvArrays = getCsvArrays(50000);
    previewCsvAt(Math.min(numRows.length, Math.round(Number($('csvFs').value) * 6)));
    setConnPill('CSV Ready', 'good');
    analyzeFullCsv(false);
  };
  reader.readAsText(file);
}

['csvEcgCol','csvMicCol','csvLeadCol','csvTsCol','csvFs'].forEach(id => {
  $(id).addEventListener('change', () => {
    if (!csvParsed) return;
    csvArrays = getCsvArrays(50000);
    previewCsvAt(Math.min(csvArrays.ecg.length, Math.round((csvArrays.fallback_fs || 250) * 6)));
  });
});

function getCsvArrays(maxRows=20000) {
  if (!csvParsed) return null;
  const ei = parseInt($('csvEcgCol').value, 10);
  const mi = parseInt($('csvMicCol').value, 10);
  const li = parseInt($('csvLeadCol').value, 10);
  const ti = parseInt($('csvTsCol').value, 10);
  const src = csvParsed.rows.length > maxRows ? csvParsed.rows.slice(-maxRows) : csvParsed.rows;
  return {
    timestamps: ti >= 0 ? src.map(r => r[ti]) : null,
    ecg: src.map(r => r[ei]),
    mic: mi >= 0 ? src.map(r => r[mi]) : null,
    leads: li >= 0 ? src.map(r => r[li]) : null,
    fallback_fs: parseFloat($('csvFs').value) || 250,
  };
}

function previewCsvAt(endIdx) {
  if (!csvArrays || !csvArrays.ecg.length) return;
  const fs = csvArrays.fallback_fs || 250;
  const start = Math.max(0, endIdx - Math.min(MAX_BUF, Math.round(fs * 11)));
  rawBuf = [];
  lastRawTs = null;
  dupDropped = 0;
  for (let i = start; i < endIdx; i++) {
    const ts = csvArrays.timestamps ? csvArrays.timestamps[i] : (i * 1000 / fs);
    const mic = csvArrays.mic ? csvArrays.mic[i] : null;
    const lo = csvArrays.leads ? csvArrays.leads[i] : 0;
    pushSample(ts, csvArrays.ecg[i], mic, lo, false);
  }
  const curS = (endIdx / fs).toFixed(1);
  const totS = (csvArrays.ecg.length / fs).toFixed(1);
  $('csvScrubber').value = Math.min(csvArrays.ecg.length - 1, endIdx);
  $('csvPosLabel').textContent = `${curS} / ${totS} s`;
  liveDirty = true;
}

function scrubCsv(val) {
  if (!csvParsed) return;
  csvArrays = csvArrays || getCsvArrays(50000);
  const idx = parseInt(val, 10) || 0;
  csvPlayIdx = idx;
  previewCsvAt(Math.max(10, idx));
}

function startCsvPlayback() {
  if (!csvParsed) { $('csvInfo').textContent = 'Please select a CSV file first.'; return; }
  stopSim();
  csvArrays = getCsvArrays(50000);
  clearBuffers(false);
  lastAnalyzeSource = 'live';
  csvPlayIdx = 0;
  csvCarry = 0;
  csvPlayActive = true;
  csvPlayPaused = false;
  csvLastFrame = performance.now();
  detectedFmt = 'CSV Playback';
  setConnPill('Playing CSV', 'good');
  $('btnCsvPause').classList.remove('hidden');
  $('btnCsvPause').textContent = '⏸ Pause';
}

function toggleCsvPause() {
  if (!csvPlayActive) return;
  csvPlayPaused = !csvPlayPaused;
  $('btnCsvPause').textContent = csvPlayPaused ? '▶ Resume' : '⏸ Pause';
  if (!csvPlayPaused) csvLastFrame = performance.now();
  setConnPill(csvPlayPaused ? 'Paused' : 'Playing CSV', csvPlayPaused ? 'fair' : 'good');
}

function stopPlayback() {
  csvPlayActive = false;
  csvPlayPaused = false;
  $('btnCsvPause').classList.add('hidden');
  if (mode === 'csv' && csvParsed) setConnPill('CSV Ready', 'good');
}

async function analyzeFullCsv(silent=false) {
  if (!silent) stopPlayback();
  const arr = getCsvArrays(15000);
  if (!arr) { $('csvInfo').textContent = 'Please select a CSV file first.'; return; }
  lastAnalyzeSource = 'csv_full';
  const btn = $('btnCsvFull');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Analyzing...';
  setConnPill('Analyzing CSV...', 'fair');
  const tStart = performance.now();
  try {
    const r = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...arr,
        mains_hz: parseFloat($('optMains').value),
        use_mic: $('optUseMic').checked,
        mode: 'full',
        symptoms: getSymptoms(),
      }),
    });
    const d = await r.json();
    if (d.error) showNote('sqiAlert', d.error, true);
    else {
      applyAnalysisResult(d, false);
      const totalMs = Math.round(performance.now() - tStart);
      const srv = d.server_ms != null ? `${d.server_ms} ms server` : '';
      setConnPill(`CSV Done (${(totalMs/1000).toFixed(1)} s)`, 'good');
      if (srv && !silent) {
        const cur = $('csvInfo').textContent.split(' · AI:')[0];
        $('csvInfo').textContent = `${cur} · AI: ${srv}`;
      }
    }
  } catch (e) {
    showNote('sqiAlert', 'Analysis request failed: ' + e, true);
    setConnPill('Error', 'bad');
  } finally {
    btn.disabled = false;
    btn.textContent = '⚡ Analyze Full CSV Now';
  }
}

// ----------------- SMOOTH RAF SIMULATOR -----------------
function gauss(d, c, w, a) { return a * Math.exp(-0.5 * ((d - c) / w) ** 2); }
function startSim() {
  stopPlayback();
  clearBuffers(true);
  lastAnalyzeSource = 'live';
  simT = 0; simNextBeat = 0.25; simBeatTs = []; simCarry = 0;
  simActive = true;
  simLastFrame = performance.now();
  detectedFmt = 'Simulator (' + $('simType').value + ')';
  setConnPill('Simulating', 'good');
}
function stopSim() {
  simActive = false;
  if (mode === 'sim') setConnPill('Sim Stopped', '');
}
function stepSimSamples(n) {
  const kind = $('simType').value;
  const fs = 250, dt = 1 / fs;
  for (let k = 0; k < n; k++) {
    if (simT >= simNextBeat) {
      simBeatTs.push(simT);
      if (simBeatTs.length > 10) simBeatTs.shift();
      const rr = (kind === 'afib') ? (0.38 + Math.random() * 0.72) : (60 / 74 + 0.012 * Math.sin(2 * Math.PI * 0.25 * simT) + (Math.random() - 0.5) * 0.008);
      simNextBeat += rr;
    }
    let mv = 0;
    for (let j = 0; j < simBeatTs.length; j++) {
      const d = simT - simBeatTs[j];
      if (d > -0.3 && d < 0.4) {
        mv += gauss(d, -0.16, 0.022, 0.14) + gauss(d, -0.028, 0.008, -0.12) + gauss(d, 0, 0.009, 1.12) + gauss(d, 0.026, 0.009, -0.25) + gauss(d, 0.25, 0.045, 0.28);
      }
    }
    const sign = (kind === 'inverted') ? -1 : 1;
    let ecg = (kind === 'leadoff') ? (601 + (Math.random() - 0.5) * 3) : (512 + sign * mv * 240 + (Math.random() - 0.5) * 7 + 6 * Math.sin(2 * Math.PI * 0.2 * simT));
    if (kind === 'hum50') ecg += 110 * Math.sin(2 * Math.PI * 50 * simT);
    if (kind === 'twitch' && Math.abs((simT % 7.0) - 3.5) < 0.008) ecg += 420;
    ecg = Math.max(0, Math.min(1023, Math.round(ecg)));
    let mic = 338 + (Math.random() - 0.5) * 10;
    for (let j = 0; j < simBeatTs.length; j++) {
      const d = simT - simBeatTs[j];
      if (d > 0 && d < 0.08) mic += 32 * Math.exp(-0.5 * ((d - 0.035)/0.016)**2) * Math.sin(2 * Math.PI * 42 * (d - 0.035));
    }
    pushSample(Math.round(simT * 1000), ecg, Math.round(mic), kind === 'leadoff' ? 1 : 0, true);
    simT += dt;
  }
}

// ----------------- SAVE RECORDED CSV -----------------
function saveRecordedCSV() {
  if (!recBuf.length) { showNote('sqiAlert', 'No recorded samples yet to save.'); return; }
  const lines = ['timestamp,ecgValue,micValue,leadsOff'];
  for (let i = 0; i < recBuf.length; i++) {
    const r = recBuf[i];
    lines.push(`${Math.round(r.tsMs)},${r.ecg},${r.mic === null ? '' : r.mic},${r.lo}`);
  }
  const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `prana_live_${new Date().toISOString().replace(/[:.]/g, '-')}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

// ----------------- BACKEND AI POLLING -----------------
async function triggerAnalyze(force=false, analyzeMode='live') {
  if (analysisInFlight) {
    if (force) pendingForceAnalyze = true;
    return;
  }
  if (rawBuf.length < 150) return;
  const now = performance.now();
  if (!force && (now - lastAnalyzeAt) < 1900) return;

  analysisInFlight = true;
  pendingForceAnalyze = false;
  lastAnalyzeAt = now;
  const slice = rawBuf.slice(-3000);
  try {
    const r = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        timestamps: slice.map(x => x.tsMs),
        ecg: slice.map(x => x.ecg),
        mic: slice.some(x => x.mic !== null) ? slice.map(x => x.mic) : null,
        leads: slice.map(x => x.lo),
        fallback_fs: liveRateHz > 50 ? liveRateHz : 250,
        mains_hz: parseFloat($('optMains').value),
        use_mic: $('optUseMic').checked,
        mode: analyzeMode,
        symptoms: getSymptoms(),
      }),
    });
    const d = await r.json();
    if (d.error) showNote('sqiAlert', d.error, true);
    else applyAnalysisResult(d, true);
  } catch (e) {
    showNote('sqiAlert', 'Lost connection to Colab backend (keep Colab tab open).', true);
  } finally {
    analysisInFlight = false;
    if (pendingForceAnalyze) {
      pendingForceAnalyze = false;
      triggerAnalyze(true, analyzeMode);
    }
  }
}

function renderTriage(t) {
  const box = $('triageBox');
  box.className = 'triage ' + (t.level || '');
  $('triageTitle').textContent = t.title || 'WAITING';
  $('triageHead').textContent = t.headline || '';
  const ul = $('triageTests'); ul.innerHTML = '';
  (t.tests || []).forEach(txt => {
    const li = document.createElement('li'); li.textContent = txt; ul.appendChild(li);
  });
  $('triageNote').textContent = t.note || '';
}

function applyAnalysisResult(d, isLive) {
  lastResult = d;
  const sq = d.sqi || 'IDLE';
  $('sqiPill').textContent = 'SQI: ' + sq;
  $('sqiPill').className = 'pill ' + (sq === 'GOOD' ? 'good' : (sq === 'FAIR' || sq === 'WARMING_UP' ? 'fair' : 'bad'));

  const notes = [...(d.sqi_notes || [])];
  if (d.block_reason) notes.unshift(d.block_reason);
  showNote('sqiAlert', notes.join(' · '), d.status === 'blocked');

  const m = d.metrics || {};
  $('mBpm').textContent = m.bpm != null ? `${Math.round(m.bpm)} BPM` : '-- BPM';
  $('mRmssd').textContent = m.rmssd != null ? `${m.rmssd.toFixed(1)} ms` : '-- ms';
  $('mSnr').textContent = m.snr != null ? `SNR ${m.snr.toFixed(1)} | H:${m.hum50_ratio != null ? m.hum50_ratio.toFixed(1) : '--'}` : '--';

  if (d.mic) {
    $('mMic').textContent = d.mic.status;
    $('snapMicMeta').textContent = `RMS ${d.mic.rms} | Peak ${d.mic.peak} | Bursts/10s ${d.mic.big_bursts_10s}`;
  } else {
    $('mMic').textContent = $('optUseMic').checked ? 'No Mic Data' : 'Muted';
    $('snapMicMeta').textContent = '--';
  }

  const ai = d.ai || {};
  if (ai.ran) {
    if (isLive) {
      if (ai.abnormal) abnormalStreak++;
      else abnormalStreak = 0;
      if (ai.abnormal && abnormalStreak < 2) {
        $('mAi').textContent = 'Confirming (1/2)...';
        $('mConf').textContent = `${ai.confidence != null ? Math.round(ai.confidence) : '--'}%`;
      } else {
        $('mAi').textContent = ai.label;
        $('mConf').textContent = `${ai.confidence != null ? Math.round(ai.confidence) : '--'}%`;
      }
      if (ai.abnormal && abnormalStreak < 2 && d.triage.level !== 'red' && !getSymptoms().red_flags.length) {
        renderTriage({
          title: 'CONFIRMING RHYTHM (1 OF 2 WINDOWS)',
          level: 'soft',
          headline: 'One irregular window spotted — holding steady to verify whether it is real or a brief motion bump.',
          tests: [], note: 'Screening prototype only—not a medical diagnosis.'
        });
      } else {
        renderTriage(d.triage);
      }
    } else {
      $('mAi').textContent = `${ai.label} (${ai.windows_flagged}/${ai.windows_total})`;
      $('mConf').textContent = `${ai.confidence != null ? Math.round(ai.confidence) : '--'}%`;
      renderTriage(d.triage);
    }
  } else {
    abnormalStreak = 0;
    $('mAi').textContent = ai.label || '--';
    $('mConf').textContent = '--%';
    renderTriage(d.triage);
  }

  if (d.filtered_window) drawSnapshot(d.filtered_window, d.status === 'ok');
}

// ----------------- FIXED-HEIGHT HI-DPI CANVAS (NEVER GROWS!) -----------------
function prepCanvas(canvas) {
  const box = canvas.parentElement;
  const w = Math.max(200, Math.round(box.clientWidth));
  const h = Math.max(80, Math.round(box.clientHeight));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);

  const prev = canvasCache.get(canvas);
  if (!prev || prev.bw !== bw || prev.bh !== bh) {
    canvas.width = bw;
    canvas.height = bh;
    canvasCache.set(canvas, { bw, bh, w, h, dpr });
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawGrid(ctx, w, h, majorStepX=80, step=20) {
  ctx.fillStyle = '#070b0f';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(56, 229, 141, 0.06)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x < w; x += step) { ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, h); }
  for (let y = 0; y < h; y += step) { ctx.moveTo(0, y + 0.5); ctx.lineTo(w, y + 0.5); }
  ctx.stroke();

  ctx.strokeStyle = 'rgba(56, 229, 141, 0.13)';
  ctx.beginPath();
  for (let x = 0; x < w; x += majorStepX) { ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, h); }
  ctx.moveTo(0, Math.round(h / 2) + 0.5);
  ctx.lineTo(w, Math.round(h / 2) + 0.5);
  ctx.stroke();
}

function findWindowStart(buf, tEnd, winSpan) {
  let i = buf.length - 1;
  while (i > 0 && (tEnd - buf[i - 1].tsMs) <= winSpan) i--;
  return i;
}

function drawLiveCanvases() {
  // ---- LIVE ECG ----
  const ecgC = prepCanvas($('liveEcgCanvas'));
  const ctx = ecgC.ctx, w = ecgC.w, h = ecgC.h;
  ctx.save();
  ctx.beginPath(); ctx.rect(0, 0, w, h); ctx.clip();
  drawGrid(ctx, w, h);

  if (rawBuf.length >= 2) {
    const unitScale = detectTsScale(rawBuf);
    const tEnd = rawBuf[rawBuf.length - 1].tsMs;
    const winSpan = LIVE_WIN_SEC * unitScale;
    const sIdx = findWindowStart(rawBuf, tEnd, winSpan);
    const count = rawBuf.length - sIdx;

    if (count >= 2) {
      let sum = 0;
      for (let i = sIdx; i < rawBuf.length; i++) sum += rawBuf[i].ecg;
      const mean = sum / count;

      let peakAbs = 20;
      for (let i = sIdx; i < rawBuf.length; i++) {
        const a = Math.abs(rawBuf[i].ecg - mean);
        if (a > peakAbs) peakAbs = a;
      }
      // Smooth auto-gain prevents jarring vertical jumps
      const targetScale = peakAbs * 1.18;
      smoothEcgScale = smoothEcgScale * 0.85 + targetScale * 0.15;
      const scale = Math.max(15, smoothEcgScale);

      // Highlight leadsOff=1 spans
      ctx.fillStyle = 'rgba(255, 91, 91, 0.18)';
      let loStart = -1;
      for (let i = sIdx; i < rawBuf.length; i++) {
        const x = w * (1 - (tEnd - rawBuf[i].tsMs) / winSpan);
        if (rawBuf[i].lo && loStart < 0) loStart = x;
        else if (!rawBuf[i].lo && loStart >= 0) {
          ctx.fillRect(loStart, 0, Math.max(2, x - loStart), h);
          loStart = -1;
        }
      }
      if (loStart >= 0) ctx.fillRect(loStart, 0, Math.max(2, w - loStart), h);

      // Crisp smooth trace
      ctx.strokeStyle = '#38e58d';
      ctx.lineWidth = 1.9;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      let started = false;
      for (let i = sIdx; i < rawBuf.length; i++) {
        const x = w * (1 - (tEnd - rawBuf[i].tsMs) / winSpan);
        const y = h * 0.5 - ((rawBuf[i].ecg - mean) / scale) * (h * 0.44);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Leading edge dot
      const lastY = h * 0.5 - ((rawBuf[rawBuf.length - 1].ecg - mean) / scale) * (h * 0.44);
      ctx.fillStyle = '#b9ffd8';
      ctx.beginPath();
      ctx.arc(w - 2, lastY, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();

  // ---- LIVE MIC ----
  const micC = prepCanvas($('liveMicCanvas'));
  const mctx = micC.ctx, mw = micC.w, mh = micC.h;
  mctx.save();
  mctx.beginPath(); mctx.rect(0, 0, mw, mh); mctx.clip();
  drawGrid(mctx, mw, mh);

  if (rawBuf.length >= 2) {
    const unitScale = lastUnitScale;
    const tEnd = rawBuf[rawBuf.length - 1].tsMs;
    const winSpan = LIVE_WIN_SEC * unitScale;
    const sIdx = findWindowStart(rawBuf, tEnd, winSpan);
    let mSum = 0, mCount = 0;
    for (let i = sIdx; i < rawBuf.length; i++) {
      if (rawBuf[i].mic !== null) { mSum += rawBuf[i].mic; mCount++; }
    }
    if (mCount >= 2) {
      const mMean = mSum / mCount;
      // Fast RMS-based display scaling (zero sorting per frame!)
      let sqSum = 0;
      for (let i = sIdx; i < rawBuf.length; i++) {
        if (rawBuf[i].mic !== null) {
          const d = rawBuf[i].mic - mMean;
          sqSum += d * d;
        }
      }
      const rms = Math.sqrt(sqSum / mCount);
      const targetMic = Math.max(30, Math.min(400, rms * 4.0));
      smoothMicScale = smoothMicScale * 0.85 + targetMic * 0.15;
      $('liveMicMeta').textContent = `Center ~${mMean.toFixed(0)} · Display ±${smoothMicScale.toFixed(0)}`;

      mctx.strokeStyle = '#4dabf7';
      mctx.lineWidth = 1.4;
      mctx.lineJoin = 'round';
      mctx.beginPath();
      let started = false;
      for (let i = sIdx; i < rawBuf.length; i++) {
        if (rawBuf[i].mic === null) continue;
        const x = mw * (1 - (tEnd - rawBuf[i].tsMs) / winSpan);
        const c = Math.max(-smoothMicScale, Math.min(smoothMicScale, rawBuf[i].mic - mMean));
        const y = mh * 0.5 - (c / smoothMicScale) * (mh * 0.42);
        if (!started) { mctx.moveTo(x, y); started = true; }
        else mctx.lineTo(x, y);
      }
      mctx.stroke();
    }
  }
  mctx.restore();
}

function drawEmptySnap() {
  const c1 = prepCanvas($('snapEcgCanvas')); drawGrid(c1.ctx, c1.w, c1.h);
  const c2 = prepCanvas($('snapMicCanvas')); drawGrid(c2.ctx, c2.w, c2.h);
}

function drawSnapshot(fw, isClean) {
  const c1 = prepCanvas($('snapEcgCanvas'));
  const ctx = c1.ctx, w = c1.w, h = c1.h;
  ctx.save();
  ctx.beginPath(); ctx.rect(0, 0, w, h); ctx.clip();
  drawGrid(ctx, w, h);

  const t = fw.t || [], y = fw.ecg || [];
  if (t.length >= 2) {
    const t0 = t[0], t1 = t[t.length - 1], span = Math.max(0.5, t1 - t0);
    let ymin = Infinity, ymax = -Infinity;
    for (let i = 0; i < y.length; i++) {
      if (Number.isFinite(y[i])) {
        if (y[i] < ymin) ymin = y[i];
        if (y[i] > ymax) ymax = y[i];
      }
    }
    if (!Number.isFinite(ymin)) { ymin = -1; ymax = 1; }
    const pad = Math.max(1, (ymax - ymin) * 0.16);
    const lo = ymin - pad, hi = ymax + pad, yspan = Math.max(1e-6, hi - lo);
    ctx.strokeStyle = isClean ? '#38e58d' : '#ffb020';
    ctx.lineWidth = 1.65;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < t.length; i++) {
      if (!Number.isFinite(y[i])) continue;
      const px = ((t[i] - t0) / span) * w;
      const py = h - ((y[i] - lo) / yspan) * h;
      if (!started) { ctx.moveTo(px, py); started = true; }
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    ctx.fillStyle = '#ff4d4f';
    for (const rt of (fw.rpeaks_t || [])) {
      let bestI = 0, bestD = Infinity;
      for (let i = 0; i < t.length; i++) {
        const d = Math.abs(t[i] - rt);
        if (d < bestD) { bestD = d; bestI = i; }
      }
      if (!Number.isFinite(y[bestI])) continue;
      const px = ((t[bestI] - t0) / span) * w;
      const py = h - ((y[bestI] - lo) / yspan) * h;
      ctx.beginPath();
      ctx.arc(px, py, 3.8, 0, Math.PI * 2);
      ctx.fill();
    }
    $('snapMeta').textContent = `${(fw.rpeaks_t || []).length} R-peaks · ${span.toFixed(1)} s window`;
  }
  ctx.restore();

  const c2 = prepCanvas($('snapMicCanvas'));
  const mctx = c2.ctx, mw = c2.w, mh = c2.h;
  mctx.save();
  mctx.beginPath(); mctx.rect(0, 0, mw, mh); mctx.clip();
  drawGrid(mctx, mw, mh);

  const mt = fw.mic_t || [], my = fw.mic_y || [];
  if (mt.length >= 2) {
    const t0 = mt[0], t1 = mt[mt.length - 1], span = Math.max(0.5, t1 - t0);
    let maxA = 25;
    for (let i = 0; i < my.length; i++) {
      if (Number.isFinite(my[i]) && Math.abs(my[i]) > maxA) maxA = Math.abs(my[i]);
    }
    maxA *= 1.15;
    mctx.strokeStyle = '#4dabf7';
    mctx.lineWidth = 1.4;
    mctx.lineJoin = 'round';
    mctx.beginPath();
    let started = false;
    for (let i = 0; i < mt.length; i++) {
      if (!Number.isFinite(my[i])) continue;
      const px = ((mt[i] - t0) / span) * mw;
      const py = mh * 0.5 - (my[i] / maxA) * (mh * 0.42);
      if (!started) { mctx.moveTo(px, py); started = true; }
      else mctx.lineTo(px, py);
    }
    mctx.stroke();
  }
  mctx.restore();
}

// ----------------- MAIN 60 FPS FRAME LOOP -----------------
function renderLiveLoop(now) {
  // Smooth delta-time CSV playback (1x / 2x / 5x / 10x)
  if (csvPlayActive && !csvPlayPaused && csvArrays) {
    const dt = Math.min(0.08, Math.max(0, (now - csvLastFrame) / 1000));
    csvLastFrame = now;
    const fs = csvArrays.fallback_fs || 250;
    const speed = parseFloat($('csvSpeed').value) || 2;
    csvCarry += dt * fs * speed;
    const count = Math.floor(csvCarry);
    if (count > 0) {
      csvCarry -= count;
      for (let k = 0; k < count; k++) {
        if (csvPlayIdx >= csvArrays.ecg.length) {
          stopPlayback();
          triggerAnalyze(true, 'live');
          break;
        }
        const ts = csvArrays.timestamps ? csvArrays.timestamps[csvPlayIdx] : (csvPlayIdx * 1000 / fs);
        const mic = csvArrays.mic ? csvArrays.mic[csvPlayIdx] : null;
        const lo = csvArrays.leads ? csvArrays.leads[csvPlayIdx] : 0;
        pushSample(ts, csvArrays.ecg[csvPlayIdx], mic, lo, false);
        csvPlayIdx++;
      }
      $('csvScrubber').value = Math.min(csvArrays.ecg.length - 1, csvPlayIdx);
      $('csvPosLabel').textContent = `${(csvPlayIdx / fs).toFixed(1)} / ${(csvArrays.ecg.length / fs).toFixed(1)} s`;
    }
  }

  // Smooth delta-time Simulator
  if (simActive) {
    const dt = Math.min(0.08, Math.max(0, (now - simLastFrame) / 1000));
    simLastFrame = now;
    simCarry += dt * 250;
    const count = Math.floor(simCarry);
    if (count > 0) {
      simCarry -= count;
      stepSimSamples(count);
    }
  }

  // Update header telemetry pills lightly (~every frame only when changed)
  while (packetTimes.length && now - packetTimes[0] > 2000) packetTimes.shift();
  liveRateHz = packetTimes.length / 2.0;
  $('hzPill').textContent = `Rate: ${liveRateHz > 0 ? liveRateHz.toFixed(0) : '--'} Hz`;
  $('fmtInfo').textContent = `Format: ${detectedFmt}`;
  $('recCount').textContent = `Saved: ${recBuf.length} rows`;

  if (rawBuf.length >= 2) {
    const rawSpan = rawBuf[rawBuf.length - 1].tsMs - rawBuf[0].tsMs;
    const unit = detectTsScale(rawBuf);
    const durS = rawSpan / unit;
    const displayDur = durS > 0 && durS < 120 ? durS.toFixed(1) : (rawBuf.length / 250).toFixed(1);
    $('liveMeta').textContent = `Buffer: ${displayDur} s · Duplicates dropped: ${dupDropped}`;
  }

  if (rawBuf.length >= 250 && (now - lastArrivalTime) < 1500 && lastAnalyzeSource === 'live') {
    triggerAnalyze(false, 'live');
  }

  if (liveDirty) {
    drawLiveCanvases();
    liveDirty = false;
  }
  requestAnimationFrame(renderLiveLoop);
}

window.addEventListener('resize', () => {
  liveDirty = true;
  if (lastResult && lastResult.filtered_window) drawSnapshot(lastResult.filtered_window, lastResult.status === 'ok');
  else drawEmptySnap();
});

checkHealth();
drawEmptySnap();
liveDirty = true;
requestAnimationFrame(renderLiveLoop);
</script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    return Response(INDEX_HTML, mimetype="text/html; charset=utf-8")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8501"))
    print(f"Starting Project PRANA Real-Time Server on http://0.0.0.0:{port}")
    print(f"Model loaded: {load_prana_model() is not None} | NeuroKit2: {HAS_NK} | sklearn: {SKLEARN_VER}")
    app.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False)
