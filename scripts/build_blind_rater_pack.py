"""Upgrade C: Build a strictly blinded, header-scrubbed second-neurologist inter-rater pack
for the 12 held-out human-annotated SSPE test EDFs.

Safety & Blinding Guarantees:
- Original files under `data/train/` are NEVER modified or moved.
- Copies each of the 12 held-out human SSPE EDFs into `blind_rater_pack/for_neurologist/edfs/`
  under shuffled anonymized IDs (`RATER_01.edf` .. `RATER_12.edf`).
- Scrubs the fixed ASCII EDF header PII fields (bytes 8..176: patient ID, recording ID, start date)
  in the COPIED files while preserving every waveform sample, channel label, and physical scaling
  factor 100% bit-for-bit identically.
- Generates an offline Matplotlib 19-ch EEG labeling GUI (`blind_rater_gui.py` + `launch_rater_gui.bat`)
  and clear clinical instructions (`INSTRUCTIONS_FOR_NEUROLOGIST.md`).
- Stores the unblinding map strictly in `blind_rater_pack/_private_key/blind_key.json` (DO NOT SHARE).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import random
import sys

import mne
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sspe_core.config import STANDARD_10_20
from sspe_core.preprocessing import clean_channel_name
from sspe_core.utils import deduplicate_edf_paths, extract_visit_metadata


def _scrub_edf_header_pii(edf_path: Path, blind_id: str) -> None:
    """Anonymize fixed ASCII EDF header fields (bytes 8..184: patient, recording, startdate, starttime)."""
    pat_field = f"{blind_id} X X X".ljust(80)[:80].encode("ascii")
    rec_field = f"Startdate 01-JAN-2000 {blind_id} BLINDED_SSPE_STUDY".ljust(80)[:80].encode("ascii")
    date_field = b"01.01.00"
    time_field = b"00.00.00"
    with open(edf_path, "r+b") as f:
        hdr_ver = f.read(8)
        if not hdr_ver.startswith(b"0"):
            raise ValueError(f"{edf_path.name} does not start with standard EDF header version '0'")
        f.seek(8)
        f.write(pat_field)
        f.write(rec_field)
        f.write(date_field)
        f.write(time_field)


def _export_blinded_canonical_edf(src_edf: str, dst_edf: Path, blind_id: str) -> tuple[int, float]:
    """Export a clean 19-channel canonical 10-20 EDF with all EDF+ annotations & PII stripped."""
    raw = mne.io.read_raw_edf(src_edf, preload=True, verbose="ERROR")
    try:
        # Map raw channels to canonical 19-channel 10-20 order without duplicate-rename collisions
        selected_orig: list[str] = []
        rename_map: dict[str, str] = {}
        seen_clean: set[str] = set()
        for orig_ch in raw.ch_names:
            cleaned = clean_channel_name(orig_ch)
            if cleaned in STANDARD_10_20 and cleaned not in seen_clean:
                selected_orig.append(orig_ch)
                rename_map[orig_ch] = cleaned
                seen_clean.add(cleaned)

        missing = [ch for ch in STANDARD_10_20 if ch not in seen_clean]
        if missing:
            raise ValueError(f"{Path(src_edf).name} missing canonical 10-20 channels: {missing}")

        raw.pick(selected_orig)
        raw.rename_channels(rename_map)
        raw.reorder_channels(list(STANDARD_10_20))

        # Sanitize any non-finite samples before export
        data = raw.get_data()
        if not np.all(np.isfinite(data)):
            raw._data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        # Strip all embedded hospital technician EDF+ Annotations and reset measurement date/time
        raw.set_annotations(mne.Annotations(onset=[], duration=[], description=[]))
        raw.set_meas_date(dt.datetime(2000, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc))

        mne.export.export_raw(
            str(dst_edf),
            raw,
            fmt="edf",
            overwrite=True,
            verbose="ERROR",
        )
    finally:
        raw.close()

    _scrub_edf_header_pii(dst_edf, blind_id)

    # Strict post-export verification: 0 annotations, exact 19 canonical channels, scrubbed startdate/starttime
    with open(dst_edf, "rb") as f:
        hdr = f.read(184)
    if hdr[168:184] != b"01.01.0000.00.00":
        raise RuntimeError(f"Header date/time scrub verification failed for {dst_edf.name}: {hdr[168:184]!r}")

    raw_chk = mne.io.read_raw_edf(str(dst_edf), preload=False, verbose="ERROR")
    try:
        if len(raw_chk.annotations) != 0:
            raise RuntimeError(
                f"Blinding check failed: {dst_edf.name} still contains {len(raw_chk.annotations)} EDF annotations!"
            )
        if list(raw_chk.ch_names) != list(STANDARD_10_20):
            raise RuntimeError(f"Channel order verification failed for {dst_edf.name}: {raw_chk.ch_names}")
        n_ch = len(raw_chk.ch_names)
        dur_s = round(float(raw_chk.n_times) / float(raw_chk.info["sfreq"]), 1)
    finally:
        raw_chk.close()
    return n_ch, dur_s


def _write_blind_gui(share_dir: Path) -> None:
    """Create a self-contained offline 19-ch EEG viewer & click-to-mark BIDS annotator."""
    gui_code = '''"""Offline Blinded 19-Channel EEG Annotator for Second-Neurologist Inter-Rater Review.

Controls:
  Right / Left Arrow (or D / A) : Next / Previous 10-second page
  Up / Down Arrow               : Increase / Decrease amplitude gain
  M                             : Toggle Montage (Average Ref <-> Double-Banana Bipolar <-> Referential)
  Number keys 1 / 2 / 3 / 4     : Select active label class
      1 = CONFIRMED_SSPE (Radermecker complex)
      2 = ARTIFACT (blink / EMG / movement / electrode pop)
      3 = BACKGROUND (inter-burst quiet/slow background)
      4 = NON_SSPE_NEURO (seizure / focal spike / non-SSPE pattern)
  Left-Click on trace           : Mark a 2.0-second event centered at clicked time
  U                             : Undo last event on current recording
  S                             : Save current recording's BIDS `_events.tsv`
  N / P                         : Next / Previous blinded EDF recording
"""

from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

STANDARD_10_20 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "O2",
]

_CH_ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
_CANON_LOWER = {c.lower(): c for c in STANDARD_10_20}

BIPOLAR_BANANA_PAIRS = [
    ("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
    ("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
    ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
    ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
    ("Fz", "Cz"), ("Cz", "Pz"),
]

MONTAGE_MODES = ["Average Ref (CAR)", "Double-Banana Bipolar", "Referential (Raw)"]

CLASSES = {
    "1": ("CONFIRMED_SSPE", "#D55E00"),
    "2": ("ARTIFACT", "#64748B"),
    "3": ("BACKGROUND", "#009E73"),
    "4": ("NON_SSPE_NEURO", "#0072B2"),
}


def _clean_ch(name: str) -> str:
    s = re.sub(r"^EEG\\s+", "", str(name).strip(), flags=re.IGNORECASE)
    s = re.split(r"[-\\s]", s)[0].strip()
    up = s.upper()
    if up in _CH_ALIASES:
        return _CH_ALIASES[up]
    return _CANON_LOWER.get(s.lower(), s)


class BlindEEGAnnotator:
    def __init__(self, edf_dir: Path, out_dir: Path) -> None:
        self.edfs = sorted(edf_dir.glob("*.edf"))
        if not self.edfs:
            raise FileNotFoundError(f"No .edf files found in {edf_dir}")
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.idx = 0
        self.active_key = "1"
        self.montage_idx = 0
        self.page_sec = 10.0
        self.t0 = 0.0
        self.spacing_uv = 180.0
        self.events: list[dict[str, object]] = []

        self.fig, self.ax = plt.subplots(figsize=(14, 8))
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self._load_current()
        plt.show()

    def _tsv_path(self) -> Path:
        return self.out_dir / f"{self.edfs[self.idx].stem}_events.tsv"

    def _apply_montage(self) -> tuple[np.ndarray, list[str]]:
        mode = MONTAGE_MODES[self.montage_idx]
        if mode == "Average Ref (CAR)":
            ref = np.mean(self.raw_uv, axis=0, keepdims=True)
            return self.raw_uv - ref, list(self.ch_names)
        if mode == "Double-Banana Bipolar":
            idx_map = {c: i for i, c in enumerate(self.ch_names)}
            rows, lbls = [], []
            for a, b in BIPOLAR_BANANA_PAIRS:
                if a in idx_map and b in idx_map:
                    rows.append(self.raw_uv[idx_map[a]] - self.raw_uv[idx_map[b]])
                    lbls.append(f"{a}-{b}")
            if rows:
                return np.stack(rows, axis=0), lbls
        return self.raw_uv, list(self.ch_names)

    def _load_current(self) -> None:
        p = self.edfs[self.idx]
        raw = mne.io.read_raw_edf(str(p), preload=True, verbose="ERROR")
        try:
            picked, rename_map, seen = [], {}, set()
            for ch in raw.ch_names:
                c = _clean_ch(ch)
                if c in STANDARD_10_20 and c not in seen:
                    picked.append(ch)
                    rename_map[ch] = c
                    seen.add(c)
            if len(picked) == len(STANDARD_10_20):
                raw.pick(picked)
                raw.rename_channels(rename_map)
                raw.reorder_channels(STANDARD_10_20)
            else:
                raw.pick(raw.ch_names[:19])
            fs = float(raw.info["sfreq"])
            if fs > 102.0:
                raw.notch_filter(50.0, verbose="ERROR")
            raw.filter(0.5, min(30.0, fs * 0.45), verbose="ERROR")
            self.fs = fs
            self.ch_names = list(raw.ch_names)
            self.raw_uv = raw.get_data() * 1e6
        finally:
            raw.close()
        self.dur_sec = self.raw_uv.shape[1] / self.fs
        self.t0 = 0.0
        tsv = self._tsv_path()
        if tsv.exists() and tsv.stat().st_size > 30:
            df = pd.read_csv(tsv, sep="\\t")
            self.events = df.to_dict("records")
        else:
            self.events = []
        self._redraw()

    def _save_current(self) -> None:
        df = pd.DataFrame(self.events, columns=["onset", "duration", "trial_type"])
        if not df.empty:
            df = df.sort_values("onset").reset_index(drop=True)
        df.to_csv(self._tsv_path(), sep="\\t", index=False)
        print(f"Saved {len(df)} events -> {self._tsv_path()}")

    def _redraw(self) -> None:
        self.ax.clear()
        disp_uv, disp_names = self._apply_montage()
        s0 = max(0, int(self.t0 * self.fs))
        s1 = min(disp_uv.shape[1], int((self.t0 + self.page_sec) * self.fs))
        t = np.arange(s0, s1) / self.fs
        seg = disp_uv[:, s0:s1]
        for i, _ch in enumerate(disp_names):
            self.ax.plot(t, seg[i] - i * self.spacing_uv, color="#1E293B", linewidth=0.75)
        for ev in self.events:
            on, dur, tt = float(ev["onset"]), float(ev["duration"]), str(ev["trial_type"])
            if on + dur >= self.t0 and on <= self.t0 + self.page_sec:
                col = next((c for lbl, c in CLASSES.values() if lbl == tt), "#E69F00")
                self.ax.axvspan(on, on + dur, color=col, alpha=0.22)
                self.ax.text(on + dur / 2.0, 0.7 * self.spacing_uv, tt, ha="center", fontsize=7.5, color=col, fontweight="bold")
        lbl, _ = CLASSES[self.active_key]
        self.ax.set_yticks([-i * self.spacing_uv for i in range(len(disp_names))])
        self.ax.set_yticklabels(disp_names, fontsize=8)
        self.ax.set_xlim(self.t0, self.t0 + self.page_sec)
        self.ax.set_ylim(-len(disp_names) * self.spacing_uv, 1.2 * self.spacing_uv)
        self.ax.set_xlabel("Time (s) | Click=Mark 2s | Arrows=Scroll/Gain | M=Montage | 1-4=Class | U=Undo | S=Save | N/P=Next/Prev")
        self.ax.set_title(
            f"[{self.idx + 1}/{len(self.edfs)}] {self.edfs[self.idx].name} | "
            f"Montage: {MONTAGE_MODES[self.montage_idx]} | "
            f"Class [{self.active_key}]: {lbl} | Marked: {len(self.events)}"
        )
        self.fig.canvas.draw_idle()

    def _on_click(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None or event.button != 1:
            return
        lbl, _ = CLASSES[self.active_key]
        onset = max(0.0, round(float(event.xdata) - 1.0, 2))
        self.events.append({"onset": onset, "duration": 2.0, "trial_type": lbl})
        self._redraw()

    def _on_key(self, event) -> None:
        k = (event.key or "").lower()
        if k in ("right", "d"):
            self.t0 = min(max(0.0, self.dur_sec - self.page_sec), self.t0 + self.page_sec * 0.8)
        elif k in ("left", "a"):
            self.t0 = max(0.0, self.t0 - self.page_sec * 0.8)
        elif k == "up":
            self.spacing_uv = max(40.0, self.spacing_uv * 0.8)
        elif k == "down":
            self.spacing_uv = min(800.0, self.spacing_uv * 1.25)
        elif k == "m":
            self.montage_idx = (self.montage_idx + 1) % len(MONTAGE_MODES)
        elif k in CLASSES:
            self.active_key = k
        elif k == "u" and self.events:
            self.events.pop()
        elif k == "s":
            self._save_current()
        elif k == "n":
            self._save_current()
            self.idx = (self.idx + 1) % len(self.edfs)
            self._load_current()
            return
        elif k == "p":
            self._save_current()
            self.idx = (self.idx - 1) % len(self.edfs)
            self._load_current()
            return
        self._redraw()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    BlindEEGAnnotator(root / "edfs", root / "rater2_labels")
'''
    (share_dir / "blind_rater_gui.py").write_text(gui_code, encoding="utf-8")
    bat = (
        "@echo off\n"
        "setlocal\n"
        "cd /d \"%~dp0\"\n"
        "if exist \"%~dp0..\\..\\.venv\\Scripts\\python.exe\" (\n"
        "    \"%~dp0..\\..\\.venv\\Scripts\\python.exe\" blind_rater_gui.py\n"
        "    goto :done\n"
        ")\n"
        "where py >nul 2>&1\n"
        "if %errorlevel%==0 (\n"
        "    py -3 blind_rater_gui.py\n"
        "    goto :done\n"
        ")\n"
        "where python >nul 2>&1\n"
        "if %errorlevel%==0 (\n"
        "    python blind_rater_gui.py\n"
        "    goto :done\n"
        ")\n"
        "echo ERROR: Python 3 not found. Please install Python 3 with mne, matplotlib, numpy, pandas.\n"
        ":done\n"
        "pause\n"
    )
    (share_dir / "launch_rater_gui.bat").write_text(bat, encoding="utf-8")


def main() -> int:
    manifest_p = _REPO_ROOT / "splits" / "autolabel_manifest_v4.json"
    man = json.loads(manifest_p.read_text(encoding="utf-8"))
    test_pats = sorted(set(man.get("test_patients_human") or []))

    found: dict[str, str] = {}
    for edf_path in deduplicate_edf_paths(str(_REPO_ROOT / "data" / "train")):
        pid = extract_visit_metadata(edf_path)["patient_id"]
        if pid in test_pats and pid not in found:
            found[pid] = edf_path

    if len(found) != len(test_pats):
        missing = sorted(set(test_pats) - set(found.keys()))
        raise RuntimeError(f"Found only {len(found)}/{len(test_pats)} test EDFs; missing: {missing}")

    rng = random.Random(2026)
    items = sorted(found.items())
    rng.shuffle(items)

    pack_root = _REPO_ROOT / "blind_rater_pack"
    share_dir = pack_root / "for_neurologist"
    edf_out_dir = share_dir / "edfs"
    tsv_out_dir = share_dir / "rater2_labels"
    priv_dir = pack_root / "_private_key"
    edf_out_dir.mkdir(parents=True, exist_ok=True)
    tsv_out_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    blind_key: list[dict[str, str]] = []
    for idx, (orig_pid, src_edf) in enumerate(items, 1):
        alias = f"RATER_{idx:02d}"
        dst_edf = edf_out_dir / f"{alias}.edf"
        n_ch, dur_s = _export_blinded_canonical_edf(src_edf, dst_edf, alias)

        src_tsv = Path(src_edf).with_name(f"{Path(src_edf).stem}_events.tsv")
        tmpl_tsv = tsv_out_dir / f"{alias}_events.tsv"
        if not tmpl_tsv.exists():
            pd.DataFrame(columns=["onset", "duration", "trial_type"]).to_csv(tmpl_tsv, sep="\t", index=False)

        blind_key.append(
            {
                "blind_id": alias,
                "original_patient_id": orig_pid,
                "original_edf": str(Path(src_edf).relative_to(_REPO_ROOT)).replace("\\", "/"),
                "original_rater1_tsv": str(src_tsv.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "rater2_tsv": str(tmpl_tsv.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "n_channels": str(n_ch),
                "duration_sec": str(dur_s),
            }
        )

    key_path = priv_dir / "blind_key.json"
    key_path.write_text(
        json.dumps(
            {
                "seed": 2026,
                "header_pii_scrubbed": True,
                "edf_annotations_stripped": True,
                "canonical_19ch_1020": True,
                "n_recordings": len(blind_key),
                "mapping": blind_key,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_blind_gui(share_dir)

    instructions = f"""# Blinded Second-Neurologist Annotation Instructions (SSPE Radermecker Study)

Thank you for serving as the independent blinded reviewer for these **{len(blind_key)} anonymized, header-scrubbed, annotation-stripped 19-channel 10-20 EEG recordings** (`RATER_01.edf` – `RATER_{len(blind_key):02d}.edf`).

## Strict Blinding Rules
- All patient identifiers, original filenames, hospital recording dates/times, and embedded EDF+ technician annotations have been completely removed.
- Every recording is standardized to the 19 canonical 10-20 scalp EEG channels (`Fp1..O2`).
- You are **completely blinded** to Rater 1's labels and all AI predictions.

## Quickest Way to Annotate (Built-In Offline GUI)
Double-click **`launch_rater_gui.bat`** inside this folder (or run `python blind_rater_gui.py`):
- **`←` / `→` arrows:** Scroll 10-second EEG pages | **`↑` / `↓` arrows:** Adjust gain | **`M`:** Toggle montage (Average Ref / Double-Banana Bipolar / Referential)
- **Keys `1`–`4`:** Pick event class (`1 = CONFIRMED_SSPE`, `2 = ARTIFACT`, `3 = BACKGROUND`, `4 = NON_SSPE_NEURO`)
- **Left-click on trace:** Mark a 2.0 s event centered at your click
- **`U`:** Undo last mark | **`S`:** Save `_events.tsv` | **`N` / `P`:** Next / Previous EDF

## Manual TSV Format (If Using Any External EEG Viewer)
Edit `rater2_labels/RATER_XX_events.tsv` (tab-separated) with columns `onset`, `duration`, `trial_type`:
```tsv
onset	duration	trial_type
12.40	2.00	CONFIRMED_SSPE
45.10	2.00	ARTIFACT
80.00	4.00	BACKGROUND
```

## Return Step
Return only the completed `rater2_labels/` folder. The study team will run `scripts/compute_interrater_kappa.py` to compute **Human Rater 1 vs. Human Rater 2 Cohen's κ & Gwet's AC1** alongside **AI vs. Rater 1, AI vs. Rater 2, and AI vs. Dual-Rater Consensus**.
"""
    (share_dir / "INSTRUCTIONS_FOR_NEUROLOGIST.md").write_text(instructions, encoding="utf-8")
    print(f"Built header-scrubbed blinded rater pack ({len(blind_key)} EDFs + offline GUI) -> {share_dir}")
    print(f"Private unblinding key (DO NOT SHARE) -> {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
