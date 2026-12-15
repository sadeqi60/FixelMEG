"""Validate the EEG readers (fxcore::eegio, EEGLAB .fdt) against MNE-Python.

usage: python val_eegio.py path/to/fxcli path/to/mne-testing-data
"""
import json, subprocess, sys, os, tempfile
import numpy as np
import mne

CLI, D = sys.argv[1], sys.argv[2]
tmp = tempfile.mkdtemp()
cases = [
    ("edf", [f"{D}/EDF/test_reduced.edf"], lambda: mne.io.read_raw_edf(f"{D}/EDF/test_reduced.edf", preload=True, verbose=False)),
    ("edf", [f"{D}/EDF/test_edf_overlapping_annotations.edf"], lambda: mne.io.read_raw_edf(f"{D}/EDF/test_edf_overlapping_annotations.edf", preload=True, verbose=False)),
    ("edf", [f"{D}/BDF/test_generator_2.bdf"], lambda: mne.io.read_raw_bdf(f"{D}/BDF/test_generator_2.bdf", preload=True, verbose=False)),
    ("edf", [f"{D}/EDF/test_generator_2.edf"], lambda: mne.io.read_raw_edf(f"{D}/EDF/test_generator_2.edf", preload=True, verbose=False)),
    ("vhdr", [f"{D}/Brainvision/test_NO.vhdr", f"{D}/Brainvision/test_NO.eeg", f"{D}/Brainvision/test_NO.vmrk"], lambda: mne.io.read_raw_brainvision(f"{D}/Brainvision/test_NO.vhdr", preload=True, verbose=False)),
    ("vhdr", [f"{D}/Brainvision/Analyzer_nV_Export.vhdr", f"{D}/Brainvision/Analyzer_nV_Export.eeg", f"{D}/Brainvision/Analyzer_nV_Export.vmrk"], lambda: mne.io.read_raw_brainvision(f"{D}/Brainvision/Analyzer_nV_Export.vhdr", preload=True, verbose=False)),
    ("set", [f"{D}/EEGLAB/test_raw.set", f"{D}/EEGLAB/test_raw.fdt"], lambda: mne.io.read_raw_eeglab(f"{D}/EEGLAB/test_raw.set", preload=True, verbose=False)),
]
rep = {}
for kind, files, ref in cases:
    out = os.path.join(tmp, "d.bin")
    hdr = json.loads(subprocess.run([CLI, "eegread", kind, *files, out], check=True, capture_output=True, text=True).stdout)
    x = np.fromfile(out, "<f4").reshape(len(hdr["names"]), -1)
    raw = ref()
    names = [n for n in raw.ch_names]
    # compare channels present in both (MNE may rename / drop annotation channels)
    common = [n for n in names if n in hdr["names"]]
    if len(common) < len(names) and len(names) == len(hdr["names"]):  # names differ (e.g. EEGLAB labels): compare by position
        y, xi, common = raw.get_data(), x, names
    else:
        y = raw.get_data(picks=common)
        xi = x[[hdr["names"].index(n) for n in common]]
    sc = np.max(np.abs(y), axis=1, keepdims=True); sc[sc == 0] = 1
    err = float(np.max(np.abs(xi - y) / sc))
    ev_mne = mne.events_from_annotations(raw, verbose=False)[0] if len(raw.annotations) else np.zeros((0, 3))
    rep[os.path.basename(files[0])] = {
        "sfreq": [hdr["sfreq"], float(raw.info["sfreq"])], "n_times": [hdr["n_times"], int(raw.n_times)],
        "channels_matched": f"{len(common)}/{len(names)}", "max_rel_err_per_channel": err,
        "n_events": [len(hdr["events"]), int(len(ev_mne))],
        "event_samples_equal": bool(len(ev_mne) == len(hdr["events"]) and np.all(np.sort([e[0] for e in hdr["events"]]) == np.sort(ev_mne[:, 0]))) if len(ev_mne) else None,
    }
print(json.dumps(rep, indent=1))
json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_eegio.json"), "w"), indent=1)
