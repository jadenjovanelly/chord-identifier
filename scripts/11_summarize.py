# Write results/SUMMARY.md: every number used in the reports, with the file it comes from.
# Reads the saved results only; nothing is recomputed here.
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR


def load(name):
    path = RESULTS_DIR / f"{name}.json"
    return json.load(open(path)) if path.exists() else None


def pm(r, key):
    return f"{r[key + '_mean']:.3f} +- {r[key + '_std']:.3f}"


def pct(pair):
    return f"{100 * pair[0]:.0f}% +- {100 * pair[1]:.0f}%"


def wins(folds, main_folds):
    # players where this version scores higher macro-F1 than the main system
    return sum(f["macro_f1"] > m["macro_f1"] + 1e-9 for f, m in zip(folds, main_folds))


def better_same_worse(folds, main_folds):
    # per-player comparison with the main system: "better / same / worse"
    worse = sum(f["macro_f1"] < m["macro_f1"] - 1e-9 for f, m in zip(folds, main_folds))
    better = wins(folds, main_folds)
    return f"{better} / {len(folds) - better - worse} / {worse}"


seg, base, svm, mlp = load("segments"), load("baselines"), load("svm_mic"), load("mlp_mic")
ana, rob, abl, fb = load("analysis"), load("robustness"), load("ablations"), load("fallback")
main = {"svm": svm, "mlp": mlp}

lines = [
    "# Results Summary",
    "",
    "Written by `scripts/11_summarize.py` from the files in `results/`. Every number in the reports should appear here.",
    "",
    "## Data (`segments.json`, `dropped_labels.csv`)",
    "",
    f"- Comping tracks: {seg['n_comp_tracks']}",
    f"- Segments in the dataset: {seg['n_segments']}",
    f"- Segments left out: {sum(seg['dropped'].values())} (power chords `(1,5)`: {seg['dropped'].get('dropped_(1,5)', 0)})",
    f"- Segments per class: {min(seg['class_counts'].values())} to {max(seg['class_counts'].values())}",
    f"- Segments per player: {min(seg['segments_per_player'].values())} to {max(seg['segments_per_player'].values())}",
    "",
    "## Main results, mic audio (`baselines.json`, `svm_mic.json`, `mlp_mic.json`)",
    "",
    "| System | Accuracy | Macro-F1 |",
    "|:--|:--|:--|",
    f"| Template matching | {pm(base['mic']['template'], 'acc')} | {pm(base['mic']['template'], 'f1')} |",
    f"| SVM | {pm(svm, 'acc')} | {pm(svm, 'f1')} |",
    f"| MLP | {pm(mlp, 'acc')} | {pm(mlp, 'f1')} |",
    "",
    "Macro-F1 per held-out player (0-5):",
    "",
    "- Template: " + ", ".join("%.3f" % f["macro_f1"] for f in base["mic"]["template"]["folds"]),
    "- SVM: " + ", ".join("%.3f" % f["macro_f1"] for f in svm["folds"]),
    "- MLP: " + ", ".join("%.3f" % f["macro_f1"] for f in mlp["folds"]),
    f"- MLP higher than SVM on {wins(mlp['folds'], svm['folds'])} of 6 players",
    "",
    "## Tuning, inner cross-validation averaged over the 6 folds (`analysis.json`)",
    "",
    "SVM, RBF kernel, gamma = 0.01, train / validation macro-F1 vs. C:",
    "",
]
lines += [f"- C = {c}: {v['train_f1']:.3f} / {v['val_f1']:.3f}" for c, v in ana["svm_C_sweep"].items()]
lines += [f"- best linear: {ana['svm_linear_best']['val_f1']:.3f} validation; "
          f"best RBF: {ana['svm_rbf_best']['val_f1']:.3f} validation",
          "", "MLP, train / validation macro-F1 vs. hidden size (best L2 strength for each):", ""]
lines += [f"- {h}: {v['train_f1']:.3f} / {v['val_f1']:.3f} (alpha {v['alpha']})" for h, v in ana["mlp_width_sweep"].items()]

if abl:
    lines += ["", "## Ablations (`ablations.json`)", "",
              "One change at a time, same protocol and test segments as the main results. "
              "The last column compares each held-out player's macro-F1 with the main system.", "",
              "| Change | Model | Accuracy | Macro-F1 | Players better / same / worse |", "|:--|:--|:--|:--|:--|"]
    for m in ["svm", "mlp"]:
        lines.append(f"| main system (24 values) | {m} | {pm(main[m], 'acc')} | {pm(main[m], 'f1')} | - |")
    for cond, models in abl.items():
        for m, r in models.items():
            lines.append(f"| {cond} | {m} | {pm(r, 'acc')} | {pm(r, 'f1')} | {better_same_worse(r['folds'], main[m]['folds'])} |")

lines += ["", "## Error types (`analysis.json`, pooled held-out predictions)", ""]
for name in ["template", "svm", "mlp"]:
    e = ana[f"{name}_errors"]
    lines.append(f"- {name}: {e['total']} errors; same-root major/minor {e['same_root']} "
                 f"({e['same_root'] / e['total']:.0%}); relative major/minor {e['relative']} "
                 f"({e['relative'] / e['total']:.0%})")

r = ana["rootless"]
lines += ["", f"## Chords labeled without their root ({r['segments']} of {seg['n_segments']} segments, pooled accuracy)", "",
          "| Model | All | Rootless only | Without rootless | Errors on rootless |", "|:--|:--|:--|:--|:--|"]
for name in ["svm", "mlp"]:
    e = r[name]
    lines.append(f"| {name} | {e['acc_all']:.3f} | {e['acc_rootless']:.3f} | {e['acc_without_rootless']:.3f} "
                 f"| {e['errors_rootless']} of {e['errors_all']} |")

if rob:
    lines += ["", "## Mic vs. pickup (`robustness.json`)", "",
              "| Model | Train -> test | Accuracy | Macro-F1 |", "|:--|:--|:--|:--|"]
    for m, conds in rob.items():
        for cond, res in conds.items():
            lines.append(f"| {m} | {cond} | {pm(res, 'acc')} | {pm(res, 'f1')} |")
    if "pickup" in base:
        t = base["pickup"]["template"]
        lines += ["", f"Template matching on pickup audio: accuracy {pm(t, 'acc')}, macro-F1 {pm(t, 'f1')}"]

if fb:
    lines += ["", "## \"Not recognized\" fallback, MLP (`fallback.json`)", "",
              f"Known segments {fb['n_known']}; unknown segments {fb['n_unknown']}, of which {fb['n_unknown_scored']} "
              "are scored (chords with only the fifth left out are ambiguous, so they are reported but not scored).",
              "Thresholds, players 0-5: " + ", ".join("%.2f" % f["threshold"] for f in fb["folds"]), "",
              "| | Right answer overall | Known chords named | Accuracy when named | Unknown chords rejected | Wrong chord named |",
              "|:--|:--|:--|:--|:--|:--|"]
    for label, key in [("No fallback", "no_fallback"), ("With fallback", "fallback")]:
        lines.append(f"| {label} | " + " | ".join(pct(fb[key][k]) for k in [
            "right_overall", "known_named", "acc_named", "unknown_rejected", "wrong_name"]) + " |")
    better = sum(f["fallback"]["right_overall"] > f["no_fallback"]["right_overall"] for f in fb["folds"])
    lines += ["", f"Right answer overall is higher with the fallback on {better} of 6 players.", "",
              "| Unknown chord type | Segments | Answered \"not recognized\" |", "|:--|--:|--:|"]
    lines += [f"| {t} | {d['segments']} | {d['share']:.0%} |" for t, d in fb["not_recognized_by_type"].items()]
    lines += ["", "## Reliability of each chord, MLP without fallback (`fallback.json`, pooled held-out predictions)", "",
              f"Reliable: F1 >= 0.80; fair: 0.60-0.80; weak: below 0.60. Recall: major {fb['recall_major']:.0%}, "
              f"minor {fb['recall_minor']:.0%}.", "",
              "| Chord | Segments | Precision | Recall | F1 | Rating |", "|:--|--:|--:|--:|--:|:--|"]
    lines += [f"| {c['chord']} | {c['segments']} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.2f} | {c['rating']} |"
              for c in fb["chords"]]

lines += ["", "## Example chords for the report figure (`analysis.json`)", "",
          "Rule: the MLP's most confident held-out case of each kind.", "",
          "| Kind | Track | Time (s) | Label | True | MLP | Confidence | Root left out |", "|:--|:--|:--|:--|:--|:--|:--|:--|"]
lines += [f"| {e['kind']} | {e['track']} | {e['start']:.1f}-{e['end']:.1f} | `{e['label']}` | {e['true']} | {e['pred']} "
          f"| {e['confidence']:.3f} | {'yes' if e['rootless'] else 'no'} |" for e in ana["examples"]]

(RESULTS_DIR / "SUMMARY.md").write_text("\n".join(lines) + "\n")
print("wrote results/SUMMARY.md")
