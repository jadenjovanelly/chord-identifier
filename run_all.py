# Run the whole pipeline in order. Downloading and the ablations are slow, so they only run when asked.
#   python run_all.py                scripts 02-07 and 09-12 (needs GuitarSet; about 15 minutes)
#   python run_all.py --download     download GuitarSet first (annotations, mic and pickup audio)
#   python run_all.py --ablations    also rerun every ablation in 08 (several hours)
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent / "scripts"

steps = []
if "--download" in sys.argv:
    steps.append(["01_download.py", "--with-pickup"])
steps += [["02_build_segments.py"], ["03_extract_features.py"], ["04_run_baselines.py"],
          ["05_run_models.py", "svm"], ["05_run_models.py", "mlp"], ["06_run_robustness.py"], ["07_fallback.py"]]
if "--ablations" in sys.argv:
    for condition in ["mean12", "wider_grid", "learning_rate", "no_fifth", "rotation"]:
        for model in ["svm", "mlp"]:
            if not (condition == "learning_rate" and model == "svm"):
                steps.append(["08_ablations.py", condition, model])
steps += [["09_analysis.py"], ["10_make_figures.py"], ["11_summarize.py"], ["12_train_demo_model.py"]]

for step in steps:
    print("\n=== " + " ".join(step), flush=True)
    # stop at the first script that fails
    subprocess.run([sys.executable, str(SCRIPTS / step[0]), *step[1:]], check=True)
print("\nall steps finished")
