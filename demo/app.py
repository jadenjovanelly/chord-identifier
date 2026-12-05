# Live chord-recognition demo: strum a chord into the microphone and see the prediction.
#   run:  python demo/app.py   (then open http://127.0.0.1:7860)
# Needs models/demo_models.joblib from scripts/11_train_demo_model.py.
# Demo only: live accuracy is not a reported result (different guitar, room and microphone).
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import CLASS_NAMES, PITCHES
from src.data import display_name
from src.live import identify, load_models

MODELS = load_models()
LOG_FILE = Path(__file__).resolve().parent / "live_log.csv"
NOT_SET = "(not set)"
OTHER = "Something else (not one of the 24)"
LOG_COLUMNS = ["time", "played", "MLP", "confidence", "SVM", "template", "MLP correct"]
CHORDS = [display_name(c) for c in CLASS_NAMES]


def chroma_plot(mean_chroma, class_name, recognized):
    # bar chart of the 12 pitch classes, with the notes of the predicted chord highlighted
    root, is_min = divmod(CLASS_NAMES.index(class_name), 2)
    notes = [(root + k) % 12 for k in ([0, 3, 7] if is_min else [0, 4, 7])]
    colors = ["tab:orange" if i in notes else "tab:blue" for i in range(12)]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.bar(PITCHES, mean_chroma, color=colors)
    ax.set_ylabel("average energy")
    which = "" if recognized else "best guess "
    ax.set_title(f"Notes heard (orange = notes of {which}{display_name(class_name)})")
    ax.grid(True, axis="y")
    fig.tight_layout()
    plt.close(fig)
    return fig


def summary_text(log):
    rated = [row for row in log if row[1] != NOT_SET]
    if not rated:
        return "Pick the chord you are playing to keep score."
    right = sum(row[6] == "yes" for row in rated)
    return f"MLP correct on **{right} of {len(rated)}** strums where the chord was set ({right / len(rated):.0%})."


def is_correct(result, played):
    if played == NOT_SET:
        return ""
    if played == OTHER:
        # playing a chord outside the vocabulary: "not recognized" is the right answer
        return "yes" if result["mlp"] is None else "no"
    return "yes" if result["mlp"] == played else "no"


def answer_text(result, played, correct, info):
    if result["mlp"] is None:
        head = (f"## Not recognized\nBest guess **{result['mlp_guess']}**, but the MLP is only "
                f"{result['confidence']:.0%} sure (it needs {result['threshold']:.0%}).")
    else:
        head = f"## {result['mlp']}\nMLP confidence {result['confidence']:.0%}."
    if correct == "yes":
        head += " Correct."
    elif correct == "no":
        head += f" You played **{played}**."
    return (f"{head}  \nSVM: **{result['svm']}** | Template matching: **{result['template']}**  \n"
            f"Analyzed {info['length_s']:.1f} s starting {info['start_s']:.1f} s into the recording.")


def on_recording(audio, played, log):
    if audio is None:
        return None, "Record a strum first.", None, log, summary_text(log)
    sr, data = audio
    result, info = identify(MODELS, sr, data)
    if result is None:
        msg = f"Too quiet or too short (level {info['level']:.4f}). Strum louder or closer to the mic."
        return None, msg, None, log, summary_text(log)

    correct = is_correct(result, played)
    shown = result["mlp"] or "not recognized"
    row = [datetime.now().strftime("%H:%M:%S"), played, shown, f"{result['confidence']:.2f}",
           result["svm"], result["template"], correct]
    log = [row] + log
    new_file = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(LOG_COLUMNS)
        writer.writerow(row)

    plot = chroma_plot(result["mean_chroma"], result["mlp_class"], result["mlp"] is not None)
    return result["mlp_probs"], answer_text(result, played, correct, info), plot, log, summary_text(log)


def on_stream(chunk, buffer):
    # continuous mode: keep the last 3 s of audio and re-identify every half second
    if chunk is None:
        return None, "Listening...", buffer
    sr, data = chunk
    data = np.asarray(data)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if buffer is not None and buffer[0] == sr:
        data = np.concatenate([buffer[1], data])
    data = data[-3 * sr:]
    buffer = (sr, data)
    result, info = identify(MODELS, sr, data)
    if result is None:
        return None, "Listening... (strum a chord)", buffer
    head = result["mlp"] or f"Not recognized (best guess {result['mlp_guess']})"
    return result["mlp_probs"], f"## {head}\nSVM: {result['svm']} | Template: {result['template']}", buffer


with gr.Blocks(title="Guitar Chord Recognizer") as app:
    gr.Markdown(
        "# Guitar Chord Recognizer\n"
        "Strum one chord, let it ring for about 2 seconds, then stop recording. "
        "The models were trained on GuitarSet (six guitarists, room microphone) and know 24 chords: "
        "12 roots, major or minor. A 7th chord is named as its basic chord (G7 -> G). "
        "When the MLP is not confident enough it answers **Not recognized** "
        "(meant for other chord types, such as power, sus and diminished chords; it catches only some). "
        "See the README for which chords are identified reliably."
    )
    log_state = gr.State([])

    with gr.Tab("Strum and identify"):
        with gr.Row():
            with gr.Column():
                mic = gr.Audio(sources=["microphone"], type="numpy", label="Microphone")
                played = gr.Dropdown([NOT_SET] + CHORDS + [OTHER], value=NOT_SET,
                                     label="Chord I'm playing (optional, for keeping score)")
                identify_btn = gr.Button("Identify again", variant="secondary")
            with gr.Column():
                probs = gr.Label(num_top_classes=3, label="MLP: top 3 chords")
                answer = gr.Markdown("Record a strum to start.")
        plot = gr.Plot(label="Chroma of the strum")
        score = gr.Markdown(summary_text([]))
        log_table = gr.Dataframe(headers=LOG_COLUMNS, label="This session (also saved to demo/live_log.csv)")

        outputs = [probs, answer, plot, log_state, score]
        mic.stop_recording(on_recording, [mic, played, log_state], outputs).then(
            lambda log: log, log_state, log_table)
        identify_btn.click(on_recording, [mic, played, log_state], outputs).then(
            lambda log: log, log_state, log_table)

    with gr.Tab("Continuous (experimental)"):
        gr.Markdown("Keeps listening and updates about twice a second. Strum, let it ring, change chords.")
        stream_buffer = gr.State(None)
        live_mic = gr.Audio(sources=["microphone"], type="numpy", streaming=True, label="Microphone (streaming)")
        live_probs = gr.Label(num_top_classes=3, label="MLP: top 3 chords")
        live_answer = gr.Markdown("Listening...")
        live_mic.stream(on_stream, [live_mic, stream_buffer], [live_probs, live_answer, stream_buffer],
                        stream_every=0.5)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
