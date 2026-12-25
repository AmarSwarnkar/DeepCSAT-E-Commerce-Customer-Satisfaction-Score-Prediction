"""Local browser dashboard for the DeepCSAT research model."""

import argparse
import html
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from predict_local import predict

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = Path(__file__).with_name("example.json")
FIELDS = json.loads(EXAMPLE.read_text(encoding="utf-8"))
METRICS = json.loads((ROOT / "reports/evaluation/final_test_evaluation/final_metrics.json").read_text())
RELEASE = ROOT / "releases/DeepCSAT_Experiment_A_Frozen_20261223"
META = json.loads((RELEASE / "reports/experiment_metadata.json").read_text())
NETWORK_CSS = Path(__file__).with_name("network_view.css").read_text(encoding="utf-8")
NETWORK_JS = Path(__file__).with_name("network_view.js").read_text(encoding="utf-8")
EXPLANATIONS = {
    "Input validation": "Checked required fields and derived cyclical time features.",
    "Frozen preprocessing": "Encoded categories, imputed and scaled using the saved pipeline.",
    "ANN model loading": "Loaded Experiment A weights and switched the network to evaluation mode.",
    "Prediction": "Calculated five class scores and selected the highest-scoring class.",
}


def run_prediction(record):
    steps = []
    trace = []
    started = time.perf_counter()

    def completed(name):
        nonlocal started
        now = time.perf_counter()
        steps.append((name, now - started))
        started = now

    result = predict(record, on_step=completed, on_trace=trace.extend)[0]
    return result, steps, trace


def escape(value):
    return html.escape(str(value), quote=True)


def network_panel(trace, steps):
    if not trace:
        return ""
    payload = json.dumps(trace, allow_nan=False).replace("<", "\\u003c")
    timings = [(name, seconds * 1000) for name, seconds in steps]
    slowest = max(timings, key=lambda item: item[1]) if timings else ("", 0)
    maximum = max((ms for _, ms in timings), default=1) or 1
    bars = "".join(
        f'<div class="timing-row"><span>{escape(name)}</span><div class="track">'
        f'<div class="fill" style="width:{ms / maximum * 100:.2f}%"></div></div>'
        f'<span>{ms:.2f} ms</span></div>'
        for name, ms in timings
    )
    compute = "".join(
        f'<tr><td>{escape(stage["name"])}</td><td>{stage["width"]:,}</td>'
        f'<td>{stage["ms"]:.3f} ms</td></tr>'
        for stage in trace[1:]
    )
    return f"""
<section class="card network-card">
<div class="eyebrow">Live inference trace</div><h2>Inside the neural network</h2>
<p class="muted">Animated flow through the actual frozen ANN. Each column shows up to 12
values with the largest absolute magnitude. Hover over a node for its index and value.
Teal indicates positive values and orange negative values. Brightness is relative to
the largest displayed magnitude in each column. Lines illustrate sampled dense
connections and the corresponding output scores. Softmax normalizes all five logits
together. Animation speed is for explanation.</p>
<div class="network-scroll"><svg id="network-svg" viewBox="0 0 1120 350"
role="img" aria-label="Sampled neural network layers and activations"></svg></div>
<div class="network-controls"><button type="button" id="network-toggle">Play animation</button>
<label for="network-slider">Inspect stage</label>
<input id="network-slider" type="range" min="0" max="{len(trace)-1}" value="0" step="1"></div>
<p id="network-detail" class="network-detail" aria-live="polite"></p>
<div class="grid"><div><h3>Pipeline time</h3>
<p class="muted">Slowest measured stage · {escape(slowest[0])} ({slowest[1]:.2f} ms)</p>
{bars}<p class="muted">Includes file loading and trace collection where applicable.</p></div>
<div><h3>Forward-pass compute</h3><table class="compute-table">
<thead><tr><th>Layer</th><th>Values</th><th>CPU time</th></tr></thead><tbody>{compute}</tbody></table>
<p class="muted">Single-pass measurements exclude activation sampling. Timings vary between runs.
Dropout is disabled during inference and batch normalization uses saved statistics.</p></div></div>
<script id="network-data" type="application/json">{payload}</script>
<script>{NETWORK_JS}</script>
</section>"""


def render(record, result=None, steps=(), error=None, trace=()):
    inputs = []
    for name, default in FIELDS.items():
        numeric = isinstance(default, (int, float))
        kind = 'number' if numeric else 'text'
        value = record.get(name, default)
        inputs.append(
            f'<label>{escape(name.replace("_", " "))}'
            f'<input name="{escape(name)}" type="{kind}" step="any" '
            f'value="{escape(value if value is not None else "")}"></label>'
        )
    if result:
        bars = "".join(
            f'<div class="barrow"><b>{i}</b><div class="track"><div class="fill '
            f'{"winner" if i == result["predicted_csat"] else ""}" style="width:{score * 100:.2f}%"></div></div>'
            f'<span>{score:.1%}</span></div>'
            for i, score in enumerate(result["class_scores"], 1)
        )
        prediction = (
            f'<div class="score">{result["predicted_csat"]}<small> / 5</small></div>'
            f'<p class="muted">Predicted CSAT score</p><h3>Class scores</h3>{bars}'
            '<p class="muted">Softmax scores are uncalibrated and should not be treated as confidence guarantees.</p>'
        )
    else:
        prediction = '<p class="muted">Run a prediction to see the result.</p>'
    timeline = "".join(
        f'<li><strong>{escape(name)} · Complete</strong><p>{escape(EXPLANATIONS[name])} '
        f'<span class="muted">{seconds:.2f}s</span></p></li>'
        for name, seconds in steps
    )
    if not timeline:
        timeline = '<li>Waiting for a successful prediction.</li>'
    error_html = f'<p class="error">{escape(error)}</p>' if error else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepCSAT Dashboard</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fa;color:#17263c;font:15px/1.5 system-ui,Segoe UI,sans-serif}}
header{{background:#132b47;color:white;padding:30px max(5vw,24px)}}header h1{{margin:3px 0;font-size:32px}}
header p{{margin:0;color:#c6d7e8}}.eyebrow{{font-size:12px;letter-spacing:.14em;text-transform:uppercase;font-weight:700}}
main{{max-width:1320px;margin:auto;padding:24px}}h2,h3{{margin:0 0 12px}}h2{{font-size:21px}}h3{{font-size:16px}}
.grid{{display:grid;grid-template-columns:1.25fr 1fr;gap:18px;align-items:start}}.card{{background:white;border:1px solid #dce4ee;border-radius:16px;padding:22px;box-shadow:0 3px 14px #18334c0a;margin-bottom:18px}}
.metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:18px}}.metric{{background:white;border:1px solid #dce4ee;border-radius:12px;padding:16px}}
.metric b{{display:block;font-size:25px;color:#116b72}}.muted{{color:#54677c;font-size:13px}}.score{{font-size:58px;font-weight:750;color:#116b72;line-height:1}}.score small{{font-size:22px;color:#64768b}}
.barrow{{display:grid;grid-template-columns:18px 1fr 50px;gap:9px;align-items:center;margin:9px 0}}.track{{height:12px;background:#e4ebf2;border-radius:8px;overflow:hidden}}.fill{{height:100%;background:#7796b9;border-radius:8px}}.winner{{background:#118577}}
details{{margin-top:14px}}summary{{cursor:pointer;font-weight:650}}.fields{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:16px 0}}
label{{font-size:12px;color:#40536b;font-weight:600}}input{{display:block;width:100%;margin-top:4px;padding:9px;border:1px solid #c9d5e2;border-radius:8px;font:inherit;color:#17263c;background:#fbfdff}}
button{{background:#116b72;color:white;border:0;border-radius:9px;padding:11px 20px;font:inherit;font-weight:700;cursor:pointer}}button:disabled{{opacity:.7}}
ol{{padding-left:23px;margin-bottom:0}}li{{padding:5px 0}}li strong{{color:#116b72}}li p{{margin:2px 0 8px;color:#40536b;font-size:14px}}
.note{{padding:12px 15px;background:#fff5dd;border:1px solid #ead7a4;border-radius:10px;margin-bottom:18px;color:#604c20}}.error{{color:#a32c26}}
@media(max-width:760px){{.grid,.metrics{{grid-template-columns:1fr}}main{{padding:14px}}}}
{NETWORK_CSS}
.compute-table{{width:100%;border-collapse:collapse;font-size:14px}}.compute-table th,.compute-table td{{text-align:left;padding:7px;border-bottom:1px solid #dce4ee}}
</style></head><body><header><div class="eyebrow">DeepCSAT · Local research dashboard</div>
<h1>DeepCSAT: E-Commerce Customer Satisfaction Score Prediction</h1><p>Frozen ANN Experiment A · Five-class inference</p></header>
<main><div class="note">Research prototype. Final test accuracy is below the majority baseline. Use this dashboard for demonstration and aggregate exploration.</div>
<div class="metrics"><div class="metric"><span class="muted">Final test accuracy</span><b>{METRICS["accuracy"]:.2%}</b></div>
<div class="metric"><span class="muted">Balanced accuracy</span><b>{METRICS["balanced_accuracy"]:.2%}</b></div>
<div class="metric"><span class="muted">Macro F1</span><b>{METRICS["macro_f1"]:.2%}</b></div></div>
{network_panel(trace, steps)}
<div class="grid"><section><div class="card"><h2>Interaction inputs</h2>
<p class="muted">Edit the synthetic example, then run the frozen model. Fields use the processed feature format.</p>
{error_html}<form method="post" onsubmit="let b=this.querySelector('button'); b.disabled=true; b.textContent='Processing…'">
<details open><summary>Feature values</summary><div class="fields">{''.join(inputs)}</div></details>
<button type="submit">Run prediction</button></form></div></section>
<section><div class="card"><h2>Prediction result</h2>{prediction}</div>
<div class="card"><h2>Processing status</h2><ol>{timeline}</ol></div>
<div class="card"><h2>How the model was built</h2><p class="muted">Saved research workflow</p>
<ol><li><strong>Data preparation</strong><p>Clean timestamps, mark missing values and create time features.</p></li>
<li><strong>Training</strong><p>{META["training_records"]:,} training records. Dense layers 256, 128 and 64 with weighted cross-entropy and AdamW.</p></li>
<li><strong>Validation</strong><p>{META["validation_records"]:,} chronological validation records. Best epoch {META["best_epoch"]}.</p></li>
<li><strong>Final evaluation</strong><p>14,770 later records evaluated after freezing the model.</p></li></ol></div></section></div></main></body></html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    initial_result = None
    initial_steps = ()
    initial_trace = ()

    def respond(self, page):
        data = page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.respond(render(FIELDS, self.initial_result, self.initial_steps, trace=self.initial_trace))

    def do_POST(self):
        record = dict(FIELDS)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 100000:
                raise ValueError("Input is too large.")
            values = parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True)
            for name, default in FIELDS.items():
                value = values.get(name, [str(default)])[0]
                record[name] = float(value) if isinstance(default, (int, float)) and value else value
                if isinstance(default, (int, float)) and value == "":
                    record[name] = float("nan")
            result, steps, trace = run_prediction(record)
            self.respond(render(record, result, steps, trace=trace))
        except (ValueError, TypeError, KeyError) as exc:
            self.respond(render(record, error=f"Prediction could not be completed: {exc}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8501")))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    print("Loading the example prediction…", flush=True)
    (DashboardHandler.initial_result, DashboardHandler.initial_steps,
     DashboardHandler.initial_trace) = run_prediction(FIELDS)
    with HTTPServer((args.host, args.port), DashboardHandler) as server:
        browser_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        url = f"http://{browser_host}:{server.server_port}"
        print(f"DeepCSAT dashboard running at {url}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard stopped.")


if __name__ == "__main__":
    main()
