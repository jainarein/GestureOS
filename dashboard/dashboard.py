"""
dashboard/dashboard.py

A lightweight local web dashboard showing live recognition status:
current gesture, confidence, FPS, active action, and recent gesture
history. Runs alongside the recognition loop in main.py.

Open http://127.0.0.1:8765 while GestureOS is running.
"""

import threading

from flask import Flask, jsonify, render_template_string

from utils.logger import GestureLogger

app = Flask(__name__)
_status = {"gesture": None, "confidence": 0.0, "action": None, "fps": 0.0}
_logger = GestureLogger()

PAGE = """
<!doctype html>
<html>
<head>
  <title>GestureOS Dashboard</title>
  <meta http-equiv="refresh" content="1">
  <style>
    body { font-family: -apple-system, Arial, sans-serif; background:#0B1330; color:#fff; margin:0; padding:40px; }
    h1 { color:#17D9C4; }
    .grid { display:flex; gap:20px; flex-wrap:wrap; margin-top:20px; }
    .card { background:#121C42; border-radius:10px; padding:20px 26px; min-width:180px; }
    .label { color:#9AA2C0; font-size:12px; text-transform:uppercase; letter-spacing:1px; }
    .value { font-size:28px; font-weight:bold; margin-top:6px; }
    table { margin-top:30px; border-collapse:collapse; width:100%; max-width:700px; }
    td, th { text-align:left; padding:8px 12px; border-bottom:1px solid #2A3560; font-size:13px; }
    th { color:#17D9C4; }
  </style>
</head>
<body>
  <h1>GestureOS &mdash; Live Dashboard</h1>
  <div class="grid">
    <div class="card"><div class="label">Current Gesture</div><div class="value">{{ status.gesture or "-" }}</div></div>
    <div class="card"><div class="label">Confidence</div><div class="value">{{ "%.0f"|format((status.confidence or 0) * 100) }}%</div></div>
    <div class="card"><div class="label">Active Action</div><div class="value">{{ status.action or "-" }}</div></div>
    <div class="card"><div class="label">FPS</div><div class="value">{{ status.fps }}</div></div>
  </div>
  <table>
    <tr><th>Time</th><th>Gesture</th><th>Action</th><th>Confidence</th></tr>
    {% for row in history|reverse %}
    <tr>
      <td>{{ row.timestamp|round(1) }}</td>
      <td>{{ row.gesture }}</td>
      <td>{{ row.action }}</td>
      <td>{{ "%.0f"|format(row.confidence * 100) }}%</td>
    </tr>
    {% endfor %}
  </table>
</body>
</html>
"""


@app.route("/")
def index():
    history = _logger.tail(15)
    return render_template_string(PAGE, status=_status, history=history)


@app.route("/api/status")
def api_status():
    return jsonify(_status)


def update_status(status_dict):
    """Called by the recognition loop on every frame to keep the dashboard live."""
    _status.update(status_dict)


def run_dashboard(host="127.0.0.1", port=8765):
    """Runs the Flask app in a background thread so it doesn't block the
    recognition loop."""
    thread = threading.Thread(
        target=lambda: app.run(host=host, port=port, debug=False, use_reloader=False),
        daemon=True,
    )
    thread.start()
    print(f"[dashboard] Live at http://{host}:{port}")
