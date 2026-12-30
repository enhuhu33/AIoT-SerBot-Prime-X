import atexit
import signal
import threading
import time
import sys
from pathlib import Path
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request

from config import (
    OBSTACLE_AVOID_DIST,
    OBSTACLE_FRONT_AVOID_DIST,
    FRAME_H,
    FRAME_W,
    FIXED_QR_LIST,
    MAP_SIZE_PX,
    DWELL_TARGET_SEC,
)
from main import Runner

WEB_HOST = "0.0.0.0"
WEB_PORT = 5000
STREAM_FPS = 18
JPEG_QUALITY = 80

app = Flask(__name__)
navigator = Runner()
atexit.register(navigator.stop)


def _handle_exit_signal(signum, frame):
    try:
        navigator.stop()
    except Exception as e:
        print(f"[ERR] Loi khi tat tai nguyen: {e}")
    raise SystemExit(128 + signum)


for _signal_name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT", "SIGBREAK"):
    _signal = getattr(signal, _signal_name, None)
    if _signal is not None:
        signal.signal(_signal, _handle_exit_signal)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AIoT SerBot Prime X</title>
  <style>
    :root {
      --bg-main: #FEF9E7;
      --card-bg: #FFFDF7;
      --border-amber: #F3D179;
      --accent: #D97706;
      --accent-hover: #B45309;
      --accent-soft: #FDE68A;
      --text-dark: #292524;
      --text-muted: #78716C;
      --green: #16A34A;
      --green-bg: #DCFCE7;
      --btn-bg: #E7E5E4;
      --btn-border: #D6D3D1;
      --btn-hover: #DDD6C5;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    }

    body {
      background-color: var(--bg-main);
      color: var(--text-dark);
      min-height: 100vh;
      padding: 12px;
      display: flex;
      justify-content: center;
      align-items: center;
    }

    .app-container {
      width: 100%;
      max-width: 1020px;
      display: grid;
      grid-template-columns: 1.3fr 1fr;
      grid-template-rows: auto auto;
      gap: 12px;
      align-items: stretch;
    }

    .panel {
      background: var(--card-bg);
      border: 2px solid var(--border-amber);
      border-radius: 14px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      box-shadow: 0 3px 10px rgba(217, 119, 6, 0.08);
      min-width: 0;
    }

    .panel-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 8px;
      padding-bottom: 6px;
      border-bottom: 1px solid #F7E4A6;
      flex-shrink: 0;
    }

    .panel-title {
      font-size: 0.9rem;
      font-weight: 700;
      letter-spacing: 0.5px;
      color: var(--accent);
      text-transform: uppercase;
      white-space: nowrap;
    }

    .sensor-bar {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 6px;
      margin-top: 8px;
    }

    .sensor-card {
      background: #FFFBEB;
      border: 1px solid #FDE68A;
      border-radius: 8px;
      padding: 5px 6px;
      text-align: center;
    }

    .sensor-label {
      font-size: 0.7rem;
      color: var(--text-muted);
      font-weight: 600;
      margin-bottom: 2px;
    }

    .sensor-value {
      font-size: 0.85rem;
      font-weight: 700;
      color: var(--text-dark);
    }

    .sensor-value.danger {
      color: #DC2626;
    }

    .video-box {
      width: 100%;
      aspect-ratio: 4 / 3;
      background: #1C1917;
      border-radius: 10px;
      overflow: hidden;
    }

    .video-box img,
    .map-box img {
      width: 100%;
      height: 100%;
      object-fit: fill;
      display: block;
    }

    .map-box {
      width: 100%;
      aspect-ratio: 1 / 1;
      margin: auto 0;
      background: #EBF5FA;
      border: 1px solid #FDE68A;
      border-radius: 10px;
      overflow: hidden;
    }

    .map-pose,
    .qr-mode {
      font-size: 0.8rem;
      font-weight: 700;
      white-space: nowrap;
    }

    .mode-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 10px;
    }

    .mode-label {
      font-size: 0.88rem;
      font-weight: 700;
      color: var(--text-dark);
    }

    .mode-switch {
      display: flex;
      flex: 1;
      max-width: 240px;
      background: #FDE68A;
      border-radius: 10px;
      padding: 4px;
      gap: 4px;
    }

    .mode-btn {
      flex: 1;
      padding: 7px 10px;
      border: none;
      border-radius: 8px;
      font-weight: 700;
      font-size: 0.84rem;
      cursor: pointer;
      background: transparent;
      color: var(--text-dark);
      transition: background 0.15s, color 0.15s;
    }

    .mode-btn.active {
      background: var(--accent);
      color: #FFF;
      box-shadow: 0 2px 5px rgba(0, 0, 0, 0.15);
    }

    .mode-btn:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }

    .mode-badge {
      padding: 6px 12px;
      border-radius: 8px;
      background: var(--accent);
      color: #FFF;
      font-size: 0.84rem;
      font-weight: 700;
    }

    .btn:active:not(:disabled),
    .btn.flash-press {
      background: var(--accent-hover);
      border-color: var(--accent-hover);
      color: #FFF;
      transform: scale(0.98);
    }

    .qr-panel-body {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      flex: 1;
      gap: 8px;
    }

    .completed-box {
      flex: 1;
      min-height: 100px;
      background: #FFFBEB;
      border: 1px solid #FDE68A;
      border-radius: 10px;
      padding: 12px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      gap: 8px;
    }

    .completed-title {
      font-size: 0.8rem;
      font-weight: 700;
      color: var(--text-muted);
    }

    .qr-value {
      font-size: 1.15rem;
      font-weight: 700;
      color: var(--text-dark);
      overflow-wrap: anywhere;
    }

    .qr-btn-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
    }

    .qr-choice-btn {
      padding: 10px 6px;
      border-radius: 10px;
      border: 2px solid var(--border-amber);
      background: #FFF;
      color: var(--text-dark);
      font-size: 0.92rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 0.15s;
    }

    .qr-choice-btn:hover:not(:disabled) {
      border-color: var(--accent);
      background: #FEF3C7;
    }

    .qr-choice-btn.active {
      background: var(--accent);
      border-color: var(--accent-hover);
      color: #FFF;
      box-shadow: 0 2px 6px rgba(217, 119, 6, 0.3);
    }

    .qr-choice-btn:disabled {
      opacity: 0.42;
      cursor: not-allowed;
      background: #F5F5F4;
      border-color: #E7E5E4;
      color: #A8A29E;
    }

    .completed-list {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }

    .qr-badge {
      background: var(--green-bg);
      border: 1px solid #86EFAC;
      color: #14532D;
      font-size: 0.78rem;
      font-weight: 700;
      padding: 3px 9px;
      border-radius: 999px;
    }

    .empty-text {
      font-size: 0.8rem;
      color: var(--text-muted);
      font-style: italic;
    }

    .toast {
      position: fixed;
      bottom: 16px;
      left: 50%;
      transform: translateX(-50%);
      background: #292524;
      color: #FEF9E7;
      padding: 8px 16px;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 700;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.2s;
      z-index: 999;
    }

    .toast.show {
      opacity: 1;
    }

    .control-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      flex: 1;
    }

    .btn {
      background: var(--btn-bg);
      color: var(--text-dark);
      border: 1.5px solid var(--btn-border);
      border-radius: 10px;
      font-weight: 700;
      font-size: 0.9rem;
      cursor: pointer;
      padding: 12px 10px;
      transition: background 0.12s, border-color 0.12s, color 0.12s, transform 0.08s, box-shadow 0.12s;
    }

    .btn:hover:not(:disabled):not(.active):not(.estop-active) {
      background: var(--btn-hover);
      border-color: #C7B99E;
    }

    .btn:active:not(:disabled) {
      background: var(--accent-hover);
      border-color: var(--accent-hover);
      color: #FFF;
      transform: scale(0.98);
    }

    .btn.active {
      background: var(--accent);
      border-color: var(--accent-hover);
      color: #FFF;
      box-shadow: 0 2px 6px rgba(217, 119, 6, 0.32);
    }

    .btn.estop-active {
      background: #292524;
      border-color: #1C1917;
      color: #FFF;
      box-shadow: 0 2px 6px rgba(28, 25, 23, 0.35);
    }

    .btn:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }

    @media (max-width: 860px) {
      .app-container {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>

  <div class="app-container">
    <section class="panel">
      <div class="panel-header">
        <span class="panel-title">Camera</span>
        <span id="activeQrBadge" class="qr-mode">QR: --</span>
      </div>
      <div class="video-box">
        <img src="/video_feed" alt="SerBot Camera Stream">
      </div>
      <div class="sensor-bar">
        <div class="sensor-card">
          <div class="sensor-label">Trước</div>
          <div id="valZoneFront" class="sensor-value">-- mm</div>
        </div>
        <div class="sensor-card">
          <div class="sensor-label">Sau</div>
          <div id="valZoneRear" class="sensor-value">-- mm</div>
        </div>
        <div class="sensor-card">
          <div class="sensor-label">Cạnh trái</div>
          <div id="valZoneLeft" class="sensor-value">-- mm</div>
        </div>
        <div class="sensor-card">
          <div class="sensor-label">Cạnh phải</div>
          <div id="valZoneRight" class="sensor-value">-- mm</div>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <span class="panel-title">MAP 2D</span>
        <div>
          <span id="poseText" class="map-pose">X: 0.00m | Y: 0.00m | Yaw: 0.0°</span>
        </div>
      </div>
      <div class="map-box">
        <img src="/map_feed" alt="Bản đồ LiDAR 2D">
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <span class="panel-title">Điều Khiển Hệ Thống</span>
        <span id="stateTag" class="map-pose">STATE: IDLE</span>
      </div>
      <div class="mode-row">
        <span class="mode-label">MODE:</span>
        <div class="mode-switch">
          <button id="btnModeAuto" class="mode-btn active" onclick="setMode('AUTO')">AUTO</button>
          <button id="btnModeControl" class="mode-btn" onclick="setMode('CONTROL')">CONTROL</button>
        </div>
      </div>
      <div class="control-grid">
        <button id="btnStart" class="btn" onclick="handleStart()">START</button>
        <button id="btnStop" class="btn active" onclick="handleStop()">STOP</button>
        <button id="btnEstop" class="btn" onclick="toggleEstop()" title="Phím tắt: Space hoặc Esc">E-STOP</button>
        <button id="btnReset" class="btn" onclick="handleReset()">RESET MAP</button>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <span class="panel-title">TRACK QR</span>
        <span id="completedCount" class="qr-mode">Đã lưu: 0</span>
      </div>
      <div class="qr-panel-body">
        <div class="qr-btn-grid">
          {% for qr_name in fixed_qrs %}
          <button class="qr-choice-btn" data-qr="{{ qr_name }}" onclick="selectQr('{{ qr_name }}')" disabled>{{ qr_name }}</button>
          {% endfor %}
        </div>
        <div class="completed-box">
          <div class="completed-title">QR đạt đích:</div>
          <div id="completedQrList" class="completed-list">
            <span class="empty-text">Chưa có mã QR đạt đích</span>
          </div>
        </div>
      </div>
    </section>
  </div>

  <div id="toastMsg" class="toast" role="status" aria-live="polite"></div>

  <script>
    const FRONT_AVOID_DIST_MM = { front_avoid_dist };
    const AVOID_DIST_MM = { avoid_dist };
    let selectedMode = "AUTO";
    let controlState = "IDLE";
    let isPolling = false;
    let toastTimer = null;

    function showToast(message) {
      if (!message) return;
      const element = document.getElementById("toastMsg");
      element.textContent = message;
      element.classList.add("show");
      if (toastTimer) clearTimeout(toastTimer);
      toastTimer = setTimeout(() => element.classList.remove("show"), 2200);
    }

    function flashButton(buttonId, durationMs = 350) {
      const button = document.getElementById(buttonId);
      if (!button) return;
      button.classList.add("flash-press");
      setTimeout(() => button.classList.remove("flash-press"), durationMs);
    }

    function updateControlButtons(state) {
      const btnStart = document.getElementById("btnStart");
      const btnStop = document.getElementById("btnStop");
      const btnEstop = document.getElementById("btnEstop");
      const btnReset = document.getElementById("btnReset");

      const isRunning = state === "AUTO" || state === "CONTROL";
      const isIdle = state === "IDLE";
      const isEstop = state === "ESTOP";

      btnStart.classList.toggle("active", isRunning);
      btnStop.classList.toggle("active", isIdle);
      btnReset.disabled = isEstop;

      if (isEstop) {
        btnEstop.textContent = "MỞ KHÓA E-STOP";
        btnEstop.classList.add("estop-active");
      } else {
        btnEstop.textContent = "E-STOP";
        btnEstop.classList.remove("estop-active");
      }
    }

    async function postAction(url, body = {}) {
      try {
        const res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body)
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        showToast(data.message);
        await pollStatus();
      } catch (err) {
        console.error("API error:", err);
      }
    }

    function handleStart() {
      flashButton("btnStart", 250);
      if (controlState !== "ESTOP") updateControlButtons("AUTO");
      postAction("/api/start");
    }

    function handleStop() {
      flashButton("btnStop", 250);
      if (controlState !== "ESTOP") updateControlButtons("IDLE");
      postAction("/api/stop");
    }

    function handleReset() {
      flashButton("btnReset", 400);
      postAction("/api/reset_map");
    }

    function setMode(mode) {
      postAction("/api/mode", { mode });
    }

    function selectQr(qrName) {
      if (selectedMode !== "CONTROL" || controlState === "ESTOP") return;
      postAction("/api/track_qr", { qr: qrName });
    }

    function toggleEstop() {
      flashButton("btnEstop", 250);
      const release = controlState === "ESTOP";
      postAction("/api/estop", { release });
    }

    document.addEventListener("keydown", (e) => {
      if (e.code === "Space" || e.code === "Escape") {
        e.preventDefault();
        if (controlState !== "ESTOP") {
          toggleEstop();
        }
      }
    });

    function updateQrButtons(mode, state, targetQr) {
      const buttons = document.querySelectorAll(".qr-choice-btn");
      const shouldLock = mode === "AUTO" || state === "ESTOP";

      buttons.forEach((button) => {
        const qrId = button.getAttribute("data-qr");
        button.disabled = shouldLock;
        button.classList.toggle("active", mode === "CONTROL" && qrId === targetQr);
      });

      document.getElementById("btnModeAuto").classList.toggle("active", mode === "AUTO");
      document.getElementById("btnModeControl").classList.toggle("active", mode === "CONTROL");
    }

    function renderZoneValue(valueId, valMm, threshold) {
      const valueEl = document.getElementById(valueId);
      if (valMm === null || valMm === undefined || !Number.isFinite(Number(valMm))) {
        valueEl.textContent = "-- mm";
        valueEl.classList.remove("danger");
        return;
      }

      const distance = Number(valMm);
      valueEl.textContent = `${distance} mm`;
      valueEl.classList.toggle("danger", distance < threshold);
    }

    function renderCompletedQrs(landmarks) {
      const container = document.getElementById("completedQrList");
      const list = Array.isArray(landmarks) ? landmarks : [];
      document.getElementById("completedCount").textContent = `Đã lưu: ${list.length}`;
      container.replaceChildren();

      if (list.length === 0) {
        const empty = document.createElement("span");
        empty.className = "empty-text";
        empty.textContent = "Chưa có mã QR nào đạt đích";
        container.appendChild(empty);
        return;
      }

      list.forEach((item) => {
        const badge = document.createElement("span");
        const x = Number(item.x_m || 0).toFixed(2);
        const y = Number(item.y_m || 0).toFixed(2);
        badge.className = "qr-badge";
        badge.textContent = `${item.id} (${x}m, ${y}m)`;
        container.appendChild(badge);
      });
    }

    async function pollStatus() {
      if (isPolling) return;
      isPolling = true;
      try {
        const res = await fetch("/api/status");
        const st = await res.json();

        selectedMode = (st.selected_mode || "AUTO").toUpperCase();
        controlState = (st.control_mode || "IDLE").toUpperCase();
        document.getElementById("stateTag").textContent = `STATE: ${controlState}`;
        const targetQr = st.active_qr || st.target_qr || "--";
        const dwellElapsed = Number(st.dwell_elapsed || 0);
        const dwellTarget = Number(st.dwell_target || 0);
        document.getElementById("activeQrBadge").textContent = dwellElapsed > 0
          ? `Target: ${targetQr} ${dwellElapsed.toFixed(1)}/${dwellTarget.toFixed(0)}s`
          : `Target: ${targetQr}`;
        renderZoneValue("valZoneFront", st.front_mm, FRONT_AVOID_DIST_MM);
        renderZoneValue("valZoneRear", st.rear_mm, AVOID_DIST_MM);
        renderZoneValue("valZoneLeft", st.left_mm, AVOID_DIST_MM);
        renderZoneValue("valZoneRight", st.right_mm, AVOID_DIST_MM);
        if (st.pose) {
          document.getElementById("poseText").textContent =
            `X: ${Number(st.pose.x_m).toFixed(2)}m | Y: ${Number(st.pose.y_m).toFixed(2)}m | Yaw: ${Number(st.pose.yaw_deg).toFixed(1)}°`;
        }
        updateControlButtons(controlState);
        updateQrButtons(selectedMode, controlState, st.target_qr || "");
        renderCompletedQrs(st.saved_landmarks || []);
      } catch (err) {
        console.error("Poll error:", err);
      } finally {
        isPolling = false;
      }
    }

    setInterval(pollStatus, 250);
    pollStatus();
  </script>
</body>
</html>
"""


class SharedJpegCache:
    def __init__(self, frame_getter, min_interval):
        self.frame_getter = frame_getter
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last_time = 0.0
        self._last_bytes = None

    def get_jpeg(self):
        now = time.monotonic()
        with self._lock:
            if self._last_bytes is not None and (now - self._last_time) < self.min_interval:
                return self._last_bytes
            frame = self.frame_getter()
            if frame is not None:
                ok, buffer = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
                )
                if ok:
                    self._last_bytes = buffer.tobytes()
                    self._last_time = now
            return self._last_bytes


def _make_placeholder_jpeg(width, height, text):
    image = np.full((height, width, 3), (38, 35, 32), dtype=np.uint8)
    cv2.putText(
        image, text, (20, height // 2), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (180, 220, 255), 2
    )
    ok, buffer = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    return buffer.tobytes() if ok else None


_stream_interval = 1.0 / STREAM_FPS
_video_cache = SharedJpegCache(navigator.get_hud_frame, _stream_interval * 0.8)
_map_cache = SharedJpegCache(navigator.get_map_frame, _stream_interval * 0.8)
_placeholder_video = _make_placeholder_jpeg(FRAME_W, FRAME_H, "CAMERA WAITING")
_placeholder_map = _make_placeholder_jpeg(MAP_SIZE_PX, MAP_SIZE_PX, "LIDAR MAP WAITING")


def _mjpeg_generator(jpeg_cache, fallback_jpg):
    while True:
        image = jpeg_cache.get_jpeg() or fallback_jpg
        if image is not None:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + image + b"\r\n"
        time.sleep(_stream_interval)


@app.route("/")
def index():
    return render_template_string(
        HTML_PAGE,
        fixed_qrs=FIXED_QR_LIST,
        dwell_target=int(DWELL_TARGET_SEC),
        front_avoid_dist=int(OBSTACLE_FRONT_AVOID_DIST),
        avoid_dist=int(OBSTACLE_AVOID_DIST),
    )


@app.route("/video_feed")
def video_feed():
    response = Response(
        _mjpeg_generator(_video_cache, _placeholder_video),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        direct_passthrough=True,
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response


@app.route("/map_feed")
def map_feed():
    response = Response(
        _mjpeg_generator(_map_cache, _placeholder_map),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        direct_passthrough=True,
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response


@app.route("/api/status")
def api_status():
    return jsonify(navigator.get_status())


@app.route("/api/mode", methods=["POST"])
def api_mode():
    data = request.get_json(silent=True) or {}
    ok, msg = navigator.set_mode(data.get("mode", "AUTO"))
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/start", methods=["POST"])
def api_start():
    ok, msg = navigator.start_run()
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    ok, msg = navigator.stop_run()
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/estop", methods=["POST"])
def api_estop():
    data = request.get_json(silent=True) or {}
    ok, msg = navigator.toggle_estop(data.get("release", None))
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/reset_map", methods=["POST"])
def api_reset_map():
    ok, msg = navigator.reset_map()
    return jsonify({"ok": ok, "message": msg})


@app.route("/api/track_qr", methods=["POST"])
def api_track_qr():
    data = request.get_json(silent=True) or {}
    ok, msg = navigator.set_target_qr(data.get("qr", ""))
    return jsonify({"ok": ok, "message": msg})


if __name__ == "__main__":
    navigator.start()
    try:
        app.run(host=WEB_HOST, port=WEB_PORT, threaded=True, use_reloader=False)
    finally:
        navigator.stop()
