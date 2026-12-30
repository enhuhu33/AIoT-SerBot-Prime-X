import threading
import time
import math
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from pyzbar.pyzbar import decode as zbar_decode, ZBarSymbol
from pop import Util, Pilot, LiDAR
from config import *

TARGET_DIST_MM = CAMERA_FOCAL_PX * QR_SIZE_MM / math.sqrt(TARGET_AREA)

class DistanceSpeedPD:
    """v = KP*|e| + KD*d|e|/dt, kẹp trong [v_min, v_max]."""
    def __init__(self, kp, kd, v_min, v_max):
        self.kp, self.kd = kp, kd
        self.v_min, self.v_max = v_min, v_max
        self.prev_e = None
        self.prev_t = None

    def update(self, err_dist, now):
        e = abs(err_dist)
        d = 0.0
        if self.prev_t is not None:
            d = (e - self.prev_e) / max(now - self.prev_t, 1e-3)
        self.prev_e, self.prev_t = e, now
        v = self.kp * e + self.kd * d
        return int(round(max(self.v_min, min(self.v_max, v))))


class ObstacleSensorFusion:
    """Đọc song song LiDAR (có tự kết nối lại), Ultrasonic, PSD và hợp nhất 4 vùng."""
    def __init__(self, bot=None):
        self.lock = threading.Lock()
        self.running = True
        self.bot = bot
        self.last_poll_ok = None
        self.sensor_errors = set()
        self._psd_fn = getattr(self.bot, "getPSD", None) if self.bot is not None else None
        if not callable(self._psd_fn):
            self._psd_fn = None

        self.lidar_lock = threading.Lock()
        self.lidar_vectors = None
        self.lidar_last_update = None
        self.lidar_last_valid_ts = 0.0
        self.lidar_last_sig = None
        self.lidar_scan_seq = 0
        self.lidar_connected = False
        self.lidar_thread = None
        self.lidar = None

        self.zone_min_mm = {
            "FRONT": float("inf"),
            "RIGHT": float("inf"),
            "REAR": float("inf"),
            "LEFT": float("inf"),
        }
        self.zone_samples = {
            zone: deque(maxlen=SENSOR_NOISE_WINDOW)
            for zone in self.zone_min_mm
        }

        self._connect_lidar()
        self.lidar_thread = threading.Thread(target=self._lidar_loop, daemon=True)
        self.lidar_thread.start()

        fused, ok = self._read_zones_once()
        self.zone_min_mm = fused
        if ok:
            self.last_poll_ok = time.monotonic()

        self.thread = threading.Thread(target=self._poll_loop, daemon=True)
        self.thread.start()

    @staticmethod
    def _scan_signature(vectors):
        if not vectors:
            return None
        bins = [6001.0] * 36
        for vec in vectors:
            try:
                angle = int(float(vec[0]) // 10) % 36
                dist = float(vec[1])
                if LIDAR_MIN_VALID <= dist <= LIDAR_MAX_VALID:
                    bins[angle] = min(bins[angle], dist)
            except (TypeError, ValueError, IndexError, OverflowError):
                continue
        quantized = tuple(0 if v >= 6001.0 else int(v // 20) for v in bins)
        return (len(vectors), quantized)

    @staticmethod
    def _shutdown_lidar_obj(lidar_obj):
        if lidar_obj is None:
            return
        stop_requested = False
        for fn_name in ("stop", "stopMotor"):
            try:
                fn = getattr(lidar_obj, fn_name, None)
                if callable(fn):
                    result = fn()
                    stop_requested = True
                    if result is not None:
                        print(f"[INFO] LiDAR {fn_name}() -> {result}")
            except Exception as exc:
                print(f"[WARN] Không thể gọi {fn_name}() trên LiDAR: {exc}")
        try:
            set_pwm = getattr(lidar_obj, "setMotorPWM", None)
            if callable(set_pwm):
                result = set_pwm(0)
                stop_requested = True
                if result is not None:
                    print(f"[INFO] LiDAR setMotorPWM(0) -> {result}")
        except Exception as exc:
            print(f"[WARN] Không thể đặt PWM motor LiDAR về 0: {exc}")
        if not stop_requested:
            print("[WARN] Không tìm thấy lệnh dừng motor khả dụng cho LiDAR.")
        time.sleep(0.15)
        try:
            disconnect = getattr(lidar_obj, "disconnect", None)
            if callable(disconnect):
                result = disconnect()
                if result is not None:
                    print(f"[INFO] LiDAR disconnect() -> {result}")
            else:
                print("[WARN] LiDAR không cung cấp disconnect().")
        except Exception as exc:
            print(f"[WARN] Không thể ngắt kết nối LiDAR: {exc}")

    def _connect_lidar(self):
        with self.lidar_lock:
            if not self.running:
                return False
            old = self.lidar
            self.lidar = None
            self.lidar_connected = False
            self.lidar_last_sig = None
        self._shutdown_lidar_obj(old)

        dev = None
        try:
            dev = LiDAR.Rplidar()
            dev.connect()
            dev.startMotor()
            time.sleep(0.55)
            with self.lidar_lock:
                if not self.running:
                    should_close = True
                else:
                    should_close = False
                    self.lidar = dev
                    self.lidar_connected = True
                    self.lidar_last_valid_ts = time.monotonic()
            if should_close:
                self._shutdown_lidar_obj(dev)
                return False
            self._clear_sensor_error("LiDAR")
            return True
        except Exception as exc:
            self._log_sensor_error("LiDAR", exc)
            self._shutdown_lidar_obj(dev)
            return False

    def _filter_cm_to_mm(self, raw_val, scale, min_mm, max_mm):
        if raw_val is None:
            return None
        try:
            val_mm = float(raw_val) * scale
        except (TypeError, ValueError, OverflowError):
            return None
        if min_mm <= val_mm <= max_mm:
            return val_mm
        return None

    def _filter_ultrasonic_cm_to_mm(self, raw_val):
        distance = self._filter_cm_to_mm(
            raw_val, ULTRA_TO_MM_SCALE, ULTRA_MIN_VALID, ULTRA_MAX_VALID
        )
        if distance is not None:
            return distance
        try:
            if float(raw_val) == ULTRA_TIMEOUT_CM:
                return ULTRA_TIMEOUT_CLEAR_MM
        except (TypeError, ValueError, OverflowError):
            pass
        return None

    def _log_sensor_error(self, sensor, error):
        self.sensor_errors.add(sensor)

    def _clear_sensor_error(self, sensor):
        self.sensor_errors.discard(sensor)

    def _lidar_loop(self):
        last_reconnect_attempt = 0.0
        while self.running:
            now = time.monotonic()
            with self.lidar_lock:
                dev = self.lidar
                last_ok = self.lidar_last_valid_ts

            if dev is None or (now - last_ok) > LIDAR_RECONNECT_SEC:
                if (now - last_reconnect_attempt) >= 2.5:
                    last_reconnect_attempt = now
                    print("[WARN] LiDAR mất tín hiệu -> Đang tự kết nối lại...")
                    self._connect_lidar()
                time.sleep(0.05)
                continue

            try:
                vectors = dev.getVectors()
                if vectors is not None and len(vectors) >= 5:
                    vectors_list = list(vectors)
                    sig = self._scan_signature(vectors_list)
                    self._clear_sensor_error("LiDAR")
                    if _lidar_scan_covers_all_zones(vectors_list):
                        self._clear_sensor_error("LiDAR coverage")
                    else:
                        self._log_sensor_error("LiDAR coverage", "Thiếu vùng quét.")
                    ts_now = time.monotonic()
                    with self.lidar_lock:
                        self.lidar_last_valid_ts = ts_now
                        self.lidar_connected = True
                        if sig != self.lidar_last_sig:
                            self.lidar_last_sig = sig
                            self.lidar_vectors = vectors_list
                            self.lidar_last_update = ts_now
                            self.lidar_scan_seq += 1
            except Exception as exc:
                self._log_sensor_error("LiDAR", exc)

            with self.lidar_lock:
                if (time.monotonic() - self.lidar_last_valid_ts) > LIDAR_STALE_TIMEOUT_SEC:
                    self.lidar_connected = False
            time.sleep(LIDAR_POLL_INTERVAL_SEC)

    def _get_lidar_vectors(self):
        with self.lidar_lock:
            if (
                self.lidar_vectors is None
                or self.lidar_last_update is None
                or time.monotonic() - self.lidar_last_update > LIDAR_STALE_TIMEOUT_SEC
            ):
                return None
            return list(self.lidar_vectors)

    def is_lidar_healthy(self):
        with self.lidar_lock:
            return (
                self.lidar_connected
                and (time.monotonic() - self.lidar_last_valid_ts) <= LIDAR_STALE_TIMEOUT_SEC
            )

    def get_lidar_snapshot(self):
        return self._get_lidar_vectors()

    def get_lidar_scan(self):
        with self.lidar_lock:
            if (
                self.lidar_vectors is None
                or self.lidar_last_update is None
                or time.monotonic() - self.lidar_last_update > LIDAR_STALE_TIMEOUT_SEC
            ):
                return None, self.lidar_scan_seq
            return list(self.lidar_vectors), self.lidar_scan_seq

    def _read_zones_once(self):
        lidar_buckets = {"FRONT": [], "RIGHT": [], "REAR": [], "LEFT": []}
        aux_buckets = {"FRONT": [], "RIGHT": [], "REAR": [], "LEFT": []}
        lidar_healthy = False
        aux_healthy = False

        if self.bot is not None:
            try:
                u_vals = self.bot.getUltrasonic()
                self._clear_sensor_error("Ultrasonic")
                if isinstance(u_vals, (list, tuple, np.ndarray)):
                    for idx in ULTRA_RIGHT_INDICES:
                        if idx < len(u_vals):
                            d = self._filter_ultrasonic_cm_to_mm(u_vals[idx])
                            if d is not None:
                                aux_buckets["RIGHT"].append(d)
                                aux_healthy = True
                    for idx in ULTRA_REAR_INDICES:
                        if idx < len(u_vals):
                            d = self._filter_ultrasonic_cm_to_mm(u_vals[idx])
                            if d is not None:
                                aux_buckets["REAR"].append(d)
                                aux_healthy = True
                    for idx in ULTRA_LEFT_INDICES:
                        if idx < len(u_vals):
                            d = self._filter_ultrasonic_cm_to_mm(u_vals[idx])
                            if d is not None:
                                aux_buckets["LEFT"].append(d)
                                aux_healthy = True
            except Exception as exc:
                self._log_sensor_error("Ultrasonic", exc)

        if self._psd_fn is not None:
            try:
                p_vals = self._psd_fn()
                self._clear_sensor_error("PSD")
                if isinstance(p_vals, (list, tuple, np.ndarray)):
                    for idx, zone in (
                        (PSD_FRONT_INDEX, "FRONT"),
                        (PSD_RIGHT_INDEX, "RIGHT"),
                        (PSD_LEFT_INDEX, "LEFT"),
                    ):
                        if idx < len(p_vals):
                            distance = self._filter_cm_to_mm(
                                p_vals[idx], PSD_TO_MM_SCALE, PSD_MIN_VALID, PSD_MAX_VALID
                            )
                            if distance is not None:
                                aux_buckets[zone].append(distance)
                                aux_healthy = True
            except Exception as exc:
                self._log_sensor_error("PSD", exc)

        vectors = self._get_lidar_vectors()
        if vectors is not None:
            for vec in vectors:
                try:
                    angle = (float(vec[0]) + LIDAR_ANGLE_OFFSET_DEG) % 360.0
                    dist = float(vec[1])
                except (TypeError, ValueError, IndexError, OverflowError) as exc:
                    self._log_sensor_error("LiDAR vector", exc)
                    continue
                if not np.isfinite(angle) or not np.isfinite(dist):
                    continue
                if dist <= LIDAR_MIN_VALID or dist > LIDAR_MAX_VALID:
                    continue
                zone = _lidar_zone_for_angle(angle)
                if zone is not None:
                    lidar_buckets[zone].append(dist)
                    self._clear_sensor_error("LiDAR vector")
                    lidar_healthy = True

        fused = {}
        for zone in ("FRONT", "RIGHT", "REAR", "LEFT"):
            measurements = lidar_buckets[zone] + aux_buckets[zone]
            fused[zone] = min(measurements) if measurements else float("inf")
            samples = self.zone_samples[zone]
            samples.append(fused[zone])
            fused[zone] = float("inf") if len(samples) < SENSOR_NOISE_WINDOW else float(np.median(samples))
        return fused, lidar_healthy or aux_healthy

    def _poll_loop(self):
        while self.running:
            t0 = time.monotonic()
            fused, ok = self._read_zones_once()
            with self.lock:
                self.zone_min_mm = fused
                if ok:
                    self.last_poll_ok = time.monotonic()
            sleep_time = ULTRA_POLL_INTERVAL_SEC - (time.monotonic() - t0)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def get_zones(self):
        with self.lock:
            is_healthy = (
                self.last_poll_ok is not None
                and (time.monotonic() - self.last_poll_ok) <= SENSOR_STALE_TIMEOUT_SEC
            )
            return self.zone_min_mm.copy(), is_healthy

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        with self.lidar_lock:
            dev = self.lidar
            self.lidar = None
            self.lidar_connected = False
        self._shutdown_lidar_obj(dev)
        if self.lidar_thread is not None:
            self.lidar_thread.join(timeout=2.0)


def _wrap_degrees(angle):
    return (angle + 180.0) % 360.0 - 180.0


def _reset_avoidance_state(avoid_state):
    rotate_sign = avoid_state.get("rotate_sign", ROTATE_YAW_SIGN)
    avoid_state.update({
        "phase": None,
        "phase_until": 0.0,
        "evaded": False,
        "retreat_until": 0.0,
        "advance_until": 0.0,
        "reacquire_until": 0.0,
        "chosen_dir": None,
        "qr_target_yaw": None,
        "qr_tracking_at_start": False,
        "parallax_applied": False,
        "rotate_sign": rotate_sign,
        "rotate_check_time": None,
        "rotate_check_err": None,
    })


def _apply_qr_parallax_once(avoid_state):
    if avoid_state.get("parallax_applied") or avoid_state.get("qr_target_yaw") is None:
        return
    if avoid_state.get("chosen_dir") == "LEFT":
        avoid_state["qr_target_yaw"] = _wrap_degrees(avoid_state["qr_target_yaw"] + PARALLAX_COMP_DEG)
    elif avoid_state.get("chosen_dir") == "RIGHT":
        avoid_state["qr_target_yaw"] = _wrap_degrees(avoid_state["qr_target_yaw"] - PARALLAX_COMP_DEG)
    else:
        return
    avoid_state["parallax_applied"] = True


def _lidar_zone_for_angle(angle):
    angle %= 360.0
    if angle >= 330.0 or angle < 30.0:
        return "FRONT"
    if angle < 150.0:
        return "RIGHT"
    if angle < 210.0:
        return "REAR"
    return "LEFT"


def _lidar_scan_covers_all_zones(vectors):
    covered_zones = set()
    for vec in vectors:
        try:
            angle = (float(vec[0]) + LIDAR_ANGLE_OFFSET_DEG) % 360.0
            distance = float(vec[1])
        except (TypeError, ValueError, IndexError, OverflowError):
            continue
        if np.isfinite(angle) and np.isfinite(distance) and LIDAR_MIN_VALID < distance <= LIDAR_MAX_VALID:
            covered_zones.add(_lidar_zone_for_angle(angle))
    return covered_zones == {"FRONT", "RIGHT", "REAR", "LEFT"}


class GyroHeadingTracker:
    def __init__(self, bot):
        self.bot = bot
        self.yaw_deg = 0.0
        self.bias_rate = None
        self.bias_samples = []
        self.zero_raw = None
        self.last_update = time.monotonic()
        self.stopped_since = None
        self.ready = False
        self.error_logged = False
        self._lock = threading.Lock()
        self._robot_stopped = False
        self._running = False
        self._thread = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def set_robot_stopped(self, robot_stopped):
        with self._lock:
            self._robot_stopped = bool(robot_stopped)

    def get_heading(self):
        with self._lock:
            return self.yaw_deg, self.ready

    def _poll_loop(self):
        while self._running:
            with self._lock:
                robot_stopped = self._robot_stopped
            self.update(robot_stopped)
            time.sleep(GYRO_POLL_INTERVAL_SEC)

    def _read_raw(self):
        value = self.bot.getGyro()
        if isinstance(value, dict):
            for key in ("z", "yaw", "angle", "Z", "Yaw"):
                if value.get(key) is not None:
                    return float(value[key])
        elif isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 3:
            if value[2] is not None:
                return float(value[2])
        elif isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        raise ValueError("getGyro() không trả về giá trị yaw hợp lệ")

    def update(self, robot_stopped):
        with self._lock:
            return self._update_heading(robot_stopped)

    def _update_heading(self, robot_stopped):
        now = time.monotonic()
        dt = max(0.0, min(now - self.last_update, 0.1))
        self.last_update = now

        if robot_stopped:
            if self.stopped_since is None:
                self.stopped_since = now
        else:
            self.stopped_since = None

        try:
            raw_gyro = self._read_raw()
        except Exception as exc:
            self.ready = False
            self.bias_samples.clear()
            if not self.error_logged:
                print(f"[Cảnh báo] Không đọc được gyro: {exc}")
                self.error_logged = True
            return self.yaw_deg, False

        self.error_logged = False
        if GYRO_IS_ANGULAR_RATE:
            if self.bias_rate is None:
                if not robot_stopped:
                    self.bias_samples.clear()
                    self.ready = False
                    return self.yaw_deg, False
                self.bias_samples.append(raw_gyro)
                if len(self.bias_samples) < GYRO_BIAS_SAMPLE_COUNT:
                    self.ready = False
                    return self.yaw_deg, False
                self.bias_rate = sum(self.bias_samples) / len(self.bias_samples)
                self.bias_samples.clear()
                self.ready = True
                return self.yaw_deg, True

            rate_deg_s = (
                (raw_gyro - self.bias_rate)
                / max(1.0, float(GYRO_LSB_PER_DPS))
                * float(GYRO_YAW_SIGN)
            )
            if abs(rate_deg_s) >= float(GYRO_STATIC_DEADBAND_DPS):
                self.yaw_deg = _wrap_degrees(self.yaw_deg + rate_deg_s * dt)
            elif robot_stopped and self.stopped_since is not None and (now - self.stopped_since) > 0.25:
                self.bias_rate = 0.92 * self.bias_rate + 0.08 * raw_gyro
        else:
            if self.zero_raw is None:
                self.zero_raw = raw_gyro
            self.yaw_deg = _wrap_degrees((raw_gyro - self.zero_raw) * float(GYRO_YAW_SIGN))

        self.ready = True
        return self.yaw_deg, True


def _zone_is_clear(distance, threshold=OBSTACLE_AVOID_DIST):
    return np.isfinite(distance) and distance >= threshold


def _all_zones_clear(zones):
    return all(_zone_is_clear(zones[z], _zone_threshold(z)) for z in ("FRONT", "RIGHT", "REAR", "LEFT"))


def _motion_path_is_clear(action, steering, zones):
    if not np.isfinite(steering):
        return False
    if action == "FORWARD":
        if not _zone_is_clear(zones["FRONT"], OBSTACLE_FRONT_AVOID_DIST):
            return False
        if steering > 0.0:
            return _zone_is_clear(zones["RIGHT"])
        if steering < 0.0:
            return _zone_is_clear(zones["LEFT"])
        return True
    if action == "BACKWARD":
        return _zone_is_clear(zones["REAR"]) and (
            steering == 0.0 or (_zone_is_clear(zones["LEFT"]) and _zone_is_clear(zones["RIGHT"]))
        )
    if action == "STRAFE_LEFT":
        return _zone_is_clear(zones["LEFT"])
    if action == "STRAFE_RIGHT":
        return _zone_is_clear(zones["RIGHT"])
    if action == "ROTATE":
        return _all_zones_clear(zones)
    return True


def _zone_threshold(zone):
    return OBSTACLE_FRONT_AVOID_DIST if zone == "FRONT" else OBSTACLE_AVOID_DIST


def _select_best_open_side(d_left, d_right, qr_active, qr_cx):
    left_clear = _zone_is_clear(d_left)
    right_clear = _zone_is_clear(d_right)
    if left_clear and right_clear:
        if qr_active and qr_cx is not None and abs(qr_cx - CENTER_X) > QR_SELECT_DEADZONE_PX:
            return "LEFT" if qr_cx < CENTER_X else "RIGHT"
        return "LEFT" if d_left >= d_right else "RIGHT"
    if left_clear:
        return "LEFT"
    if right_clear:
        return "RIGHT"
    return None


def _compute_avoid_steering(side, d_front, d_left, d_right, desired_steering, qr_active, qr_cx, side_only=False):
    side_sign = -1.0 if side == "LEFT" else 1.0
    if side_only:
        obs_dist = d_left if side == "RIGHT" else d_right
        if not np.isfinite(obs_dist):
            obs_dist = OBSTACLE_AVOID_DIST * 0.5
        urgency = float(np.clip((OBSTACLE_AVOID_DIST - obs_dist) / OBSTACLE_AVOID_DIST, 0.0, 1.0))
        repulse_steer = side_sign * (AVOID_STEERING_MIN + urgency * (0.50 - AVOID_STEERING_MIN))
        if qr_active:
            if desired_steering * side_sign >= 0.0:
                blended = max(abs(repulse_steer), abs(desired_steering)) * side_sign
            else:
                blended = repulse_steer + 0.35 * desired_steering
                if blended * side_sign < 0.08:
                    blended = 0.08 * side_sign
            return float(np.clip(blended, -AVOID_STEERING, AVOID_STEERING))
        return float(np.clip(repulse_steer, -AVOID_STEERING, AVOID_STEERING))

    base_steer = AVOID_STEERING
    if qr_active and qr_cx is not None:
        qr_offset_norm = (qr_cx - CENTER_X) / float(CENTER_X)
        if (qr_offset_norm * side_sign) > 0.05:
            front_urgency = 1.0 if not np.isfinite(d_front) else float(
                np.clip((OBSTACLE_FRONT_AVOID_DIST - d_front) / 200.0, 0.35, 1.0)
            )
            avoid_steer = AVOID_STEERING_MIN + front_urgency * (0.50 - AVOID_STEERING_MIN)
            base_steer = min(AVOID_STEERING, max(avoid_steer, abs(desired_steering)))
    return float(np.clip(side_sign * base_steer, -AVOID_STEERING, AVOID_STEERING))


def _start_waiting(avoid_state, now, evaded):
    avoid_state.update({
        "phase": "WAITING",
        "phase_until": now + AVOID_WAIT_SEC,
        "evaded": evaded,
        "retreat_until": 0.0,
        "advance_until": 0.0,
        "reacquire_until": 0.0,
    })
    if not evaded:
        avoid_state["chosen_dir"] = None


def apply_obstacle_avoidance(
    desired_action, desired_speed, desired_steering,
    zones, sensor_healthy, avoid_state,
    qr_detected=False, qr_tracking_active=False,
    qr_cx=None, yaw_deg=0.0, yaw_available=False,
    pd_speed=SPEED_MIN
):
    if not sensor_healthy:
        _reset_avoidance_state(avoid_state)
        return "STOP", 0, 0.0

    d_front, d_right, d_rear, d_left = zones["FRONT"], zones["RIGHT"], zones["REAR"], zones["LEFT"]
    has_front = d_front < OBSTACLE_FRONT_AVOID_DIST
    has_rear = d_rear < OBSTACLE_AVOID_DIST
    has_left = d_left < OBSTACLE_AVOID_DIST
    has_right = d_right < OBSTACLE_AVOID_DIST
    blocked_count = sum((has_front, has_rear, has_left, has_right))

    now = time.monotonic()
    phase = avoid_state.get("phase")
    if phase not in AVOIDANCE_PHASES:
        raise ValueError(f"Trạng thái né vật cản không hợp lệ: {phase!r}")

    if blocked_count == 0 and phase is None:
        if not _motion_path_is_clear(desired_action, desired_steering, zones):
            return "STOP", 0, 0.0
        return desired_action, desired_speed, desired_steering

    if phase is None and blocked_count > 0:
        qr_tracking_at_start = qr_tracking_active and qr_cx is not None
        avoid_state["qr_tracking_at_start"] = qr_tracking_at_start
        if qr_tracking_at_start and yaw_available:
            qr_bearing = math.degrees(math.atan2(qr_cx - CENTER_X, CAMERA_FOCAL_PX))
            avoid_state["qr_target_yaw"] = _wrap_degrees(yaw_deg + qr_bearing)
        else:
            avoid_state["qr_target_yaw"] = None
        _start_waiting(avoid_state, now, evaded=False)
        return "STOP", 0, 0.0

    if phase == "WAITING":
        rem = avoid_state["phase_until"] - now
        if avoid_state.get("evaded", False):
            if blocked_count > 0:
                _start_waiting(avoid_state, now, evaded=False)
                return "STOP", 0, 0.0
            if not _all_zones_clear(zones):
                return "STOP", 0, 0.0
            if qr_detected:
                _reset_avoidance_state(avoid_state)
                return desired_action, desired_speed, desired_steering
            if rem > 0.0:
                return "STOP", 0, 0.0
            _apply_qr_parallax_once(avoid_state)
            avoid_state.update({
                "phase": "RETURNING",
                "phase_until": now + QR_RETURN_HEADING_MAX_SEC,
                "reacquire_until": 0.0,
                "rotate_check_time": None,
                "rotate_check_err": None,
            })
            return "STOP", 0, 0.0

        if (
            avoid_state.get("qr_target_yaw") is None
            and avoid_state.get("qr_tracking_at_start", False)
            and qr_tracking_active
            and qr_cx is not None
            and yaw_available
        ):
            qr_bearing = math.degrees(math.atan2(qr_cx - CENTER_X, CAMERA_FOCAL_PX))
            avoid_state["qr_target_yaw"] = _wrap_degrees(yaw_deg + qr_bearing)

        if rem > 0.0:
            return "STOP", 0, 0.0

        if blocked_count == 0:
            if not _all_zones_clear(zones):
                return "STOP", 0, 0.0
            _reset_avoidance_state(avoid_state)
            return desired_action, desired_speed, desired_steering

        if blocked_count >= 3:
            return "STOP", 0, 0.0

        chosen_dir = _select_best_open_side(d_left, d_right, qr_tracking_active, qr_cx)
        avoid_state["chosen_dir"] = chosen_dir

        if has_front and not has_rear:
            if not _zone_is_clear(d_rear):
                return "STOP", 0, 0.0
            if chosen_dir is None:
                return "STOP", 0, 0.0
            avoid_state.update({
                "phase": "EVADING",
                "phase_until": 0.0,
                "retreat_until": now + FRONT_RETREAT_SEC,
                "advance_until": 0.0,
            })
            return "BACKWARD", pd_speed, 0.0

        avoid_state.update({
            "phase": "EVADING",
            "phase_until": now + AVOID_TURN_SEC,
            "retreat_until": 0.0,
            "advance_until": 0.0,
        })

    if avoid_state.get("phase") == "RETURNING":
        reacquiring = avoid_state.get("reacquire_until", 0.0) > 0.0
        if blocked_count > 0:
            _start_waiting(avoid_state, now, evaded=False)
            return "STOP", 0, 0.0

        if reacquiring:
            if not _zone_is_clear(d_front, OBSTACLE_FRONT_AVOID_DIST):
                return "STOP", 0, 0.0
            if qr_detected:
                _reset_avoidance_state(avoid_state)
                return desired_action, desired_speed, desired_steering
            if now < avoid_state["reacquire_until"]:
                return "FORWARD", pd_speed, 0.0
            _reset_avoidance_state(avoid_state)
            return desired_action, desired_speed, desired_steering

        if not _all_zones_clear(zones):
            return "STOP", 0, 0.0
        if qr_detected:
            _reset_avoidance_state(avoid_state)
            return desired_action, desired_speed, desired_steering
        if not yaw_available or avoid_state.get("qr_target_yaw") is None:
            _reset_avoidance_state(avoid_state)
            return desired_action, desired_speed, desired_steering
        if now >= avoid_state["phase_until"]:
            _reset_avoidance_state(avoid_state)
            return desired_action, desired_speed, desired_steering

        heading_error = _wrap_degrees(avoid_state["qr_target_yaw"] - yaw_deg)
        if abs(heading_error) <= SEARCH_HEADING_TOLERANCE_DEG:
            avoid_state["reacquire_until"] = now + QR_REACQUIRE_STRAIGHT_SEC
            return "FORWARD", pd_speed, 0.0

        if avoid_state["rotate_check_time"] is None:
            avoid_state["rotate_check_time"] = now + 0.35
            avoid_state["rotate_check_err"] = abs(heading_error)
        elif now >= avoid_state["rotate_check_time"]:
            if abs(heading_error) > avoid_state["rotate_check_err"] + 3.0:
                avoid_state["rotate_sign"] = -avoid_state.get("rotate_sign", ROTATE_YAW_SIGN)
            avoid_state["rotate_check_time"] = now + 0.35
            avoid_state["rotate_check_err"] = abs(heading_error)

        raw_dir = 1 if heading_error > 0.0 else -1
        rotate_direction = 1 if (raw_dir * avoid_state.get("rotate_sign", ROTATE_YAW_SIGN)) >= 0 else -1
        return "ROTATE", SEARCH_ROTATE_PWM, rotate_direction

    if avoid_state.get("retreat_until", 0.0) > 0.0:
        if has_rear or not _zone_is_clear(d_rear) or now >= avoid_state["retreat_until"]:
            avoid_state["retreat_until"] = 0.0
            avoid_state["advance_until"] = now + AVOID_TURN_SEC
        else:
            return "BACKWARD", pd_speed, 0.0

    if now < avoid_state.get("advance_until", 0.0):
        if blocked_count >= 3:
            _start_waiting(avoid_state, now, evaded=False)
            return "STOP", 0, 0.0
        chosen_dir = avoid_state.get("chosen_dir")
        if (chosen_dir == "LEFT" and not _zone_is_clear(d_left)) or (chosen_dir == "RIGHT" and not _zone_is_clear(d_right)) or chosen_dir is None:
            chosen_dir = _select_best_open_side(d_left, d_right, qr_tracking_active, qr_cx)
            avoid_state["chosen_dir"] = chosen_dir
        if has_front and not has_rear and not _zone_is_clear(d_rear):
            return "STOP", 0, 0.0
        if chosen_dir in ("LEFT", "RIGHT"):
            steer = _compute_avoid_steering(chosen_dir, d_front, d_left, d_right, desired_steering, qr_tracking_active, qr_cx, side_only=False)
            return "FORWARD", pd_speed, steer
        return "STOP", 0, 0.0

    if blocked_count == 0 and now >= avoid_state.get("phase_until", 0.0):
        if not _all_zones_clear(zones):
            return "STOP", 0, 0.0
        if avoid_state.get("qr_target_yaw") is not None:
            if qr_detected:
                _reset_avoidance_state(avoid_state)
                return desired_action, desired_speed, desired_steering
            _start_waiting(avoid_state, now, evaded=True)
            return "STOP", 0, 0.0
        _reset_avoidance_state(avoid_state)
        return desired_action, desired_speed, desired_steering

    if blocked_count == 0 and not _all_zones_clear(zones):
        return "STOP", 0, 0.0
    if blocked_count >= 3:
        _start_waiting(avoid_state, now, evaded=False)
        return "STOP", 0, 0.0

    chosen_dir = avoid_state.get("chosen_dir")
    if (chosen_dir == "LEFT" and not _zone_is_clear(d_left)) or (chosen_dir == "RIGHT" and not _zone_is_clear(d_right)) or chosen_dir is None:
        chosen_dir = _select_best_open_side(d_left, d_right, qr_tracking_active, qr_cx)
        avoid_state["chosen_dir"] = chosen_dir

    if has_front and has_rear:
        if chosen_dir == "LEFT" and _zone_is_clear(d_left):
            return "STRAFE_LEFT", pd_speed, 0.0
        if chosen_dir == "RIGHT" and _zone_is_clear(d_right):
            return "STRAFE_RIGHT", pd_speed, 0.0
        return "STOP", 0, 0.0

    if has_front:
        if not has_rear and not _zone_is_clear(d_rear):
            return "STOP", 0, 0.0
        if chosen_dir in ("LEFT", "RIGHT"):
            steer = _compute_avoid_steering(chosen_dir, d_front, d_left, d_right, desired_steering, qr_tracking_active, qr_cx, side_only=False)
            return "FORWARD", pd_speed, steer
        return "STOP", 0, 0.0

    if desired_action == "STOP" and (has_left or has_right):
        return "STOP", 0, 0.0
    if has_left and has_right:
        return "FORWARD", pd_speed, 0.0
    if has_left and not has_right:
        if not _zone_is_clear(d_right):
            return "STOP", 0, 0.0
        steer = _compute_avoid_steering("RIGHT", d_front, d_left, d_right, desired_steering, qr_tracking_active, qr_cx, side_only=True)
        return "FORWARD", pd_speed, steer
    if has_right and not has_left:
        if not _zone_is_clear(d_left):
            return "STOP", 0, 0.0
        steer = _compute_avoid_steering("LEFT", d_front, d_left, d_right, desired_steering, qr_tracking_active, qr_cx, side_only=True)
        return "FORWARD", pd_speed, steer
    if has_rear:
        if desired_action == "BACKWARD":
            return "STOP", 0, 0.0
        _reset_avoidance_state(avoid_state)
        return desired_action, desired_speed, desired_steering

    return desired_action, desired_speed, desired_steering


class LatestFrameCamera:
    """Đọc camera trên luồng riêng và xoay 180° ngay đầu tiên."""
    def __init__(self, width=640, height=480):
        base_pipeline = Util.gstrmer(width=width, height=height)
        tuned_pipeline = base_pipeline.replace(
            "appsink", "appsink max-buffers=1 drop=true sync=false"
        )
        pipelines = (
            [tuned_pipeline]
            if tuned_pipeline == base_pipeline
            else [tuned_pipeline, base_pipeline]
        )

        self.cap = None
        first_frame = None
        for pipeline in pipelines:
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if not cap.isOpened():
                cap.release()
                continue
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    first_frame = frame
                    break
                time.sleep(0.08)
            if first_frame is not None:
                self.cap = cap
                break
            cap.release()

        if self.cap is None or first_frame is None:
            raise RuntimeError("Không đọc được khung hình đầu tiên từ camera.")

        if CAMERA_ROTATE_180:
            first_frame = cv2.rotate(first_frame, cv2.ROTATE_180)
        self.ret = True
        self.frame = first_frame
        self.frame_seq = 1
        self.running = True
        self.lock = threading.Lock()
        self.last_frame_time = time.monotonic()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                if CAMERA_ROTATE_180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                with self.lock:
                    self.ret = ret
                    self.frame = frame
                    self.frame_seq += 1
                    self.last_frame_time = time.monotonic()
            else:
                time.sleep(0.002)

    def read_latest(self, last_seq):
        with self.lock:
            if self.frame_seq == last_seq:
                return False, None, last_seq, None
            if not self.ret or self.frame is None or self.last_frame_time is None:
                return False, None, last_seq, None
            if time.monotonic() - self.last_frame_time > CAMERA_STALE_TIMEOUT_SEC:
                return False, None, last_seq, None
            return True, self.frame.copy(), self.frame_seq, self.last_frame_time

    def release(self):
        self.running = False
        self.thread.join(timeout=1.5)
        try:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
        except Exception as exc:
            print(f"[WARN] Lỗi khi giải phóng camera: {exc}")


def _qr_mean_side_px(polygon, fallback):
    if polygon is None or len(polygon) != 4:
        return float(fallback)
    pts = np.array([(p.x, p.y) for p in polygon], dtype=np.float32)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    side = float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).mean())
    return side if side >= 1.0 else float(fallback)


class QRTracker:
    """Nhận diện QR (pyzbar -> ROI -> YOLO khoanh vùng cho pyzbar) + giới hạn AI 2s."""
    def __init__(self):
        self.last_box = None
        self.last_side_px = None
        self.template = None
        self.lost_frames = MAX_LOST_FRAMES
        self.last_qr_text = None
        self._query_signature = (None, ())
        self.engine = None
        self.context = None
        self.cuda_ctx = None
        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.stream = None
        self.last_ai_infer = 0.0
        self.last_ai_box = None
        self.last_ai_ts = 0.0
        self.ai_session_start = None
        self.ai_cooldown_until = 0.0
        self._ai_failed = False
        self.clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))

    def init_ai(self):
        if self.context is not None:
            return True
        engine_path = Path(__file__).resolve().with_name(YOLO_ENGINE_PATH)
        if not engine_path.exists():
            return False
        import tensorrt as trt
        import pycuda.driver as cuda

        self._cuda = cuda
        cuda.init()
        self.cuda_ctx = cuda.Device(0).make_context()
        logger = trt.Logger(trt.Logger.WARNING)
        with engine_path.open("rb") as engine_file:
            with trt.Runtime(logger) as runtime:
                self.engine = runtime.deserialize_cuda_engine(engine_file.read())

        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.inputs.clear()
        self.outputs.clear()
        self.bindings.clear()
        for binding_index in range(self.engine.num_bindings):
            raw_shape = tuple(self.engine.get_binding_shape(binding_index))
            shape = tuple(1 if dim < 0 else dim for dim in raw_shape)
            if self.engine.binding_is_input(binding_index) and any(dim < 0 for dim in raw_shape):
                self.context.set_binding_shape(binding_index, shape)
            dtype = trt.nptype(self.engine.get_binding_dtype(binding_index))
            host_mem = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(device_mem))
            item = {"host": host_mem, "device": device_mem, "shape": shape}
            if self.engine.binding_is_input(binding_index):
                self.inputs.append(item)
            else:
                self.outputs.append(item)
        return True

    def _infer_boxes(self, frame_bgr):
        if self._ai_failed or self.context is None or not self.inputs or not self.outputs:
            return []
        now = time.monotonic()
        if now - self.last_ai_infer < 0.25:
            return []
        self.last_ai_infer = now
        _, _, in_h, in_w = self.inputs[0]["shape"]
        h, w = frame_bgr.shape[:2]
        scale = min(in_w / w, in_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x, pad_y = (in_w - nw) // 2, (in_h - nh) // 2
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)))
        np.copyto(self.inputs[0]["host"], chw.ravel())
        self._cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        for output in self.outputs:
            self._cuda.memcpy_dtoh_async(output["host"], output["device"], self.stream)
        self.stream.synchronize()

        pred = self.outputs[0]["host"].reshape(self.outputs[0]["shape"])
        pred = pred[0] if pred.ndim == 3 else pred
        if pred.ndim == 2 and pred.shape[0] < pred.shape[1]:
            pred = pred.T
        boxes = []
        if pred.ndim == 2 and pred.shape[1] >= 6:
            for row in pred[pred[:, 4] >= YOLO_CONF_THRES]:
                boxes.append(tuple(row[:4]))
        elif pred.ndim == 2 and pred.shape[1] >= 5:
            scores = np.max(pred[:, 4:], axis=1)
            for cx, cy, bw, bh, *_ in pred[scores >= YOLO_CONF_THRES]:
                boxes.append((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))

        result = []
        for x1, y1, x2, y2 in boxes:
            bx1 = int(np.clip((x1 - pad_x) / scale, 0, FRAME_W - 1))
            by1 = int(np.clip((y1 - pad_y) / scale, 0, FRAME_H - 1))
            bx2 = int(np.clip((x2 - pad_x) / scale, 0, FRAME_W))
            by2 = int(np.clip((y2 - pad_y) / scale, 0, FRAME_H))
            if bx2 - bx1 >= 18 and by2 - by1 >= 18:
                result.append((bx1, by1, bx2 - bx1, by2 - by1))
        return result

    def cleanup_ai(self):
        if self.cuda_ctx is not None:
            try:
                self.cuda_ctx.pop()
            except Exception as exc:
                print(f"[WARN] Không thể pop CUDA context khi dừng AI: {exc}")
            try:
                self.cuda_ctx.detach()
            except Exception as exc:
                print(f"[WARN] Không thể detach CUDA context khi dừng AI: {exc}")
        self.cuda_ctx = None
        self.context = None
        self.engine = None

    def reset(self):
        self.last_box = None
        self.last_side_px = None
        self.template = None
        self.lost_frames = MAX_LOST_FRAMES
        self.last_qr_text = None
        self.last_ai_box = None
        self.last_ai_ts = 0.0
        self.ai_session_start = None
        self.ai_cooldown_until = 0.0

    def _decode_zbar(self, img_gray, offset_x=0, offset_y=0, target_qr=None, excluded_qrs=(), scale=1.0):
        if img_gray.size == 0:
            return None, None, None
        codes = zbar_decode(img_gray, symbols=[ZBarSymbol.QRCODE])
        matches = []
        excluded = set(excluded_qrs)
        for code in codes:
            try:
                qr_text = code.data.decode("utf-8", errors="ignore").strip()
            except (AttributeError, UnicodeError):
                continue
            if not qr_text or (target_qr is not None and qr_text != target_qr):
                continue
            if qr_text in excluded:
                continue
            x, y, w, h = code.rect
            if w >= 14 and h >= 14:
                side_px = _qr_mean_side_px(code.polygon, w)
                matches.append((
                    int(w / scale) * int(h / scale),
                    (int(x / scale) + offset_x, int(y / scale) + offset_y, int(w / scale), int(h / scale)),
                    qr_text,
                    side_px / scale,
                ))
        if not matches:
            return None, None, None
        _, box, qr_text, side_px = max(matches, key=lambda m: m[0])
        return box, qr_text, side_px

    def _is_box_pinned_on_map(self, box, robot_pose, landmarks, excluded_qrs):
        if not landmarks or not excluded_qrs:
            return False
        excluded_set = set(excluded_qrs)
        rx_mm, ry_mm, ryaw_deg = robot_pose
        bx, _, bw, _ = box
        cx = bx + bw * 0.5
        bearing_rad = math.radians(ryaw_deg + math.degrees(math.atan2(cx - CENTER_X, CAMERA_FOCAL_PX)))
        ux, uy = math.sin(bearing_rad), math.cos(bearing_rad)
        for qid, info in landmarks.items():
            if qid not in excluded_set:
                continue
            qx_mm, qy_mm = info["pos"]
            dx, dy = qx_mm - rx_mm, qy_mm - ry_mm
            if (dx * ux + dy * uy) > 0 and abs(dx * uy - dy * ux) <= 220.0:
                return True
        return False

    def update(self, gray, target_qr=None, excluded_qrs=(), frame_bgr=None, robot_pose=(0.0, 0.0, 0.0), landmarks=None):
        excluded_qrs = tuple(sorted(set(excluded_qrs or ())))
        query_signature = (target_qr, excluded_qrs)
        if query_signature != self._query_signature:
            self.reset()
            self._query_signature = query_signature

        now = time.monotonic()

        box, qr_text, side_px = self._decode_zbar(gray, target_qr=target_qr, excluded_qrs=excluded_qrs)
        if box is None:
            box, qr_text, side_px = self._decode_zbar(self.clahe.apply(gray), target_qr=target_qr, excluded_qrs=excluded_qrs)

        if box is None and self.last_box is not None:
            lx, ly, lw, lh = self.last_box
            pad = int(max(lw, lh) * 0.75)
            x1, y1 = max(0, lx - pad), max(0, ly - pad)
            x2, y2 = min(FRAME_W, lx + lw + pad), min(FRAME_H, ly + lh + pad)
            box, qr_text, side_px = self._decode_zbar(
                gray[y1:y2, x1:x2], offset_x=x1, offset_y=y1, target_qr=target_qr, excluded_qrs=excluded_qrs
            )

        if box is not None:
            x, y, w, h = box
            self.last_box = box
            self.last_side_px = side_px
            self.lost_frames = 0
            self.ai_session_start = None
            self.last_ai_box = None
            self.last_ai_ts = 0.0
            if qr_text:
                self.last_qr_text = qr_text
            if x >= 0 and y >= 0 and x + w <= FRAME_W and y + h <= FRAME_H:
                self.template = gray[y:y + h, x:x + w].copy()
            return box, "LOCKED"

        if self.last_box is not None and self.template is not None and self.lost_frames < MAX_LOST_FRAMES:
            lx, ly, lw, lh = self.last_box
            th, tw = self.template.shape[:2]
            sx1, sy1 = max(0, lx - MAX_TRACK_SHIFT), max(0, ly - MAX_TRACK_SHIFT)
            sx2, sy2 = min(FRAME_W, lx + lw + MAX_TRACK_SHIFT), min(FRAME_H, ly + lh + MAX_TRACK_SHIFT)
            search_roi = gray[sy1:sy2, sx1:sx2]
            if search_roi.shape[0] > th + 4 and search_roi.shape[1] > tw + 4:
                res = cv2.matchTemplate(search_roi, self.template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                new_x, new_y = sx1 + max_loc[0], sy1 + max_loc[1]
                if max_val >= 0.55 and np.hypot(new_x - lx, new_y - ly) <= MAX_TRACK_SHIFT:
                    self.last_box = (new_x, new_y, tw, th)
                    self.lost_frames += 1
                    return self.last_box, "TRACKING"

        self.lost_frames += 1
        if self.lost_frames < MAX_LOST_FRAMES and self.last_box is not None:
            return self.last_box, "INERTIA"

        if frame_bgr is not None and self.context is not None and now >= self.ai_cooldown_until:
            if self.ai_session_start is None:
                self.ai_session_start = now
            if (now - self.ai_session_start) <= AI_MAX_RUN_SEC:
                ai_boxes = [
                    b for b in self._infer_boxes(frame_bgr)
                    if not self._is_box_pinned_on_map(b, robot_pose, landmarks, excluded_qrs)
                ]
                ai_boxes.sort(key=lambda b: (-max(b[2], b[3]), abs((b[0] + b[2] // 2) - CENTER_X)))
                for ax, ay, aw, ah in ai_boxes:
                    pad_x = max(18, int(aw * YOLO_ROI_PADDING))
                    pad_y = max(18, int(ah * YOLO_ROI_PADDING))
                    x1, y1 = max(0, ax - pad_x), max(0, ay - pad_y)
                    x2, y2 = min(FRAME_W, ax + aw + pad_x), min(FRAME_H, ay + ah + pad_y)
                    roi = gray[y1:y2, x1:x2]
                    if roi.size == 0:
                        continue
                    scale = 2.5 if max(aw, ah) < 70 else 2.0
                    zoomed = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    roi_box, roi_text, roi_side = self._decode_zbar(
                        zoomed, offset_x=x1, offset_y=y1, target_qr=target_qr, excluded_qrs=excluded_qrs, scale=scale
                    )
                    if roi_box is None:
                        clahe_zoom = cv2.resize(self.clahe.apply(roi), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                        roi_box, roi_text, roi_side = self._decode_zbar(
                            clahe_zoom, offset_x=x1, offset_y=y1, target_qr=target_qr, excluded_qrs=excluded_qrs, scale=scale
                        )
                    if roi_box is not None:
                        self.last_box = roi_box
                        self.last_side_px = roi_side
                        self.last_qr_text = roi_text
                        self.lost_frames = 0
                        self.ai_session_start = None
                        return roi_box, "LOCKED"

                if ai_boxes:
                    self.last_box = ai_boxes[0]
                    self.last_side_px = None
                    self.lost_frames = 0
                    self.last_ai_box = ai_boxes[0]
                    self.last_ai_ts = now
                    return ai_boxes[0], "AI_APPROACH"
            else:
                self.ai_session_start = None
                self.ai_cooldown_until = now + AI_COOLDOWN_SEC
                self.last_ai_box = None
                self.last_ai_ts = 0.0

        if self.last_ai_box is not None and (now - self.last_ai_ts) <= min(QR_LOST_GRACE_SEC, AI_MAX_RUN_SEC):
            return self.last_ai_box, "AI_APPROACH"

        self.last_ai_box = None
        self.last_ai_ts = 0.0
        self.last_box = None
        self.last_side_px = None
        self.template = None
        self.last_qr_text = None
        return None, "LOST"


def _draw_tracking_guides(frame):
    guide_color = (128, 128, 128)
    for x in (CENTER_X - DEADZONE_X, CENTER_X, CENTER_X + DEADZONE_X):
        cv2.line(frame, (x, 0), (x, FRAME_H - 1), guide_color, 1, cv2.LINE_8)


def _execute_motor_command(bot, action, speed, steering, previous_command, previous_sent_at):
    command = (action, speed, steering)
    now = time.monotonic()
    if command == previous_command and now - previous_sent_at < MOTOR_COMMAND_REFRESH_SEC:
        return previous_command, previous_sent_at

    if action == "FORWARD":
        bot.setSpeed(speed)
        bot.steering = steering
        bot.forward()
    elif action == "BACKWARD":
        bot.steering = steering
        bot.move(180, speed)
    elif action == "STRAFE_LEFT":
        bot.steering = 0.0
        bot.move(270, speed)
    elif action == "STRAFE_RIGHT":
        bot.steering = 0.0
        bot.move(90, speed)
    elif action == "ROTATE":
        direction = int(steering)
        if direction not in (-1, 1):
            raise ValueError(f"Hướng quay gyro không hợp lệ: {direction}")
        wheel = getattr(getattr(bot, "drv", None), "whl", None)
        if not callable(wheel):
            raise RuntimeError("SerBot không có bot.drv.whl() để quay theo gyro.")
        continuing = previous_command is not None and previous_command[0] == "ROTATE" and previous_command[2] == direction
        if not continuing:
            bot.stop()
            bot.steering = 0.0
        for wheel_id in (1, 2, 3):
            wheel(wheel_id, direction * speed)
    elif action == "STOP":
        bot.steering = 0.0
        bot.stop()
    else:
        raise ValueError(f"Lệnh động cơ không hợp lệ: {action!r}")
    return command, now


class LocalMap:
    """Bản đồ cục bộ giữ nguyên thiết kế test.py (không vẽ đường đi), tối ưu quét tia."""
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.occupancy = np.zeros((MAP_SIZE_PX, MAP_SIZE_PX), dtype=np.float32)
            self.x_mm = 0.0
            self.y_mm = 0.0
            self.yaw_deg = 0.0
            self.last_scan_seq = -1
            self.covered_zones = set()
            self.landmarks = {}

    @staticmethod
    def _world_to_pixel(x_mm, y_mm):
        center = MAP_SIZE_PX // 2
        return (
            int(round(center + x_mm / MAP_RESOLUTION_MM)),
            int(round(center - y_mm / MAP_RESOLUTION_MM)),
        )

    @staticmethod
    def _in_bounds(x, y):
        return 0 <= x < MAP_SIZE_PX and 0 <= y < MAP_SIZE_PX

    def update(self, dt, action, speed, yaw_deg, vectors, scan_seq):
        with self.lock:
            if yaw_deg is not None and math.isfinite(yaw_deg):
                self.yaw_deg = float(yaw_deg)

            offsets = {
                "FORWARD": 0.0,
                "BACKWARD": 180.0,
                "STRAFE_LEFT": 270.0,
                "STRAFE_RIGHT": 90.0,
            }
            if action in offsets and speed is not None and speed > 0:
                safe_dt = min(max(0.0, float(dt)), 0.15)
                distance = (max(0.0, float(speed)) / 40.0) * ODOM_MM_PER_SEC_AT_40 * safe_dt
                heading = math.radians(self.yaw_deg + offsets[action])
                self.x_mm += distance * math.sin(heading)
                self.y_mm += distance * math.cos(heading)

            if vectors is None or scan_seq == self.last_scan_seq:
                return

            self.last_scan_seq = scan_seq
            robot_px, robot_py = self._world_to_pixel(self.x_mm, self.y_mm)
            if not self._in_bounds(robot_px, robot_py):
                return

            ray_stride = 1 if len(vectors) <= 240 else 2
            for vector in vectors[::ray_stride]:
                try:
                    angle = (float(vector[0]) + LIDAR_ANGLE_OFFSET_DEG) % 360.0
                    distance = float(vector[1])
                except (TypeError, ValueError, IndexError, OverflowError):
                    continue
                if not math.isfinite(angle) or not math.isfinite(distance):
                    continue
                if distance <= LIDAR_MIN_VALID or distance > LIDAR_MAX_VALID:
                    continue

                self.covered_zones.add(_lidar_zone_for_angle(angle))
                if distance > MAP_MAX_RANGE_MM:
                    continue

                ray_angle = math.radians(self.yaw_deg + angle)
                hit_x = self.x_mm + distance * math.sin(ray_angle)
                hit_y = self.y_mm + distance * math.cos(ray_angle)
                hit_px, hit_py = self._world_to_pixel(hit_x, hit_y)
                if not self._in_bounds(hit_px, hit_py):
                    continue

                step_count = max(abs(hit_px - robot_px), abs(hit_py - robot_py))
                if step_count > 1:
                    ray_x = np.linspace(robot_px, hit_px, step_count, endpoint=False).astype(np.int32)
                    ray_y = np.linspace(robot_py, hit_py, step_count, endpoint=False).astype(np.int32)
                    self.occupancy[ray_y, ray_x] = np.maximum(
                        -3.0, self.occupancy[ray_y, ray_x] - 0.18
                    )
                self.occupancy[hit_py, hit_px] = min(
                    6.0, self.occupancy[hit_py, hit_px] + 0.85
                )

            np.clip(self.occupancy, -3.0, 6.0, out=self.occupancy)

    def get_pose(self):
        with self.lock:
            return self.x_mm, self.y_mm, self.yaw_deg

    def record_landmark(self, qr_id, distance_mm, bearing_offset_deg):
        if not qr_id or not math.isfinite(distance_mm) or distance_mm <= 0.0:
            return False
        if not math.isfinite(bearing_offset_deg):
            return False
        with self.lock:
            bearing = math.radians(self.yaw_deg + bearing_offset_deg)
            self.landmarks[str(qr_id)] = {
                "pos": (
                    self.x_mm + distance_mm * math.sin(bearing),
                    self.y_mm + distance_mm * math.cos(bearing),
                )
            }
        return True

    def get_landmarks_copy(self):
        with self.lock:
            return {k: {"pos": tuple(v["pos"])} for k, v in self.landmarks.items()}

    def get_landmarks_summary(self):
        with self.lock:
            return [
                {
                    "id": qr_id,
                    "x_m": round(position["pos"][0] / 1000.0, 2),
                    "y_m": round(position["pos"][1] / 1000.0, 2),
                }
                for qr_id, position in sorted(self.landmarks.items())
            ]

    def render(self):
        with self.lock:
            image = np.full(
                (MAP_SIZE_PX, MAP_SIZE_PX, 3), (235, 245, 250), dtype=np.uint8
            )
            grid_step = max(1, int(round(1000.0 / MAP_RESOLUTION_MM)))
            for point in range(0, MAP_SIZE_PX, grid_step):
                cv2.line(image, (point, 0), (point, MAP_SIZE_PX - 1), (215, 225, 230), 1)
                cv2.line(image, (0, point), (MAP_SIZE_PX - 1, point), (215, 225, 230), 1)

            image[self.occupancy < -0.35] = (255, 255, 255)
            image[self.occupancy > 0.75] = (55, 60, 68)

            for landmark in self.landmarks.values():
                landmark_x, landmark_y = self._world_to_pixel(*landmark["pos"])
                if self._in_bounds(landmark_x, landmark_y):
                    cv2.circle(image, (landmark_x, landmark_y), 5, (30, 160, 70), -1)

            robot_x, robot_y = self._world_to_pixel(self.x_mm, self.y_mm)
            if self._in_bounds(robot_x, robot_y):
                angle = math.radians(self.yaw_deg)
                hx = int(round(robot_x + 12 * math.sin(angle)))
                hy = int(round(robot_y - 12 * math.cos(angle)))
                cv2.circle(image, (robot_x, robot_y), 7, (0, 65, 230), -1)
                cv2.line(image, (robot_x, robot_y), (hx, hy), (0, 65, 230), 2)

            return image


class Runner:
    def __init__(self):
        self._state_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._vision_lock = threading.Lock()
        self._vision_result = {
            "box": None,
            "mode": "LOST",
            "active_qr_id": None,
            "frame_seq": -1,
            "frame_ts": 0.0,
            "frame_capture_ts": 0.0,
        }
        self._vision_thread = None
        self._control_mode = "IDLE"
        self.selected_mode = "AUTO"
        self.target_qr = None
        self.completed_qrs = set()
        self._running = False
        self._stopped = False
        self._thread = None
        self._display_thread = None

        self.bot = None
        self.gyro_heading = None
        self.tracker = None
        self.camera = None
        self.sensors = None
        self.mapper = None
        self._hud_frame = None
        self._map_frame = None
        self._status = {
            "selected_mode": "AUTO",
            "control_mode": "IDLE",
            "active_qr": "--",
            "target_qr": "",
            "front_mm": None,
            "rear_mm": None,
            "left_mm": None,
            "right_mm": None,
            "lidar_ok": False,
            "dwell_elapsed": 0.0,
            "dwell_target": DWELL_TARGET_SEC,
            "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
            "saved_landmarks": [],
        }

    def _safe_stop_bot(self):
        if self.bot is None:
            return
        try:
            self.bot.steering = 0.0
        except Exception as exc:
            print(f"[WARN] Không thể đưa steering về 0 khi dừng: {exc}")
        try:
            self.bot.stop()
        except Exception as exc:
            print(f"[ERR] Không thể dừng robot: {exc}")

    def start(self):
        if self._running:
            return
        with self._stop_lock:
            self._stopped = False
        try:
            self.bot = Pilot.SerBot()
            self._safe_stop_bot()
            self.gyro_heading = GyroHeadingTracker(self.bot)
            self.gyro_heading.start()
            self.tracker = QRTracker()
            self.camera = LatestFrameCamera(width=FRAME_W, height=FRAME_H)
            self.sensors = ObstacleSensorFusion(bot=self.bot)
            self.mapper = LocalMap()

            self._running = True
            self._display_thread = threading.Thread(target=self._display_loop, daemon=True)
            self._display_thread.start()
            self._vision_thread = threading.Thread(target=self._vision_loop, daemon=True)
            self._vision_thread.start()
            self._thread = threading.Thread(target=self._control_loop, daemon=True)
            self._thread.start()
        except Exception:
            self.stop()
            raise

    def start_run(self):
        with self._state_lock:
            if self._control_mode == "ESTOP":
                return False, "Đang khóa E-STOP!"
            self._control_mode = self.selected_mode
            mode, target = self.selected_mode, self.target_qr
        if mode == "CONTROL" and not target:
            return True, "Đã bật CONTROL - Hãy chọn mã QR (QR1..QR4)."
        return True, "Đã bắt đầu chạy."

    def stop_run(self):
        with self._state_lock:
            if self._control_mode == "ESTOP":
                return False, "Robot đang khóa E-STOP."
            self._control_mode = "IDLE"
        self._safe_stop_bot()
        return True, "Đã tạm dừng robot (IDLE)."

    def set_mode(self, mode):
        m = str(mode or "AUTO").strip().upper()
        if m not in ("AUTO", "CONTROL"):
            return False, f"Chế độ không hợp lệ: {m}"
        with self._state_lock:
            if self._control_mode == "ESTOP":
                return False, "Đang khóa E-STOP!"
            self.selected_mode = m
            if m == "AUTO":
                self.target_qr = None
            if self._control_mode in ("AUTO", "CONTROL"):
                self._control_mode = m
        return True, f"Đã chuyển sang {m}."

    def set_target_qr(self, qr_name):
        qr = str(qr_name or "").strip().upper()
        if qr not in FIXED_QR_LIST:
            return False, f"Mã QR không hợp lệ ({', '.join(FIXED_QR_LIST)})."
        with self._state_lock:
            if self._control_mode == "ESTOP":
                return False, "Đang khóa E-STOP!"
            self.selected_mode = "CONTROL"
            self.target_qr = qr
            self.completed_qrs.discard(qr)
            if self._control_mode in ("IDLE", "AUTO"):
                self._control_mode = "CONTROL"
        return True, f"Đã chọn mục tiêu: {qr}."

    def reset_map(self):
        with self._state_lock:
            if self._control_mode == "ESTOP":
                return False, "Robot đang khóa E-STOP."
            mapper = self.mapper
            self.completed_qrs.clear()
        if mapper is None:
            return False, "Bản đồ chưa khởi tạo."
        mapper.reset()
        with self._status_lock:
            self._status["dwell_elapsed"] = 0.0
            self._status["saved_landmarks"] = []
        return True, "Đã đặt lại bản đồ."

    def toggle_estop(self, release=None):
        with self._state_lock:
            if release is True or (release is None and self._control_mode == "ESTOP"):
                self._control_mode = "IDLE"
                return True, "Đã mở khóa E-STOP."
            self._control_mode = "ESTOP"
        self._safe_stop_bot()
        return True, "KÍCH HOẠT E-STOP!"

    def get_hud_frame(self):
        with self._frame_lock:
            return None if self._hud_frame is None else self._hud_frame.copy()

    def get_map_frame(self):
        with self._frame_lock:
            return None if self._map_frame is None else self._map_frame.copy()

    def get_status(self):
        with self._status_lock:
            status = dict(self._status)
        with self._state_lock:
            status["control_mode"] = self._control_mode
            status["selected_mode"] = self.selected_mode
            status["target_qr"] = self.target_qr or ""
            completed = set(self.completed_qrs)
        if self.sensors is not None:
            status["lidar_ok"] = self.sensors.is_lidar_healthy()
        if self.mapper is not None:
            x_mm, y_mm, yaw_deg = self.mapper.get_pose()
            status["pose"] = {"x_m": x_mm / 1000.0, "y_m": y_mm / 1000.0, "yaw_deg": yaw_deg}
            status["saved_landmarks"] = [lm for lm in self.mapper.get_landmarks_summary() if lm["id"] in completed]
        return status

    def _display_loop(self):
        last_camera_seq = -1
        last_map_at = 0.0
        map_img = None
        while self._running:
            loop_start = time.monotonic()
            if self.camera is None:
                time.sleep(0.01)
                continue
            ret, frame, camera_seq, _ = self.camera.read_latest(last_camera_seq)
            if not ret or frame is None:
                time.sleep(0.004)
                continue
            last_camera_seq = camera_seq

            vision = self._get_vision_result()
            box, mode = vision["box"], vision["mode"]
            capture_ts = float(vision.get("frame_capture_ts", 0.0))
            overlay_is_fresh = (
                capture_ts > 0.0
                and time.monotonic() - capture_ts <= CAMERA_STALE_TIMEOUT_SEC
            )
            show_box = (
                overlay_is_fresh
                and box is not None
                and mode in ("LOCKED", "TRACKING", "AI_APPROACH")
            )
            color = (
                (0, 255, 0) if mode == "LOCKED"
                else ((0, 165, 255) if mode in ("TRACKING", "INERTIA", "AI_APPROACH") else (0, 0, 255))
            )
            _draw_tracking_guides(frame)
            if show_box:
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.line(frame, (CENTER_X, CENTER_Y), (x + w // 2, y + h // 2), color, 2)
                label = "AI" if mode == "AI_APPROACH" else "QR"
                cv2.putText(
                    frame, label, (max(5, x), max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )

            now = time.monotonic()
            if self._running and self.mapper is not None and (now - last_map_at) >= 0.20:
                map_img = self.mapper.render()
                last_map_at = now

            with self._frame_lock:
                self._hud_frame = frame
                if map_img is not None:
                    self._map_frame = map_img

            remain = DISPLAY_RENDER_INTERVAL_SEC - (time.monotonic() - loop_start)
            if remain > 0.0:
                time.sleep(remain)

    def _get_vision_result(self):
        with self._vision_lock:
            return dict(self._vision_result)

    def _vision_loop(self):
        last_seq = -1
        try:
            self.tracker.init_ai()
        except Exception as exc:
            print(f"[AI] {exc}")

        try:
            while self._running:
                t0 = time.monotonic()
                ret, frame, seq, capture_ts = self.camera.read_latest(last_seq)
                if not ret:
                    time.sleep(0.004)
                    continue
                last_seq = seq
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                with self._state_lock:
                    selected_mode = self.selected_mode
                    target_qr = self.target_qr
                    completed_qrs = set(self.completed_qrs)

                vision_target_qr = target_qr if selected_mode == "CONTROL" else None
                vision_excluded_qrs = completed_qrs if selected_mode == "AUTO" else ()
                if self.mapper is not None:
                    pose = self.mapper.get_pose()
                    landmarks = self.mapper.get_landmarks_copy()
                else:
                    pose = (0.0, 0.0, 0.0)
                    landmarks = {}

                try:
                    box, mode = self.tracker.update(
                        gray,
                        target_qr=vision_target_qr,
                        excluded_qrs=vision_excluded_qrs,
                        frame_bgr=frame,
                        robot_pose=pose,
                        landmarks=landmarks,
                    )
                except Exception as exc:
                    self.tracker._ai_failed = True
                    box, mode = None, "LOST"
                    print(f"[AI] {exc}")

                now_ts = time.monotonic()
                with self._vision_lock:
                    self._vision_result = {
                        "box": box,
                        "mode": mode,
                        "active_qr_id": self.tracker.last_qr_text,
                        "frame_seq": seq,
                        "frame_ts": now_ts,
                        "frame_capture_ts": capture_ts,
                    }

                remain = VISION_LOOP_DT - (time.monotonic() - t0)
                if remain > 0:
                    time.sleep(remain)
        finally:
            if self.tracker is not None:
                self.tracker.cleanup_ai()

    def _control_loop(self):
        avoid_state = {}
        _reset_avoidance_state(avoid_state)
        last_action, last_steering, last_speed = "STOP", 0.0, 0
        last_motor_command, last_motor_command_time = None, 0.0
        pd_dist = DistanceSpeedPD(PD_KP, PD_KD, SPEED_MIN, SPEED_MAX)
        last_pd_speed = SPEED_MIN
        last_map_update = time.monotonic()
        dwell_query = dwell_qr_id = None
        dwell_start_time = last_in_zone_time = None

        try:
            while self._running:
                try:
                    with self._state_lock:
                        control_mode = self._control_mode
                        selected_mode = self.selected_mode
                        target_qr = self.target_qr

                    current_dwell_query = (selected_mode, target_qr)
                    if current_dwell_query != dwell_query:
                        dwell_query = current_dwell_query
                        dwell_start_time = last_in_zone_time = dwell_qr_id = None
                        with self._status_lock:
                            self._status["dwell_elapsed"] = 0.0
                    if control_mode not in ("AUTO", "CONTROL"):
                        dwell_start_time = last_in_zone_time = None

                    zones, sensor_healthy = self.sensors.get_zones()
                    d_front, d_right, d_rear, d_left = zones["FRONT"], zones["RIGHT"], zones["REAR"], zones["LEFT"]
                    with self._status_lock:
                        self._status.update({
                            "front_mm": int(round(d_front)) if math.isfinite(d_front) else None,
                            "rear_mm": int(round(d_rear)) if math.isfinite(d_rear) else None,
                            "left_mm": int(round(d_left)) if math.isfinite(d_left) else None,
                            "right_mm": int(round(d_right)) if math.isfinite(d_right) else None,
                        })

                    map_now = time.monotonic()
                    map_dt = map_now - last_map_update
                    last_map_update = map_now
                    vectors, scan_seq = self.sensors.get_lidar_scan()
                    map_action, map_speed = ("STOP", 0)
                    if last_motor_command is not None and control_mode in ("AUTO", "CONTROL"):
                        map_action, map_speed = last_motor_command[:2]
                    map_yaw, map_yaw_available = self.gyro_heading.get_heading()
                    self.mapper.update(map_dt, map_action, map_speed, map_yaw if map_yaw_available else None, vectors, scan_seq)

                    vision = self._get_vision_result()
                    box, mode, active_qr_id = vision["box"], vision["mode"], vision["active_qr_id"]
                    frame_ts = float(vision.get("frame_ts", 0.0))
                    if frame_ts <= 0.0 or time.monotonic() - frame_ts > CAMERA_STALE_TIMEOUT_SEC:
                        last_motor_command, last_motor_command_time = _execute_motor_command(
                            self.bot, "STOP", 0, 0.0, last_motor_command, last_motor_command_time
                        )
                        self.gyro_heading.set_robot_stopped(True)
                        time.sleep(0.005)
                        continue

                    qr_detected = box is not None and mode in ("LOCKED", "TRACKING", "AI_APPROACH")
                    qr_tracking_active = box is not None and mode in ("LOCKED", "TRACKING", "INERTIA", "AI_APPROACH")
                    qr_cx = None
                    err_x, err_dist = 0, 0.0

                    if qr_detected:
                        x, _, w, _ = box
                        qr_cx = x + (w // 2)
                        side_px = self.tracker.last_side_px or w
                        err_x = qr_cx - CENTER_X
                        err_dist = CAMERA_FOCAL_PX * QR_SIZE_MM / max(1, side_px) - TARGET_DIST_MM
                        pd_speed = pd_dist.update(err_dist, time.monotonic())
                        last_pd_speed = pd_speed
                        steering = float(np.clip(err_x / 230.0, -0.65, 0.65)) if abs(err_x) > DEADZONE_X else 0.0

                        if err_dist > DEADBAND_DIST_MM:
                            action, speed = "FORWARD", pd_speed
                        elif err_dist < -DEADBAND_DIST_MM:
                            action, speed, steering = "BACKWARD", pd_speed, -steering * 0.5
                        elif abs(err_x) > DEADZONE_X:
                            action, speed = "FORWARD", pd_speed
                        else:
                            action, speed, steering = "STOP", 0, 0.0
                        last_action, last_steering, last_speed = action, steering, speed
                    elif mode == "INERTIA":
                        if box is not None:
                            qr_cx = box[0] + (box[2] // 2)
                        action, steering, speed = last_action, last_steering, last_speed
                    else:
                        action, steering, speed = "STOP", 0.0, 0
                        last_action = "STOP"

                    can_navigate = control_mode in ("AUTO", "CONTROL") and not (control_mode == "CONTROL" and not target_qr)
                    target_in_zone = bool(
                        can_navigate and qr_detected and active_qr_id in FIXED_QR_LIST
                        and (control_mode != "CONTROL" or active_qr_id == target_qr)
                        and abs(err_dist) <= DEADBAND_DIST_MM and action == "STOP" and speed <= 0
                    )
                    now = time.monotonic()
                    dwell_elapsed = 0.0
                    dwell_hold_active = target_in_zone
                    if target_in_zone:
                        if dwell_start_time is None or dwell_qr_id != active_qr_id:
                            dwell_start_time, dwell_qr_id = now, active_qr_id
                        last_in_zone_time = now
                        dwell_elapsed = now - dwell_start_time
                    elif dwell_start_time is not None and last_in_zone_time is not None and (now - last_in_zone_time) <= DWELL_JITTER_GRACE_SEC:
                        dwell_elapsed = now - dwell_start_time
                        dwell_hold_active = True
                    else:
                        dwell_start_time = last_in_zone_time = dwell_qr_id = None

                    if target_in_zone and dwell_elapsed >= DWELL_TARGET_SEC:
                        distance_mm = CAMERA_FOCAL_PX * QR_SIZE_MM / max(1, self.tracker.last_side_px or box[2])
                        bearing_deg = math.degrees(math.atan2(err_x, CAMERA_FOCAL_PX))
                        with self._state_lock:
                            if active_qr_id not in self.completed_qrs and self.mapper.record_landmark(active_qr_id, distance_mm, bearing_deg):
                                self.completed_qrs.add(active_qr_id)
                                if control_mode == "CONTROL":
                                    self.target_qr = None
                                    self._control_mode = "IDLE"
                        action, speed, steering = "STOP", 0, 0.0
                        dwell_start_time = last_in_zone_time = dwell_qr_id = None
                        dwell_elapsed = 0.0

                    robot_stopped = last_motor_command is None or last_motor_command[0] == "STOP" or last_motor_command[1] <= 0
                    self.gyro_heading.set_robot_stopped(robot_stopped)
                    yaw_deg, yaw_available = self.gyro_heading.get_heading()

                    if dwell_hold_active:
                        _reset_avoidance_state(avoid_state)
                        action, speed, steering = "STOP", 0, 0.0
                    elif can_navigate:
                        action, speed, steering = apply_obstacle_avoidance(
                            action, speed, steering, zones, sensor_healthy, avoid_state,
                            qr_tracking_active=qr_tracking_active, qr_detected=qr_detected,
                            qr_cx=qr_cx, yaw_deg=yaw_deg, yaw_available=yaw_available, pd_speed=last_pd_speed,
                        )
                    else:
                        _reset_avoidance_state(avoid_state)
                        action, speed, steering = "STOP", 0, 0.0

                    last_motor_command, last_motor_command_time = _execute_motor_command(
                        self.bot, action, speed, steering, last_motor_command, last_motor_command_time
                    )

                    with self._status_lock:
                        self._status.update({
                            "selected_mode": selected_mode,
                            "control_mode": control_mode,
                            "active_qr": active_qr_id or "--",
                            "target_qr": target_qr or "",
                            "dwell_elapsed": dwell_elapsed,
                            "dwell_target": DWELL_TARGET_SEC,
                        })
                    time.sleep(CONTROL_LOOP_DT)
                except Exception as exc:
                    print(f"[ERR] Lỗi vòng điều khiển: {exc}")
                    self._safe_stop_bot()
                    time.sleep(0.04)
        finally:
            self._safe_stop_bot()
