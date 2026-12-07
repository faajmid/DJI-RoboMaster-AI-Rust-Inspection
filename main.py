"""Autonomous RoboMaster wall inspection with MobileNetV4-Conv-Medium."""
from collections import defaultdict, deque
from contextlib import ExitStack
from math import atan2, copysign, cos, degrees, hypot, isfinite, radians, sin
from queue import SimpleQueue
from statistics import median
from threading import Event
from time import monotonic

from robomaster import action, led, robot
from test_model import run as run_camera

# Arm, wall scan and approach
ARM_TARGET_MM, ARM_STEP_MM, ARM_TOLERANCE_MM = (91, 63), 5, 2
ARM_STALL_S, ARM_SETTLE_S, TRAVEL_SPAN_MM = 3.0, 2.0, (220, 150)
TARGET_M, TOLERANCE_M = 0.30, 0.03
SCAN_LIMIT_DEG, SCAN_BIN_DEG, MAX_YAW_DEG = 30, 5, 38
TRANSLATION_MPS, ROTATION_DPS, MIN_DRIVE_MPS, MIN_TURN_DPS = 0.20, 30.0, 0.06, 6.0
KP_APPROACH, KP_ALIGN, KD_ALIGN = 0.8, 2.5, 0.18
ALIGN_DEADBAND_DEG, ALIGN_TOLERANCE_DEG, ALIGN_RATE_DPS, ALIGN_SETTLE_S = 1.5, 2, 3, 0.3

# Smooth movement, following controllers and feedback limits
SIDEWAYS_MPS, LEG_SECONDS = 0.07, 8.0
DISTANCE_DEADBAND_M, HEADING_DEADBAND_DEG, YAW_RATE_DEADBAND_DPS = 0.002, 0.05, 0.2
KP_DISTANCE, MAX_DISTANCE_MPS = 0.6, 0.12
KP_HEADING, KD_YAW_RATE, MAX_HEADING_DPS = 1.2, 0.15, 6.0
WALL_WINDOW_S, WALL_SPAN_M, WALL_RESIDUAL_M, WALL_BLEND = 4.0, 0.20, 0.015, 0.025
MAX_DISTANCE_ERROR_M, MAX_HEADING_ERROR_DEG = 0.15, 8.0
LINEAR_ACCEL_MPS2, ANGULAR_ACCEL_DPS2 = 0.40, 60.0
CONTROL_HZ, WATCHDOG_S, FEEDBACK_AGE_S, CAMERA_MAX_AGE_S = 20, 0.25, 0.35, 0.5
MAX_TRAVEL_M, STALL_S, MAX_SAMPLE_SKEW_S = 0.65, 2.5, 0.15
TOF_MIN_M, TOF_MAX_M = 0.10, 10.0
PERIOD = 1 / CONTROL_HZ

# Confirmed rust responses. Camera and inference settings are at the top of test_model.py.
SLIGHT_STOP_S, HEAVY_STOP_S = 3.0, 3.0
BEEP_GAP_S, BEEP_TIMEOUT_S = 0.12, 5.0
SIGNALS = {"No Rust": ((0, 255, 0), 0), "Slight Rust": ((255, 255, 0), 1), "Heavy Rust": ((255, 0, 0), 3)}
FAILURES = (action.ACTION_FAILED, action.ACTION_REJECTED, action.ACTION_ABORTED, action.ACTION_EXCEPTION)


def angle_error(target, yaw):
    return (target - yaw + 180) % 360 - 180

def bounded(value, minimum, maximum):
    return copysign(min(maximum, max(minimum, abs(value))), value)

def corrections(distance_error, heading_error, rate):
    forward = bounded(KP_DISTANCE * distance_error, 0.01, MAX_DISTANCE_MPS)
    turn = KP_HEADING * heading_error - KD_YAW_RATE * rate
    if abs(heading_error) <= HEADING_DEADBAND_DEG and abs(rate) <= YAW_RATE_DEADBAND_DPS:
        turn = 0.0
    return (forward if abs(distance_error) > DISTANCE_DEADBAND_M else 0.0,
            bounded(turn, 1.0, MAX_HEADING_DPS) if turn else 0.0)

def wall_heading(points, reference):
    """Fit the wall normal using synchronized ToF hits in the odometry frame."""
    c, s = cos(radians(reference)), sin(radians(reference))
    normal, lateral = zip(*((x*c + y*s, -x*s + y*c) for _, x, y in points))
    if max(lateral) - min(lateral) < WALL_SPAN_M:
        return reference
    mx, my = sum(normal) / len(normal), sum(lateral) / len(lateral)
    slope = sum((y - my) * (x - mx) for x, y in zip(normal, lateral)) / sum((y - my)**2 for y in lateral)
    residual = sum((x - mx - slope * (y - my))**2 for x, y in zip(normal, lateral)) / len(normal)
    if residual <= WALL_RESIDUAL_M**2:
        return angle_error(reference - WALL_BLEND * degrees(atan2(slope, 1)), 0)
    return reference


class Inspection:
    def __init__(self, ep, view):
        self.ep, self.view, self.chassis = ep, view, ep.chassis
        self.samples, self.ready, self.signals = {}, Event(), SimpleQueue()
        self.distances, self.hits = deque(maxlen=5), deque()
        self.stage, self.telemetry = "Opening camera", None
        self.reference = self.origin = None

    def overlay(self):
        status = "Inspecting" if self.stage.startswith("Following wall ") else self.stage
        tof = ("ToF: --", f"Ref: {TARGET_M*100:.1f} cm", "Error: --")
        imu = ("IMU: --", "Ref: --", "Error: --")
        telemetry = self.telemetry
        if telemetry:
            distance, yaw, target = telemetry
            tof = (f"ToF: {distance*100:.1f} cm", tof[1], f"Error: {(distance-TARGET_M)*100:+.1f} cm")
            imu = (f"IMU: {yaw:.1f}°", "Ref: --", "Error: --")
            if target is not None:
                imu = (imu[0], f"Ref: {target:.1f}°", f"Error: {angle_error(yaw, target):+.1f}°")
        x, y, z = getattr(self, "command", (0.0, 0.0, 0.0))
        direction = "Left" if y < 0 else "Right" if y > 0 else (
            "Forward" if x > 0 else "Backward" if x < 0 else "Turning" if z else "Stopped")
        return (f"Status: {status}",), tof, imu, (f"Direction: {direction}", f"Speed: {hypot(x, y):.2f} m/s")

    def stop(self):
        self.command = (0.0, 0.0, 0.0)
        self.last_drive = self.stall = self.last_yaw = self.last_tof = None
        self.rate = 0.0
        self.hits.clear()
        self.distances.clear()
        if not self.chassis.drive_wheels(w1=0, w2=0, w3=0, w4=0):
            raise RuntimeError("Wheel stop was not acknowledged.")

    def check(self, delay=0):
        if self.view.quit.wait(delay):
            raise InterruptedError
        now, frame_time = monotonic(), self.view.frame_time
        if frame_time is not None and now - frame_time > CAMERA_MAX_AGE_S:
            raise RuntimeError("Camera feedback lost.")
        return now

    def subscribe(self, stack, name, start, end, size, freq=CONTROL_HZ):
        self.samples[name] = (0, ())

        def receive(data):
            values = tuple(data[:1] if name == "ToF" else data)
            if len(values) != size or not all(v is not None and isfinite(v) for v in values):
                values = ()
            elif name == "arm":
                values = tuple(v - 2**32 if v >= 2**31 else v for v in values)
            elif name == "ToF":
                distance = values[0] / 1000.0  # Slot 1, millimeters to meters.
                values = (distance,) if TOF_MIN_M <= distance <= TOF_MAX_M else ()
            self.samples[name] = monotonic(), values

        if not start(freq=freq, callback=receive):
            raise RuntimeError(f"Could not subscribe to {name}.")
        stack.callback(end)

    def position_arm(self):
        self.stage = "Positioning arm"
        move = settled = None
        while True:
            now = self.check(PERIOD)
            stamp, xy = self.samples["arm"]
            if not stamp:
                continue
            if not xy or now - stamp >= FEEDBACK_AGE_S:
                raise RuntimeError("Arm feedback lost.")
            dx, dy = (goal - actual for goal, actual in zip(ARM_TARGET_MM, xy))
            if abs(dx) > TRAVEL_SPAN_MM[0] or abs(dy) > TRAVEL_SPAN_MM[1]:
                raise RuntimeError("Arm target exceeds its travel span.")
            if move is not None:
                if move.state in FAILURES:
                    raise RuntimeError(f"Arm action {move.state} at {xy} mm.")
                if xy != progress[0]:
                    progress = xy, now
                if not move.has_succeeded or max(abs(a-b) for a, b in zip(xy, goal)) > ARM_TOLERANCE_MM:
                    if now - progress[1] >= ARM_STALL_S:
                        raise RuntimeError(f"Arm stalled at {xy} mm on the way to {goal}.")
                    continue
                move = None
            error = max(abs(dx), abs(dy))
            if error <= ARM_TOLERANCE_MM:
                if settled is None or max(abs(a-b) for a, b in zip(xy, settled[0])) > 1:
                    settled = xy, now
                if now - settled[1] >= ARM_SETTLE_S:
                    return
            else:
                scale = min(1.0, ARM_STEP_MM / error)
                goal = xy[0] + round(dx*scale), xy[1] + round(dy*scale)
                move = self.ep.robotic_arm.moveto(x=goal[0], y=goal[1])
                progress, settled = (xy, now), None

    def read(self, scan=None, adapt=False):
        """Take one feedback snapshot per tick. Stop once during a temporary outage."""
        stage = self.stage
        while True:
            now = self.check()
            samples = self.samples.copy()
            missing = next((name for name, (stamp, values) in samples.items()
                            if not values or now - stamp >= FEEDBACK_AGE_S), None)
            if not missing:
                break
            if self.stage == stage:
                self.stop()
                self.stage, self.telemetry = f"Waiting for fresh {missing}", None
            self.view.quit.wait(PERIOD)
        self.stage = stage
        stamp, (raw,) = samples["ToF"]
        pos_time, (x, y, _) = samples["position"]
        yaw_time, (yaw, pitch, roll) = samples["attitude"]
        if max(abs(pitch), abs(roll)) > 12:
            raise RuntimeError("Unsafe chassis tilt.")
        if max(abs(a - b) for a, b in zip(samples["arm"][1], ARM_TARGET_MM)) > ARM_TOLERANCE_MM:
            raise RuntimeError("Arm left its inspection position.")
        if self.last_yaw and yaw_time > self.last_yaw[0]:
            dt = yaw_time - self.last_yaw[0]
            rate = angle_error(yaw, self.last_yaw[1]) / dt  # Yaw rate comes from timestamped attitude.
            self.rate = self.rate + 0.25 * (rate - self.rate) if dt < FEEDBACK_AGE_S else 0.0
        self.last_yaw = yaw_time, yaw
        if stamp != self.last_tof:
            self.distances.append(raw)
            self.last_tof = stamp
        distance = median(self.distances)
        tof_distance = distance
        if abs(stamp - yaw_time) <= MAX_SAMPLE_SKEW_S:
            if scan is not None:
                scan.setdefault(stamp, (raw, yaw))
            if adapt and abs(stamp - pos_time) <= MAX_SAMPLE_SKEW_S and (not self.hits or stamp > self.hits[-1][0]):
                self.hits.append((stamp, x + raw*cos(radians(yaw)), y + raw*sin(radians(yaw))))
                while stamp - self.hits[0][0] > WALL_WINDOW_S:
                    self.hits.popleft()
                self.reference = wall_heading(self.hits, self.reference)
        if self.origin:
            self.check_calibration(x, y, yaw, samples["velocity"][1][3], now)
        elif self.reference is not None:
            distance *= cos(radians(angle_error(self.reference, yaw)))
        self.telemetry = tof_distance, yaw, self.reference
        return (x, y, yaw), raw, distance

    def check_calibration(self, x, y, yaw, vx, now):
        ox, oy, start_yaw = self.origin
        if hypot(x-ox, y-oy) > MAX_TRAVEL_M or abs(angle_error(yaw, start_yaw)) > MAX_YAW_DEG:
            raise RuntimeError("Calibration travel or rotation limit reached.")
        forward = abs(self.command[0]) >= MIN_DRIVE_MPS
        if not forward and abs(self.command[2]) < MIN_TURN_DPS:
            self.stall = None
        elif self.stall is None:
            self.stall = now, x, y, yaw
        elif now - self.stall[0] >= STALL_S:
            _, sx, sy, syaw = self.stall
            if forward:
                stalled = hypot(x-sx, y-sy) < 0.01 and abs(vx) < MIN_DRIVE_MPS / 2
            else:
                stalled = abs(angle_error(yaw, syaw)) < 1
            if stalled:
                raise RuntimeError("Chassis stalled during calibration.")
            self.stall = now, x, y, yaw

    def drive(self, x=0.0, y=0.0, z=0.0):
        now = self.check()
        dt = PERIOD if self.last_drive is None else now - self.last_drive
        if dt >= WATCHDOG_S:
            raise RuntimeError("Motor command watchdog interval missed.")
        accel = (LINEAR_ACCEL_MPS2, LINEAR_ACCEL_MPS2, ANGULAR_ACCEL_DPS2)
        self.command = tuple(v + bounded(goal-v, 0, a*min(dt, PERIOD))
                             for v, goal, a in zip(self.command, (x, y, z), accel))
        self.chassis.drive_speed(*self.command, timeout=WATCHDOG_S)  # Unacknowledged DJI command.
        self.last_drive = now
        self.view.quit.wait(max(0, now + PERIOD - monotonic()))

    def align(self, target, scan=None, approach=False):
        stable = None
        while True:
            (_, _, yaw), raw, distance = self.read(scan)
            error = angle_error(target, yaw)
            turn = KP_ALIGN * error - KD_ALIGN * self.rate
            speed = min(ROTATION_DPS, max(MIN_TURN_DPS, abs(turn)))
            turn = speed if turn > 0 else -speed
            if abs(error) < ALIGN_DEADBAND_DEG and abs(self.rate) < ALIGN_RATE_DPS:
                turn = 0.0
            forward = 0.0
            if approach:
                aligned = abs(error) <= ALIGN_TOLERANCE_DEG and abs(self.rate) <= ALIGN_RATE_DPS
                done = aligned and max(abs(raw-TARGET_M), abs(distance-TARGET_M)) <= TOLERANCE_M
                if done:
                    turn = 0.0
                elif aligned and (raw-TARGET_M)*(distance-TARGET_M) >= 0:
                    speed = min(TRANSLATION_MPS, max(MIN_DRIVE_MPS, KP_APPROACH * abs(distance - TARGET_M)))
                    forward = speed if distance > TARGET_M else -speed
            else:
                stable = (stable or monotonic()) if turn == 0 else None
                done = stable is not None and monotonic() - stable >= ALIGN_SETTLE_S
            self.drive(forward, z=turn)
            if done and not any(self.command):
                return

    def calibrate(self):
        self.stage, self.reference = "Scanning wall", None
        self.origin, _, _ = self.read()
        start = self.origin[2]
        scan = {}
        self.align(start - SCAN_LIMIT_DEG)
        self.align(start + SCAN_LIMIT_DEG, scan)
        if not scan:
            raise RuntimeError("Scan had no synchronized ToF and yaw samples.")
        # Pick the measured yaw nearest the median in the shortest-distance bin.
        bins = defaultdict(list)
        for raw, yaw in scan.values():
            bins[round(angle_error(yaw, start) / SCAN_BIN_DEG)].append((raw, yaw))
        best = min(bins.values(), key=lambda group: median(d for d, _ in group))
        shortest = median(d for d, _ in best)
        _, self.reference = min(best, key=lambda pair: abs(pair[0]-shortest))
        self.stage = "Facing wall"
        self.align(self.reference)
        self.stage = "Adjusting wall distance"
        self.align(self.reference, approach=True)
        self.stop()
        self.origin = None

    def follow(self):
        direction, episode = -1, "No Rust"
        while True:
            self.view.confirm_after = float("inf")
            self.calibrate()
            self.view.confirm_after = monotonic()
            leg_end = self.view.confirm_after + LEG_SECONDS
            pending = None
            while True:
                driving = self.last_drive is not None
                (_, _, yaw), raw, distance = self.read(adapt=pending is None)
                error = angle_error(self.reference, yaw)
                if (raw < TARGET_M - MAX_DISTANCE_ERROR_M or abs(distance - TARGET_M) > MAX_DISTANCE_ERROR_M
                        or abs(error) > MAX_HEADING_ERROR_DEG):
                    self.stop()
                    self.view.confirm_after = float("inf")
                    self.ready.clear()
                    self.stage = "Place robot on ground, then press SPACE to recalibrate"
                    while not self.ready.is_set():
                        self.check(PERIOD)
                    self.samples = dict.fromkeys(self.samples, (0, ()))
                    break
                now = monotonic()
                if driving and self.last_drive is None and pending is None:
                    leg_end = now + LEG_SECONDS
                since, label = self.view.confirmed
                # The full confirmation window must come after calibration or the last rust hold.
                if pending is None and since >= self.view.confirm_after and label != episode:
                    if label == "No Rust":
                        episode = label
                        self.signals.put(label)
                    else:
                        pending, pause_start = label, now
                        self.stage = f"Slowing for {label}"
                if pending:
                    if any(self.command):
                        self.drive()
                        continue
                    self.stop()
                    episode, pending = pending, None
                    self.signals.put(episode)
                    self.stage = f"Stopped for {episode}"
                    duration = SLIGHT_STOP_S if episode == "Slight Rust" else HEAVY_STOP_S
                    hold_end = monotonic() + duration
                    while monotonic() < hold_end:
                        self.read()
                        self.view.quit.wait(PERIOD)
                    self.view.confirm_after = monotonic()
                    leg_end += self.view.confirm_after - pause_start
                    continue
                if now >= leg_end:
                    direction, leg_end = -direction, now + LEG_SECONDS
                self.stage = "Following wall left" if direction < 0 else "Following wall right"
                forward, turn = corrections(distance-TARGET_M, error, self.rate)
                self.drive(forward, direction*SIDEWAYS_MPS, turn)

    def run(self):
        with ExitStack() as stack:
            try:
                while self.view.frame_time is None:
                    self.check(PERIOD)
                self.stop()
                arm, chassis, sensor = self.ep.robotic_arm, self.chassis, self.ep.sensor
                self.subscribe(stack, "arm", arm.sub_position, arm.unsub_position, 2, 10)
                self.position_arm()
                self.subscribe(stack, "position", chassis.sub_position, chassis.unsub_position, 3)
                self.subscribe(stack, "attitude", chassis.sub_attitude, chassis.unsub_attitude, 3)
                self.subscribe(stack, "velocity", chassis.sub_velocity, chassis.unsub_velocity, 6)
                self.subscribe(stack, "ToF", sensor.sub_distance, sensor.unsub_distance, 1)
                self.follow()
            except InterruptedError:
                if not self.view.quit.is_set():
                    raise
            finally:
                self.stop()


def set_color(ep, label):
    (r, g, b), _ = SIGNALS[label]
    if not ep.led.set_led(comp=led.COMP_BOTTOM_ALL, r=r, g=g, b=b, effect=led.EFFECT_ON):
        raise RuntimeError(f"{label} LED command was not acknowledged.")

def signal_rust(ep, view, signals):
    for label in iter(signals.get, None):
        if view.quit.is_set():
            return
        set_color(ep, label)
        for i in range(SIGNALS[label][1]):
            if view.quit.wait(BEEP_GAP_S if i else 0):
                return
            beep = ep.play_sound(robot.SOUND_ID_2C, times=1)
            if (not beep.wait_for_completed(timeout=BEEP_TIMEOUT_S) or beep.state in FAILURES
                    or not (beep.has_succeeded or beep.is_completed)):
                raise RuntimeError(f"Speaker action ended in {beep.state}.")

def start_inspection(ep, view, devices, pool):
    movement = Inspection(ep, view)
    devices.callback(ep.led.set_led, comp=led.COMP_BOTTOM_ALL, effect=led.EFFECT_OFF)
    set_color(ep, "No Rust")
    for task, args in [(movement.run, ()), (signal_rust, (ep, view, movement.signals))]:
        future = pool.submit(task, *args)
        future.add_done_callback(lambda _: view.quit.set())
        devices.callback(future.result)  # Report worker failures after both have stopped.
    return movement

if __name__ == "__main__":
    raise SystemExit(run_camera(start_inspection))
