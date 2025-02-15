import threading
import time

from model import CENTER, MAX_STEP, SERVO_LIMITS, SERVO_NAMES

try:
    import serial
except ImportError:
    serial = None


class ServoBank:
    def __init__(self, port, baud=115200):
        self.angles = {name: CENTER for name in SERVO_NAMES}
        self.link = None
        self.listener = None
        self.write_lock = threading.Lock()
        self.running = False
        if serial is not None and port:
            try:
                self.link = serial.Serial(port, baud, timeout=0.2)
                time.sleep(2.0)
                self.running = True
                threading.Thread(target=self.read_loop, daemon=True).start()
                print(f"Arduino connected on {port}")
            except Exception as error:
                print(f"Arduino unavailable on {port}: {error}")
                self.link = None
        if self.link is None:
            print("Running in software-only mode, servo angles are tracked but not sent")

    def write(self, name, angle):
        low, high = SERVO_LIMITS[name]
        target = min(max(float(angle), low), high)
        move = min(max(target - self.angles[name], -MAX_STEP), MAX_STEP)
        self.angles[name] += move
        return self.angles[name]

    def flush(self):
        if self.link is None:
            return
        values = ",".join(f"{self.angles[name]:.1f}" for name in SERVO_NAMES)
        with self.write_lock:
            try:
                self.link.write(f"A,{values}\n".encode("ascii"))
            except Exception as error:
                print(f"Serial write failed: {error}")

    def read_loop(self):
        while self.running:
            try:
                raw = self.link.readline().decode("ascii", errors="ignore").strip()
            except Exception:
                time.sleep(0.1)
                continue
            if not raw.startswith("S,"):
                continue
            parts = raw.split(",")
            if len(parts) != 4:
                continue
            try:
                roll, pitch, yaw = (float(p) for p in parts[1:])
            except ValueError:
                continue
            if self.listener is not None:
                self.listener(roll, pitch, yaw)

    def close(self):
        self.running = False
        for name in SERVO_NAMES:
            self.angles[name] = CENTER
        self.flush()
        if self.link is not None:
            time.sleep(0.2)
            self.link.close()