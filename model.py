import math
import os
import threading
import time
from collections import deque

import numpy as np

SERVO_NAMES = ("rudder", "elevator", "aileron", "morph")
SERVO_LIMITS = {
    "rudder": (30.0, 150.0),
    "elevator": (40.0, 140.0),
    "aileron": (45.0, 135.0),
    "morph": (60.0, 120.0),
}
CENTER = 90.0
MAX_DEFLECTION = 60.0
MAX_STEP = 25.0
INPUT_SCALE = 45.0
WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wing_morph_model.npz")

WING_TYPES = {
    "high": {"stability": 1.00, "lift": 1.00, "drag": 1.00},
    "mid": {"stability": 0.70, "lift": 0.97, "drag": 0.96},
    "low": {"stability": 0.45, "lift": 0.95, "drag": 0.94},
    "gull": {"stability": 0.62, "lift": 0.96, "drag": 1.02},
    "inverted_gull": {"stability": 0.55, "lift": 0.94, "drag": 1.05},
    "anhedral": {"stability": 0.30, "lift": 0.93, "drag": 0.98},
    "dihedral": {"stability": 0.85, "lift": 0.98, "drag": 1.01},
}


class Kalman:
    def __init__(self, process_noise=0.02, measurement_noise=1.5):
        self.q = process_noise
        self.r = measurement_noise
        self.x = None
        self.p = 1.0

    def update(self, z):
        if self.x is None:
            self.x = float(z)
            return self.x
        self.p += self.q
        gain = self.p / (self.p + self.r)
        self.x += gain * (z - self.x)
        self.p *= 1.0 - gain
        return self.x


class Network:
    def __init__(self, sizes=(3, 5, 5, 5, 4), seed=7):
        rng = np.random.default_rng(seed)
        self.sizes = tuple(sizes)
        self.w = [rng.normal(0.0, math.sqrt(2.0 / (a + b)), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros((1, n)) for n in sizes[1:]]
        self.mw = [np.zeros_like(m) for m in self.w]
        self.vw = [np.zeros_like(m) for m in self.w]
        self.mb = [np.zeros_like(m) for m in self.b]
        self.vb = [np.zeros_like(m) for m in self.b]
        self.t = 0

    def forward(self, x):
        acts = [x]
        for w, b in zip(self.w, self.b):
            acts.append(np.tanh(acts[-1] @ w + b))
        return acts

    def predict(self, x):
        return self.forward(x)[-1]

    def mse(self, x, y):
        return float(np.mean((self.predict(x) - y) ** 2))

    def step(self, x, y, lr):
        acts = self.forward(x)
        scale = 2.0 / (x.shape[0] * y.shape[1])
        delta = (acts[-1] - y) * (1.0 - acts[-1] ** 2) * scale
        gw = [None] * len(self.w)
        gb = [None] * len(self.b)
        for i in reversed(range(len(self.w))):
            gw[i] = acts[i].T @ delta
            gb[i] = delta.sum(axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.w[i].T) * (1.0 - acts[i] ** 2)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        groups = ((self.w, gw, self.mw, self.vw), (self.b, gb, self.mb, self.vb))
        for i in range(len(self.w)):
            for params, grads, m, v in groups:
                m[i] = b1 * m[i] + (1.0 - b1) * grads[i]
                v[i] = b2 * v[i] + (1.0 - b2) * grads[i] ** 2
                m_hat = m[i] / (1.0 - b1 ** self.t)
                v_hat = v[i] / (1.0 - b2 ** self.t)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def train(self, x, y, epochs, lr=0.01, batch=64, seed=0):
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                pick = order[start:start + batch]
                self.step(x[pick], y[pick], lr)

    def clone(self):
        other = Network(self.sizes)
        other.w = [m.copy() for m in self.w]
        other.b = [m.copy() for m in self.b]
        return other

    def save(self, path):
        data = {f"w{i}": m for i, m in enumerate(self.w)}
        data.update({f"b{i}": m for i, m in enumerate(self.b)})
        np.savez(path, **data)

    def load(self, path):
        data = np.load(path)
        self.w = [data[f"w{i}"] for i in range(len(self.w))]
        self.b = [data[f"b{i}"] for i in range(len(self.b))]


def target_law(x):
    roll, pitch, yaw = x[:, 0], x[:, 1], x[:, 2]
    rudder = -(0.8 * yaw + 0.3 * roll)
    elevator = -(0.85 * pitch + 0.2 * roll)
    aileron = -0.9 * roll
    morph = np.hypot(roll, pitch) * 1.1 - 0.3
    return np.clip(np.stack([rudder, elevator, aileron, morph], axis=1), -1.0, 1.0)


def make_dataset(count, seed=1, noise=0.02):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (count, 3))
    y = np.clip(target_law(x) + rng.normal(0.0, noise, (count, 4)), -1.0, 1.0)
    return x, y


def cross_validate(x, y, folds=5, epochs=120):
    rng = np.random.default_rng(5)
    order = rng.permutation(len(x))
    parts = np.array_split(order, folds)
    scores = []
    for i in range(folds):
        val = parts[i]
        train = np.concatenate([parts[j] for j in range(folds) if j != i])
        net = Network(seed=i)
        net.train(x[train], y[train], epochs, seed=i)
        scores.append(net.mse(x[val], y[val]))
    return sum(scores) / folds, scores


def aero_estimate(alpha_deg, wing):
    profile = WING_TYPES[wing]
    magnitude = abs(alpha_deg)
    if magnitude <= 14.0:
        cl = 0.1 * alpha_deg
    else:
        cl = math.copysign(max(1.4 - 0.08 * (magnitude - 14.0), 0.4), alpha_deg)
    cl *= profile["lift"]
    cd = 0.03 * profile["drag"] + cl ** 2 / (math.pi * 6.0 * 0.85)
    return cl, cd


def recovery_estimate(disturbance, wing, effort):
    stability = WING_TYPES[wing]["stability"]
    return 0.4 + disturbance / (30.0 * (0.5 + stability) * (0.6 + effort))


class Controller:
    def __init__(self, bank, wing="high", retrain=False):
        self.bank = bank
        self.wing = wing
        self.lock = threading.RLock()
        self.filters = {axis: Kalman() for axis in ("roll", "pitch", "yaw")}
        self.first = {"roll": None, "pitch": None, "yaw": None}
        self.latest = {"roll": None, "pitch": None, "yaw": None}
        self.buffer = deque(maxlen=2000)
        self.history = deque(maxlen=300)
        self.samples = 0
        self.refinements = 0
        self.cv_score = None
        self.net = Network()
        if os.path.exists(WEIGHTS_FILE) and not retrain:
            self.net.load(WEIGHTS_FILE)
            print("Loaded saved weights")
        else:
            self.train_model()
        self.baseline = self.net.clone()

    def train_model(self):
        x, y = make_dataset(4000)
        score, folds = cross_validate(x, y)
        net = Network()
        net.train(x, y, 400)
        with self.lock:
            self.net = net
            self.baseline = net.clone()
            self.cv_score = score
        net.save(WEIGHTS_FILE)
        print(f"Cross-validation MSE {score:.5f} across {len(folds)} folds")
        return score

    def refine(self):
        with self.lock:
            if len(self.buffer) < 100:
                return
            live = np.array(self.buffer)
            current = self.net.clone()
        live_x, live_y = live[:, :3], live[:, 3:]
        fresh_x, fresh_y = make_dataset(800, seed=int(time.time()) % 100000)
        train_x = np.vstack([live_x, fresh_x])
        train_y = np.vstack([live_y, fresh_y])
        candidate = current.clone()
        candidate.train(train_x, train_y, 40, lr=0.002)
        check_x, check_y = make_dataset(1000, seed=99, noise=0.0)
        if candidate.mse(check_x, check_y) < current.mse(check_x, check_y):
            with self.lock:
                self.net = candidate
                self.refinements += 1
            candidate.save(WEIGHTS_FILE)

    def process(self, roll, pitch, yaw):
        raw = {"roll": roll, "pitch": pitch, "yaw": yaw}
        with self.lock:
            smooth = {axis: self.filters[axis].update(value) for axis, value in raw.items()}
            for axis, value in smooth.items():
                if self.first[axis] is None:
                    self.first[axis] = value
                self.latest[axis] = value
            x = np.clip(np.array([[smooth["roll"], smooth["pitch"], smooth["yaw"]]]) / INPUT_SCALE, -1.0, 1.0)
            out = self.net.predict(x)[0]
            commands = {}
            for name, value in zip(SERVO_NAMES, out):
                commands[name] = self.bank.write(name, CENTER + MAX_DEFLECTION * float(value))
            self.bank.flush()
            self.buffer.append(np.concatenate([x[0], target_law(x)[0]]))
            self.samples += 1
            due = self.samples % 200 == 0
            disturbance = math.sqrt(sum(v ** 2 for v in smooth.values()))
            effort = float(np.mean(np.abs(out)))
            alpha = 0.5 * smooth["pitch"] + 3.0 + 0.05 * (commands["morph"] - CENTER)
            cl, cd = aero_estimate(alpha, self.wing)
            record = {
                "time": time.time(),
                "raw": raw,
                "filtered": smooth,
                "servo_angles": commands,
                "angle_of_attack": alpha,
                "lift_coefficient": cl,
                "drag_coefficient": cd,
                "estimated_recovery_s": recovery_estimate(disturbance, self.wing, effort),
                "effort": effort,
            }
            self.history.append(record)
        if due:
            threading.Thread(target=self.refine, daemon=True).start()
        return record

    def compare_wings(self, disturbance=25.0, effort=0.5):
        table = {}
        for name in WING_TYPES:
            cl, cd = aero_estimate(5.0, name)
            table[name] = {
                "recovery_s": recovery_estimate(disturbance, name, effort),
                "lift_coefficient": cl,
                "drag_coefficient": cd,
                "stability": WING_TYPES[name]["stability"],
            }
        return table

    def state(self):
        with self.lock:
            return {
                "wing": self.wing,
                "samples": self.samples,
                "refinements": self.refinements,
                "cv_mse": self.cv_score,
                "first_values": self.first,
                "latest_values": self.latest,
                "servo_angles": dict(self.bank.angles),
                "last": self.history[-1] if self.history else None,
            }