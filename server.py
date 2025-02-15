import argparse
import os
import threading
import time

import numpy as np
from flask import Flask, jsonify, request, send_file

from hardware import ServoBank
from model import WING_TYPES, Controller

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def build_app(controller):
    app = Flask(__name__)

    @app.route("/", methods=["GET"])
    def page():
        return send_file(os.path.join(BASE_DIR, "index.html"))

    @app.route("/orientation", methods=["POST"])
    def receive():
        payload = request.get_json(force=True, silent=True)
        if payload is None:
            return jsonify({"error": "invalid json"}), 400
        items = payload.get("orientation", [payload]) if isinstance(payload, dict) else payload
        results = []
        for item in items:
            try:
                roll = float(item["roll"])
                pitch = float(item["pitch"])
                yaw = float(item["yaw"])
            except (KeyError, TypeError, ValueError):
                return jsonify({"error": "each item needs numeric roll, pitch and yaw"}), 400
            results.append(controller.process(roll, pitch, yaw))
        return jsonify({"results": results})

    @app.route("/state", methods=["GET"])
    def state():
        return jsonify(controller.state())

    @app.route("/history", methods=["GET"])
    def history():
        return jsonify(list(controller.history))

    @app.route("/compare", methods=["GET"])
    def compare():
        disturbance = float(request.args.get("disturbance", 25.0))
        effort = float(request.args.get("effort", 0.5))
        return jsonify(controller.compare_wings(disturbance, effort))

    @app.route("/wing", methods=["POST"])
    def wing():
        payload = request.get_json(force=True, silent=True) or {}
        name = payload.get("type")
        if name not in WING_TYPES:
            return jsonify({"error": "unknown wing", "options": list(WING_TYPES)}), 400
        controller.wing = name
        return jsonify({"wing": name})

    @app.route("/retrain", methods=["POST"])
    def retrain():
        return jsonify({"cv_mse": controller.train_model()})

    return app


def simulate(controller, stop, rate=20.0):
    rng = np.random.default_rng(3)
    state = np.zeros(3)
    while not stop.is_set():
        if rng.random() < 0.05:
            state += rng.uniform(-30.0, 30.0, 3)
        measured = state + rng.normal(0.0, 1.2, 3)
        result = controller.process(*measured)
        stability = WING_TYPES[controller.wing]["stability"]
        decay = min(0.6, 0.06 + 0.1 * stability + 0.25 * result["effort"])
        state = state * (1.0 - decay)
        time.sleep(1.0 / rate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--http-port", type=int, default=8000)
    parser.add_argument("--wing", default="high", choices=list(WING_TYPES))
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    bank = ServoBank(None if args.simulate else args.port, args.baud)
    controller = Controller(bank, args.wing, args.retrain)
    bank.listener = controller.process
    stop = threading.Event()
    if args.simulate:
        threading.Thread(target=simulate, args=(controller, stop), daemon=True).start()
    app = build_app(controller)
    try:
        app.run(host=args.host, port=args.http_port, threaded=True)
    finally:
        stop.set()
        bank.close()


if __name__ == "__main__":
    main()