# ===========================================================================================================
# File: RunEarlyFusion.py
# ===========================================================================================================
# Description:
#   Drive the QCar with the early-fusion camera + 2D LiDAR model (model/early-fusion).
#   Builds the same 5-channel input as training (fusion.to_points/pad + model.fuse), runs the TFLite
#   model, applies the LiDAR emergency-stop rule (fusion.safe_throttle), and writes to the car.
#
# Run on the QCar (from this folder):
#   sudo python3 RunEarlyFusion.py --dry-run                  # print predictions only, car never moves
#   sudo python3 RunEarlyFusion.py --throttle 0.05            # model steers, fixed slow throttle
#   sudo python3 RunEarlyFusion.py                            # model steers and sets throttle
#
#   --model defaults to ../early_fusion.tflite (repo root, where train.py --tflite writes it).
#   Ctrl+C stops the car and closes everything.
# ===========================================================================================================
import argparse
import os
import sys
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path += [os.path.join(ROOT, 'LidarStuff'), os.path.join(ROOT, 'model', 'early-fusion')]

import fusion
from model import fuse, IMAGE_WIDTH, IMAGE_HEIGHT   # numpy only; no TensorFlow import

MAX_STEERING = 0.5
LIDAR_STALE = 0.5   # s; a scan older than this counts as missing

parser = argparse.ArgumentParser()
parser.add_argument('--model', default=os.path.join(ROOT, 'early_fusion.tflite'))
parser.add_argument('--dry-run', action='store_true', help='Run the model and print, but never move the car')
parser.add_argument('--throttle', type=float, default=None,
                    help='Fixed throttle instead of the model throttle (model still steers)')
parser.add_argument('--max-throttle', type=float, default=0.08,
                    help='Cap on forward throttle (training labels max out at 0.08)')
parser.add_argument('--steering-gain', type=float, default=1.0, help='Multiply predicted steering')
parser.add_argument('--hz', type=float, default=10.0, help='Control rate; training data was 10 Hz')
parser.add_argument('--stop-distance', type=float, default=0.45, help='Emergency stop range (m)')
parser.add_argument('--no-safety', action='store_true', help='Disable the LiDAR emergency stop (not advised)')
parser.add_argument('--swap-outputs', action='store_true',
                    help='Use if steering and throttle come out swapped for your TFLite file')
args = parser.parse_args()


def load_interpreter(path):
    """TFLite interpreter from tflite_runtime if present, otherwise full TensorFlow."""
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    interp = Interpreter(model_path=path)
    interp.allocate_tensors()
    return interp


interp = load_interpreter(args.model)
inp = interp.get_input_details()[0]
expected = (1, IMAGE_HEIGHT, IMAGE_WIDTH, 5)
if tuple(inp['shape']) != expected:
    raise SystemExit('Model input %s, expected %s' % (tuple(inp['shape']), expected))
# get_output_details() order is not the Keras order; the ":0"/":1" name suffix is.
# Keras outputs are [steering, throttle].
outs = sorted(interp.get_output_details(), key=lambda o: o['name'])
steer_idx, thr_idx = outs[0]['index'], outs[1]['index']
if args.swap_outputs:
    steer_idx, thr_idx = thr_idx, steer_idx
print('Loaded %s  outputs: steering=%s throttle=%s' % (
    args.model, *[o['name'] for o in (outs[::-1] if args.swap_outputs else outs)]))

# Hardware is opened after the model loads, so a bad model file fails before the car is touched.
from pal.products.qcar import QCar
from pal.utilities.vision import Camera2D
from lidar2 import Lidar

camera = Camera2D(cameraId="3", frameWidth=420, frameHeight=220, frameRate=30)
lidar = Lidar(type='RPLidar')
car = QCar(readMode=0)

running = True
scan = (None, None, None)   # latest (t, angles, distances)
scan_lock = threading.Lock()


def lidar_loop():
    """Keep the newest scan; only re-stamp when the data changes so a dead LiDAR shows up as stale."""
    global scan
    last = None
    while running:
        lidar.read()
        d = np.array(lidar.distances, dtype=np.float32).ravel()
        if d.size and (last is None or not np.array_equal(d, last)):
            last = d
            with scan_lock:
                scan = (time.time(), np.array(lidar.angles, dtype=np.float32).ravel(), d)
        time.sleep(0.005)


def predict(image, angles, distances):
    """Same preprocessing as training. Missing sensors are zero-filled, as in train.py --keep-missing."""
    if image is not None:
        image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT))   # fusion.load_image uses cv2.resize too
    else:
        image = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    if angles is not None:
        points, mask = fusion.pad(fusion.to_points(angles, distances))
    else:
        points, mask = np.zeros((fusion.MAX_POINTS, 2), np.float32), np.zeros(fusion.MAX_POINTS, bool)
    x = fuse(image[None], points[None], mask[None]).astype(np.float32)
    interp.set_tensor(inp['index'], x)
    interp.invoke()
    return float(interp.get_tensor(steer_idx)[0, 0]), float(interp.get_tensor(thr_idx)[0, 0])


def main():
    global running
    threading.Thread(target=lidar_loop, daemon=True).start()
    period = 1.0 / args.hz
    LEDs = np.zeros(8)
    print('DRY RUN: the car will not move' if args.dry_run else 'DRIVING: Ctrl+C to stop')

    # Wait for the first scan so the safety rule has data from the start.
    t0 = time.time()
    while scan[0] is None and time.time() - t0 < 5:
        time.sleep(0.05)
    if scan[0] is None:
        print('Warning: no LiDAR scan after 5 s; the car will not drive without one')

    try:
        while True:
            start = time.time()
            camera.read()
            image = camera.imageData
            if image is not None:
                image = image.copy()
            with scan_lock:
                lidar_t, angles, distances = scan
            lidar_ok = lidar_t is not None and start - lidar_t < LIDAR_STALE
            if not lidar_ok:
                angles = distances = None

            t_inf = time.time()
            raw_steer, raw_thr = predict(image, angles, distances)
            ms = (time.time() - t_inf) * 1000

            steering = float(np.clip(raw_steer * args.steering_gain, -MAX_STEERING, MAX_STEERING))
            throttle = args.throttle if args.throttle is not None else raw_thr
            throttle = float(np.clip(throttle, 0.0, args.max_throttle))   # forward only

            stopped = ''
            if not lidar_ok:
                throttle, stopped = 0.0, 'NO LIDAR'      # can't check for obstacles: don't drive
            elif not args.no_safety:
                safe = fusion.safe_throttle(throttle, angles, distances, stop_distance=args.stop_distance)
                if safe != throttle:
                    throttle, stopped = safe, 'STOP (obstacle)'
            if image is None:
                stopped += ' no camera'

            if not args.dry_run:
                car.write(throttle=throttle, steering=steering, LEDs=LEDs)
            print('steer %+.3f (raw %+.3f)  thr %.3f (raw %+.3f)  %4.0f ms  %s' % (
                steering, raw_steer, throttle, raw_thr, ms, stopped))

            time.sleep(max(0.0, period - (time.time() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        car.write(throttle=0, steering=0, LEDs=np.zeros(8))
        time.sleep(0.1)
        lidar.terminate()
        camera.terminate()
        car.terminate()
        print('Stopped')


if __name__ == '__main__':
    main()
