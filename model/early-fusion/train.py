"""Train the early-fusion driving model on SensorFusion session folders."""

import argparse
import csv
import glob
import json
import math
import os
import sys
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Allow this script to import the shared loader when run from this folder.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from SensorFusion import fusion
from model import fuse, build_model


def filter_samples(data, max_skew, keep_missing):
    """Drop rows with a missing sensor (unless keep_missing) or a large camera/LiDAR time gap."""
    if keep_missing:
        keep = data['image_ok'] | data['lidar_ok']
    else:
        keep = data['image_ok'] & data['lidar_ok']
    keep &= ~(np.abs(data['skew']) > max_skew)  # NaN skew (a sensor missing) is not a skew failure
    print('kept %d / %d samples' % (keep.sum(), len(keep)))
    return {k: v[keep] for k, v in data.items()}


def split_data_by_scenario(sessions, size, max_skew, keep_missing, seed):
    """Make 60/20/20 frame splits within every scenario folder.

    The repository currently has one recording session per scenario. Splitting
    whole sessions would therefore make it impossible for every split to
    contain every scenario. This function preserves all folder varieties in
    train, validation, and test, while acknowledging that the splits share
    same-session recording conditions.
    """
    rng = np.random.default_rng(seed)
    buckets = {'train': [], 'val': [], 'test': []}
    counts = {key: {} for key in buckets}
    for session in sorted(sessions):
        scenario = os.path.basename(session)
        data = filter_samples(fusion.load(session, size=size), max_skew, keep_missing)
        n = len(data['steering'])
        if n < 3:
            continue
        order = rng.permutation(n)
        n_train = max(1, int(round(n * 0.60)))
        n_val = max(1, int(round(n * 0.20)))
        n_train = min(n_train, n - 2)
        n_val = min(n_val, n - n_train - 1)
        slices = {
            'train': order[:n_train],
            'val': order[n_train:n_train + n_val],
            'test': order[n_train + n_val:],
        }
        for key, indices in slices.items():
            buckets[key].append({k: v[indices] for k, v in data.items()})
            counts[key][scenario] = len(indices)

    result = {}
    for key, parts in buckets.items():
        if not parts:
            result[key] = None
            continue
        result[key] = {k: np.concatenate([part[k] for part in parts], axis=0)
                       for k in parts[0]}
        print('%s: %d samples across %d scenarios' %
              (key, len(result[key]['steering']), len(counts[key])))
    return result


class FusionSequence(keras.utils.Sequence):
    """Builds fused 5-channel batches on the fly, so only uint8 images live in memory.

    With augment=True it shuffles each epoch, mirrors samples left/right
    (image, LiDAR y, steering sign) and optionally blanks one sensor to train
    for sensor failure.
    """

    def __init__(self, data, batch_size, augment=False, flip_prob=0.5,
                 sensor_dropout=0.0, seed=0, **kwargs):
        super().__init__(**kwargs)
        self.data, self.batch_size, self.augment = data, batch_size, augment
        self.flip_prob, self.sensor_dropout = flip_prob, sensor_dropout
        self.rng = np.random.default_rng(seed)
        self.index = np.arange(len(data['steering']))
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.index) / self.batch_size)

    def __getitem__(self, i):
        idx = self.index[i * self.batch_size:(i + 1) * self.batch_size]
        d = self.data
        image, points, mask = d['image'][idx], d['points'][idx], d['mask'][idx]
        steering = d['steering'][idx].astype('float32')

        if self.augment:
            flip = self.rng.random(len(idx)) < self.flip_prob
            image[flip] = image[flip][:, :, ::-1]
            points[flip, :, 1] *= -1.0
            steering[flip] *= -1.0

            # Conservative image-only robustness augmentation. Keep the
            # LiDAR/action labels unchanged because these effects affect only
            # the camera sensor.
            lighting = self.rng.random(len(idx)) < 0.40
            blur = self.rng.random(len(idx)) < 0.15
            for j in np.flatnonzero(lighting):
                # Mostly darker frames, with a small amount of brightening.
                alpha = self.rng.uniform(0.85, 1.10)       # contrast
                beta = self.rng.uniform(-55.0, 12.0)       # brightness
                image[j] = cv2.convertScaleAbs(image[j], alpha=alpha, beta=beta)
            for j in np.flatnonzero(blur):
                image[j] = cv2.GaussianBlur(image[j], (3, 3), 0)

        x = fuse(image, points, mask)

        if self.augment and self.sensor_dropout > 0:
            drop = self.rng.random(len(idx)) < self.sensor_dropout
            camera = self.rng.random(len(idx)) < 0.5
            x[drop & camera, ..., :3] = 0.0
            x[drop & ~camera, ..., 3:] = 0.0

        y = {
            'steering': steering,
            'throttle': d['throttle'][idx].astype('float32'),
        }
        return x, y

    def on_epoch_end(self):
        if self.augment:
            self.rng.shuffle(self.index)


def export_tflite(model, path):
    """Write a TFLite copy for the QCar, which cannot run the .keras file."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    with open(path, 'wb') as f:
        f.write(converter.convert())
    print('Saved', path)


def save_results(path, args, sessions, splits, history, test_results):
    """Save complete experiment metadata and metrics as JSON and CSV."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    record = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'config': vars(args),
        'sessions': [os.path.basename(s) for s in sessions],
        'split_sizes': {
            key: int(len(value['steering'])) for key, value in splits.items()
        },
        'split_scenarios': {
            key: [os.path.basename(s) for s in sessions]
            for key in splits
        },
        'history': {key: [float(v) for v in values]
                   for key, values in history.history.items()},
        'test_results': {key: float(value)
                         for key, value in test_results.items()},
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2)

    csv_path = os.path.splitext(path)[0] + '_history.csv'
    metric_names = list(record['history'])
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch'] + metric_names)
        writer.writeheader()
        for i in range(len(record['history'].get('loss', []))):
            writer.writerow({'epoch': i + 1,
                             **{name: record['history'][name][i]
                                for name in metric_names}})
    print('Saved results', path)
    print('Saved history', csv_path)


def main():
    """Load sessions, train the model, and save a Keras model file."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Folder containing session folders')
    parser.add_argument('--output', default='early_fusion.keras')
    parser.add_argument('--tflite', default=None, help='Also export a .tflite model to this path')
    parser.add_argument('--results', default='training_results.json',
                        help='JSON results path; also writes a *_history.csv file')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-skew', type=float, default=0.15,
                        help='Drop samples whose camera/LiDAR timestamps differ by more (s)')
    parser.add_argument('--keep-missing', action='store_true',
                        help='Keep samples with one sensor missing (filled with zeros)')
    parser.add_argument('--sensor-dropout', type=float, default=0.0,
                        help='Probability of blanking one sensor per training sample')
    parser.add_argument('--no-flip', action='store_true', help='Disable left/right mirroring')
    args = parser.parse_args()

    sessions = sorted(glob.glob(os.path.join(args.data, '*')))
    sessions = [p for p in sessions if os.path.isfile(os.path.join(p, 'labels.csv'))]
    if not sessions:
        raise SystemExit('No SensorFusion session folders found under ' + args.data)

    size = (160, 120)
    splits = split_data_by_scenario(sessions, size, args.max_skew,
                                    args.keep_missing, args.seed)
    train_data, val_data, test_data = (splits['train'], splits['val'], splits['test'])
    if train_data is None or val_data is None or test_data is None:
        raise SystemExit('Could not create train/validation/test splits')
    train = FusionSequence(train_data, args.batch_size, augment=True, seed=args.seed,
                           flip_prob=0.0 if args.no_flip else 0.5,
                           sensor_dropout=args.sensor_dropout)
    val = FusionSequence(val_data, args.batch_size)
    test = FusionSequence(test_data, args.batch_size)

    model = build_model(input_shape=(size[1], size[0], 5))
    history = model.fit(
        train,
        validation_data=val,
        epochs=args.epochs,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor='val_loss' if val is not None else 'loss',
            patience=5, restore_best_weights=True)],
    )
    print('Test results:')
    test_results = model.evaluate(test, return_dict=True, verbose=1)
    print(test_results)
    save_results(args.results, args, sessions, splits, history, test_results)
    model.save(args.output)
    print('Saved', args.output)
    if args.tflite:
        export_tflite(model, args.tflite)


if __name__ == '__main__':
    main()
