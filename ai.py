# -*- coding: utf-8 -*-
"""
Created on Thu Mar  5 17:41:38 2026

@author: acb78
"""

# =====================================================
# Force CPU only (disable GPU)
# =====================================================
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Import packages
import cv2
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import sys
from collections import OrderedDict

sys.path.append("..")
from utils import label_map_util
from utils import visualization_utils as vis_util

# =====================================================
# PMV (pythermalcomfort) - optional import
# =====================================================
try:
    # Newer API (ASHRAE)
    from pythermalcomfort.models import pmv_ppd_ashrae as _pmv_model
    _PMV_MODEL = "ashrae"
except Exception:
    try:
        # Older API
        from pythermalcomfort.models import pmv_ppd as _pmv_model
        _PMV_MODEL = "legacy"
    except Exception:
        _pmv_model = None
        _PMV_MODEL = None

# =====================================================
# PMV settings (modify to your indoor conditions)
# =====================================================
TA = 26.5   # air temperature (°C)
TR = 26.5   # mean radiant temperature (°C)
RH = 60.0   # relative humidity (%)
V  = 0.20   # air speed (m/s)
MET = 1.2   # activity (met)
WME = 0.0   # external work (met)

# Clothing mapping (adjust as needed)
# label 1: short sleeve/top, label 2: long sleeve/top
# label 3: short pants,     label 4: long pants
TOP_CLO = {1: 0.25, 2: 0.35}
BOT_CLO = {3: 0.08, 4: 0.24}
BASE_CLO = 0.04  # base underwear etc. (optional)

# =====================================================
# Centroid Tracker (for label 1–4)
# =====================================================
class CentroidTracker:
    def __init__(self, max_disappeared=20, max_distance=80):
        self.next_id = 0
        self.objects = OrderedDict()      # id -> (cx, cy)
        self.boxes = OrderedDict()        # id -> (x1,y1,x2,y2)
        self.labels = OrderedDict()       # id -> class_id (1–4)
        self.zone = OrderedDict()         # id -> 'UP' / 'DOWN'
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, box, label):
        oid = self.next_id
        self.next_id += 1
        self.objects[oid] = centroid
        self.boxes[oid] = box
        self.labels[oid] = label
        self.zone[oid] = None
        self.disappeared[oid] = 0
        return oid

    def deregister(self, oid):
        del self.objects[oid]
        del self.boxes[oid]
        del self.labels[oid]
        del self.zone[oid]
        del self.disappeared[oid]

    def update(self, detections):
        """
        detections: list of (centroid, box, label)
        """
        if len(detections) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return {}

        input_centroids = np.array([d[0] for d in detections])
        input_boxes = [d[1] for d in detections]
        input_labels = [d[2] for d in detections]

        if len(self.objects) == 0:
            matched = {}
            for i in range(len(detections)):
                oid = self.register(input_centroids[i], input_boxes[i], input_labels[i])
                matched[oid] = (input_centroids[i], input_boxes[i], input_labels[i])
            return matched

        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()))

        D = np.linalg.norm(object_centroids[:, None] - input_centroids[None, :], axis=2)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        matched = {}

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue

            oid = object_ids[row]
            self.objects[oid] = input_centroids[col]
            self.boxes[oid] = input_boxes[col]
            self.labels[oid] = input_labels[col]
            self.disappeared[oid] = 0

            used_rows.add(row)
            used_cols.add(col)
            matched[oid] = (input_centroids[col], input_boxes[col], input_labels[col])

        # disappeared
        for row in set(range(len(object_ids))) - used_rows:
            oid = object_ids[row]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self.deregister(oid)

        # new
        for col in set(range(len(detections))) - used_cols:
            oid = self.register(input_centroids[col], input_boxes[col], input_labels[col])
            matched[oid] = (input_centroids[col], input_boxes[col], input_labels[col])

        return matched


# =====================================================
# TensorFlow model loading
# =====================================================
MODEL_NAME = 'inference_graph'
VIDEO_NAME = 'video_20260303_123023.mp4'
CWD_PATH = os.getcwd()

PATH_TO_CKPT = os.path.join(CWD_PATH, MODEL_NAME, 'frozen_inference_graph-1.pb')
PATH_TO_LABELS = os.path.join(CWD_PATH, 'training/1', 'labelmap.pbtxt')
PATH_TO_VIDEO = os.path.join(CWD_PATH, VIDEO_NAME)

NUM_CLASSES = 4

label_map = label_map_util.load_labelmap(PATH_TO_LABELS)
categories = label_map_util.convert_label_map_to_categories(
    label_map, max_num_classes=NUM_CLASSES, use_display_name=True
)
category_index = label_map_util.create_category_index(categories)

detection_graph = tf.Graph()
with detection_graph.as_default():
    od_graph_def = tf.GraphDef()
    with tf.gfile.GFile(PATH_TO_CKPT, 'rb') as fid:
        serialized_graph = fid.read()
        od_graph_def.ParseFromString(serialized_graph)
        tf.import_graph_def(od_graph_def, name='')

    # CPU session (also disables GPU usage)
    config = tf.ConfigProto(device_count={'GPU': 0})
    sess = tf.Session(graph=detection_graph, config=config)

image_tensor = detection_graph.get_tensor_by_name('image_tensor:0')
detection_boxes = detection_graph.get_tensor_by_name('detection_boxes:0')
detection_scores = detection_graph.get_tensor_by_name('detection_scores:0')
detection_classes = detection_graph.get_tensor_by_name('detection_classes:0')

video = cv2.VideoCapture(PATH_TO_VIDEO)

# =====================================================
# Video Writer (save output video)
# =====================================================
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = video.get(cv2.CAP_PROP_FPS)
if fps is None or fps <= 0:
    fps = 30

width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

OUTPUT_VIDEO = 'output_detect_result.mp4'
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

# =====================================================
# Counting logic
# =====================================================
ct = CentroidTracker()
line_y = 660

# ✅ Use count_by_label as the main source for PMV/CLO
#    UP->DOWN +1; DOWN->UP -1  (interpreted as net count below the line)
count_by_label = {1: 0, 2: 0, 3: 0, 4: 0}

SCORE_THR = 0.9

# =====================================================
# Color by label (BGR for OpenCV)
# =====================================================
COLOR_BY_LABEL = {
    1: (0, 0, 255),     # label 1: Red
    2: (0, 255, 0),     # label 2: Green
    3: (255, 0, 0),     # label 3: Blue
    4: (0, 255, 255),   # label 4: Yellow
}
DEFAULT_COLOR = (255, 255, 255)

# =====================================================
# Main loop
# =====================================================
while video.isOpened():
    ret, frame = video.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_exp = np.expand_dims(rgb, axis=0)

    boxes, scores, classes = sess.run(
        [detection_boxes, detection_scores, detection_classes],
        feed_dict={image_tensor: rgb_exp}
    )

    detections = []

    for i in range(min(100, boxes.shape[1])):
        if scores[0][i] < SCORE_THR:
            continue

        cls = int(classes[0][i])
        if cls not in (1, 2, 3, 4):
            continue

        y1 = int(boxes[0][i][0] * frame.shape[0])
        x1 = int(boxes[0][i][1] * frame.shape[1])
        y2 = int(boxes[0][i][2] * frame.shape[0])
        x2 = int(boxes[0][i][3] * frame.shape[1])

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        detections.append(((cx, cy), (x1, y1, x2, y2), cls))

    tracked = ct.update(detections)

    # draw counting line (red)
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0, 0, 255), 2)

    # =====================================================
    # Draw tracked boxes + update count_by_label (net count below the line)
    # =====================================================
    for oid, (centroid, box, cls) in tracked.items():
        cx, cy = centroid
        zone = 'UP' if cy < line_y else 'DOWN'
        prev_zone = ct.zone.get(oid)

        # Update net count by label
        if prev_zone is not None and prev_zone != zone:
            if prev_zone == 'UP' and zone == 'DOWN':
                count_by_label[cls] += 1
            elif prev_zone == 'DOWN' and zone == 'UP':
                count_by_label[cls] -= 1

        ct.zone[oid] = zone

        # draw bbox + ID/class with label color
        color = COLOR_BY_LABEL.get(cls, DEFAULT_COLOR)
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
        cv2.putText(frame, f"ID{oid} C{cls}", (box[0], box[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # =====================================================
    # PMV: calculate CLO using count_by_label as main source
    # IMPORTANT: clamp negative values to 0 to avoid invalid ratios
    # =====================================================
    short_sleeve = max(count_by_label[1], 0)
    long_sleeve  = max(count_by_label[2], 0)
    short_pants  = max(count_by_label[3], 0)
    long_pants   = max(count_by_label[4], 0)

    top_n = short_sleeve + long_sleeve
    bot_n = short_pants + long_pants

    if top_n > 0:
        avg_top_clo = (short_sleeve * TOP_CLO[1] + long_sleeve * TOP_CLO[2]) / top_n
    else:
        avg_top_clo = 0.30  # fallback

    if bot_n > 0:
        avg_bot_clo = (short_pants * BOT_CLO[3] + long_pants * BOT_CLO[4]) / bot_n
    else:
        avg_bot_clo = 0.15  # fallback

    clo_est = BASE_CLO + avg_top_clo + avg_bot_clo

    pmv_value = None
    if _pmv_model is not None:
        try:
            if _PMV_MODEL == "ashrae":
                res = _pmv_model(tdb=TA, tr=TR, vr=V, rh=RH, met=MET, clo=clo_est, wme=WME)
                pmv_value = float(res["pmv"]) if isinstance(res, dict) else float(res.pmv)
            else:
                res = _pmv_model(TA, TR, V, RH, MET, clo_est, WME)
                pmv_value = float(res["pmv"]) if isinstance(res, dict) else float(res.pmv)
        except Exception:
            pmv_value = None

    # draw PMV under the red line
    x_pmv = 20
    y_pmv = min(line_y + 35, frame.shape[0] - 10)

    if pmv_value is None:
        pmv_text = f"PMV: N/A  (clo={clo_est:.2f})"
        pmv_color = (0, 0, 255)
    else:
        pmv_text = f"PMV: {pmv_value:+.2f}  (clo={clo_est:.2f})"
        if pmv_value <= -0.5:
            pmv_color = (255, 0, 0)   # cold
        elif pmv_value >= 0.5:
            pmv_color = (0, 0, 255)   # hot
        else:
            pmv_color = (0, 255, 0)   # neutral

    cv2.putText(frame, pmv_text, (x_pmv, y_pmv),
                cv2.FONT_HERSHEY_TRIPLEX, 0.8, pmv_color, 2)

    # show counts for label 1–4 (color by label)  [net counts]
    cv2.putText(frame, f"short: {count_by_label[1]}", (20, 30),
                cv2.FONT_HERSHEY_TRIPLEX, 0.7, COLOR_BY_LABEL[1], 2)
    cv2.putText(frame, f"long: {count_by_label[2]}", (20, 55),
                cv2.FONT_HERSHEY_TRIPLEX, 0.7, COLOR_BY_LABEL[2], 2)
    cv2.putText(frame, f"shortpants: {count_by_label[3]}", (20, 80),
                cv2.FONT_HERSHEY_TRIPLEX, 0.7, COLOR_BY_LABEL[3], 2)
    cv2.putText(frame, f"longpants: {count_by_label[4]}", (20, 105),
                cv2.FONT_HERSHEY_TRIPLEX, 0.7, COLOR_BY_LABEL[4], 2)

    # display + save
    cv2.imshow("Tracking + Counting", frame)
    out.write(frame)

    if cv2.waitKey(1) == ord('q'):
        break

video.release()
out.release()
cv2.destroyAllWindows()

print(f"[INFO] Saved output video: {OUTPUT_VIDEO}")