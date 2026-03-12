
# Vision-Based Thermal Comfort Estimation System

This project integrates **computer vision** and **thermal comfort modeling** to estimate indoor thermal comfort using **clothing recognition and PMV calculation**.

The system detects clothing types from video, estimates clothing insulation (**clo**), and computes the **Predicted Mean Vote (PMV)** index in real time.

---

# System Overview

The proposed system combines:

- Object Detection (TensorFlow)
- Object Tracking (Centroid Tracker)
- Clothing Classification
- Clothing Insulation Estimation (clo)
- Thermal Comfort Model (PMV)

Workflow:

Video Input
↓
Clothing Detection
↓
Object Tracking
↓
Clothing Statistics
↓
CLO Estimation
↓
PMV Calculation
↓
Real-Time Visualization

---

# Clothing Categories

| Label | Clothing Type |
|------|---------------|
|1|Short sleeve|
|2|Long sleeve|
|3|Short pants|
|4|Long pants|

---

# Clothing Insulation (CLO)

| Clothing | clo |
|---------|-----|
|Short sleeve|0.25|
|Long sleeve|0.35|
|Short pants|0.08|
|Long pants|0.24|

Total clothing insulation:

clo = base_clo + avg_top_clo + avg_bottom_clo

---

# PMV Model

Thermal comfort is evaluated using the **Predicted Mean Vote (PMV)** model.

PMV considers:

- Air temperature (Ta)
- Mean radiant temperature (Tr)
- Relative humidity (RH)
- Air velocity (v)
- Metabolic rate (met)
- Clothing insulation (clo)

PMV scale:

| PMV | Thermal sensation |
|----|-------------------|
|-3|Cold|
|-2|Cool|
|-1|Slightly cool|
|0|Neutral|
|+1|Slightly warm|
|+2|Warm|
|+3|Hot|

---

# System Features

- Real-time clothing detection
- Multi-object tracking
- Clothing statistics
- Clothing insulation estimation
- Real-time PMV estimation
- Video visualization
- Output video recording

---

# Project Structure

AI-Thermal-Comfort-System

├── AI.py  
├── README.md  
├── requirements.txt  

├── inference_graph/  
│   └── frozen_inference_graph.pb  

├── training/  
│   └── labelmap.pbtxt  

├── utils/  
│   ├── label_map_util.py  
│   └── visualization_utils.py  

└── video/  
    └── video_example.mp4  

---

# Requirements

Python 3.8+

Install dependencies:

pip install -r requirements.txt

Example requirements:

tensorflow==1.15.0  
opencv-python  
numpy  
pythermalcomfort  
protobuf==3.20.3  

---

# Run the Program

python AI.py

The system will:

1. Load the trained object detection model
2. Detect clothing types from the video
3. Track detected objects
4. Estimate clothing insulation
5. Calculate PMV
6. Display results on the video
7. Save the output video automatically

---

# Output Example

short: 3  
long: 2  
shortpants: 1  
longpants: 4  

PMV: +0.31 (clo=0.56)

---

# Applications

This system can be applied to:

- Smart buildings
- Indoor environmental monitoring
- HVAC control systems
- Thermal comfort research
- AI-based building management systems

---

# Author

Hsieh-Chih Hsu

Research Areas:
- Artificial Intelligence
- Computer Vision
- Indoor Environmental Quality
- Thermal Comfort Modeling

---

# License

MIT License
