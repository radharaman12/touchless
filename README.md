# Touchless — AI Real-Time Hand Gesture Virtual Mouse

Control your computer cursor, clicks, scrolling, and system volume in real time using a webcam, **OpenCV** image processing (no MediaPipe or landmark models), a custom **TensorFlow/Keras 2D CNN**, and **PyAutoGUI**.

## Key Features
- **Pure image-based 2D CNN:** Classifies cropped `128×128` RGB hand ROIs directly across 8 gesture classes.
- **Configurable OpenCV hand segmentation:** Supports `ycrcb`, `hsv`, `combined`, `bg_sub` (`MOG2`), and `roi_box` strategies to adapt to lighting and skin tones.
- **Smooth & safe cursor control:** Velocity-adaptive EMA smoothing, deadzone filtering, consecutive-frame debouncing, edge-triggered click cooldowns, standby/activate/pause state machine, and emergency stop (`X` / `ESC`).
- **End-to-end tooling:** Interactive dataset collector, leakage-free chronological splitting & augmentation, model trainer, evaluation suite, and optional Streamlit dashboard.

## Gesture Controls
| Class | Hand Gesture | Action |
|---|---|---|
| `activate` | Open palm | Activate virtual mouse |
| `pause` | Closed fist | Pause virtual mouse |
| `move` | Index finger up | Move cursor |
| `left_click` | Thumb + index pinch | Left click |
| `right_click` | Thumb + middle pinch | Right click |
| `scroll` | Two fingers up (V) | Vertical scroll |
| `volume` | Three fingers up | Volume up / down |
| `no_hand` | Empty background | Idle / reject false positives |

## Model Performance
Evaluated on the held-out chronological test split (`304` images, `38` per class):
- **Test Accuracy:** `97.70%`
- **Macro Precision / Recall / F1:** `0.9778` / `0.9770` / `0.9770`
- **Single-Frame Inference (`tf.function`):** `2.34 ms` (`~428 FPS` CNN throughput)

![Confusion Matrix](models/confusion_matrix.png)

## Repository Structure
```text
Touchless/
├── dataset/                   # 8 gesture class folders (images gitignored; .gitkeep tracked)
│   ├── activate/
│   ├── left_click/
│   ├── move/
│   ├── no_hand/
│   ├── pause/
│   ├── right_click/
│   ├── scroll/
│   └── volume/
├── models/
│   ├── gesture_cnn.keras      # Trained 2D CNN checkpoint
│   ├── class_names.json       # Class index mapping
│   ├── confusion_matrix.png   # Test confusion matrix plot
│   └── eval_metrics.json      # Saved test metrics
├── src/
│   ├── webcam_capture.py      # OpenCV capture wrapper & FPS counter
│   ├── hand_segmentation.py   # Configurable OpenCV hand ROI segmentation
│   ├── collect_data.py        # Webcam dataset collection tool
│   ├── preprocessing.py       # 128x128 RGB [0,1] preprocessing & augmentation
│   ├── train_cnn.py           # Custom 2D CNN architecture & training
│   ├── gesture_recognition.py # Real-time compiled CNN inference & debouncer
│   ├── virtual_mouse.py       # PyAutoGUI virtual mouse controller
│   └── evaluation.py          # Accuracy, P/R/F1, confusion matrix & latency
├── tests/                     # Unit tests for all modules
├── app.py                     # Optional Streamlit dashboard
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
```bash
git clone <your-repo-url>
cd Touchless
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

> **macOS Permissions:** Grant **Camera** and **Accessibility** permissions to your terminal app in `System Settings → Privacy & Security` before running the virtual mouse.

## Usage
1. **Test hand segmentation:**
   ```bash
   .venv/bin/python -m src.hand_segmentation --method ycrcb
   ```
2. **Collect custom gesture samples (`250+` per class):**
   ```bash
   .venv/bin/python -m src.collect_data --target 250
   ```
3. **Train the 2D CNN:**
   ```bash
   .venv/bin/python -m src.train_cnn --epochs 40
   ```
4. **Evaluate on the held-out test split:**
   ```bash
   .venv/bin/python -m src.evaluation
   ```
5. **Run real-time virtual mouse:**
   ```bash
   .venv/bin/python -m src.virtual_mouse --threshold 0.70 --debounce 3
   ```
   - Controls: `A` toggle manual On/Off · `S` cycle segmentation method · `X` emergency stop · `Q` / `ESC` quit.
6. **Optional Streamlit dashboard:**
   ```bash
   .venv/bin/streamlit run app.py
   ```

## Run Tests
```bash
.venv/bin/python -m unittest discover -s tests -v
```
