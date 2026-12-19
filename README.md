# YOLO Media Processor

A simple web app that detects objects in images and videos using [YOLOv8](https://docs.ultralytics.com/) and [Streamlit](https://streamlit.io/). Upload a file, pick which object classes you care about from the sidebar, and see the original and the detections side by side.

![Demo](images/demo.png)

<!-- Replace images/demo.png with a real screenshot or GIF of the app. -->

## Features

- **Image and video support**: upload `.jpg`, `.jpeg`, `.png`, or `.mp4` files
- **Class filtering**: choose any of the 80 COCO classes (person, car, dog, etc.) from the sidebar
- **Select All / Reset** buttons for quick filtering
- **Side-by-side view**: original media next to the annotated result
- **Detection summary** for images, e.g. `2 persons, 1 dog`

## How it works

1. The uploaded file is decoded with OpenCV.
2. The `yolov8n.pt` model (YOLOv8 nano) runs inference, restricted to the classes ticked in the sidebar.
3. Bounding boxes and labels are drawn on the result and displayed in the app.
4. For videos, frames are read one by one, passed through the model, and shown live.

## Installation

```bash
git clone https://github.com/Sametric/YOLO_Media_Processor.git
cd YOLO_Media_Processor

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install ultralytics streamlit opencv-python numpy
```

The `yolov8n.pt` weights are downloaded automatically by Ultralytics the first time you run the app.

## Usage

```bash
streamlit run main.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

1. Upload an image or an `.mp4` video.
2. Tick the classes you want to detect in the sidebar.
3. View the results on the right.

## Project structure

```
YOLO_Media_Processor/
├── main.py        # Streamlit app
├── images/        # Screenshots / demo assets
└── .gitignore
```

## Tech stack

- Python
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Streamlit](https://streamlit.io/)
- [OpenCV](https://opencv.org/)
- NumPy

## Known limitations

- Only `.mp4` is supported for video.
- With no classes selected, the model may fall back to detecting everything.
- Video is processed frame by frame inside the app, so changing a sidebar option mid-video restarts it. Playback speed depends on your hardware.
- Uses the smallest YOLOv8 model (`yolov8n`) for speed, so accuracy is lower than larger variants.

## Roadmap

- [ ] Confidence threshold slider
- [ ] Detection summary for videos
- [ ] Download the annotated image/video
- [ ] Choice of model size (n / s / m)
- [ ] `requirements.txt`

## Author

Made by [Sametric](https://github.com/Sametric).
