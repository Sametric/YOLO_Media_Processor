from ultralytics import YOLO
import streamlit as st
import numpy as np
import cv2
from collections import Counter
import os,tempfile

st.title("YOLO Object Detection")

file = st.file_uploader(
    "Upload your Image",
    type=["jpg", "jpeg", "png", "mp4"]
)
ext = file.name.split(".")[-1].lower() if file is not None else None
model = YOLO("yolov8n.pt")


def reset_all():
    for cid in model.names:
        st.session_state[f"cls_{cid}"] = False


def select_all():
    for cid in model.names:
        st.session_state[f"cls_{cid}"] = True


st.sidebar.button("Reset", on_click=reset_all)
st.sidebar.button("Select All", on_click=select_all)

class_id_lst = []
for class_id, name in model.names.items():
    if st.sidebar.checkbox(name, key=f"cls_{class_id}"):
        class_id_lst.append(class_id)

if file is not None and file.name.split(".")[-1].lower() in ["jpg", "jpeg", "png"]:

    bytes_data = file.getvalue()
    img_array = np.frombuffer(bytes_data, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(img, channels="BGR")

        results = model.predict(source=img, classes=class_id_lst)
    with col2:
        st.subheader("Detection Results")

        for result in results:
            detected_img = result.plot()
            st.image(detected_img, channels="BGR")
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            object_counts = Counter(
                result.names[class_id] for class_id in class_ids
            )

            detection_summary = ", ".join(
                f"{count} {name}{'s' if count > 1 else ''}"
                for name, count in object_counts.items()
            )

            st.write(detection_summary)
elif file is not None and ext == "mp4":
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Video")
        orig_placeholder = st.empty()
    with col2:
        st.subheader("Detection Results")
        det_placeholder = st.empty()

    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(file.read())
    tfile.close()

    vc = cv2.VideoCapture(tfile.name)
    while vc.isOpened():
        ret, frame = vc.read()
        if not ret:
            break
        results = model.predict(frame, classes=class_id_lst, verbose=False)
        orig_placeholder.image(frame, channels="BGR")
        det_placeholder.image(results[0].plot(), channels="BGR")
    vc.release()
    os.remove(tfile.name)