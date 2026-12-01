import os
import json
import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cnn_ocr_model.onnx")
LABELS_PATH = os.path.join(BASE_DIR, "class_labels.json")

@st.cache_resource
def _load_ocr_assets():
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        idx_to_char = {int(k): v for k, v in json.load(f).items()}
    return session, idx_to_char

def _merge_vertical_parts(boxes):
    """Merges dots above/below stems (e.g., i, j, !, ?) into single character boxes."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [list(boxes[0])]
    for x, y, w, h in boxes[1:]:
        px, py, pw, ph = merged[-1]
        overlap_x = min(px + pw, x + w) - max(px, x)
        if overlap_x > 0.4 * min(pw, w):
            nx = min(px, x)
            ny = min(py, y)
            nw = max(px + pw, x + w) - nx
            nh = max(py + ph, y + h) - ny
            merged[-1] = [nx, ny, nw, nh]
        else:
            merged.append([x, y, w, h])
    return merged

def _prepare_glyph(binary_crop, pad_ratio=0.18):
    h, w = binary_crop.shape
    side = int(max(w, h) * (1 + 2 * pad_ratio))
    square = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    square[y_off:y_off + h, x_off:x_off + w] = binary_crop
    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0)[None, None, :, :]

def extract_text_from_image(image_file) -> str:
    session, idx_to_char = _load_ocr_assets()
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape

    img_bytes = image_file.read()
    if hasattr(image_file, "seek"):
        image_file.seek(0)

    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode the uploaded image.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh_flag = cv2.THRESH_BINARY_INV if np.mean(gray) > 127 else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 255, thresh_flag + cv2.THRESH_OTSU)

    # Horizontal projection for line segmentation
    row_sums = np.sum(binary > 0, axis=1)
    lines = []
    in_line, start = False, 0
    for y, val in enumerate(row_sums):
        if val > 0 and not in_line:
            start, in_line = y, True
        elif val == 0 and in_line:
            if not lines or start - lines[-1][1] > 4:
                lines.append([start, y])
            else:
                lines[-1][1] = y
            in_line = False
    if in_line:
        lines.append([start, len(row_sums)])

    output_lines = []
    for y1, y2 in lines:
        if y2 - y1 < 6:
            continue
        line_img = binary[y1:y2, :]
        contours, _ = cv2.findContours(line_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_boxes = [cv2.boundingRect(c) for c in contours if cv2.boundingRect(c)[2] >= 2 and cv2.boundingRect(c)[3] >= 3]
        boxes = _merge_vertical_parts(raw_boxes)
        if not boxes:
            continue

        glyphs = np.vstack([_prepare_glyph(line_img[y:y+h, x:x+w]) for x, y, w, h in boxes])

        if isinstance(input_shape[0], str) or input_shape[0] is None:
            logits = session.run(None, {input_name: glyphs})[0]
        else:
            logits = np.vstack([session.run(None, {input_name: glyphs[i:i+1]})[0] for i in range(len(glyphs))])

        preds = np.argmax(logits, axis=1)
        med_w = np.median([b[2] for b in boxes])

        line_chars = []
        for i, (x, y, w, h) in enumerate(boxes):
            if i > 0:
                prev_x, _, prev_w, _ = boxes[i - 1]
                if (x - (prev_x + prev_w)) > 0.55 * med_w:
                    line_chars.append(" ")
            line_chars.append(idx_to_char.get(int(preds[i]), ""))

        output_lines.append("".join(line_chars))

    extracted = "\n".join(output_lines).strip()
    if not extracted:
        raise ValueError("No readable text was detected in the image.")
    return extracted
