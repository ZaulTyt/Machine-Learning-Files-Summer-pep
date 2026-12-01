import os
import json
import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cnn_ocr_v2.onnx")
LABELS_PATH = os.path.join(BASE_DIR, "class_labels.json")


@st.cache_resource
def _load_ocr_assets():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Missing {MODEL_PATH}. Upload cnn_ocr_v2.onnx into fact-check-agent-main."
        )
    if os.path.getsize(MODEL_PATH) < 1_000_000:
        raise ValueError(
            "cnn_ocr_v2.onnx is too small (missing weights). Upload the ~6.5 MB file from Colab."
        )
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        idx_to_char = {int(k): v for k, v in json.load(f).items()}
    return session, idx_to_char


def _merge_vertical_parts(boxes):
    """Merges dots above/below stems (i, j, !, ?) within the same text line."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [list(boxes[0])]
    for x, y, w, h in boxes[1:]:
        px, py, pw, ph = merged[-1]
        overlap_x = min(px + pw, x + w) - max(px, x)
        gap_y = max(y, py) - min(y + h, py + ph)
        if overlap_x > 0.35 * min(pw, w) and gap_y <= 0.5 * max(ph, h):
            nx, ny = min(px, x), min(py, y)
            merged[-1] = [nx, ny, max(px + pw, x + w) - nx, max(py + ph, y + h) - ny]
        else:
            merged.append([x, y, w, h])
    return merged


def _prepare_glyph(binary_crop, pad_ratio=0.18):
    h, w = binary_crop.shape
    side = max(int(max(w, h) * (1 + 2 * pad_ratio)), h, w)
    square = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    square[y_off:y_off + h, x_off:x_off + w] = binary_crop
    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0)[None, None, :, :]


def extract_text_from_image(image_file) -> str:
    session, idx_to_char = _load_ocr_assets()
    inp = session.get_inputs()[0]
    input_name = inp.name
    dynamic_batch = isinstance(inp.shape[0], str) or inp.shape[0] is None

    img_bytes = image_file.read()
    if hasattr(image_file, "seek"):
        image_file.seek(0)

    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode the uploaded image.")

    img_h, img_w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh_flag = cv2.THRESH_BINARY_INV if np.mean(gray) > 127 else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 255, thresh_flag + cv2.THRESH_OTSU)

    # Connected components ignore outer page borders and inner letter holes
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = []
    for i in range(1, num_labels):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= 6 and 2 <= w < 0.25 * img_w and 3 <= h < 0.25 * img_h:
            boxes.append((x, y, w, h))

    if not boxes:
        raise ValueError("No readable text was detected in the image.")

    # Group boxes into horizontal lines by vertical center
    med_h = np.median([b[3] for b in boxes])
    boxes.sort(key=lambda b: b[1] + b[3] / 2)
    lines, cur_line = [], [boxes[0]]
    cur_cy = boxes[0][1] + boxes[0][3] / 2

    for b in boxes[1:]:
        cy = b[1] + b[3] / 2
        if abs(cy - cur_cy) <= 0.65 * med_h:
            cur_line.append(b)
            cur_cy = np.mean([item[1] + item[3] / 2 for item in cur_line])
        else:
            lines.append(_merge_vertical_parts(cur_line))
            cur_line, cur_cy = [b], cy
    lines.append(_merge_vertical_parts(cur_line))

    output_lines = []
    for line_boxes in lines:
        if not line_boxes:
            continue
        glyphs = np.vstack([_prepare_glyph(binary[y:y + h, x:x + w]) for x, y, w, h in line_boxes])
        if dynamic_batch:
            logits = session.run(None, {input_name: glyphs})[0]
        else:
            logits = np.vstack(
                [session.run(None, {input_name: glyphs[i:i + 1]})[0] for i in range(len(glyphs))]
            )
        preds = np.argmax(logits, axis=1)
        med_w = np.median([b[2] for b in line_boxes])

        line_chars = []
        for i, (x, y, w, h) in enumerate(line_boxes):
            if i > 0 and (x - (line_boxes[i - 1][0] + line_boxes[i - 1][2])) > 0.55 * med_w:
                line_chars.append(" ")
            line_chars.append(idx_to_char.get(int(preds[i]), ""))
        output_lines.append("".join(line_chars))

    extracted = "\n".join(output_lines).strip()
    if not extracted:
        raise ValueError("No readable text was detected in the image.")
    return extracted
