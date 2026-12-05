"""
NE111 Plot Digitizer
====================
A single-page Streamlit app for extracting x-y data from an image of a graph.

Workflow
  1. Upload an image (PNG, JPG, GIF, TIFF, BMP; colour or greyscale).
  2. Calibrate: click two known points on the x-axis (X1, X2) and two known
     points on the y-axis (Y1, Y2), and type in their values. Linear and log
     axes are supported on either axis (so semi-log and log-log plots work).
     Because a full affine transform is solved from the four points, scans
     that are rotated (or slightly skewed) are handled automatically.
  3. Digitize: click on the data points. Each dataset gets its own colour.
  4. Edit: undo points, delete datasets, or type corrections straight into
     the data table (the markers on the image move to match).
  5. Export the data as a CSV file in the format required by the handout.

Run locally:   streamlit run app.py
"""

import csv
import hashlib
import html
import io
import math

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except ImportError:  # handled with a friendly message in main()
    streamlit_image_coordinates = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CAL_KEYS = ["X1", "X2", "Y1", "Y2"]
CAL_HINTS = {
    "X1": "a point on the x-axis whose value you know (e.g. the first labelled tick)",
    "X2": "a second point on the x-axis, as far from X1 as possible",
    "Y1": "a point on the y-axis whose value you know",
    "Y2": "a second point on the y-axis, as far from Y1 as possible",
}
CAL_COLORS = {"X1": "#ff2e88", "X2": "#ff2e88", "Y1": "#00b8ff", "Y2": "#00b8ff"}

# Distinct, high-contrast colours (readable on white and on greyscale scans)
PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#00a3a3", "#f032e6", "#808000", "#9a6324", "#000075",
]

MODE_CAL = "🎯 Calibrate axes"
MODE_DIG = "✏️ Add data points"

SUPPORTED_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"]


# ---------------------------------------------------------------------------
# Pure helper functions (no Streamlit calls) - easy to test
# ---------------------------------------------------------------------------
def load_image(data: bytes) -> Image.Image:
    """Open any supported image and return an 8-bit RGB copy.

    Handles greyscale, palette, transparent, 16-bit/float TIFFs, CMYK,
    multi-frame GIF/TIFF (first frame) and EXIF rotation.
    """
    img = Image.open(io.BytesIO(data))
    try:
        img.seek(0)  # first frame of animated GIF / multi-page TIFF
    except (EOFError, AttributeError):
        pass
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        img = img.copy()

    # High bit-depth greyscale (common for scientific TIFFs): stretch to 8-bit
    if img.mode in ("I", "F", "I;16", "I;16B", "I;16L", "I;16N"):
        arr = np.asarray(img, dtype=np.float64)
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255.0
        else:
            arr = np.zeros_like(arr)
        img = Image.fromarray(np.nan_to_num(arr).astype(np.uint8), "L")

    # Flatten transparency onto white so transparent PNG/GIF plots stay visible
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        img = bg

    return img.convert("RGB")


def compute_calibration(cal_px, values, xlog, ylog):
    """Solve the pixel -> data mapping.

    cal_px : dict with pixel coordinates for "X1", "X2", "Y1", "Y2"
    values : (x1, x2, y1, y2) known data values at those points
    xlog, ylog : True if that axis is logarithmic

    The mapping is an affine transform  [u, v] = A @ [px, py] + t,
    where u = x (or log10 x) and v = y (or log10 y). Six unknowns are found
    from six conditions:
      u(X1) = x1, u(X2) = x2, u(Y1) = u(Y2)   (the y-axis has constant x)
      v(Y1) = y1, v(Y2) = y2, v(X1) = v(X2)   (the x-axis has constant y)
    This handles rotation, different x/y scales and mild skew of the scan.
    Raises ValueError with a user-friendly message if it cannot be solved.
    """
    x1, x2, y1, y2 = (float(v) for v in values)
    if xlog and (x1 <= 0 or x2 <= 0):
        raise ValueError("Log-scale x values must be greater than zero.")
    if ylog and (y1 <= 0 or y2 <= 0):
        raise ValueError("Log-scale y values must be greater than zero.")
    u1, u2 = (math.log10(x1), math.log10(x2)) if xlog else (x1, x2)
    v1, v2 = (math.log10(y1), math.log10(y2)) if ylog else (y1, y2)
    if u1 == u2:
        raise ValueError("X1 and X2 must have different values.")
    if v1 == v2:
        raise ValueError("Y1 and Y2 must have different values.")

    X1, X2, Y1, Y2 = (np.asarray(cal_px[k], dtype=float) for k in CAL_KEYS)
    if np.linalg.norm(X2 - X1) < 3:
        raise ValueError("X1 and X2 are too close together - spread them out along the x-axis.")
    if np.linalg.norm(Y2 - Y1) < 3:
        raise ValueError("Y1 and Y2 are too close together - spread them out along the y-axis.")

    mx = np.array([[X1[0], X1[1], 1.0],
                   [X2[0], X2[1], 1.0],
                   [Y1[0] - Y2[0], Y1[1] - Y2[1], 0.0]])
    my = np.array([[Y1[0], Y1[1], 1.0],
                   [Y2[0], Y2[1], 1.0],
                   [X1[0] - X2[0], X1[1] - X2[1], 0.0]])
    try:
        a, b, c = np.linalg.solve(mx, [u1, u2, 0.0])
        d, e, f = np.linalg.solve(my, [v1, v2, 0.0])
    except np.linalg.LinAlgError:
        raise ValueError("The x-axis and y-axis points are parallel. "
                         "Place X1/X2 along the x-axis and Y1/Y2 along the y-axis.")

    A = np.array([[a, b], [d, e]])
    t = np.array([c, f])
    if abs(np.linalg.det(A)) < 1e-15 or not np.all(np.isfinite(A)):
        raise ValueError("Calibration is degenerate - check the point placement.")

    # Tilt of the x-axis in the image (positive = counter-clockwise)
    dx, dy = X2 - X1
    if x2 < x1:
        dx, dy = -dx, -dy
    tilt = math.degrees(math.atan2(-dy, dx))
    # Tolerances used to snap floating-point noise (e.g. 1e-16) to exactly 0
    eps_u = 1e-9 * max(abs(u1), abs(u2), abs(u2 - u1))
    eps_v = 1e-9 * max(abs(v1), abs(v2), abs(v2 - v1))
    return {"A": A, "t": t, "Ainv": np.linalg.inv(A), "xlog": bool(xlog),
            "ylog": bool(ylog), "tilt": tilt, "eps": (eps_u, eps_v)}


def pixel_to_data(calib, px, py):
    u, v = calib["A"] @ np.array([px, py], dtype=float) + calib["t"]
    if abs(u) < calib["eps"][0]:
        u = 0.0
    if abs(v) < calib["eps"][1]:
        v = 0.0
    x = 10.0 ** u if calib["xlog"] else u
    y = 10.0 ** v if calib["ylog"] else v
    return float(x), float(y)


def data_to_pixel(calib, x, y):
    """Inverse mapping. Returns None if the value is invalid (e.g. <=0 on log)."""
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if (calib["xlog"] and x <= 0) or (calib["ylog"] and y <= 0):
        return None
    u = math.log10(x) if calib["xlog"] else x
    v = math.log10(y) if calib["ylog"] else y
    px, py = calib["Ainv"] @ (np.array([u, v]) - calib["t"])
    return [float(px), float(py)]


def sig(v, digits=6):
    """Round to a number of significant figures (keeps CSV tidy)."""
    if v == 0 or not math.isfinite(v):
        return v
    return float(f"{v:.{digits}g}")


def dataset_values(ds, calib, sort_x=False):
    vals = [pixel_to_data(calib, px, py) for px, py in ds["points"]]
    if sort_x:
        vals.sort(key=lambda p: p[0])
    return vals


def build_csv_rows(datasets, x_label, y_label, calib, sort_x=False):
    """Rows in the handout format:
    row 1: dataset names (each over two columns)
    row 2: x-label, y-label for each dataset
    rows 3+: x, y values (blank where a dataset has fewer points)
    """
    cols = [dataset_values(ds, calib, sort_x) for ds in datasets]
    rows = [[], []]
    for ds in datasets:
        rows[0] += [ds["name"], ""]
        rows[1] += [x_label, y_label]
    n = max((len(c) for c in cols), default=0)
    for i in range(n):
        row = []
        for c in cols:
            if i < len(c):
                row += [f"{c[i][0]:.6g}", f"{c[i][1]:.6g}"]
            else:
                row += ["", ""]
        rows.append(row)
    return rows


def rows_to_csv(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


def get_font(size):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def render_view(img, zoom, cx, cy, disp_w):
    """Crop (for zoom) and scale the image for display.

    Returns the display image and a 'view' dict that maps display pixels
    back to original image pixels.
    """
    W, H = img.size
    zoom = max(1.0, float(zoom))
    cw, ch = W / zoom, H / zoom
    left = min(max(cx * W - cw / 2, 0.0), W - cw)
    top = min(max(cy * H - ch / 2, 0.0), H - ch)
    scale = disp_w / cw
    disp_h = max(1, int(round(ch * scale)))
    disp = img.resize((int(disp_w), disp_h), Image.LANCZOS,
                      box=(left, top, left + cw, top + ch))
    view = {"left": left, "top": top, "scale": scale,
            "disp_w": int(disp_w), "disp_h": disp_h}
    return disp, view


def draw_overlay(disp, view, cal_px, datasets, active_id):
    """Draw calibration markers, axis guides and data points on the display image."""
    base = disp.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = get_font(13)

    def to_disp(p):
        return ((p[0] - view["left"]) * view["scale"], (p[1] - view["top"]) * view["scale"])

    # Axis guide lines between calibration pairs
    for a, b in (("X1", "X2"), ("Y1", "Y2")):
        if cal_px.get(a) and cal_px.get(b):
            col = hex_to_rgb(CAL_COLORS[a])
            d.line([to_disp(cal_px[a]), to_disp(cal_px[b])], fill=col + (140,), width=2)

    # Calibration markers: crosshair + label tag
    for k in CAL_KEYS:
        p = cal_px.get(k)
        if not p:
            continue
        x, y = to_disp(p)
        col = hex_to_rgb(CAL_COLORS[k])
        r = 11
        d.line([(x - r, y), (x + r, y)], fill=(255, 255, 255, 255), width=5)
        d.line([(x, y - r), (x, y + r)], fill=(255, 255, 255, 255), width=5)
        d.line([(x - r, y), (x + r, y)], fill=col + (255,), width=2)
        d.line([(x, y - r), (x, y + r)], fill=col + (255,), width=2)
        tx, ty = x + 8, y - 24
        bbox = d.textbbox((tx, ty), k, font=font)
        d.rounded_rectangle((bbox[0] - 4, bbox[1] - 3, bbox[2] + 4, bbox[3] + 3),
                            radius=4, fill=col + (230,))
        d.text((tx, ty), k, fill=(255, 255, 255, 255), font=font)

    # Data points: same colour for every point in a dataset
    for ds in datasets:
        col = hex_to_rgb(ds["color"])
        active = ds["id"] == active_id
        r = 7 if active else 6
        for i, p in enumerate(ds["points"]):
            x, y = to_disp(p)
            if x < -r or y < -r or x > view["disp_w"] + r or y > view["disp_h"] + r:
                continue
            d.ellipse((x - r - 1, y - r - 1, x + r + 1, y + r + 1), fill=(0, 0, 0, 120))
            d.ellipse((x - r, y - r, x + r, y + r), fill=col + (235,),
                      outline=(255, 255, 255, 255), width=2)
            if active and i == len(ds["points"]) - 1:  # highlight the latest point
                d.ellipse((x - r - 4, y - r - 4, x + r + 4, y + r + 4),
                          outline=col + (255,), width=2)

    return Image.alpha_composite(base, layer).convert("RGB")


def make_sample_image():
    """A synthetic, slightly rotated 'scan' so users can try the app instantly."""
    W, H = 760, 540
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f = get_font(14)
    ox, oy, sx, sy = 90, 460, 62.0, 4.1  # origin and pixels per unit

    def P(x, y):
        return (ox + x * sx, oy - y * sy)

    for x in range(0, 11):
        d.line([P(x, 0), P(x, 100)], fill=(225, 225, 225))
        d.line([P(x, 0), (P(x, 0)[0], oy + 6)], fill="black", width=2)
        d.text((P(x, 0)[0] - 5, oy + 10), str(x), fill="black", font=f)
    for y in range(0, 101, 20):
        d.line([P(0, y), P(10, y)], fill=(225, 225, 225))
        d.line([(ox - 6, P(0, y)[1]), P(0, y)], fill="black", width=2)
        d.text((ox - 40, P(0, y)[1] - 8), str(y), fill="black", font=f)
    d.line([P(0, 0), P(10.4, 0)], fill="black", width=2)
    d.line([P(0, 0), P(0, 104)], fill="black", width=2)
    d.text((ox + 260, oy + 40), "Time (s)", fill="black", font=f)
    d.text((12, 6), "Distance (m)", fill="black", font=f)

    # Black/grey curves, like an old printed figure
    curves = [(lambda x: x ** 2, (40, 40, 40), "circle"),
              (lambda x: 90 * (1 - math.exp(-x / 2.5)), (110, 110, 110), "square")]
    for fn, col, marker in curves:
        pts = [P(x / 10, fn(x / 10)) for x in range(0, 101)]
        d.line(pts, fill=col, width=2)
        for x in range(0, 11):
            px, py = P(x, fn(x))
            box = (px - 4, py - 4, px + 4, py + 4)
            if marker == "circle":
                d.ellipse(box, fill=col)
            else:
                d.rectangle(box, outline=col, width=2, fill="white")

    return img.rotate(2.5, resample=Image.BICUBIC, expand=True, fillcolor="white")



# ---------------------------------------------------------------------------
# Session state and callbacks
# ---------------------------------------------------------------------------
def new_dataset():
    ss = st.session_state
    i = ss.next_ds_id
    ss.next_ds_id += 1
    ds = {"id": i, "name": f"Dataset {len(ss.datasets) + 1}",
          "color": PALETTE[i % len(PALETTE)], "points": []}
    ss.datasets.append(ds)
    return ds


def init_state():
    ss = st.session_state
    defaults = {
        "image": None, "image_id": None, "image_name": None, "last_upload_id": None,
        "cal_px": {k: None for k in CAL_KEYS}, "cal_target": "X1",
        "datasets": [], "next_ds_id": 0, "active_ds": None,
        "handled_click": None, "last_view": None, "editor_ver": 0,
        "flash": [], "pending_mode": None,
        "mode": MODE_CAL, "xscale": "Linear", "yscale": "Linear",
        "x1v": 0.0, "x2v": 10.0, "y1v": 0.0, "y2v": 100.0,
        # Axis labels are stored in plain (non-widget) keys so they can never be
        # wiped by Streamlit's widget-state cleanup.
        "x_label": "x", "y_label": "y",
        "zoom": 1.0, "panx": 50, "pany": 50, "disp_w": 850,
    }
    for k, v in defaults.items():
        if k not in ss:
            ss[k] = v
    if not ss.datasets:
        ss.active_ds = new_dataset()["id"]


def set_labels(x_label, y_label):
    """Change the axis labels from code and refresh the text boxes."""
    ss = st.session_state
    ss.x_label, ss.y_label = x_label, y_label
    for k in ("x_label_in", "y_label_in"):
        ss.pop(k, None)  # text boxes re-initialise from x_label / y_label


def set_image(img, image_id, name):
    """Install a new image and reset calibration/datasets/view."""
    ss = st.session_state
    ss.image, ss.image_id, ss.image_name = img, image_id, name
    ss.cal_px = {k: None for k in CAL_KEYS}
    ss.cal_target = "X1"
    ss.datasets, ss.next_ds_id = [], 0
    ss.active_ds = new_dataset()["id"]
    # The mode radio may already be drawn in this run, so switch it on the next run
    ss.pending_mode = MODE_CAL
    ss.zoom, ss.panx, ss.pany = 1.0, 50, 50
    ss.last_view = None
    ss.editor_ver += 1


def cb_load_sample():
    ss = st.session_state
    set_image(make_sample_image(), "sample", "sample_plot.png")
    set_labels("Time (s)", "Distance (m)")
    ss.x1v, ss.x2v, ss.y1v, ss.y2v = 0.0, 10.0, 0.0, 100.0
    ss.xscale = ss.yscale = "Linear"


def cb_label(axis):
    ss = st.session_state
    val = ss.get(f"{axis}_label_in", "")
    ss[f"{axis}_label"] = val.strip() or axis


def active_dataset():
    ss = st.session_state
    for ds in ss.datasets:
        if ds["id"] == ss.active_ds:
            return ds
    ss.active_ds = ss.datasets[0]["id"]
    return ss.datasets[0]


def cb_place(k):
    st.session_state.cal_target = k
    st.session_state.mode = MODE_CAL


def cb_reset_cal():
    st.session_state.cal_px = {k: None for k in CAL_KEYS}
    st.session_state.cal_target = "X1"
    st.session_state.mode = MODE_CAL


def cb_new_dataset():
    ss = st.session_state
    ss.active_ds = new_dataset()["id"]
    ss.editor_ver += 1
    if all(ss.cal_px.values()):
        ss.mode = MODE_DIG


def cb_undo():
    ds = active_dataset()
    if ds["points"]:
        ds["points"].pop()
        st.session_state.editor_ver += 1


def cb_clear_points():
    active_dataset()["points"] = []
    st.session_state.editor_ver += 1


def cb_delete_dataset():
    ss = st.session_state
    ss.datasets = [d for d in ss.datasets if d["id"] != ss.active_ds]
    if not ss.datasets:
        new_dataset()
    ss.active_ds = ss.datasets[-1]["id"]
    ss.editor_ver += 1


def cb_rename(ds_id):
    new = st.session_state.get(f"dsname_{ds_id}", "").strip()
    for ds in st.session_state.datasets:
        if ds["id"] == ds_id and new:
            ds["name"] = new


def _blank(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def cb_table_edit(editor_key, calib):
    """Apply edits from the data table to the points (in pixel space).

    A newly added row starts empty. We wait until BOTH x and y have been
    typed before applying anything, otherwise the half-finished row would
    vanish as soon as it was created.
    """
    ss = st.session_state
    edits = ss.get(editor_key, {})
    added = edits.get("added_rows", [])
    if any(_blank(r.get("x")) or _blank(r.get("y")) for r in added):
        return  # keep the editor's pending state until the row is complete

    ds = active_dataset()
    pts = [list(p) for p in ds["points"]]
    bad = 0

    for idx, change in edits.get("edited_rows", {}).items():
        idx = int(idx)
        if idx >= len(pts):
            continue
        x, y = pixel_to_data(calib, *pts[idx])
        x = x if _blank(change.get("x", x)) else change.get("x", x)
        y = y if _blank(change.get("y", y)) else change.get("y", y)
        p = data_to_pixel(calib, x, y)
        if p is None:
            bad += 1
        else:
            pts[idx] = p

    deleted = set(int(i) for i in edits.get("deleted_rows", []))
    pts = [p for i, p in enumerate(pts) if i not in deleted]

    for row in added:
        p = data_to_pixel(calib, row.get("x"), row.get("y"))
        if p is None:
            bad += 1
        else:
            pts.append(p)

    ds["points"] = pts
    ss.editor_ver += 1  # fresh editor so it shows the updated data
    if bad:
        ss.flash.append(("warning", f"{bad} row(s) ignored: values must be numbers "
                                    "(and positive on a log axis)."))


def cb_add_manual(calib):
    ss = st.session_state
    x, y = ss.get("man_x"), ss.get("man_y")
    if _blank(x) or _blank(y):
        ss.flash.append(("warning", "Enter both an x and a y value to add a point."))
        return
    p = data_to_pixel(calib, x, y)
    if p is None:
        ss.flash.append(("warning", "That point can't be placed (log axes need positive values)."))
        return
    active_dataset()["points"].append(p)
    ss.pop("man_x", None)  # clear the inputs (they re-initialise as empty)
    ss.pop("man_y", None)
    ss.editor_ver += 1


# ---------------------------------------------------------------------------
# Click handling
# ---------------------------------------------------------------------------
def current_calibration():
    ss = st.session_state
    if not all(ss.cal_px.values()):
        return None, None
    try:
        calib = compute_calibration(
            ss.cal_px, (ss.x1v, ss.x2v, ss.y1v, ss.y2v),
            ss.xscale == "Log", ss.yscale == "Log")
        return calib, None
    except ValueError as exc:
        return None, str(exc)


def handle_click(value):
    """Process a click from the image component. Returns True if state changed."""
    ss = st.session_state
    if not value or value.get("x") is None:
        return False
    signature = (value.get("x"), value.get("y"), value.get("unix_time"))
    if signature == ss.handled_click:
        return False
    ss.handled_click = signature
    view = ss.last_view
    if not view:
        return False

    dx, dy = float(value["x"]), float(value["y"])
    # If the component reports a different rendered size, rescale.
    if value.get("width"):
        dx *= view["disp_w"] / float(value["width"])
    if value.get("height"):
        dy *= view["disp_h"] / float(value["height"])
    px = view["left"] + dx / view["scale"]
    py = view["top"] + dy / view["scale"]

    if ss.mode == MODE_CAL:
        k = ss.cal_target
        ss.cal_px[k] = [px, py]
        remaining = [c for c in CAL_KEYS if not ss.cal_px[c]]
        if remaining:
            ss.cal_target = remaining[0]
        else:
            ss.cal_target = CAL_KEYS[(CAL_KEYS.index(k) + 1) % 4]
            calib, err = current_calibration()
            if calib:
                ss.pending_mode = MODE_DIG
                ss.flash.append(("success", "Calibration locked in. Now click on your data points."))
            else:
                ss.flash.append(("error", err))
        return True

    calib, _ = current_calibration()
    if not calib:
        ss.flash.append(("warning", "Finish calibrating the axes before adding data points."))
        return True
    active_dataset()["points"].append([px, py])
    ss.editor_ver += 1
    return True


# ---------------------------------------------------------------------------
# UI - futuristic "HUD" theme
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
  --neon: #00e5ff; --neon2: #ff2e88; --neon3: #7c4dff;
  --panel: rgba(13, 22, 42, .72); --line: rgba(0, 229, 255, .22);
}
.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, rgba(124, 77, 255, .18), transparent 60%),
    radial-gradient(900px 500px at 110% 10%, rgba(0, 229, 255, .12), transparent 60%),
    linear-gradient(rgba(0, 229, 255, .035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0, 229, 255, .035) 1px, transparent 1px),
    #060a14;
  background-size: auto, auto, 32px 32px, 32px 32px, auto;
}
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1560px;}
header[data-testid="stHeader"] {background: transparent;}
h1, h2, h3, h4 {font-family: 'Orbitron', sans-serif !important; letter-spacing: .06em;}

/* ---------- header ---------- */
.hud-header {
  display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1rem;
  padding: 1rem 1.4rem; margin-bottom: .9rem; border-radius: 16px;
  background: linear-gradient(120deg, rgba(0,229,255,.10), rgba(124,77,255,.12) 50%, rgba(255,46,136,.10));
  border: 1px solid var(--line);
  box-shadow: 0 0 24px rgba(0, 229, 255, .12), inset 0 0 30px rgba(0, 229, 255, .05);
}
.hud-title {font-family: 'Orbitron', sans-serif; font-weight: 900; font-size: 1.85rem;
  letter-spacing: .14em; color: #e8fbff; text-shadow: 0 0 12px rgba(0, 229, 255, .7);}
.hud-title span {color: var(--neon2); text-shadow: 0 0 12px rgba(255, 46, 136, .8);}
.hud-sub {font-family: 'JetBrains Mono', monospace; font-size: .78rem; color: #7fdfff;
  letter-spacing: .18em; opacity: .85; margin-top: .15rem;}

/* ---------- step tracker ---------- */
.steps {display: flex; align-items: center; gap: .35rem;}
.stepn {display: flex; align-items: center; gap: .45rem; font-family: 'Orbitron', sans-serif;
  font-size: .7rem; letter-spacing: .12em; color: #5d7590; text-transform: uppercase;}
.stepn .b {width: 1.7rem; height: 1.7rem; border-radius: 50%; display: flex; align-items: center;
  justify-content: center; border: 1.5px solid #2b3d57; font-weight: 700; font-size: .75rem;}
.stepn.done {color: #8ff7c8;}
.stepn.done .b {border-color: #23d18b; background: rgba(35, 209, 139, .15); color: #8ff7c8;}
.stepn.active {color: #e8fbff;}
.stepn.active .b {border-color: var(--neon); color: var(--neon); box-shadow: 0 0 12px var(--neon);
  animation: pulse 1.6s infinite;}
.steps .bar {width: 1.6rem; height: 2px; background: #22324a;}
.steps .bar.done {background: linear-gradient(90deg, #23d18b, var(--neon));}
@keyframes pulse {0%,100% {box-shadow: 0 0 6px var(--neon);} 50% {box-shadow: 0 0 16px var(--neon);}}

/* ---------- panels / cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--panel); border: 1px solid var(--line) !important; border-radius: 14px;
  box-shadow: 0 0 18px rgba(0, 229, 255, .06); backdrop-filter: blur(6px);
}
.sec {font-family: 'Orbitron', sans-serif; font-size: .78rem; letter-spacing: .2em;
  color: var(--neon); text-transform: uppercase; margin: .1rem 0 .5rem 0;
  display: flex; align-items: center; gap: .5rem;}
.sec::after {content: ""; flex: 1; height: 1px; background: linear-gradient(90deg, var(--line), transparent);}
.badge {font-family: 'Orbitron', sans-serif; font-weight: 700; font-size: .75rem; color: #06101f;
  padding: .3rem .6rem; border-radius: 6px; display: inline-block; margin-top: 1.9rem;
  letter-spacing: .08em;}

/* ---------- status banner ---------- */
.status {border-radius: 10px; padding: .6rem .9rem; margin: .1rem 0 .6rem 0; font-size: .95rem;
  border: 1px solid; display: flex; align-items: center; gap: .6rem;}
.status .pip {width: .6rem; height: .6rem; border-radius: 50%; flex: none; animation: blink 1.2s infinite;}
.status.cal {background: rgba(255, 46, 136, .08); border-color: rgba(255, 46, 136, .45);}
.status.cal .pip {background: var(--neon2); box-shadow: 0 0 10px var(--neon2);}
.status.dig {background: rgba(35, 209, 139, .08); border-color: rgba(35, 209, 139, .45);}
.status.warn {background: rgba(255, 176, 32, .08); border-color: rgba(255, 176, 32, .5);}
.status.warn .pip {background: #ffb020; box-shadow: 0 0 10px #ffb020;}
@keyframes blink {50% {opacity: .35;}}

/* ---------- image frame ---------- */
iframe[title*="streamlit_image_coordinates"] {
  border-radius: 10px; border: 1px solid rgba(0, 229, 255, .45);
  box-shadow: 0 0 22px rgba(0, 229, 255, .22);
}

/* ---------- widgets ---------- */
.stTabs [data-baseweb="tab-list"] {gap: .3rem;}
.stTabs [data-baseweb="tab"] {font-family: 'Orbitron', sans-serif; font-size: .74rem;
  letter-spacing: .12em; text-transform: uppercase;}
.stButton > button, .stDownloadButton > button {
  border-radius: 8px; border: 1px solid rgba(0, 229, 255, .35); transition: all .15s ease;
  font-weight: 600;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--neon); box-shadow: 0 0 14px rgba(0, 229, 255, .35); color: #e8fbff;
}
button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #00b8d9, #7c4dff) !important; color: white !important;
  border: none !important; box-shadow: 0 0 14px rgba(0, 229, 255, .35);
}
div[role="radiogroup"] label {font-weight: 600;}
input, textarea {font-family: 'JetBrains Mono', monospace !important;}

/* ---------- chips, readouts, table ---------- */
.chip {display: inline-flex; align-items: center; gap: .4rem; padding: .22rem .7rem;
  border-radius: 999px; margin: .15rem .3rem .15rem 0; font-size: .82rem;
  border: 1px solid rgba(255,255,255,.14); background: rgba(255,255,255,.03); color: #cfe9f5;}
.chip.active {border-color: currentColor; box-shadow: 0 0 10px currentColor;}
.dot {width: .7rem; height: .7rem; border-radius: 50%; display: inline-block;
  box-shadow: 0 0 6px currentColor;}
.readout {font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: #9fe9ff;
  background: rgba(0, 229, 255, .06); border: 1px dashed rgba(0, 229, 255, .3);
  padding: .45rem .7rem; border-radius: 8px; margin: .3rem 0;}
.readout b {color: #e8fbff;}
.csvwrap {max-height: 320px; overflow: auto; border: 1px solid var(--line); border-radius: 10px;}
table.csvprev {border-collapse: collapse; width: 100%; font-size: .84rem;
  font-family: 'JetBrains Mono', monospace;}
table.csvprev td, table.csvprev th {border: 1px solid rgba(0, 229, 255, .12);
  padding: .28rem .55rem; text-align: center; white-space: nowrap; color: #d8f3ff;}
table.csvprev th.ds {color: #06101f; font-family: 'Orbitron', sans-serif; letter-spacing: .06em;}
table.csvprev th.lab {background: rgba(0, 229, 255, .08); color: #9fe9ff;}
table.csvprev tr:nth-child(even) td {background: rgba(255, 255, 255, .02);}

/* ---------- welcome ---------- */
.hero {text-align: center; padding: 1.2rem 0 .4rem 0;}
.hero h2 {font-size: 1.5rem; color: #e8fbff; text-shadow: 0 0 10px rgba(0,229,255,.5);}
.hero p {color: #9fb8cc;}
.feat {display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; margin-top: 1rem;}
.feat div {background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
  padding: .8rem; font-size: .88rem; color: #b8d4e3;}
.feat b {font-family: 'Orbitron', sans-serif; color: var(--neon); font-size: .78rem;
  letter-spacing: .12em; display: block; margin-bottom: .3rem;}
@media (max-width: 900px) {.feat {grid-template-columns: 1fr 1fr;}}
</style>
"""


def step_tracker(calib):
    ss = st.session_state
    has_img = ss.image is not None
    has_pts = any(d["points"] for d in ss.datasets)
    states = [
        ("Upload", "done" if has_img else "active"),
        ("Calibrate", "done" if calib else ("active" if has_img else "")),
        ("Digitize", "done" if has_pts else ("active" if calib else "")),
        ("Export", "active" if (calib and has_pts) else ""),
    ]
    parts = []
    for i, (name, state) in enumerate(states):
        if i:
            parts.append(f'<div class="bar {"done" if states[i - 1][1] == "done" else ""}"></div>')
        mark = "✓" if state == "done" else str(i + 1)
        parts.append(f'<div class="stepn {state}"><div class="b">{mark}</div>{name}</div>')
    return '<div class="steps">' + "".join(parts) + "</div>"


def header(calib):
    st.markdown(
        '<div class="hud-header"><div>'
        '<div class="hud-title">PLOT<span>//</span>DIGITIZER</div>'
        '<div class="hud-sub">GRAPH → DATA EXTRACTION INTERFACE</div></div>'
        f"{step_tracker(calib)}</div>",
        unsafe_allow_html=True)


def uploader_widget():
    """File uploader + sample button. Loads a new image when one is chosen."""
    ss = st.session_state
    up = st.file_uploader("Upload an image of a graph", type=SUPPORTED_TYPES, key="uploader",
                          help="PNG, JPG, GIF, TIFF, BMP or WEBP. Colour or greyscale.")
    if up is not None:
        data = up.getvalue()
        uid = hashlib.md5(data).hexdigest()
        if uid != ss.last_upload_id:
            ss.last_upload_id = uid
            try:
                set_image(load_image(data), uid, up.name)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not read this image: {exc}")
    st.button("🧪 Load sample plot", on_click=cb_load_sample, width="stretch",
              help="A slightly rotated example graph to practise on.")


def welcome():
    st.markdown('<div class="hero"><h2>INITIALIZE DATA EXTRACTION</h2>'
                "<p>Upload a picture of a graph to pull the numbers back out of it.</p></div>",
                unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        with st.container(border=True):
            uploader_widget()
    st.markdown(
        '<div class="feat">'
        "<div><b>01 UPLOAD</b>PNG, JPG, GIF or TIFF, in colour or greyscale.</div>"
        "<div><b>02 CALIBRATE</b>Click 2 points per axis. Linear, log and semi-log axes are supported, and rotated scans are corrected.</div>"
        "<div><b>03 DIGITIZE</b>Click on the data. Each named dataset gets its own colour.</div>"
        "<div><b>04 EXPORT</b>Download a CSV with dataset names, axis labels and x-y values.</div>"
        "</div>", unsafe_allow_html=True)


def status_banner(calib, cal_err):
    ss = st.session_state
    if ss.mode == MODE_CAL:
        k = ss.cal_target
        if all(ss.cal_px.values()):
            msg = (f"All four points are placed. Your next click <b>moves {k}</b>. "
                   "Switch to <b>✏️ Add data points</b> when you're ready.")
        else:
            msg = f"<b>CALIBRATE:</b> click on <b>{k}</b>, which is {CAL_HINTS[k]}."
        st.markdown(f'<div class="status cal"><span class="pip"></span><div>{msg}</div></div>',
                    unsafe_allow_html=True)
    elif calib is None:
        txt = cal_err or "Calibrate the axes first (switch to 🎯 Calibrate axes)."
        st.markdown(f'<div class="status warn"><span class="pip"></span><div>{html.escape(txt)}</div></div>',
                    unsafe_allow_html=True)
    else:
        ds = active_dataset()
        st.markdown(
            f'<div class="status dig"><span class="pip" style="background:{ds["color"]};'
            f'box-shadow:0 0 10px {ds["color"]}"></span><div><b>DIGITIZING:</b> click to add points to '
            f'<b>{html.escape(ds["name"])}</b> ({len(ds["points"])} so far).</div></div>',
            unsafe_allow_html=True)


def image_panel(calib, cal_err):
    ss = st.session_state
    with st.container(border=True):
        top1, top2 = st.columns([3, 2])
        with top1:
            st.radio("Click mode", [MODE_CAL, MODE_DIG], key="mode", horizontal=True,
                     label_visibility="collapsed")
        with top2:
            with st.popover("📁 Image / view"):
                st.caption(f"Current: **{ss.image_name}** · {ss.image.size[0]} × {ss.image.size[1]} px")
                uploader_widget()
                st.slider("Image width on screen (px)", 500, 1400, step=50, key="disp_w")

        t1, t2, t3 = st.columns([2.2, 1, 1])
        with t1:
            st.selectbox("Active dataset", [d["id"] for d in ss.datasets], key="active_ds",
                         format_func=lambda i: next(d["name"] for d in ss.datasets if d["id"] == i))
        with t2:
            st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            st.button("↩️ Undo", on_click=cb_undo, width="stretch", key="undo_top")
        with t3:
            st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            st.button("➕ Dataset", on_click=cb_new_dataset, width="stretch", key="new_top")

        status_banner(calib, cal_err)

        z1, z2, z3 = st.columns([1.2, 1, 1])
        z1.select_slider("🔍 Zoom", options=[1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0], key="zoom",
                         format_func=lambda z: f"{z:g}×")
        z2.slider("Pan ↔", 0, 100, key="panx", disabled=ss.zoom == 1.0)
        z3.slider("Pan ↕", 0, 100, key="pany", disabled=ss.zoom == 1.0)

        disp, view = render_view(ss.image, ss.zoom, ss.panx / 100, ss.pany / 100, ss.disp_w)
        disp = draw_overlay(disp, view, ss.cal_px, ss.datasets, ss.active_ds)
        ss.last_view = view

        value = streamlit_image_coordinates(disp, key=f"click_{ss.image_id}")
        # Fallback in case the value was not available at the top of the run
        if handle_click(value):
            st.rerun()

        if calib is not None:
            ds = active_dataset()
            if ds["points"]:
                x, y = pixel_to_data(calib, *ds["points"][-1])
                st.markdown(
                    f'<div class="readout">LAST POINT · {html.escape(ds["name"])} · '
                    f'{html.escape(ss.x_label)} = <b>{x:.6g}</b> · '
                    f'{html.escape(ss.y_label)} = <b>{y:.6g}</b></div>', unsafe_allow_html=True)


def axis_card(axis, keys, calib):
    """Settings for one axis: label, scale and its two calibration points."""
    ss = st.session_state
    color = CAL_COLORS[keys[0]]
    with st.container(border=True):
        st.markdown(f'<div class="sec" style="color:{color}">{axis.upper()}-AXIS</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns([1.6, 1])
        c1.text_input(f"{axis.upper()}-axis label", value=ss[f"{axis}_label"],
                      key=f"{axis}_label_in", on_change=cb_label, args=(axis,),
                      placeholder="e.g. Time (s)", help="Used in the CSV header, table and chart.")
        c2.radio("Scale", ["Linear", "Log"], key=f"{axis}scale", horizontal=True)
        for k, vkey in zip(keys, [f"{axis}1v", f"{axis}2v"]):
            b, v, p = st.columns([0.55, 1.5, 1.2])
            b.markdown(f'<span class="badge" style="background:{color}">{k}</span>',
                       unsafe_allow_html=True)
            v.number_input(f"Value at {k}", key=vkey, format="%g", step=1.0)
            active = ss.mode == MODE_CAL and ss.cal_target == k
            if active:
                lab = "◉ Placing…"
            elif ss.cal_px[k]:
                lab = "✓ Re-place"
            else:
                lab = "◎ Place"
            p.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            p.button(lab, key=f"place_{k}", on_click=cb_place, args=(k,), width="stretch",
                     type="primary" if active else "secondary")


def axes_tab(calib, cal_err):
    ss = st.session_state
    axis_card("x", ["X1", "X2"], calib)
    axis_card("y", ["Y1", "Y2"], calib)

    if calib:
        st.markdown(f'<div class="readout">STATUS: <b>CALIBRATED</b> · axis tilt '
                    f'<b>{calib["tilt"]:+.2f}°</b> (corrected automatically)</div>',
                    unsafe_allow_html=True)
    elif cal_err:
        st.error(cal_err)
    else:
        n = sum(1 for v in ss.cal_px.values() if v)
        st.markdown(f'<div class="readout">STATUS: <b>{n}/4</b> calibration points placed</div>',
                    unsafe_allow_html=True)
    st.button("🔄 Reset calibration", on_click=cb_reset_cal, width="stretch")
    with st.expander("How calibration works"):
        st.markdown(
            "- Place **X1** and **X2** on the x-axis and **Y1** and **Y2** on the y-axis, as far apart "
            "as you can. X1 and Y1 can both be the origin.\n"
            "- Type the axis value at each point. On a log axis, type the real value "
            "(e.g. 1000), not its logarithm.\n"
            "- From these points the app solves the transform from pixels to data, so rotated "
            "scans are corrected automatically.\n"
            "- Zoom in when placing points: their accuracy affects every value.")


def datasets_tab(calib):
    ss = st.session_state
    ds = active_dataset()

    with st.container(border=True):
        st.markdown('<div class="sec">Datasets</div>', unsafe_allow_html=True)
        chips = []
        for d in ss.datasets:
            cls = "chip active" if d["id"] == ds["id"] else "chip"
            chips.append(f'<span class="{cls}" style="color:{d["color"]}">'
                         f'<span class="dot" style="background:{d["color"]}"></span>'
                         f'<span style="color:#cfe9f5">{html.escape(d["name"])} · '
                         f'{len(d["points"])} pts</span></span>')
        st.markdown("".join(chips), unsafe_allow_html=True)
        st.text_input("Rename selected dataset", value=ds["name"], key=f"dsname_{ds['id']}",
                      on_change=cb_rename, args=(ds["id"],))
        b1, b2, b3 = st.columns(3)
        b1.button("↩️ Undo last", on_click=cb_undo, width="stretch")
        b2.button("🧹 Clear", on_click=cb_clear_points, width="stretch")
        b3.button("🗑️ Delete", on_click=cb_delete_dataset, width="stretch")

    with st.container(border=True):
        st.markdown(f'<div class="sec">Points · {html.escape(ds["name"])}</div>',
                    unsafe_allow_html=True)
        if calib is None:
            st.caption("Calibrate the axes to see and edit point values.")
            return
        vals = dataset_values(ds, calib)
        df = pd.DataFrame({"x": [sig(v[0]) for v in vals], "y": [sig(v[1]) for v in vals]},
                          dtype=float)
        editor_key = f"editor_{ds['id']}_{ss.editor_ver}"
        st.data_editor(
            df, key=editor_key, num_rows="dynamic", hide_index=False, height=250,
            width="stretch",
            column_config={
                "x": st.column_config.NumberColumn(ss.x_label or "x"),
                "y": st.column_config.NumberColumn(ss.y_label or "y"),
            },
            on_change=cb_table_edit, args=(editor_key, calib),
        )
        st.caption("Edit a cell to move its marker. Use **+** at the bottom of the table to add a "
                   "row: it's saved once both values are filled in. Select rows and press Delete "
                   "to remove them.")

        st.markdown('<div class="sec" style="margin-top:.6rem">Add point by value</div>',
                    unsafe_allow_html=True)
        m1, m2, m3 = st.columns([1, 1, 0.8])
        m1.number_input(ss.x_label or "x", key="man_x", value=None, format="%g",
                        placeholder="x value")
        m2.number_input(ss.y_label or "y", key="man_y", value=None, format="%g",
                        placeholder="y value")
        m3.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        m3.button("➕ Add", on_click=cb_add_manual, args=(calib,), width="stretch",
                  type="primary")


def export_tab(calib):
    ss = st.session_state
    if calib is None:
        st.info("Calibrate the axes and add some points to enable export.")
        return
    datasets = [d for d in ss.datasets if d["points"]]
    if not datasets:
        st.info("Add some data points to enable export.")
        return

    with st.container(border=True):
        st.markdown('<div class="sec">CSV export</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([2, 1])
        fname = c1.text_input("File name", value="digitized_data.csv")
        c2.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
        sort_x = c2.checkbox("Sort by x", value=False,
                             help="Otherwise points keep the order you clicked them.")
        if not fname.lower().endswith(".csv"):
            fname += ".csv"

        rows = build_csv_rows(datasets, ss.x_label, ss.y_label, calib, sort_x)
        st.download_button("⬇️ Download CSV", rows_to_csv(rows).encode("utf-8"), file_name=fname,
                           mime="text/csv", type="primary", width="stretch")

        head1 = "".join(f'<th class="ds" colspan="2" style="background:{d["color"]}">'
                        f'{html.escape(d["name"])}</th>' for d in datasets)
        head2 = "".join(f'<th class="lab">{html.escape(ss.x_label)}</th>'
                        f'<th class="lab">{html.escape(ss.y_label)}</th>' for _ in datasets)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>"
                       for r in rows[2:])
        st.markdown(f'<div class="csvwrap"><table class="csvprev"><tr>{head1}</tr><tr>{head2}</tr>'
                    f"{body}</table></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="sec">Re-plot check</div>', unsafe_allow_html=True)
        recs, names, colors = [], [], []
        for d in datasets:
            label = d["name"]
            while label in names:
                label += " "
            names.append(label)
            colors.append(d["color"])
            for i, (x, y) in enumerate(dataset_values(d, calib, sort_x)):
                recs.append({"x": x, "y": y, "dataset": label, "i": i})
        spec = {
            "width": "container", "height": 250,
            "mark": {"type": "line", "point": True},
            "encoding": {
                "x": {"field": "x", "type": "quantitative", "title": ss.x_label,
                      "scale": {"type": "log" if calib["xlog"] else "linear", "zero": False}},
                "y": {"field": "y", "type": "quantitative", "title": ss.y_label,
                      "scale": {"type": "log" if calib["ylog"] else "linear", "zero": False}},
                "color": {"field": "dataset", "type": "nominal", "title": None,
                          "scale": {"domain": names, "range": colors},
                          "legend": {"orient": "bottom"}},
                "order": {"field": "i", "type": "quantitative"},
            },
        }
        st.vega_lite_chart(pd.DataFrame(recs), spec)


def main():
    st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    ss = st.session_state

    # Process the latest click before any widgets are drawn, so it can
    # update widget-backed state (e.g. switch mode after calibration).
    if ss.image_id is not None:
        handle_click(ss.get(f"click_{ss.image_id}"))
    if ss.pending_mode:
        ss.mode, ss.pending_mode = ss.pending_mode, None

    calib, cal_err = current_calibration()
    header(calib)
    if streamlit_image_coordinates is None:
        st.error("Missing package `streamlit-image-coordinates`. "
                 "Add it to requirements.txt (or `pip install streamlit-image-coordinates`).")
        st.stop()

    for kind, msg in ss.flash:
        getattr(st, kind)(msg)
    ss.flash = []

    if ss.image is None:
        welcome()
        return

    left, right = st.columns([3, 2], gap="medium")
    with left:
        image_panel(calib, cal_err)
    with right:
        tab1, tab2, tab3 = st.tabs(["01 · Axes", "02 · Datasets", "03 · Export"])
        with tab1:
            axes_tab(calib, cal_err)
        with tab2:
            datasets_tab(calib)
        with tab3:
            export_tab(calib)


if __name__ == "__main__":
    main()
