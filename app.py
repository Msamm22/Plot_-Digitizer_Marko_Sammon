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
CAL_COLORS = {"X1": "#e63946", "X2": "#e63946", "Y1": "#1d70b8", "Y2": "#1d70b8"}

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
        "xlabel": "x", "ylabel": "y",
        "zoom": 1.0, "panx": 50, "pany": 50, "disp_w": 850,
    }
    for k, v in defaults.items():
        if k not in ss:
            ss[k] = v
    if not ss.datasets:
        ss.active_ds = new_dataset()["id"]


def set_image(img, image_id, name):
    """Install a new image and reset calibration/datasets/view."""
    ss = st.session_state
    ss.image, ss.image_id, ss.image_name = img, image_id, name
    ss.cal_px = {k: None for k in CAL_KEYS}
    ss.cal_target = "X1"
    ss.datasets, ss.next_ds_id = [], 0
    ss.active_ds = new_dataset()["id"]
    ss.mode = MODE_CAL
    ss.zoom, ss.panx, ss.pany = 1.0, 50, 50
    ss.last_view = None
    ss.editor_ver += 1


def cb_load_sample():
    set_image(make_sample_image(), "sample", "sample_plot.png")
    st.session_state.xlabel, st.session_state.ylabel = "Time (s)", "Distance (m)"
    st.session_state.x1v, st.session_state.x2v = 0.0, 10.0
    st.session_state.y1v, st.session_state.y2v = 0.0, 100.0
    st.session_state.xscale = st.session_state.yscale = "Linear"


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


def cb_table_edit(editor_key, calib):
    """Apply edits from the data table to the points (in pixel space)."""
    ss = st.session_state
    edits = ss.get(editor_key, {})
    ds = active_dataset()
    pts = [list(p) for p in ds["points"]]
    bad = 0

    for idx, change in edits.get("edited_rows", {}).items():
        idx = int(idx)
        if idx >= len(pts):
            continue
        x, y = pixel_to_data(calib, *pts[idx])
        x = change.get("x", x)
        y = change.get("y", y)
        p = data_to_pixel(calib, x, y)
        if p is None:
            bad += 1
        else:
            pts[idx] = p

    deleted = set(int(i) for i in edits.get("deleted_rows", []))
    pts = [p for i, p in enumerate(pts) if i not in deleted]

    for row in edits.get("added_rows", []):
        p = data_to_pixel(calib, row.get("x"), row.get("y"))
        if p is None:
            if row.get("x") is not None or row.get("y") is not None:
                bad += 1
            continue
        pts.append(p)

    ds["points"] = pts
    ss.editor_ver += 1  # fresh editor so it shows the updated data
    if bad:
        ss.flash.append(("warning", f"{bad} row(s) ignored: values must be numbers "
                                    "(and positive on a log axis)."))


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
                ss.flash.append(("success", "Calibration complete - now click on your data points."))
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
# UI
# ---------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}
.app-header {
  background: linear-gradient(120deg, #0f4c81 0%, #1d70b8 55%, #00a3a3 100%);
  color: white; padding: 1.05rem 1.4rem; border-radius: 14px; margin-bottom: 1rem;
  box-shadow: 0 4px 14px rgba(15, 76, 129, .25);
}
.app-header h1 {color: white; font-size: 1.7rem; margin: 0; padding: 0;}
.app-header p {margin: .2rem 0 0 0; opacity: .92; font-size: .95rem;}
.status {
  border-radius: 10px; padding: .65rem .9rem; margin: .2rem 0 .6rem 0;
  font-size: .98rem; border-left: 5px solid;
}
.status.cal {background: rgba(230, 57, 70, .09); border-color: #e63946;}
.status.dig {background: rgba(60, 180, 75, .10); border-color: #3cb44b;}
.status.warn {background: rgba(245, 130, 49, .12); border-color: #f58231;}
.chip {
  display: inline-flex; align-items: center; gap: .4rem; padding: .2rem .65rem;
  border-radius: 999px; margin: .15rem .25rem .15rem 0; font-size: .85rem;
  border: 1px solid rgba(128,128,128,.35);
}
.chip.active {border: 2px solid currentColor; font-weight: 600;}
.dot {width: .75rem; height: .75rem; border-radius: 50%; display: inline-block;}
.calpt {font-weight: 700; color: white; padding: .15rem .55rem; border-radius: 6px;
        display: inline-block; margin-top: 1.85rem;}
.placed {color: #2e9e44; font-weight: 600; margin-top: 1.95rem; display: inline-block;}
.notplaced {color: #999; margin-top: 1.95rem; display: inline-block;}
.step {display: flex; gap: .8rem; align-items: flex-start; margin: .55rem 0;}
.step .num {background: #1d70b8; color: white; border-radius: 50%; min-width: 1.8rem;
            height: 1.8rem; display: flex; align-items: center; justify-content: center;
            font-weight: 700;}
.csvwrap {max-height: 320px; overflow: auto; border: 1px solid rgba(128,128,128,.3);
          border-radius: 8px;}
table.csvprev {border-collapse: collapse; width: 100%; font-size: .85rem;}
table.csvprev td, table.csvprev th {border: 1px solid rgba(128,128,128,.25);
          padding: .25rem .5rem; text-align: center; white-space: nowrap;}
table.csvprev th.ds {color: white;}
table.csvprev th.lab {background: rgba(128,128,128,.12); font-weight: 600;}
</style>
"""


def header():
    st.markdown(
        '<div class="app-header"><h1>📈 Plot Digitizer</h1>'
        "<p>Extract numerical data from images of graphs: upload, calibrate, click, export.</p></div>",
        unsafe_allow_html=True)


def sidebar():
    ss = st.session_state
    with st.sidebar:
        st.markdown("### 1️⃣ Upload a plot")
        up = st.file_uploader("Image of a graph", type=SUPPORTED_TYPES,
                              help="PNG, JPG, GIF, TIFF, BMP or WEBP. Colour or greyscale.")
        if up is not None:
            data = up.getvalue()
            uid = hashlib.md5(data).hexdigest()
            if uid != ss.last_upload_id:
                ss.last_upload_id = uid
                try:
                    set_image(load_image(data), uid, up.name)
                except Exception as exc:
                    st.error(f"Could not read this image: {exc}")
        st.button("🧪 Try a sample plot", on_click=cb_load_sample,
                  help="Loads a slightly rotated example graph to practise on.")
        if ss.image is not None:
            w, h = ss.image.size
            st.caption(f"Loaded **{ss.image_name}** · {w} × {h} px")

        st.markdown("### 2️⃣ Axis labels")
        st.text_input("X-axis label", key="xlabel", help="Used in the CSV file header.")
        st.text_input("Y-axis label", key="ylabel")

        st.markdown("### 🖥️ Display")
        st.slider("Image width on screen (px)", 500, 1400, step=50, key="disp_w")

        with st.expander("❓ How to use", expanded=False):
            st.markdown(
                "1. **Upload** an image of a graph (or try the sample).\n"
                "2. **Calibrate**: choose linear/log scales, then click 4 reference points: "
                "two on the x-axis (X1, X2) and two on the y-axis (Y1, Y2), and type their values. "
                "Pick points far apart for best accuracy. Rotated scans are corrected automatically.\n"
                "3. **Digitize**: click on data points. Use **➕ New dataset** for each line or curve.\n"
                "4. **Fix mistakes** with **↩️ Undo**, or edit/delete rows in the data table.\n"
                "5. **Zoom** in for precise clicks.\n"
                "6. **Export** the CSV from the Export tab.")


def welcome():
    st.markdown("#### Get started")
    c1, c2 = st.columns([3, 2])
    with c1:
        steps = [
            ("Upload", "Drop an image of a graph in the sidebar: PNG, JPG, GIF or TIFF, colour or greyscale."),
            ("Calibrate", "Click two known points on each axis and type in their values. "
                          "Linear, log and semi-log axes are supported, and rotated scans are corrected."),
            ("Digitize", "Click on the data. Each dataset (line) gets its own colour and name."),
            ("Export", "Download a CSV with dataset names, axis labels and your x-y values."),
        ]
        for i, (t, d) in enumerate(steps, 1):
            st.markdown(f'<div class="step"><div class="num">{i}</div>'
                        f"<div><b>{t}</b><br>{d}</div></div>", unsafe_allow_html=True)
    with c2:
        st.info("No plot handy? Click **🧪 Try a sample plot** in the sidebar.")
        st.button("🧪 Load sample plot", on_click=cb_load_sample, type="primary", key="sample2")


def status_banner(calib, cal_err):
    ss = st.session_state
    if ss.mode == MODE_CAL:
        k = ss.cal_target
        msg = (f"<b>Calibration:</b> click on <b>{k}</b>, which is {CAL_HINTS[k]}. "
               f"Set its value in the <b>🎯 Calibrate</b> panel.")
        if all(ss.cal_px.values()):
            msg = (f"All four points are placed. Clicking will <b>move {k}</b>. "
                   "Switch to <b>✏️ Add data points</b> when you're happy.")
        st.markdown(f'<div class="status cal">{msg}</div>', unsafe_allow_html=True)
    elif calib is None:
        txt = cal_err or "Calibrate the axes first (switch to 🎯 Calibrate axes)."
        st.markdown(f'<div class="status warn">⚠️ {html.escape(txt)}</div>', unsafe_allow_html=True)
    else:
        ds = active_dataset()
        st.markdown(
            f'<div class="status dig"><span class="dot" style="background:{ds["color"]}"></span> '
            f'Click on the plot to add points to <b>{html.escape(ds["name"])}</b> '
            f'({len(ds["points"])} so far).</div>', unsafe_allow_html=True)


def image_panel(calib, cal_err):
    ss = st.session_state
    st.radio("Click mode", [MODE_CAL, MODE_DIG], key="mode", horizontal=True,
             label_visibility="collapsed")

    # Dataset toolbar: always visible beside the image
    t1, t2, t3 = st.columns([2.2, 1, 1])
    with t1:
        st.selectbox("Adding points to", [d["id"] for d in ss.datasets], key="active_ds",
                     format_func=lambda i: next(d["name"] for d in ss.datasets if d["id"] == i))
    with t2:
        st.button("↩️ Undo point", on_click=cb_undo, width="stretch", key="undo_top")
    with t3:
        st.button("➕ New dataset", on_click=cb_new_dataset, width="stretch", key="new_top")

    status_banner(calib, cal_err)

    with st.expander("🔍 Zoom & pan", expanded=ss.zoom > 1):
        z1, z2, z3 = st.columns(3)
        z1.select_slider("Zoom", options=[1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0], key="zoom",
                         format_func=lambda z: f"{z:g}×")
        z2.slider("Pan left ↔ right", 0, 100, key="panx", disabled=ss.zoom == 1.0)
        z3.slider("Pan up ↕ down", 0, 100, key="pany", disabled=ss.zoom == 1.0)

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
            st.caption(f"Last point in {ds['name']}: {ss.xlabel} = {x:.6g}, {ss.ylabel} = {y:.6g}")


def calibrate_tab(calib, cal_err):
    ss = st.session_state
    st.markdown("Choose the axis types, then place **X1, X2** on the x-axis and **Y1, Y2** on the "
                "y-axis and enter the values at those points.")
    s1, s2 = st.columns(2)
    s1.radio("X-axis scale", ["Linear", "Log"], key="xscale", horizontal=True)
    s2.radio("Y-axis scale", ["Linear", "Log"], key="yscale", horizontal=True)

    for k, vkey in zip(CAL_KEYS, ["x1v", "x2v", "y1v", "y2v"]):
        c1, c2, c3, c4 = st.columns([0.7, 2, 1.3, 1.3])
        c1.markdown(f'<span class="calpt" style="background:{CAL_COLORS[k]}">{k}</span>',
                    unsafe_allow_html=True)
        axis = "x" if k[0] == "X" else "y"
        c2.number_input(f"{axis}-value at {k}", key=vkey, format="%g", step=1.0)
        if ss.cal_px[k]:
            c3.markdown('<span class="placed">✓ placed</span>', unsafe_allow_html=True)
        else:
            c3.markdown('<span class="notplaced">not placed</span>', unsafe_allow_html=True)
        active = ss.mode == MODE_CAL and ss.cal_target == k
        c4.button("📍 Placing…" if active else ("📍 Re-place" if ss.cal_px[k] else "📍 Place"),
                  key=f"place_{k}", on_click=cb_place, args=(k,), width="stretch",
                  type="primary" if active else "secondary")

    if calib:
        st.success(f"✅ Calibrated. Detected axis tilt: {calib['tilt']:+.2f}° "
                   "(rotation is corrected automatically).")
    elif cal_err:
        st.error(cal_err)
    else:
        n = sum(1 for v in ss.cal_px.values() if v)
        st.info(f"{n} of 4 calibration points placed.")
    st.button("🔄 Reset calibration", on_click=cb_reset_cal)
    st.caption("Tip: zoom in when placing calibration points, since accuracy here affects every value.")


def datasets_tab(calib):
    ss = st.session_state
    ds = active_dataset()

    chips = []
    for d in ss.datasets:
        cls = "chip active" if d["id"] == ds["id"] else "chip"
        chips.append(f'<span class="{cls}" style="color:{d["color"]}">'
                     f'<span class="dot" style="background:{d["color"]}"></span>'
                     f'<span style="color:var(--text-color, inherit)">{html.escape(d["name"])} '
                     f'· {len(d["points"])} pts</span></span>')
    st.markdown("".join(chips), unsafe_allow_html=True)

    st.text_input("Name of the selected dataset", value=ds["name"], key=f"dsname_{ds['id']}",
                  on_change=cb_rename, args=(ds["id"],))
    b1, b2, b3 = st.columns(3)
    b1.button("↩️ Undo last", on_click=cb_undo, width="stretch")
    b2.button("🧹 Clear points", on_click=cb_clear_points, width="stretch")
    b3.button("🗑️ Delete dataset", on_click=cb_delete_dataset, width="stretch")

    st.markdown(f"**Points in {html.escape(ds['name'])}**")
    if calib is None:
        st.caption("Calibrate the axes to see and edit point values.")
        return
    vals = dataset_values(ds, calib)
    df = pd.DataFrame({"x": [sig(v[0]) for v in vals], "y": [sig(v[1]) for v in vals]},
                      dtype=float)
    editor_key = f"editor_{ds['id']}_{ss.editor_ver}"
    st.data_editor(
        df, key=editor_key, num_rows="dynamic", hide_index=False, height=260,
        column_config={
            "x": st.column_config.NumberColumn(ss.xlabel or "x"),
            "y": st.column_config.NumberColumn(ss.ylabel or "y"),
        },
        on_change=cb_table_edit, args=(editor_key, calib),
    )
    st.caption("Edit a value to move its marker, add rows to create points, or select rows "
               "and press Delete to remove them.")


def export_tab(calib):
    ss = st.session_state
    if calib is None:
        st.info("Calibrate the axes and add some points to enable export.")
        return
    datasets = [d for d in ss.datasets if d["points"]]
    if not datasets:
        st.info("Add some data points to enable export.")
        return

    c1, c2 = st.columns([2, 1])
    fname = c1.text_input("File name", value="digitized_data.csv")
    sort_x = c2.checkbox("Sort by x", value=False, help="Otherwise points keep the order you clicked them.")
    if not fname.lower().endswith(".csv"):
        fname += ".csv"

    rows = build_csv_rows(datasets, ss.xlabel, ss.ylabel, calib, sort_x)
    st.download_button("⬇️ Download CSV", rows_to_csv(rows).encode("utf-8"), file_name=fname,
                       mime="text/csv", type="primary", width="stretch")

    # Preview that mirrors the CSV layout (dataset names span two columns)
    head1 = "".join(f'<th class="ds" colspan="2" style="background:{d["color"]}">'
                    f'{html.escape(d["name"])}</th>' for d in datasets)
    head2 = "".join(f'<th class="lab">{html.escape(ss.xlabel)}</th>'
                    f'<th class="lab">{html.escape(ss.ylabel)}</th>' for _ in datasets)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>"
                   for r in rows[2:])
    st.markdown("**CSV preview**")
    st.markdown(f'<div class="csvwrap"><table class="csvprev"><tr>{head1}</tr><tr>{head2}</tr>'
                f"{body}</table></div>", unsafe_allow_html=True)

    # Quick re-plot of the extracted data to sanity-check it
    st.markdown("**Re-plot of digitized data**")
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
        "width": "container", "height": 260,
        "mark": {"type": "line", "point": True},
        "encoding": {
            "x": {"field": "x", "type": "quantitative", "title": ss.xlabel,
                  "scale": {"type": "log" if calib["xlog"] else "linear", "zero": False}},
            "y": {"field": "y", "type": "quantitative", "title": ss.ylabel,
                  "scale": {"type": "log" if calib["ylog"] else "linear", "zero": False}},
            "color": {"field": "dataset", "type": "nominal", "title": None,
                      "scale": {"domain": names, "range": colors},
                      "legend": {"orient": "bottom"}},
            "order": {"field": "i", "type": "quantitative"},
        },
    }
    st.vega_lite_chart(pd.DataFrame(recs), spec)


def main():
    st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    ss = st.session_state

    # Process the latest click before any widgets are drawn, so it can
    # update widget-backed state (e.g. switch mode after calibration).
    if ss.image_id is not None:
        handle_click(ss.get(f"click_{ss.image_id}"))
    if ss.pending_mode:
        ss.mode, ss.pending_mode = ss.pending_mode, None

    header()
    if streamlit_image_coordinates is None:
        st.error("Missing package `streamlit-image-coordinates`. "
                 "Add it to requirements.txt (or `pip install streamlit-image-coordinates`).")
        st.stop()

    sidebar()

    for kind, msg in ss.flash:
        getattr(st, kind)(msg)
    ss.flash = []

    if ss.image is None:
        welcome()
        return

    calib, cal_err = current_calibration()
    left, right = st.columns([3, 2], gap="large")
    with left:
        image_panel(calib, cal_err)
    with right:
        tab1, tab2, tab3 = st.tabs(["🎯 Calibrate", "📊 Datasets & editing", "💾 Export"])
        with tab1:
            calibrate_tab(calib, cal_err)
        with tab2:
            datasets_tab(calib)
        with tab3:
            export_tab(calib)


if __name__ == "__main__":
    main()
