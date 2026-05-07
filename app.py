from flask import Flask, render_template, request, send_file
import cv2
import numpy as np
from io import BytesIO

app = Flask(__name__)

img_global = None


def process_image(img, brightness, contrast, blur, edge,
                  grayscale, invert, sepia, sharpen, sketch, cartoon,
                  saturation, resize_w, resize_h, rotate,
                  crop_top, crop_bottom, crop_left, crop_right,
                  exposure, lightness, shadows, vibrance, warmth, tint, fade, grain,
                  remove_bg=False):

    h_orig, w_orig = img.shape[:2]

    # --- REMOVE BACKGROUND ---
    if remove_bg:
        rembg_ok = False

        # ── Try rembg (AI, best quality) ──────────────────────────
        try:
            from rembg import remove as rembg_remove, new_session
            from PIL import Image as PILImage

            session = new_session("u2net")
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = PILImage.fromarray(img_rgb)
            output_pil = rembg_remove(pil_img, session=session)
            img_rgba = np.array(output_pil)           # H×W×4 RGBA
            img = cv2.cvtColor(img_rgba, cv2.COLOR_RGBA2BGRA)
            rembg_ok = True
        except Exception:
            rembg_ok = False

        # ── Fallback: GrabCut (pure OpenCV, always available) ─────
        if not rembg_ok:
            h_gb, w_gb = img.shape[:2]

            # margin = 2 % of each side
            mx = max(1, int(w_gb * 0.02))
            my = max(1, int(h_gb * 0.02))
            rect = (mx, my, w_gb - 2 * mx, h_gb - 2 * my)

            mask     = np.zeros((h_gb, w_gb), np.uint8)
            bgd_mdl  = np.zeros((1, 65), np.float64)
            fgd_mdl  = np.zeros((1, 65), np.float64)

            cv2.grabCut(img, mask, rect, bgd_mdl, fgd_mdl, 8, cv2.GC_INIT_WITH_RECT)

            # pixels marked definite/probable foreground → keep
            fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

            # smooth the mask edges
            fg_mask = cv2.GaussianBlur(fg_mask, (5, 5), 0)
            _, fg_mask = cv2.threshold(fg_mask, 127, 255, cv2.THRESH_BINARY)

            # build BGRA output
            bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            bgra[:, :, 3] = fg_mask
            img = bgra

    # --- EXPOSURE ---
    if exposure != 0:
        factor = 2 ** (exposure / 100.0)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    # --- BRIGHTNESS + CONTRAST ---
    img = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

    # --- LIGHTNESS ---
    if lightness != 0:
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[:, :, 0] = np.clip(lab[:, :, 0] + lightness * 1.5, 0, 255)
            bgr = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            img = np.dstack([bgr, alpha])
        else:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[:, :, 0] = np.clip(lab[:, :, 0] + lightness * 1.5, 0, 255)
            img = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # --- SHADOWS (lift shadows only) ---
    if shadows != 0:
        img_f = img.astype(np.float32)
        if img.shape[2] == 4:
            shadow_mask = 1.0 - (img_f[:,:,:3] / 255.0)
            img_f[:,:,:3] = img_f[:,:,:3] + shadow_mask * shadows * 1.2
        else:
            shadow_mask = 1.0 - (img_f / 255.0)
            img_f = img_f + shadow_mask * shadows * 1.2
        img = np.clip(img_f, 0, 255).astype(np.uint8)

    # --- SATURATION ---
    if img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        img = np.dstack([bgr, alpha])
    else:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # --- VIBRANCE (smart saturation - boosts less-saturated colors more) ---
    if vibrance != 0:
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
            hsv2 = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
            sat = hsv2[:, :, 1] / 255.0
            boost = (1.0 - sat) * (vibrance / 100.0)
            hsv2[:, :, 1] = np.clip(hsv2[:, :, 1] + boost * 255, 0, 255)
            bgr = cv2.cvtColor(hsv2.astype(np.uint8), cv2.COLOR_HSV2BGR)
            img = np.dstack([bgr, alpha])
        else:
            hsv2 = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            sat = hsv2[:, :, 1] / 255.0
            boost = (1.0 - sat) * (vibrance / 100.0)
            hsv2[:, :, 1] = np.clip(hsv2[:, :, 1] + boost * 255, 0, 255)
            img = cv2.cvtColor(hsv2.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # --- WARMTH ---
    if warmth != 0:
        img_f = img.astype(np.float32)
        if warmth > 0:
            img_f[:, :, 2] = np.clip(img_f[:, :, 2] + warmth * 1.5, 0, 255)  # R up
            img_f[:, :, 0] = np.clip(img_f[:, :, 0] - warmth * 0.5, 0, 255)  # B down
        else:
            img_f[:, :, 0] = np.clip(img_f[:, :, 0] - warmth * 1.5, 0, 255)  # B up
            img_f[:, :, 2] = np.clip(img_f[:, :, 2] + warmth * 0.5, 0, 255)  # R down
        img = img_f.astype(np.uint8)

    # --- TINT (green-magenta axis) ---
    if tint != 0:
        img_f = img.astype(np.float32)
        if tint > 0:
            img_f[:, :, 1] = np.clip(img_f[:, :, 1] + tint * 1.2, 0, 255)  # G up
        else:
            img_f[:, :, 1] = np.clip(img_f[:, :, 1] + tint * 1.2, 0, 255)  # G down (magenta)
            img_f[:, :, 0] = np.clip(img_f[:, :, 0] - tint * 0.3, 0, 255)
            img_f[:, :, 2] = np.clip(img_f[:, :, 2] - tint * 0.3, 0, 255)
        img = img_f.astype(np.uint8)

    # --- FADE ---
    if fade > 0:
        img_f = img.astype(np.float32)
        fade_amount = fade / 100.0
        if img.shape[2] == 4:
            img_f[:,:,:3] = img_f[:,:,:3] * (1 - fade_amount) + 128 * fade_amount
        else:
            img_f = img_f * (1 - fade_amount) + 128 * fade_amount
        img = np.clip(img_f, 0, 255).astype(np.uint8)

    # --- BLUR ---
    if blur > 0:
        k = 2 * blur + 1
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
            bgr = cv2.GaussianBlur(bgr, (k, k), 0)
            img = np.dstack([bgr, alpha])
        else:
            img = cv2.GaussianBlur(img, (k, k), 0)

    # --- GRAYSCALE ---
    if grayscale:
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            img = np.dstack([bgr, alpha])
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # --- INVERT ---
    if invert:
        if img.shape[2] == 4:
            img[:,:,:3] = cv2.bitwise_not(img[:,:,:3])
        else:
            img = cv2.bitwise_not(img)

    # --- SEPIA ---
    if sepia:
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
            bgr = cv2.transform(bgr, kernel)
            bgr = np.clip(bgr, 0, 255).astype(np.uint8)
            img = np.dstack([bgr, alpha])
        else:
            img = cv2.transform(img, kernel)
            img = np.clip(img, 0, 255).astype(np.uint8)

    # --- SHARPEN ---
    if sharpen:
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
            bgr = cv2.filter2D(bgr, -1, kernel)
            img = np.dstack([bgr, alpha])
        else:
            img = cv2.filter2D(img, -1, kernel)

    # --- EDGE ---
    if edge:
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
        else:
            bgr = img
        edges = cv2.Canny(bgr, 100, 200)
        img = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # --- SKETCH ---
    if sketch:
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
        else:
            bgr = img
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        blur_img = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch_img = cv2.divide(gray, 255 - blur_img, scale=256.0)
        img = cv2.cvtColor(sketch_img, cv2.COLOR_GRAY2BGR)

    # --- CARTOON ---
    if cartoon:
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
        else:
            bgr = img
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255,
                                      cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(bgr, 9, 300, 300)
        img = cv2.bitwise_and(color, color, mask=edges)

    # --- GRAIN ---
    if grain > 0:
        if img.shape[2] == 4:
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
            noise = np.random.normal(0, grain * 2.5, bgr.shape).astype(np.float32)
            bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            img = np.dstack([bgr, alpha])
        else:
            noise = np.random.normal(0, grain * 2.5, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # --- RESIZE ---
    if resize_w > 0 and resize_h > 0:
        img = cv2.resize(img, (resize_w, resize_h))

    # --- ROTATE ---
    if rotate != 0:
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, -rotate, 1.0)
        img = cv2.warpAffine(img, M, (w, h))

    # --- CROP ---
    h, w = img.shape[:2]
    top_px = int(h * crop_top / 100)
    bottom_px = int(h * (1 - crop_bottom / 100))
    left_px = int(w * crop_left / 100)
    right_px = int(w * (1 - crop_right / 100))

    if bottom_px > top_px and right_px > left_px:
        img = img[top_px:bottom_px, left_px:right_px]

    return img


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/upload', methods=['POST'])
def upload():
    global img_global
    file = request.files['image']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img_global = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    h, w = img_global.shape[:2]
    return f"{w},{h}"


@app.route('/process', methods=['POST'])
def process():
    global img_global

    if img_global is None:
        return "no image", 400

    def gi(key, default): return int(request.form.get(key, default))
    def gf(key, default): return float(request.form.get(key, default))
    def gb(key): return request.form.get(key) == 'true'

    result = process_image(
        img_global.copy(),
        brightness=gi('brightness', 0),
        contrast=gf('contrast', 1),
        blur=gi('blur', 0),
        edge=gb('edge'),
        grayscale=gb('grayscale'),
        invert=gb('invert'),
        sepia=gb('sepia'),
        sharpen=gb('sharpen'),
        sketch=gb('sketch'),
        cartoon=gb('cartoon'),
        saturation=gf('saturation', 1),
        resize_w=gi('resize_w', 0),
        resize_h=gi('resize_h', 0),
        rotate=gf('rotate', 0),
        crop_top=gf('crop_top', 0),
        crop_bottom=gf('crop_bottom', 0),
        crop_left=gf('crop_left', 0),
        crop_right=gf('crop_right', 0),
        exposure=gf('exposure', 0),
        lightness=gf('lightness', 0),
        shadows=gf('shadows', 0),
        vibrance=gf('vibrance', 0),
        warmth=gf('warmth', 0),
        tint=gf('tint', 0),
        fade=gf('fade', 0),
        grain=gf('grain', 0),
        remove_bg=gb('remove_bg'),
    )

    # Encode as PNG (preserves alpha if present)
    _, buffer = cv2.imencode('.png', result)
    return send_file(BytesIO(buffer.tobytes()), mimetype='image/png')


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)