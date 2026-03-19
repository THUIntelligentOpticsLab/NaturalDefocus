import numpy as np
import cv2

def random_closed_polygon(num_vertices=64, base_radius=1.0, noise=0.35, smooth_radius=5, seed=None, axis_scale=(1.0, 1.0)):
    """
    Create a random closed 2D polygon by sampling radii on a circle and smoothing.
    Returns an (N, 2) array of vertex coordinates in angular order.
    """
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, num_vertices, endpoint=False)

    # Random radii around base_radius
    r = base_radius + noise * rng.standard_normal(num_vertices)

    # Circular smoothing of radii to avoid sharp spikes
    if smooth_radius > 0:
        r_sm = r.copy()
        k = max(1, int(smooth_radius))
        count = 1
        for d in range(1, k + 1):
            r_sm += np.roll(r, d) + np.roll(r, -d)
            count += 2
        r = r_sm / count

    # Ellipse-like anisotropy via axis scaling
    sx, sy = axis_scale
    x = sx * r * np.cos(angles)
    y = sy * r * np.sin(angles)
    pts = np.column_stack([x, y])
    return pts


def catmull_rom_closed(points, samples_per_segment=20):
    """
    Closed Catmull–Rom spline through given control points.
    Returns an (M, 2) array of sampled curve points that starts/ends at the same location.
    """
    pts = np.asarray(points)
    n = len(pts)
    curve = []

    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i % n]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]

        # Uniform Catmull–Rom basis
        for t in np.linspace(0.0, 1.0, samples_per_segment, endpoint=False):
            t2 = t * t
            t3 = t2 * t
            # 0.5 * [2p1 + (-p0 + p2)t + (2p0 - 5p1 + 4p2 - p3)t^2 + (-p0 + 3p1 - 3p2 + p3)t^3]
            point = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            curve.append(point)

    curve.append(curve[0])  # explicit closure
    return np.vstack(curve)

def random_blob_contour(width=256, height=256, sigma=8.0, threshold=0.5, seed=None):
    """
    Generate a random closed contour by thresholding a smoothed random field.
    Returns an (N, 2) array of contour points (x, y).
    """
    rng = np.random.default_rng(seed)
    noise = rng.random((height, width)).astype(np.float32)

    # Smooth the noise field
    field = cv2.GaussianBlur(noise, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
    mask = (field > threshold).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float32)

    largest = max(contours, key=cv2.contourArea).squeeze(1).astype(np.float32)
    return largest

def render_shape_to_image(points,
                          out_path="src/random_shape.png",
                          img_size=(1024, 1024),
                          margin=32,
                          bg_color=(255, 255, 255),
                          stroke_color=(10, 10, 10),
                          fill_color=(0, 153, 255),
                          stroke_thickness=2,
                          center=False,
                          offset_px=None,
                          seed=None):
    img_w, img_h = img_size
    img = np.full((img_h, img_w, 3), bg_color, dtype=np.uint8)

    pts = np.asarray(points, dtype=np.float32)
    if pts.shape[0] == 0:
        raise ValueError("Empty points array; cannot render shape.")

    # Fit shape into image with margin, compute scale
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    center_pts = (min_xy + max_xy) / 2.0
    wh = (max_xy - min_xy)
    wh[wh == 0] = 1e-6  # avoid divide-by-zero

    scale = min((img_w - 2 * margin) / wh[0], (img_h - 2 * margin) / wh[1])
    pts_centered = pts - center_pts

    # Choose target placement (off-center by default)
    half_w = wh[0] * scale / 2.0
    half_h = wh[1] * scale / 2.0
    x_min = margin + half_w
    x_max = img_w - margin - half_w
    y_min = margin + half_h
    y_max = img_h - margin - half_h

    if center:
        target_x = img_w / 2.0
        target_y = img_h / 2.0
    else:
        rng = np.random.default_rng(seed)
        if offset_px is not None:
            ox, oy = offset_px
            target_x = np.clip(img_w / 2.0 + ox, x_min, x_max)
            target_y = np.clip(img_h / 2.0 + oy, y_min, y_max)
        else:
            # bounded random placement within valid region
            target_x = rng.uniform(x_min, x_max)
            target_y = rng.uniform(y_min, y_max)

    px = pts_centered[:, 0] * scale + target_x
    py = -pts_centered[:, 1] * scale + target_y

    contour = np.round(np.column_stack([px, py])).astype(np.int32).reshape(-1, 1, 2)

    if fill_color is not None:
        cv2.fillPoly(img, [contour], fill_color)
    cv2.polylines(img, [contour], isClosed=True, color=stroke_color, thickness=stroke_thickness)

    ok = cv2.imwrite(out_path, img)
    if not ok:
        raise IOError(f"Failed to write image to {out_path}")
    return img

if __name__ == "__main__":
    # Ellipse-like polygonal control points (wider in x than y)
    poly = random_closed_polygon(
        num_vertices=64,
        base_radius=1.0,
        noise=1.2,
        smooth_radius=3,
        seed=42,
        axis_scale=(1.8, 1.0)
    )
    # Smooth closed curve from control points
    curve = catmull_rom_closed(poly, samples_per_segment=20)

    # Off-center render with bounded random shift
    out_file = "random_shape.png"
    render_shape_to_image(curve,
                          out_path=out_file,
                          img_size=(1024, 1024),
                          margin=48,
                          bg_color=(255, 255, 255),
                          stroke_color=(20, 20, 20),
                          fill_color=(0, 153, 255),
                          stroke_thickness=3,
                          center=False,
                          seed=123)
    print(f"Wrote {out_file}")