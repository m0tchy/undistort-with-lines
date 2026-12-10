
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares


# ============================================================
# 1. Load image
# ============================================================

image = cv2.imread("court.jpg")
if image is None:
    raise FileNotFoundError("court.jpg")

h, w = image.shape[:2]
scale = max(w, h)


# ============================================================
# 2. Interactive point selection
# ============================================================

def select_lines(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(rgb)
    ax.set_title(
        "Left click: add point | Right click: undo\n"
        "Enter: finish line | Q: finish all"
    )

    lines = []
    current = []

    artist, = ax.plot([], [], "o-", color="red", markersize=5)

    def on_click(event):
        if event.inaxes != ax:
            return

        if event.button == 1:
            current.append([event.xdata, event.ydata])

        elif event.button == 3:
            if current:
                current.pop()

        artist.set_data(
            np.array(current).T if current
            else ([], [])
        )
        fig.canvas.draw_idle()

    def on_key(event):
        nonlocal artist

        if event.key in ("enter", "return"):
            if len(current) < 3:
                print("Please select at least 3 points.")
                return

            lines.append(np.array(current, dtype=np.float64))
            print(f"Line {len(lines)}: {len(current)} points")

            current.clear()

            artist, = ax.plot(
                [], [], "o-",
                color=f"C{len(lines) % 10}",
                markersize=5
            )
            fig.canvas.draw_idle()

        elif event.key == "q":
            if len(current) >= 3:
                lines.append(np.array(current, dtype=np.float64))

            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)

    plt.show()

    return lines


lines = select_lines(image)

if not lines:
    raise RuntimeError("No lines selected.")


# ============================================================
# 3. Camera matrix and distortion model
# ============================================================

def make_camera_matrix(cx, cy):
    return np.array([
        [scale, 0, cx],
        [0, scale, cy],
        [0, 0, 1]
    ], dtype=np.float64)


def undistort_points(points, k1, cx, cy):
    K = make_camera_matrix(cx, cy)

    dist = np.array(
        [k1, 0, 0, 0, 0],
        dtype=np.float64
    )

    points = points.reshape(-1, 1, 2)

    corrected = cv2.undistortPoints(
        points,
        K,
        dist,
        P=K
    )

    return corrected.reshape(-1, 2)


# ============================================================
# 4. Line fitting and residual calculation
# ============================================================

def line_residuals(params, lines):
    k1, cx, cy = params

    residuals = []

    for points in lines:
        # Undistort clicked points
        q = undistort_points(points, k1, cx, cy)

        # Fit a line using PCA / Total Least Squares
        center = q.mean(axis=0)
        centered = q - center

        _, _, vh = np.linalg.svd(
            centered,
            full_matrices=False
        )

        normal = vh[-1]

        # Signed distances from the fitted line
        distances = centered @ normal

        residuals.extend(distances)

    return np.asarray(residuals)


# ============================================================
# 5. Optimization
# ============================================================

cx0 = (w - 1) / 2
cy0 = (h - 1) / 2

# Stage 1: optimize k1 with fixed distortion center

result1 = least_squares(
    lambda p: line_residuals(
        [p[0], cx0, cy0], lines
    ),
    x0=[0.0],
    bounds=([-2.0], [2.0]),
    loss="soft_l1",
    f_scale=1.0
)

k1_initial = result1.x[0]

print("Stage 1:")
print("k1 =", k1_initial)


# Stage 2: optimize k1, cx, cy simultaneously

result = least_squares(
    line_residuals,
    x0=[k1_initial, cx0, cy0],
    args=(lines,),
    bounds=(
        [-2.0, 0, 0],
        [2.0, w - 1, h - 1]
    ),
    x_scale=[0.1, scale, scale],
    loss="soft_l1",
    f_scale=1.0
)

k1, cx, cy = result.x

print("\nFinal parameters:")
print(f"k1 = {k1:.8f}")
print(f"cx = {cx:.2f}")
print(f"cy = {cy:.2f}")
print(f"Cost = {result.cost:.4f}")


# ============================================================
# 6. Undistort image using OpenCV
# ============================================================

K = make_camera_matrix(cx, cy)

dist = np.array(
    [k1, 0, 0, 0, 0],
    dtype=np.float64
)

corrected = cv2.undistort(
    image,
    K,
    dist,
    None,
    K
)


# ============================================================
# 7. Display results
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
axes[0].set_title("Original")

axes[1].imshow(cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB))
axes[1].set_title("Undistorted")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# 8. Save result
# ============================================================

cv2.imwrite("court_undistorted.png", corrected)
print("Saved: court_undistorted.png")
