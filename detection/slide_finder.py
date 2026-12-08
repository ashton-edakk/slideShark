# slide_finder.py
# finds the slide in a photo and flattens it.
# version 1: method a (contour) and method b (hough lines) work on canny edges of the photo.
# version 2 (improved): both methods work on a "bright region" mask instead, plus a sanity check.

import cv2
import numpy as np

FLAT_WIDTH = 960    # size of the flattened slide
FLAT_HEIGHT = 540


# =====================================================================
# version 1 (original)
# =====================================================================

def get_edges(image):
    # same steps as the lecture 9 hough code: grayscale -> canny
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)   # blur first to remove noise (lecture 2-4)
    edges = cv2.Canny(gray, 50, 150)           # low / high thresholds (lecture 5)
    return edges


# ---------------- method a: contour ----------------
# from: pyimagesearch document scanner (credited in report)

def corners_contour(image):
    edges = get_edges(image)

    # find every outline in the edge map
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # keep the 5 biggest outlines (the slide should be one of the biggest things)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    contours = contours[:5]

    for c in contours:
        # simplify the outline into a few straight sides.
        # 0.02 * perimeter = how far the simple shape is allowed to be from the real outline
        perimeter = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)

        # a slide is a rectangle, so its outline should simplify to 4 corners
        if len(approx) == 4:
            return approx.reshape(4, 2)

    return None   # no 4-sided outline found


# ---------------- method b: hough lines ----------------
# uses opencv's houghlines (same idea as the lecture 9 hough code)

def corners_hough(image):
    return hough_corners(get_edges(image), image, 30)


def hough_corners(edges, image, angle_window):
    # finds the 4 slide corners from the outermost hough lines.
    # angle_window = how many degrees away from horizontal / vertical a line may be
    height, width = image.shape[0], image.shape[1]

    # each line comes back as (rho, theta) from the normal form: rho = x*cos(theta) + y*sin(theta)
    # last number = how many edge pixels must vote for a line
    min_votes = int(0.12 * min(height, width))
    lines = cv2.HoughLines(edges, 1, np.pi / 180, min_votes)
    if lines is None:
        return None

    horizontal = []   # each item: [height at the middle of the photo, rho, theta]
    vertical = []     # each item: [x position at the middle of the photo, rho, theta]

    for line in lines:
        rho = line[0][0]
        theta = line[0][1]
        angle = theta * 180 / np.pi   # radians -> degrees

        # theta is the angle of the line's normal, so a horizontal line has theta near 90 degrees
        if 90 - angle_window < angle < 90 + angle_window:
            # plug x = middle of the photo into the line to get its height (slope/intercept from lecture 9)
            slope = -np.cos(theta) / np.sin(theta)
            intercept = rho / np.sin(theta)
            y = slope * (width / 2) + intercept
            horizontal.append([y, rho, theta])

        # a vertical line has theta near 0 or 180 degrees
        elif angle < angle_window or angle > 180 - angle_window:
            # same idea, solved for x instead: x = (rho - y*sin(theta)) / cos(theta)
            x = (rho - (height / 2) * np.sin(theta)) / np.cos(theta)
            vertical.append([x, rho, theta])

    if len(horizontal) < 2 or len(vertical) < 2:
        return None

    # sort by position, then the outermost lines are the slide's border
    horizontal.sort()
    vertical.sort()
    top = horizontal[0]
    bottom = horizontal[-1]
    left = vertical[0]
    right = vertical[-1]

    top_left = crossing_point(top, left)
    top_right = crossing_point(top, right)
    bottom_right = crossing_point(bottom, right)
    bottom_left = crossing_point(bottom, left)
    return np.array([top_left, top_right, bottom_right, bottom_left])


def crossing_point(line1, line2):
    # where two lines cross = the (x, y) that fits both normal-form equations:
    #   x*cos(theta1) + y*sin(theta1) = rho1
    #   x*cos(theta2) + y*sin(theta2) = rho2
    # 2 equations, 2 unknowns -> np.linalg.solve
    rho1, theta1 = line1[1], line1[2]
    rho2, theta2 = line2[1], line2[2]
    A = np.array([[np.cos(theta1), np.sin(theta1)],
                  [np.cos(theta2), np.sin(theta2)]])
    b = np.array([rho1, rho2])
    x, y = np.linalg.solve(A, b)
    return [x, y]


# =====================================================================
# version 2 (improved)
# fix 1: find the slide by brightness instead of edges, so text, pictures and
#        the moire pattern inside the slide no longer create edges
# fix 2: a sanity check, so a strange shape is rejected ("not found" is better than wrong)
# =====================================================================

def get_slide_mask(image):
    # the projected slide is the brightest thing in the photo.
    # use the V (value / brightness) channel of hsv instead of grayscale (lecture 10):
    # V = the strongest of r, g, b, so dark blue or purple slides still count as bright
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2]

    # bigger blur than version 1 (11x11 instead of 5x5) to wash out the moire pattern
    brightness = cv2.GaussianBlur(brightness, (11, 11), 0)

    # otsu picks the threshold automatically: bright (slide) -> 255, dark (wall) -> 0 (lecture 2-3)
    threshold, mask = cv2.threshold(brightness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def looks_like_slide(corners, image):
    # reject shapes that can't be a slide
    height, width = image.shape[0], image.shape[1]
    corners = order_corners(corners)

    # 1. every corner must be inside the photo (2% margin)
    for x, y in corners:
        if x < -0.02 * width or x > 1.02 * width or y < -0.02 * height or y > 1.02 * height:
            return False

    # 2. a slide seen from any angle is still convex (no dents, no crossing sides)
    if not cv2.isContourConvex(corners.reshape(4, 1, 2)):
        return False

    # 3. it must be at least 5% of the photo
    if cv2.contourArea(corners) < 0.05 * height * width:
        return False

    return True


# ---------------- method a, version 2 ----------------

def corners_contour_v2(image):
    mask = get_slide_mask(image)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_fill = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.05 * image.shape[0] * image.shape[1]:   # too small to be the slide
            continue

        # convex hull = the outline with all dents filled in (like a rubber band around it)
        hull = cv2.convexHull(c)
        approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(approx) != 4:
            continue

        # fill = how much of the 4-corner shape the bright region really covers.
        # a slide is close to 1. a blob of light on the wall is much less.
        fill = area / cv2.contourArea(approx)
        if fill > best_fill:
            best_fill = fill
            best = approx.reshape(4, 2)

    if best is None or best_fill < 0.7 or not looks_like_slide(best, image):
        return None
    return best


# ---------------- method b, version 2 ----------------

def corners_hough_v2(image):
    # hough lines on the edges of the bright mask, so only the slide's border votes.
    # wider angle window (45 instead of 30 degrees) for photos taken at a steep angle.
    edges = cv2.Canny(get_slide_mask(image), 50, 150)
    corners = hough_corners(edges, image, 45)
    if corners is None or not looks_like_slide(corners, image):
        return None
    return corners


# =====================================================================
# flattening (week 18)
# =====================================================================

def order_corners(corners):
    # put corners in order: top-left, top-right, bottom-right, bottom-left
    # from: pyimagesearch 4-point transform
    #   top-left has the smallest x + y, bottom-right has the largest x + y
    #   top-right has the smallest y - x, bottom-left has the largest y - x
    corners = np.array(corners, dtype=np.float32).reshape(4, 2)
    sums = corners[:, 0] + corners[:, 1]
    diffs = corners[:, 1] - corners[:, 0]

    top_left = corners[np.argmin(sums)]
    bottom_right = corners[np.argmax(sums)]
    top_right = corners[np.argmin(diffs)]
    bottom_left = corners[np.argmax(diffs)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def dlt_homography(src, dst):
    # our own homography using the dlt algorithm from the week 18 lecture
    # each point pair gives 2 rows of the matrix A
    rows = []
    for i in range(4):
        x, y = src[i]
        xp, yp = dst[i]
        rows.append([x, y, 1, 0, 0, 0, -xp * x, -xp * y, -xp])
        rows.append([0, 0, 0, x, y, 1, -yp * x, -yp * y, -yp])
    A = np.array(rows)

    # solve A h = 0 with svd: the answer is the last row of vt (smallest singular value)
    U, S, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]   # scale so the bottom-right number is 1


def flatten(image, corners):
    src = order_corners(corners)
    dst = np.array([[0, 0],
                    [FLAT_WIDTH - 1, 0],
                    [FLAT_WIDTH - 1, FLAT_HEIGHT - 1],
                    [0, FLAT_HEIGHT - 1]], dtype=np.float32)
    H = dlt_homography(src, dst)
    flat = cv2.warpPerspective(image, H, (FLAT_WIDTH, FLAT_HEIGHT))   # inverse warping (week 18)
    return flat


def draw_outline(image, corners):
    # draw the found slide border in green
    result = image.copy()
    points = order_corners(corners).astype(np.int32)
    cv2.polylines(result, [points], True, (0, 255, 0), 5)
    return result