# slide_finder.py
# finds the slide in a photo and flattens it.
# method a (contour) and method b (hough lines) both return the slide's 4 corners.

import cv2
import numpy as np

FLAT_WIDTH = 960    # size of the flattened slide
FLAT_HEIGHT = 540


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
    height, width = image.shape[0], image.shape[1]
    edges = get_edges(image)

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
        if 60 < angle < 120:
            # plug x = middle of the photo into the line to get its height (slope/intercept from lecture 9)
            slope = -np.cos(theta) / np.sin(theta)
            intercept = rho / np.sin(theta)
            y = slope * (width / 2) + intercept
            horizontal.append([y, rho, theta])

        # a vertical line has theta near 0 or 180 degrees
        elif angle < 30 or angle > 150:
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


# ---------------- flattening ----------------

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