# run_detection.py
# runs method a and method b on every photo in data/photos.
# saves a side-by-side picture for each photo and a table (results/detection.csv).
# afterwards: look at the pictures and type good or bad into the table.

import os
import cv2
from slide_finder import corners_contour, corners_hough, flatten, draw_outline

PHOTO_FOLDER = "../data/photos"
OUTPUT_FOLDER = "../results/detection"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)   # make the folder if it isn't there yet

table = open("../results/detection.csv", "w")
table.write("photo,a_found,a_correct,b_found,b_correct\n")

for name in sorted(os.listdir(PHOTO_FOLDER)):
    image = cv2.imread(PHOTO_FOLDER + "/" + name)
    if image is None:   # skip files that aren't pictures
        continue

    # phone photos are huge, so shrink every photo to 1200 pixels wide
    scale = 1200 / image.shape[1]
    image = cv2.resize(image, None, fx=scale, fy=scale)
    short_name = name.split(".")[0]   # "p01.jpg" -> "p01"

    # ----- method a -----
    corners_a = corners_contour(image)
    if corners_a is None:
        found_a = "no"
        picture_a = image.copy()
    else:
        found_a = "yes"
        picture_a = draw_outline(image, corners_a)
        cv2.imwrite(OUTPUT_FOLDER + "/" + short_name + "_a_flat.jpg", flatten(image, corners_a))
    cv2.putText(picture_a, "A contour", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)

    # ----- method b -----
    corners_b = corners_hough(image)
    if corners_b is None:
        found_b = "no"
        picture_b = image.copy()
    else:
        found_b = "yes"
        picture_b = draw_outline(image, corners_b)
        cv2.imwrite(OUTPUT_FOLDER + "/" + short_name + "_b_flat.jpg", flatten(image, corners_b))
    cv2.putText(picture_b, "B hough", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)

    # put a and b side by side in one picture
    side_by_side = cv2.hconcat([picture_a, picture_b])
    cv2.imwrite(OUTPUT_FOLDER + "/" + short_name + "_compare.jpg", side_by_side)

    # the "correct" columns stay empty: you fill them in after looking at the pictures
    table.write(name + "," + found_a + ",," + found_b + ",\n")
    print(name, "A:", found_a, "B:", found_b)

table.close()
print("done. look at results/detection and fill in results/detection.csv")