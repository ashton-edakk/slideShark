# run_detection.py
# runs all 4 detectors on every photo in data/test_photos:
#   a = contour (version 1), b = hough (version 1), a2 = contour (version 2), b2 = hough (version 2)
# saves a 4-panel picture for each photo and a table (results/detection.csv).
# afterwards: look at the pictures and type good or bad into the table.
# (run convert_heic.py first: opencv can't read .HEIC files, so they are skipped)

import os
import cv2
from slide_finder import corners_contour, corners_hough, corners_contour_v2, corners_hough_v2
from slide_finder import flatten, draw_outline

PHOTO_FOLDER = "../data/test_photos"
OUTPUT_FOLDER = "../results/detection"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)   # make the folder if it isn't there yet

METHODS = [["a", corners_contour], ["b", corners_hough],
           ["a2", corners_contour_v2], ["b2", corners_hough_v2]]

table = open("../results/detection.csv", "w")
table.write("photo,a_found,a_correct,b_found,b_correct,a2_found,a2_correct,b2_found,b2_correct\n")

for name in sorted(os.listdir(PHOTO_FOLDER)):
    image = cv2.imread(PHOTO_FOLDER + "/" + name)
    if image is None:   # skip files that aren't pictures (like .HEIC)
        continue

    # phone photos are huge, so shrink every photo to 1200 pixels wide
    scale = 1200 / image.shape[1]
    image = cv2.resize(image, None, fx=scale, fy=scale)
    short_name = name.split(".")[0]   # "CS415L7Slide30_20deg.png" -> "CS415L7Slide30_20deg"

    pictures = []
    row = name
    for method in METHODS:
        label = method[0]
        find = method[1]
        corners = find(image)
        if corners is None:
            row = row + ",no,"
            picture = image.copy()
        else:
            row = row + ",yes,"
            picture = draw_outline(image, corners)
            cv2.imwrite(OUTPUT_FOLDER + "/" + short_name + "_" + label + "_flat.jpg", flatten(image, corners))
        cv2.putText(picture, label.upper(), (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 6)
        pictures.append(picture)

    # put all 4 side by side in one picture
    side_by_side = cv2.hconcat(pictures)
    cv2.imwrite(OUTPUT_FOLDER + "/" + short_name + "_compare.jpg", side_by_side)

    # the "correct" columns stay empty: you fill them in after looking at the pictures
    table.write(row + "\n")
    print(row)

table.close()
print("done. look at results/detection and fill in results/detection.csv")