# summarize.py
# reads your good/bad marks (results/detection.csv) and the photo conditions (data/labels.csv),
# then counts how often each method worked, overall and for each condition.
# copy the printed table into google sheets / excel to make the chart for the slides.

# ----- read the condition of each photo -----
condition_of = {}   # photo name -> condition, e.g. "p01.jpg" -> "angled"
labels = open("../data/labels.csv")
labels.readline()   # skip the header row
for line in labels:
    parts = line.strip().split(",")
    photo = parts[0]
    condition = parts[4]
    condition_of[photo] = condition
labels.close()

# ----- count good results for each condition -----
total = {}    # condition -> number of photos
good_a = {}   # condition -> number of photos where method a was good
good_b = {}   # condition -> number of photos where method b was good

results = open("../results/detection.csv")
results.readline()   # skip the header row
for line in results:
    parts = line.strip().split(",")
    photo = parts[0]
    a_correct = parts[2]
    b_correct = parts[4]
    condition = condition_of.get(photo, "unknown")

    # add this photo to its condition and to "all"
    for group in [condition, "all"]:
        if group not in total:
            total[group] = 0
            good_a[group] = 0
            good_b[group] = 0
        total[group] += 1
        if a_correct == "good":
            good_a[group] += 1
        if b_correct == "good":
            good_b[group] += 1
results.close()

# ----- print the table and save it -----
summary = open("../results/detection_summary.csv", "w")
summary.write("condition,photos,a_contour_success_%,b_hough_success_%\n")
print("condition, photos, A contour %, B hough %")
for group in total:
    percent_a = round(100 * good_a[group] / total[group])
    percent_b = round(100 * good_b[group] / total[group])
    print(group, total[group], percent_a, percent_b)
    summary.write(group + "," + str(total[group]) + "," + str(percent_a) + "," + str(percent_b) + "\n")
summary.close()
print("saved results/detection_summary.csv")