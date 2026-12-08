# summarize.py
# reads your good/bad marks (results/detection.csv) and counts how often each detector worked,
# overall and for each condition.
# the condition comes from the photo name: "CS415L7Slide30_20deg.png" -> "20deg"
# copy the printed table into google sheets / excel to make the chart for the slides.

METHODS = ["a", "b", "a2", "b2"]

total = {}   # condition -> number of photos
good = {}    # condition -> {method: number of good results}

results = open("../results/detection.csv")
results.readline()   # skip the header row
for line in results:
    parts = line.strip().split(",")
    photo = parts[0]
    condition = photo.split(".")[0].split("_")[-1].lower()   # part after the last "_"

    # the good/bad column of each method: a = 2, b = 4, a2 = 6, b2 = 8
    marks = [parts[2], parts[4], parts[6], parts[8]]

    # add this photo to its condition and to "all"
    for group in [condition, "all"]:
        if group not in total:
            total[group] = 0
            good[group] = {"a": 0, "b": 0, "a2": 0, "b2": 0}
        total[group] += 1
        for i in range(4):
            if marks[i] == "good":
                good[group][METHODS[i]] += 1
results.close()

# ----- print the table and save it -----
summary = open("../results/detection_summary.csv", "w")
summary.write("condition,photos,a_%,b_%,a2_%,b2_%\n")
print("condition, photos, A %, B %, A2 %, B2 %")
for group in total:
    row = group + "," + str(total[group])
    for m in METHODS:
        row = row + "," + str(round(100 * good[group][m] / total[group]))
    print(row)
    summary.write(row + "\n")
summary.close()
print("saved results/detection_summary.csv")