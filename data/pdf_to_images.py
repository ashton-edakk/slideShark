# pdf_to_images.py
# turns every lecture pdf in data/slides_pdf into one image per slide, saved in data/slides_img.
# example: CS415-L7.pdf, page 12 -> CS415-L7_slide12.png
# uses the pymupdf library (install: python3 -m pip install pymupdf)

import os
import pymupdf

PDF_FOLDER = "slides_pdf"
IMAGE_FOLDER = "slides_img"

# limit how many slides to use from a lecture (only the first N slides).
# lectures not listed here use all of their slides.
SLIDE_LIMIT = {
    "CS421-L1": 60,
}

os.makedirs(IMAGE_FOLDER, exist_ok=True)   # make the folder if it isn't there yet

for name in sorted(os.listdir(PDF_FOLDER)):
    if not name.endswith(".pdf"):   # skip anything that isn't a pdf
        continue

    pdf = pymupdf.open(PDF_FOLDER + "/" + name)
    lecture_name = name.replace(".pdf", "")   # "CS415-L7.pdf" -> "CS415-L7"

    # use the limit if this lecture has one, otherwise use every slide
    if lecture_name in SLIDE_LIMIT:
        number_of_slides = min(SLIDE_LIMIT[lecture_name], len(pdf))
    else:
        number_of_slides = len(pdf)

    for page_number in range(number_of_slides):
        page = pdf[page_number]
        # "render" the page into pixels, like a perfect screenshot of the slide.
        # dpi = how sharp the image is (100 is plenty for matching)
        picture = page.get_pixmap(dpi=100)
        slide_number = page_number + 1   # pages start at 0, slides start at 1
        picture.save(IMAGE_FOLDER + "/" + lecture_name + "_slide" + str(slide_number) + ".png")

    print(name, "->", number_of_slides, "slides")
    pdf.close()

print("done. slide images are in data/slides_img")