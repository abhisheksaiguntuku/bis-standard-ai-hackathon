from pypdf import PdfReader

reader = PdfReader("data/dataset.pdf")
text = ""
for i, page in enumerate(reader.pages):
    if i > 15: # just sample first 15 pages
        break
    text += page.extract_text() + "\n"

with open("scratch.txt", "w", encoding="utf-8") as f:
    f.write(text)
