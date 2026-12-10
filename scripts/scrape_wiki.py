from wiki_dump_extractor import WikiDumpExtractor
import json, os

# First download a dump fragment, or point directly to a pre-downloaded file
# Use requests to grab a multistream block, or use the library to handle the local file
extractor = WikiDumpExtractor(file_path="path/to/dump.xml.bz2")

os.makedirs("data", exist_ok=True)
with open("data/wiki_sample.jsonl", "w") as f:
    for i, page in enumerate(extractor.iter_pages(limit=50000)):  # control quantity
        if len(page.text) < 200:
            continue
        f.write(json.dumps({"title": page.title, "text": page.text}) + "\n")
        if i % 1000 == 0:
            print(f"processed {i}")
