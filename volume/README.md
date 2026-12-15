# Building the combined paper

The first five pages present the argument. Page 6 links to the supporting studies and the theory chapters. The inputs are the ten individual PDFs in [papers](../papers/) and the [theory manuscript](../quantum_search_query_memory/main.pdf). The build uses those PDF files as distributed.

From the repository root, run the following with Python 3.12.

```sh
cd volume
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python article.py
.venv/bin/python assemble.py
.venv/bin/python verify.py
```

The typesetter uses the regular, italic, bold and bold italic TrueType files for Georgia and Arial. It looks in the macOS supplemental font directory by default. On other systems set `PQSB_FONT_DIR` to a directory containing the same files with the names listed in `article.py`.

- `contents.py` maps a study and its printed page number to a page in the volume.
- `article.py` contains the main text, table, diagram and reading guide.
- `assemble.py` writes `joint.pdf`. It preserves local numbering, adds a return link to page 6 and moves the page number on page 19 of P2 clear of the part title.
- `verify.py` checks internal link destinations, bookmark ranges, extracted text and the rendered body of each supporting page. It excludes the new navigation strip and the original page number position on P2 page 19 from the image comparison.

The scripts leave the [distributed PDF](../papers/PQSB-and-Quantum-Search.pdf) in place. The links on page 6 and the source checks refer to the pagination of this edition.
