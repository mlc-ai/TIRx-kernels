# Build the docs

The documentation is Sphinx with the Furo theme; pages are Markdown read through MyST.

```bash
python -m pip install furo matplotlib myst-parser sphinx
sphinx-build -W -n docs docs/_build/html
```

`-W -n` turns every warning, a broken cross-reference included, into an error.

The pages under `docs/results/` and the figures under `docs/_static/` are generated from the examples' declared
defects, their `report.csv` and the latest faults evidence:

```bash
python docs/gen_results.py --evidence .scratch/example-results
```

Run it after `python -m mvtools.example faults all` and `report all`, and commit the regenerated pages.
