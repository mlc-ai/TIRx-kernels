# MegaVerify examples documentation

The documentation is built with [Sphinx](https://www.sphinx-doc.org/).

## Dependencies

Install Sphinx, the theme and the figure library:

```bash
python -m pip install furo matplotlib myst-parser sphinx
```

## Build the documentation

```bash
sphinx-build -b html docs docs/_build/html
```

## View the documentation

Start a local web server:

```bash
python -m http.server 8000 -d docs/_build/html
```

Then open <http://localhost:8000> in a browser. To use another port, replace `8000`.
