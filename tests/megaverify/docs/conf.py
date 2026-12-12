# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Sphinx configuration: ``sphinx-build -W -n docs docs/_build`` (docs/development/build-docs.md)."""

project = "MegaVerify examples"
author = "MLC"
copyright = "2026, MLC"

extensions = ["myst_parser"]
source_suffix = {".md": "markdown"}
myst_enable_extensions = ["colon_fence"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "development", "gen_results.py", "conf.py", "README.md"]

html_theme = "furo"
html_title = "MegaVerify examples"
html_static_path = ["_static"]
html_theme_options = {
    "source_repository": "https://github.com/mlc-ai/TIRx-kernels",
    "source_branch": "main",
    "source_directory": "tests/megaverify/docs/",
}
