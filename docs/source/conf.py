# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from sphinx.util import logging

# -- Path setup --------------------------------------------------------------

import os
from pathlib import Path
import sys

# Always document this checkout, even if another pyBrown is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src' / 'bdsim'))

# -- Project information -----------------------------------------------------

project = 'pyBrown'
copyright = '2021, Tomasz Skóra'
author = 'Tomasz Skóra'

# The full version, including alpha/beta/rc tags
release = '0.1'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.doctest',
    'sphinx.ext.todo',
    'sphinx.ext.viewcode',
    'sphinx_rtd_theme',
    'sphinx_copybutton',
]

autodoc_member_order = 'bysource'


def _check_docstring(app, what, name, obj, options, lines):
    # With :undoc-members: a missing docstring would otherwise give a bare signature.
    if name.startswith('pyBrown.') and what in ('module', 'class', 'function', 'method'):
        if not any(line.strip() for line in lines):
            logging.getLogger(__name__).warning('Missing API docstring for %s', name)


def setup(app):
    app.connect('autodoc-process-docstring', _check_docstring)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}


todo_include_todos = True

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
# html_theme = 'alabaster'
html_theme = "sphinx_rtd_theme"
html_last_updated_fmt = "%Y-%m-%d"
if os.environ.get("GITHUB_SHA"):
    # Distinguish multiple releases of the manual built on the same day.
    html_last_updated_fmt += f" (commit {os.environ['GITHUB_SHA'][:8]})"

pygments_style = 'sphinx'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# -- Options for LatexPDF output ----------------------------------------------

latex_engine = 'xelatex'
# The API index uses ASCII identifiers, so the standard makeindex suffices.
latex_use_xindy = False

latex_elements = {
    'papersize': 'a4paper',
    'classoptions': ',openany,oneside',
    # Use system fonts when the TeX distribution lacks GNU FreeFont.
    'fontpkg': r'''
\IfFontExistsTF{DejaVu Serif}{\setmainfont{DejaVu Serif}[Scale=0.93]}{}
\IfFontExistsTF{DejaVu Sans}{\setsansfont{DejaVu Sans}[Scale=0.91]}{}
\IfFontExistsTF{DejaVu Sans Mono}{\setmonofont{DejaVu Sans Mono}[Scale=0.83]}{}
''',
}

# The name of an image file (relative to this directory) to place at the top of
# the title page.
# latex_logo = './_static/banner-large.png'

# For "manual" documents, if this is true, then toplevel headings are parts,
# not chapters.
latex_use_parts = True

# If false, no module index is generated.
latex_domain_indices = True

