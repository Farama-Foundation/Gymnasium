# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute.

# -- Project information -----------------------------------------------------
import os
import sys
import time

import sphinx_gallery.gen_rst
import sphinx_gallery.sorting
from celshast.gen_tutorials import generate_tutorials
from docutils import nodes

# Path setup for building from source tree
sys.path.insert(0, os.path.abspath("."))  # For building from root
sys.path.insert(0, os.path.abspath(".."))  # For building from docs dir

import gymnasium

project = "Gymnasium"
copyright = f"{time.localtime().tm_year} Farama Foundation"
author = "Farama Foundation"

# The full version, including alpha/beta/rc tags
release = gymnasium.__version__


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.githubpages",
    "sphinx.ext.viewcode",
    "sphinx.ext.coverage",
    "myst_parser",
    "celshast.gen_tutorials",
    "sphinx_gallery.gen_gallery",
    "sphinx_github_changelog",
    "sphinx_copybutton",
    "sphinx_sitemap",
]

# Strip Python prompts, copying only input lines in console examples.
# Blocks without prompts are copied in full, including indentation and blank lines.
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["README.md", "tutorials/README.rst", "tutorials/*/README.rst"]

# Napoleon settings
napoleon_use_ivar = True
napoleon_use_admonition_for_references = True
# See https://github.com/sphinx-doc/sphinx/issues/9119
napoleon_custom_sections = [("Returns", "params_style")]

# Autodoc
autoclass_content = "both"
autodoc_preserve_defaults = True


# This function removes the content before the parameters in the __init__ function.
# This content is often not useful for the website documentation as it replicates
# the class docstring.
def remove_lines_before_parameters(app, what, name, obj, options, lines):
    if what == "class":
        # ":param" represents args values
        first_idx_to_keep = next(
            (i for i, line in enumerate(lines) if line.startswith(":param")), 0
        )
        lines[:] = lines[first_idx_to_keep:]


def add_agent_links(app, pagename, templatename, context, doctree):
    """Fix the canonical URL and advertise each page's markdown version.

    Sphinx builds ``pageurl`` (used for ``rel="canonical"`` and ``og:url``) as
    ``pagename + ".html"`` even with the ``dirhtml`` builder, which produces a URL
    that 404s (``api/env.html`` rather than ``api/env/``). The canonical URL always
    uses the root (latest release) site, so versioned copies point to the latest docs.
    """
    if app.builder.name != "dirhtml":
        return

    context["pageurl"] = (
        f"{app.config.html_baseurl.rstrip('/')}/{app.builder.get_target_uri(pagename)}"
    )

    # The markdown builder writes ``<pagename>.md``, see the docs workflows
    if pagename in app.env.found_docs:
        md_href = context["pathto"](f"{pagename}.md", 1)
        context["metatags"] = (
            context.get("metatags", "")
            + f'\n<link rel="alternate" type="text/markdown" href="{md_href}" />'
        )


def fix_bare_code_blocks(app, doctree, docname):
    """Drop the lone "code" class from literal blocks in the Markdown build.

    sphinx_github_changelog >= 2 renders GitHub release notes with MyST, so a
    fenced block without a language becomes a literal block whose classes are
    just ``["code"]``, which crashes sphinx-markdown-builder (IndexError).
    """
    if app.builder.name != "markdown":
        return
    for node in doctree.findall(nodes.literal_block):
        if node["classes"] == ["code"]:
            node["classes"] = []


def setup(app):
    app.connect("autodoc-process-docstring", remove_lines_before_parameters)
    app.connect("doctree-resolved", fix_bare_code_blocks)
    app.connect("html-page-context", add_agent_links)


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "celshast"
html_title = "Gymnasium Documentation"
html_baseurl = "https://gymnasium.farama.org"
html_copy_source = False
html_favicon = "_static/img/favicon.svg"
html_theme_options = {
    "light_logo": "img/gymnasium_black.svg",
    "dark_logo": "img/gymnasium_white.svg",
    "gtag": "G-6H9C8TWXZ8",
    "description": "A standard API for reinforcement learning and a diverse set of reference environments (formerly Gym)",
    "image": "img/gymnasium-github.png",
    "versioning": True,
    "source_repository": "https://github.com/Farama-Foundation/Gymnasium/",
    "source_branch": "main",
    "source_directory": "docs/",
}

html_static_path = ["_static"]
# Files copied verbatim to the build root (robots.txt, llms.txt)
html_extra_path = ["_extra"]

# Sitemap (sphinx-sitemap), always listing the root (latest release) URLs.
# `site_url` needs the trailing slash as sphinx-sitemap concatenates it with the page link.
site_url = f"{html_baseurl}/"
sitemap_url_scheme = "{link}"
sitemap_excludes = [
    "404/",
    "search/",
    "genindex/",
    "py-modindex/",
    "_modules/*",
]

# Markdown version of each page (sphinx-markdown-builder, `-b markdown`), for LLMs and agents
# Links between pages are relative, so they stay within the same docs version
markdown_uri_doc_suffix = ".md"

html_css_files = ["css/copybutton.css"]

# -- Generate Tutorials -------------------------------------------------

sphinx_gallery.gen_rst.EXAMPLE_HEADER = """
.. DO NOT EDIT.
.. THIS FILE WAS AUTOMATICALLY GENERATED BY SPHINX-GALLERY.
.. TO MAKE CHANGES, EDIT THE SOURCE PYTHON FILE:
.. "{0}"
.. LINE NUMBERS ARE GIVEN BELOW.

.. rst-class:: sphx-glr-example-title

.. note::
    This tutorial is compatible with Gymnasium version |release|.

.. _sphx_glr_{1}:

"""

tutorial_sorting = {
    "tutorials/gymnasium_basics": [
        "environment_creation",
        "implementing_custom_wrappers",
        "handling_time_limits",
        "vector_environments",
        "load_quadruped_model",
        "*",
    ],
    "tutorials/training_agents": [
        "blackjack_q_learning",
        "frozenlake_q_learning",
        "action_masking_taxi",
        "mujoco_reinforce",
        "vector_a2c",
        "*",
    ],
}

sphinx_gallery_conf = {
    "ignore_pattern": r"__init__\.py",
    "examples_dirs": "./tutorials",
    "gallery_dirs": "./tutorials",
    "copyfile_regex": r"./tutorials/.*\.md",
    "show_signature": False,
    "show_memory": False,
    "min_reported_time": float("inf"),
    # "filename_pattern": f"{re.escape(os.sep)}run_",
    "default_thumb_file": os.path.join(
        os.path.dirname(__file__), "_static/img/gymnasium-github.png"
    ),
    # order the tutorial presentation order
    "within_subsection_order": sphinx_gallery.sorting.FileNameSortKey,
    "subsection_order": lambda folder: tutorial_sorting[folder],
}

# All tutorials in the tutorials directory will be generated automatically
# by sphinx-gallery.
# However, we also want to generate some tutorials without the gallery
# and to a more specific location so we use this custom function.
generate_tutorials("introduction/*.py", "./introduction")

# -- Generate Changelog -------------------------------------------------

sphinx_github_changelog_token = os.environ.get("SPHINX_GITHUB_CHANGELOG_TOKEN")


# -- Link check (`python docs/_scripts/linkcheck.py`) ---------------------------

linkcheck_timeout = 30
linkcheck_retries = 2
# GitHub renders line and heading anchors with JavaScript, so they can't be checked
linkcheck_anchors_ignore_for_url = [r"https://github\.com/"]
