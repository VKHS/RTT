# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""GOOD-Arxiv time/concept profile."""
from .good_arxiv import load as _load


def load(root, options=None, download=False):
    return _load(root, options, download, domain="time")
