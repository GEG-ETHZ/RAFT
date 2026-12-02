# SPDX-FileCopyrightText: 2026 ETH Zurich
# SPDX-License-Identifier: Apache-2.0

"""Finite element simulator for coupled fluid flow and heat transport in geologic reservoirs."""

from importlib.metadata import version

from .api import UrsonModel

__all__ = ["UrsonModel"]
__version__ = version("urson")
