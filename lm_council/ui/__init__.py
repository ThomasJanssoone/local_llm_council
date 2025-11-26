"""
User interface module for the Language Model Council.

Provides a Gradio-based web interface for interacting with the council,
managing documents, and viewing results.
"""

from .gradio_app import create_app, launch_gradio

__all__ = ["create_app", "launch_gradio"]

