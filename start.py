"""
CreditSage Agent — Alternate Entry Point
==========================================
Run this file to launch the Streamlit application:
    python start.py

This is an alternate entry point as specified by the exam guidelines.
"""

import subprocess
import sys
import os

if __name__ == "__main__":
    app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", app_path, "--server.headless", "true"])
