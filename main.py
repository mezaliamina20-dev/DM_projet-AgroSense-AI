"""
DM_projet — Main Entry Point
Runs the Streamlit frontend directly without requiring any separate backend server.

Usage:
    python main.py
    # or
    streamlit run app.py
"""

import sys
import subprocess

def main():
    print("🌱 Launching DM_projet frontend...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])

if __name__ == "__main__":
    main()
