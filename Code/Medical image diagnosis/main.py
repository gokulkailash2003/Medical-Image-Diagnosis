import os
import sys
from pathlib import Path

# Add the backend directory to the path
backend_dir = Path(__file__).parent / "backend"
sys.path.append(str(backend_dir))
os.chdir(str(backend_dir))

# Import the Flask app from backend/app.py
from app import app

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)