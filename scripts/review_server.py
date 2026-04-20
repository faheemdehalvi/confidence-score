"""
Review server launcher
Starts FastAPI backend + prints instructions for starting frontend
"""
import subprocess
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    backend_dir = Path(__file__).parent.parent / "backend"
    
    logger.info("=" * 70)
    logger.info("🍎 STARTING REVIEW SERVER")
    logger.info("=" * 70)
    
    logger.info("\n📝 Backend starting at http://localhost:8000")
    logger.info("📖 API docs: http://localhost:8000/docs")
    
    logger.info("\n" + "=" * 70)
    logger.info("⚠️  IN A NEW TERMINAL, RUN:")
    logger.info("=" * 70)
    logger.info("\ncd frontend")
    logger.info("npm install")
    logger.info("npm start")
    
    logger.info("\n" + "=" * 70)
    logger.info("Then open: http://localhost:3000 in your browser")
    logger.info("=" * 70)
    
    # Start backend
    try:
        subprocess.run(
            [sys.executable, "-m", "uvicorn", "main:app", "--reload", "--port", "8000"],
            cwd=backend_dir
        )
    except KeyboardInterrupt:
        logger.info("\n✓ Server stopped")


if __name__ == "__main__":
    main()
