import logging
import os
import sys

try:
    from from_root import from_root
    root_path = from_root()
except Exception:
    root_path = os.getcwd()

from src.constant.training_pipeline import ARTIFACT_DIR, LOG_DIR, LOG_FILE, PIPELINE_NAME

logs_path = os.path.join(root_path, PIPELINE_NAME, ARTIFACT_DIR, LOG_DIR)
os.makedirs(logs_path, exist_ok=True)
LOG_FILE_PATH = os.path.join(logs_path, LOG_FILE)

logging.basicConfig(
    format="[ %(asctime)s ] %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[
        logging.FileHandler(LOG_FILE_PATH),
        logging.StreamHandler(sys.stdout),
    ],
)

