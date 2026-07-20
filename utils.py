import re
import os
import logging
import json
from datetime import datetime

def clean_headline(text):
    """
    Cleans a news headline by removing metadata bracket markers,
    parentheses, common sensationalist prefixes, and extra whitespace.
    """
    if not isinstance(text, str):
        return ""
    # Remove text in brackets like [VIDEO], [PHOTOS], [WATCH], [BREAKING]
    text = re.sub(r'\[.*?\]', '', text)
    # Remove text in parentheses like (IMAGES)
    text = re.sub(r'\(.*?\)', '', text)
    # Remove common prefixes like WATCH:, VIDEO:, PHOTOS:, BREAKING:
    text = re.sub(
        r'(WATCH|VIDEO|PHOTOS|BREAKING|UPDATE|ALERT|JUST IN|COURT DOCUMENT|PDF):\s*',
        '',
        text,
        flags=re.IGNORECASE
    )
    # Replace multiple spaces with a single space and strip whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


class StructuredFormatter(logging.Formatter):
    """
    Custom formatter that outputs log records as single-line JSON structures.
    """
    def format(self, record):
        log_data = {
            "timestamp": datetime.utcfromtimestamp(record.created).isoformat() + "Z",
            "level": record.levelname,
            "module": record.module,
            "message": record.getMessage()
        }
        
        # Include custom attributes if present
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            log_data.update(record.extra_data)
            
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
            
        return json.dumps(log_data)


def setup_logger(name, log_file_path):
    """
    Sets up a logger with structured JSON output writing to both console and log file.
    """
    # Ensure logs directory exists
    log_dir = os.path.dirname(log_file_path)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Avoid duplicate handlers if setup is called multiple times
    if not logger.handlers:
        # File Handler
        file_handler = logging.FileHandler(log_file_path, encoding='utf-8')
        file_handler.setFormatter(StructuredFormatter())
        logger.addHandler(file_handler)
        
        # Console Handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(StructuredFormatter())
        logger.addHandler(console_handler)
        
    return logger
