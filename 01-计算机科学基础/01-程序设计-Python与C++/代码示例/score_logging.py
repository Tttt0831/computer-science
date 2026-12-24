import logging
import sys
logging.basicConfig(level=logging.INFO,
                    format="%(levelname)s: %(message)s",
                    stream=sys.stdout)
logger = logging.getLogger(__name__)
scores = [80, -1, 100]
valid = [score for score in scores if 0 <= score <= 100]
logger.info("accepted=%d rejected=%d", len(valid), len(scores) - len(valid))
if valid:
    logger.info("average=%.1f", sum(valid) / len(valid))
