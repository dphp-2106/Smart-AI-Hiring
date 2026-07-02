"""
One-time setup script to download and cache the sentence-transformer model.
This is required before running the pipeline because the pipeline operates
under a strict no-network-calls constraint.
"""
import os
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

def main():
    model_name = "all-MiniLM-L6-v2"
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    save_dir = os.path.join(base_dir, "models", model_name)
    
    if os.path.exists(save_dir) and os.listdir(save_dir):
        logger.info(f"Model {model_name} already exists at {save_dir}. Skipping download.")
        return

    logger.info(f"Downloading model {model_name} to {save_dir}...")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.error("sentence-transformers is not installed. Please install it first.")
        sys.exit(1)

    # Download from huggingface and save locally
    model = SentenceTransformer(model_name)
    os.makedirs(save_dir, exist_ok=True)
    model.save(save_dir)
    logger.info("Model downloaded and saved successfully.")
    logger.info(f"Pipeline can now be run entirely offline from local cache.")

if __name__ == "__main__":
    main()
