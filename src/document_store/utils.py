import base64
from pathlib import Path

from langchain_classic.retrievers.multi_vector import MultiVectorRetriever

from src.logging_utils.logger import logger
from src.config.config import config


def export_all_images_from_redis(
    retriever: MultiVectorRetriever,
    output_dir: str = config.document_store.get(
        "images_directory", "./extracted_images"
    ),
) -> list:
    """
    Export ALL images from Redis to files.

    Args:
        retriever (MultiVectorRetriever): MultiVectorRetriever with access to Redis
        output_dir (str): Directory to save images

    Returns:
        list: Paths to exported images
    """

    try:
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Get all keys from docstore
        all_keys = list(retriever.docstore.yield_keys())

        logger.info(f"Scanning {len(all_keys)} documents in Redis...")

        exported_paths = []

        for key in all_keys:
            try:
                doc = retriever.docstore.mget([key])[0]

                if not doc or doc.metadata.get("type") != "image":
                    continue

                image_id = doc.metadata.get("image_id", "unknown")
                image_format = doc.metadata.get("format", "png")
                page = doc.metadata.get("page", 0)

                # Create filename
                filename = f"{image_id}_page{page}.{image_format}"
                output_path = Path(output_dir) / filename

                # Get base64 data
                image_b64 = doc.metadata.get("image_base64")

                if not image_b64:
                    logger.warning(f"No base64 data for {image_id}")
                    continue

                # Decode and save
                image_bytes = base64.b64decode(image_b64)

                with open(output_path, "wb") as f:
                    f.write(image_bytes)

                logger.info(f"Exported: {filename}")
                exported_paths.append(str(output_path))

            except Exception as e:
                logger.error(f"Failed to export image: {e}")
                continue

        logger.info(f"Exported {len(exported_paths)} images to {output_dir}")
        return exported_paths

    except Exception as e:
        logger.error(f"Error exporting all images: {e}")
        return []
