import base64
from pathlib import Path
import fitz
from PIL import Image
import io
import shutil

from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Image as UnstructuredImage

from src.config.config import config
from src.prompts.prompts_loader import prompt_loader
from src.logging_utils.logger import logger
from src.client.client_setup import get_client


class ImageExtractor:
    """Extract images from PDFs with context."""

    def __init__(self, llm_client=None) -> None:
        """
        Initialize ImageExtractor with LLM client.
        Args:
            llm_client: LLM client with vision capabilities
        """
        self.client = llm_client or get_client()

    def extract_images_from_pdf(
        self,
        pdf_path: str = config.loader.get("document_path"),
        min_width: int = config.image_description.get("min_width", 200),
        min_height: int = config.image_description.get("min_height", 200),
    ) -> list[dict]:
        """
        Extract all images from PDF with surrounding context using Unstructured.

        Args:
            pdf_path (str): Path to PDF file
            min_width (int): Minimum image width to extract
            min_height (int): Minimum image height to extract

        Returns:
            List of image dictionaries with data, context, and metadata
        """
        try:
            logger.info("Starting image extraction using Unstructured...")
            images = self._extract_images_unstructured(pdf_path, min_width, min_height)

            if images:
                logger.info(
                    f"Successfully extracted {len(images)} images using Unstructured"
                )
                return images
            else:
                logger.warning("No images extracted with Unstructured")
                return []
        except Exception as e:
            logger.error(f"Unstructured extraction failed: {e}")

    def _extract_images_unstructured(
        self,
        pdf_path: str = config.loader.get("document_path"),
        min_width: int = config.image_description.get("min_width", 200),
        min_height: int = config.image_description.get("min_height", 200),
    ) -> list[dict]:
        """
        Extract images using Unstructured library.

        Args:
            pdf_path (str): Path to PDF file
            min_width (int): Minimum image width
            min_height (int): Minimum image height

        Returns:
            List of image dictionaries
        """

        images = []

        # Create output directory for images
        output_dir = Path("./temp_images")
        output_dir.mkdir(exist_ok=True)

        try:
            # Partition PDF with image extraction
            elements = partition_pdf(
                filename=pdf_path,
                extract_images_in_pdf=True,
                extract_image_block_types=["Image"],
                extract_image_block_output_dir=str(output_dir),
                strategy="hi_res",  # High resolution for better image quality
            )

            # Load PDF for context extraction
            pdf_document = fitz.open(pdf_path)

            img_idx_per_page = {}

            for element in elements:
                if isinstance(element, UnstructuredImage):
                    try:
                        # Get metadata
                        metadata = element.metadata
                        page_num = (
                            metadata.page_number - 1 if metadata.page_number else 0
                        )

                        # Get image file path from metadata
                        image_path = (
                            metadata.image_path
                            if hasattr(metadata, "image_path")
                            else None
                        )

                        if not image_path or not Path(image_path).exists():
                            logger.warning(
                                f"Image file not found for element on page {page_num}"
                            )
                            continue

                        # Load image
                        with open(image_path, "rb") as f:
                            image_bytes = f.read()

                        # Check image dimensions
                        pil_image = Image.open(io.BytesIO(image_bytes))
                        width, height = pil_image.size

                        # Filter small images
                        if width < min_width or height < min_height:
                            continue

                        # Track image index per page
                        if page_num not in img_idx_per_page:
                            img_idx_per_page[page_num] = 0
                        img_idx = img_idx_per_page[page_num]
                        img_idx_per_page[page_num] += 1

                        # Generate image ID
                        image_id = f"image_{page_num}_{img_idx}"

                        # Convert to base64
                        image_b64 = base64.b64encode(image_bytes).decode("utf-8")

                        # Detect image format
                        image_ext = (
                            pil_image.format.lower() if pil_image.format else "png"
                        )

                        # Extract context from page
                        page = pdf_document[page_num]
                        page_text = page.get_text()
                        context = self._extract_image_context(page_text)

                        # Generate description
                        description = self._generate_image_description(
                            image_bytes, image_ext, context
                        )

                        # Store image info
                        image_info = {
                            "id": image_id,
                            "page": page_num,
                            "image_index": img_idx,
                            "description": description,
                            "context": context,
                            "width": width,
                            "height": height,
                            "format": image_ext,
                            "image_base64": image_b64,
                            "size_bytes": len(image_bytes),
                        }

                        images.append(image_info)
                        logger.info(
                            f"Extracted image {image_id} from page {page_num} ({width}x{height})"
                        )

                    except Exception as e:
                        logger.warning(f"Failed to process image element: {e}")
                        continue

            pdf_document.close()

            # Clean up temp images
            if output_dir.exists():
                shutil.rmtree(output_dir)

            return images

        except Exception as e:
            logger.error(f"Error in Unstructured image extraction: {e}")
            # Clean up temp directory
            if output_dir.exists():
                shutil.rmtree(output_dir)
            return []

    def _extract_image_context(
        self,
        page_text: str,
        context_chars: int = config.image_description.get("context_chars", 300),
    ) -> str:
        """
        Extract text context from the page.
        Args:
            page_text (str): Full text of the page
            context_chars (int): Number of characters to include as context
        Returns:
            str: Extracted context string
        """
        if not page_text:
            return "No context available"

        # Get first portion of page text as context
        context = page_text[:context_chars].strip()
        return f"Context: {context}"

    def _generate_image_description(
        self, image_bytes: bytes, image_ext: str, context: str
    ) -> str:
        """
        Generate natural language description of image using LLM with vision.
        Args:
            image_bytes (bytes): Image data in bytes
            image_ext (str): Image file extension/type
            context (str): Surrounding text context
        Returns:
            str: Generated image description
        """
        try:
            # Convert image bytes to base64
            image_b64 = base64.b64encode(image_bytes).decode("utf-8")

            prompt = prompt_loader.get_image_description_prompt(context=context)

            # Use vision model (Gemini supports vision)
            response = self.client.models.generate_content(
                model=config.rag_model.get("vision_model", "gemini-2.5-flash"),
                contents=[
                    {
                        "role": "user",
                        "parts": [
                            {"text": prompt},
                            {
                                "inline_data": {
                                    "mime_type": f"image/{image_ext}",
                                    "data": image_b64,
                                }
                            },
                        ],
                    }
                ],
            )

            description = response.text.strip()
            return description

        except Exception as e:
            logger.warning(f"Failed to generate image description: {e}")
            # Fallback description
            return f"Image ({image_ext}) from financial document"
