import os
import io
import time
from typing import Any

import torch
import matplotlib.pyplot as plt
from pdf2image import convert_from_path
from qdrant_client import QdrantClient
from qdrant_client.http import models
from tqdm import tqdm
from colpali_engine.models import ColPali, ColPaliProcessor
from google import genai
from google.genai import types

from src.config.config import config
from src.logging_utils.logger import logger
from src.prompts.prompts_loader import prompt_loader

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class ColPaliRAGSystem:
    """Main class for ColPali-based RAG system."""

    def __init__(
        self,
        model_name: str = None,
        collection_name: str = None,
        compression: bool = True,
    ) -> None:
        """
        Initialize ColPali RAG System with configuration.
        Args:
            model_name (str): Name of the model to use.
            collection_name (str): Name of the collection to use.
            compression (bool): Whether to use compressed embeddings.
        """
        self.model_name = model_name or config.colpali.get("model_name")
        self.collection_name = collection_name or config.colpali.get("collection_name")
        self.vector_size = config.colpali.get("vector_size")
        self.batch_size = config.colpali.get("batch_size")
        self.pdf_dir = config.colpali.get("pdf_directory")
        self.vision_model = config.colpali.get("vision_model")
        self.qdrant_url = config.colpali.get("qdrant_url")
        self.compression = compression

        self.device = self._get_device()
        self.model = None
        self.processor = None
        self.qdrant_client = None
        self.dataset = None

    def _get_device(self) -> str:
        """
        Determine the best available device.
        Returns:
            str: Device string ("cuda", "mps", or "cpu")
        """
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def initialize_models(self) -> None:
        """
        Initialize ColPali model and processor.
        """
        logger.info(f"Loading models on {self.device}...")
        self.model = ColPali.from_pretrained(
            pretrained_model_name_or_path=self.model_name,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
        )
        self.processor = ColPaliProcessor.from_pretrained(
            pretrained_model_name_or_path=self.model_name,
        )
        logger.info("Models loaded successfully!")

    def collection_exists(self) -> bool:
        """
        Check if the collection exists in Qdrant.
        Returns:
            bool: True if collection exists, False otherwise
        """
        try:
            collections = self.qdrant_client.get_collections()
            return any(c.name == self.collection_name for c in collections.collections)
        except Exception as e:
            logger.error(f"Error checking collection existence: {e}")
            return False

    def initialize_vector_db(
        self, url: str = None, force_recreate: bool = False
    ) -> bool:
        """
        Initialize Qdrant vector database.

        Args:
            url (str): Qdrant server URL (None uses config value or in-memory)
            force_recreate (bool): If True, delete and recreate collection even if it exists
        Returns:
            bool: True if collection already existed, False if created new
        """
        logger.info("Initializing Qdrant...")

        # Use provided URL or fall back to config
        qdrant_url = url or self.qdrant_url

        if qdrant_url:
            self.qdrant_client = QdrantClient(url=qdrant_url)
        else:
            self.qdrant_client = QdrantClient(":memory:")

        collection_exists = self.collection_exists()

        if collection_exists and not force_recreate:
            logger.info(
                f"Collection '{self.collection_name}' already exists. Reusing existing collection."
            )
            collection_info = self.qdrant_client.get_collection(self.collection_name)
            logger.info(f"Collection has {collection_info.points_count} points")
            return True

        if collection_exists and force_recreate:
            logger.info(f"Deleting existing collection '{self.collection_name}'...")
            self.qdrant_client.delete_collection(collection_name=self.collection_name)

        logger.info(f"Creating new collection '{self.collection_name}'...")
        if self.compression:
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                on_disk_payload=True,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                ),
                quantization_config=models.BinaryQuantization(
                    binary=models.BinaryQuantizationConfig(
                        always_ram=True,  # Keep compressed vectors in RAM for speed
                    ),
                ),
            )
        else:
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                on_disk_payload=True,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                ),
            )
        logger.info("Qdrant initialized with new collection!")
        return False

    def convert_pdfs_to_images(self, pdf_folder: str = None) -> list[dict]:
        """
        Convert PDFs into a list of image dictionaries.
        Args:
            pdf_folder (str): Directory containing PDF files (None uses default)
        Returns:
            list[dict]: List of dictionaries with 'doc_id', 'page_num', and 'image'
        """
        pdf_folder = pdf_folder or self.pdf_dir
        logger.info(f"Converting PDFs from {pdf_folder}...")
        pdf_files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]
        all_images = []

        for doc_id, pdf_file in enumerate(pdf_files):
            pdf_path = os.path.join(pdf_folder, pdf_file)
            images = convert_from_path(pdf_path)

            for page_num, image in enumerate(images):
                all_images.append(
                    {
                        "doc_id": doc_id,
                        "page_num": page_num,
                        "image": image.convert("RGB"),
                    }
                )

        logger.info(f"Converted {len(all_images)} pages from {len(pdf_files)} PDFs")
        return all_images

    def index_documents(self, skip_if_exists: bool = True) -> None:
        """
        Create embeddings and index documents in Qdrant.

        Args:
            skip_if_exists (bool): If True, skip indexing if collection already has data
        """
        # Convert PDFs to images
        self.dataset = self.convert_pdfs_to_images()

        if skip_if_exists:
            collection_info = self.qdrant_client.get_collection(self.collection_name)
            if collection_info.points_count > 0:
                logger.info(
                    f"Collection already contains {collection_info.points_count} points. Skipping indexing."
                )
                logger.info("Set skip_if_exists=False to force reindexing.")
                return

        logger.info("Indexing documents...")
        with tqdm(total=len(self.dataset), desc="Indexing Progress") as pbar:
            for i in range(0, len(self.dataset), self.batch_size):
                batch = self.dataset[i : i + self.batch_size]
                images = [item["image"] for item in batch]

                # Generate embeddings
                with torch.no_grad():
                    batch_images = self.processor.process_images(images).to(
                        self.model.device
                    )
                    image_embeddings = self.model(**batch_images)

                # Prepare points for Qdrant
                points = [
                    models.PointStruct(
                        id=i + j,
                        vector=embedding.tolist(),
                        payload={
                            "doc_id": batch[j]["doc_id"],
                            "page_num": batch[j]["page_num"],
                            "source": "pdf archive",
                        },
                    )
                    for j, embedding in enumerate(image_embeddings)
                ]

                # Upload to Qdrant
                try:
                    self.qdrant_client.upsert(
                        collection_name=self.collection_name, points=points
                    )
                except Exception as e:
                    logger.error(f"Error during upsert: {e}")
                    continue

                pbar.update(self.batch_size)

        logger.info("Indexing complete!")

    def search(
        self, query_text: str, top_k: int = config.rag_retriever.get("top_k", 5)
    ):
        """
        Search for relevant documents using query text.
        Args:
            query_text (str): Text query
            top_k (int): Number of results to return
        Returns:
            Result from Qdrant search
        """
        logger.info(f"\nSearching for: '{query_text}'")

        # Generate query embedding
        with torch.no_grad():
            text_embedding = self.processor.process_queries([query_text]).to(
                self.model.device
            )
            text_embedding = self.model(**text_embedding)

        token_query = text_embedding[0].cpu().float().numpy().tolist()

        # Query Qdrant
        start_time = time.time()
        if self.compression:
            query_result = self.qdrant_client.query_points(
                collection_name=self.collection_name,
                query=token_query,
                limit=top_k,
                search_params=models.SearchParams(
                    quantization=models.QuantizationSearchParams(
                        ignore=False,  # For faster retrieval when we use compressed embeddings
                        rescore=True,
                        oversampling=2.0,
                    )
                ),
            )
        else:
            query_result = self.qdrant_client.query_points(
                collection_name=self.collection_name,
                query=token_query,
                limit=top_k,
                search_params=models.SearchParams(
                    quantization=models.QuantizationSearchParams(
                        ignore=True,  # No need to rescore if not using compressed embeddings
                    )
                ),
            )

        elapsed = time.time() - start_time
        logger.info(f"Search completed in {elapsed:.3f}s")
        logger.info(f"Found {len(query_result.points)} results")

        return query_result

    def visualize_result(self, page_index: int) -> None:
        """
        Display a specific page from the dataset.
        Args:
            page_index (int): index of the page
        """
        if self.dataset and 0 <= page_index < len(self.dataset):
            plt.imshow(self.dataset[page_index]["image"])
            plt.axis("off")
            plt.title(f"Page {page_index}")
            plt.show()
        else:
            logger.error(f"Invalid page index: {page_index}")

    def generate_answer_with_gemini(
        self, query_text: str, query_result: Any, gemini_client: genai.Client
    ) -> str:
        """
        Generate answer using Gemini with retrieved images.
        Args:
            query_text (str): The query text.
            query_result (Any): The result from the search.
            gemini_client (genai.Client): The Gemini client.
        Returns:
            str: Generated response
        """
        logger.info("\nGenerating answer with Gemini...")

        # Prepare image parts
        images_parts = []
        for point in query_result.points:
            page_num = point.payload["page_num"]
            image = self.dataset[page_num]["image"]

            # Convert to bytes
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format="PNG")
            img_byte_arr = img_byte_arr.getvalue()

            image_part = types.Part.from_bytes(
                data=img_byte_arr, mime_type="image/jpeg"
            )
            images_parts.append(image_part)

        prompt = prompt_loader.get_colpali_prompt(question=query_text)
        # Generate response using vision model from config
        response = gemini_client.models.generate_content(
            model=self.vision_model,
            contents=[prompt, *images_parts],
        )

        logger.info("\nAnswer:")
        logger.info(response.text)
        return response.text


def main():
    """Main execution function."""
    # Initialize system (now uses config automatically)
    rag_system = ColPaliRAGSystem()

    # Setup
    logger.info(f"Device: {rag_system.device}")
    rag_system.initialize_models()

    # Initialize vector DB (will reuse if exists)
    collection_existed = rag_system.initialize_vector_db(
        force_recreate=False  # Set to True to force recreation
    )

    # Index documents (will skip if collection already has data)
    rag_system.index_documents(skip_if_exists=True)

    # Example queries
    queries = [
        "How many global investors had pledged funds to the Managed Co-Lending Portfolio Program (MCPP) by June 30, 2024, and what was their total pledged amount?",
        "What is the initial stage of IFC's Investment Project Cycle?",
    ]

    for query in queries:
        result = rag_system.search(query)
        logger.info(result.points)
        logger.info("\n" + "=" * 80 + "\n")


# if __name__ == "__main__":
#     main()
