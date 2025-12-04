import uuid
import json

from langchain_core.documents import Document
from langchain_classic.retrievers.multi_vector import MultiVectorRetriever

from src.document_store.redis_store import PickleRedisStore
from src.preprocessing.metadata_modification import (
    get_section_info_by_page_from_docs,
    extract_sections_and_enrich_docs,
    clean_metadata,
)
from src.preprocessing.semantic_text_splitter import semantic_documents_split
from src.document_loader.document_loader import load_document
from src.preprocessing.tables_extractor import TableExtractor
from src.preprocessing.images_extractor import ImageExtractor
from src.vectorstore.vector_store import (
    create_vector_store,
    add_documents_to_vector_store,
    get_existing_vector_store,
)
from src.logging_utils.logger import logger
from src.config.config import config


class MultimodalRedisRAG:
    """Build multimodal RAG system with Redis document store and MultiVectorRetriever."""

    def __init__(
        self,
        redis_url: str = config.document_store.get(
            "redis_url", "redis://localhost:6379"
        ),
        collection_name: str = config.document_store.get(
            "collection_name", "multimodal_rag_redis_with_imagesv4"
        ),
        persist_directory: str = config.document_store.get(
            "persist_directory", "./chroma_multimodal_redis_with_imagesv4"
        ),
    ) -> None:
        """
        Initialize MultimodalRedisRAG.
        Args:
            redis_url (str): Redis connection URL
            collection_name (str): Name of the collection / namespace
            persist_directory (str): Directory to persist vector store
        """
        self.redis_url = redis_url
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # Initialize custom Redis store with pickle serialization
        self.docstore = PickleRedisStore(
            redis_url=redis_url, namespace=f"{collection_name}_docstore"
        )

        # Initialize clients
        self.table_extractor = TableExtractor()
        self.image_extractor = ImageExtractor()

        logger.info(f"Initialized MultimodalRedisRAG with Redis at {redis_url}")

    def build_system(self, pdf_path: str) -> MultiVectorRetriever:
        """
        Build complete multimodal RAG system.

        Args:
            pdf_path (str): Path to PDF document

        Returns:
            MultiVectorRetriever instance
        """
        logger.info("=" * 80)
        logger.info(
            "Building MultiModal RAG System with Text, Tables, and Images using Redis Document Store"
        )
        logger.info("=" * 80)

        # Step 1: Extract tables
        logger.info("\n[1/8] Extracting tables from PDF...")
        tables = self.table_extractor.extract_tables_from_pdf(pdf_path)
        logger.info(f"Extracted {len(tables)} tables")

        # Step 2: Extract images
        logger.info("\n[2/8] Extracting images from PDF...")
        images = self.image_extractor.extract_images_from_pdf(pdf_path)
        logger.info(f"Extracted {len(images)} images")

        # Step 3: Load and process text documents
        logger.info("\n[3/8] Loading PDF documents...")
        documents = load_document(pdf_path, loader_type="pdfminer", extract_tables=None)
        logger.info(f"Loaded {len(documents)} pages")

        # Extract sections and clean metadata
        logger.info("\n[4/8] Processing metadata...")
        documents, _ = extract_sections_and_enrich_docs(documents)
        documents = clean_metadata(documents)
        logger.info(f"Processed {len(documents)} documents")

        # Split documents into chunks
        logger.info("\n[5/8] Splitting documents into chunks...")
        text_chunks = semantic_documents_split(documents)
        logger.info(f"Created {len(text_chunks)} text chunks")

        # Step 4: Create summary documents and store full content in Redis
        logger.info("\n[6/8] Creating summary documents and storing in Redis...")

        summary_docs = []  # For vector store (summaries)
        doc_ids = []  # Document IDs for MultiVectorRetriever

        # Process text chunks
        for chunk in text_chunks:
            doc_id = str(uuid.uuid4())
            doc_ids.append(doc_id)

            # Store full chunk in Redis (auto-serialized by PickleRedisStore)
            self.docstore.mset([(doc_id, chunk)])

            # Create summary doc for vector store
            summary_doc = Document(
                page_content=chunk.page_content,
                metadata={**chunk.metadata, "doc_id": doc_id, "type": "text"},
            )
            summary_docs.append(summary_doc)

        # Process tables
        for table in tables:
            doc_id = str(uuid.uuid4())
            doc_ids.append(doc_id)

            # Get section info
            section_info = get_section_info_by_page_from_docs(
                page_num=table["page"], enriched_docs=documents
            )
            section = (
                section_info.get("section", "Unknown") if section_info else "Unknown"
            )
            section_number = (
                section_info.get("section_number", 0) if section_info else 0
            )

            # Create full table document for Redis
            full_table_doc = Document(
                page_content=table["table_markdown"],  # Store full markdown
                metadata={
                    "type": "table",
                    "table_id": table["id"],
                    "page": table["page"],
                    "section": section,
                    "section_number": section_number,
                    "table_data": json.dumps(table["table_data"]),
                    "context": table["context"],
                },
            )

            # Store full table in Redis (auto-serialized)
            self.docstore.mset([(doc_id, full_table_doc)])

            # Create summary doc for vector store
            summary_doc = Document(
                page_content=table["summary"],  # Use LLM-generated summary
                metadata={
                    "doc_id": doc_id,
                    "type": "table",
                    "page": table["page"],
                    "section": section,
                    "section_number": section_number,
                    "num_rows": table["num_rows"],
                    "num_cols": table["num_cols"],
                },
            )
            summary_docs.append(summary_doc)

        # Process images
        for image in images:
            doc_id = str(uuid.uuid4())
            doc_ids.append(doc_id)

            # Get section info
            section_info = get_section_info_by_page_from_docs(
                page_num=image["page"], enriched_docs=documents
            )
            section = (
                section_info.get("section", "Unknown") if section_info else "Unknown"
            )
            section_number = (
                section_info.get("section_number", 0) if section_info else 0
            )

            # Create full image document for Redis
            full_image_doc = Document(
                page_content=image["description"],
                metadata={
                    "type": "image",
                    "image_id": image["id"],
                    "page": image["page"],
                    "section": section,
                    "section_number": section_number,
                    "image_base64": image["image_base64"],
                    "width": image["width"],
                    "height": image["height"],
                    "format": image["format"],
                    "context": image["context"],
                },
            )

            # Store full image in Redis (auto-serialized)
            self.docstore.mset([(doc_id, full_image_doc)])

            # Create summary doc for vector store
            summary_doc = Document(
                page_content=image["description"],  # Use LLM-generated description
                metadata={
                    "doc_id": doc_id,
                    "type": "image",
                    "page": image["page"],
                    "section": section,
                    "section_number": section_number,
                    "width": image["width"],
                    "height": image["height"],
                },
            )
            summary_docs.append(summary_doc)

        logger.info(f"Stored {len(text_chunks)} text chunks in Redis")
        logger.info(f"Stored {len(tables)} tables in Redis")
        logger.info(f"Stored {len(images)} images in Redis")
        logger.info(f"Created {len(summary_docs)} summary documents for vector store")

        # Step 5: Create vector store with summaries
        logger.info("\n[7/8] Creating vector store...")
        vector_store = create_vector_store(
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )

        # Add summary documents to vector store
        add_documents_to_vector_store(
            vector_store,
            summary_docs,
            batch_size=config.vector_store.get("batch_size", 250),
        )

        # Step 6: Create MultiVectorRetriever
        logger.info("\n[8/8] Creating MultiVectorRetriever...")
        retriever = MultiVectorRetriever(
            vectorstore=vector_store, docstore=self.docstore, id_key="doc_id"
        )

        logger.info("=" * 80)
        logger.info("MultiModal RAG System with Redis Creation Complete")
        logger.info("=" * 80)
        logger.info(f"Vector store: {self.persist_directory}")
        logger.info(f"Redis namespace: {self.collection_name}_docstore")
        logger.info(f"Text chunks: {len(text_chunks)}")
        logger.info(f"Tables: {len(tables)}")
        logger.info(f"Images: {len(images)}")
        logger.info(f"Total documents: {len(summary_docs)}")
        logger.info("=" * 80)

        return retriever

    def get_existing_retriever(
        self, k: int = config.rag_model.get("k", 5)
    ) -> MultiVectorRetriever:
        """
        Load existing MultiVectorRetriever from saved vector store.

        Args:
            k (int): Number of documents to retrieve

        Returns:
            MultiVectorRetriever instance
        """

        vector_store = get_existing_vector_store(
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
            embedding_model_name=config.rag_model.get(
                "embedding_model", "gemini-embedding-001"
            ),
        )

        retriever = MultiVectorRetriever(
            vectorstore=vector_store,
            docstore=self.docstore,
            id_key="doc_id",
            search_kwargs={"k": k},
        )

        return retriever
