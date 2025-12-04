from langchain_core.documents import Document

from src.document_loader.document_loader import load_document
from src.preprocessing.semantic_text_splitter import semantic_documents_split
from src.preprocessing.metadata_modification import (
    extract_sections_and_enrich_docs,
    clean_metadata,
    get_section_info_by_page_from_docs,
)
from src.preprocessing.tables_extractor import TableExtractor
from src.preprocessing.images_extractor import ImageExtractor
from src.vectorstore.vector_store import (
    create_vector_store,
    add_documents_to_vector_store,
)
from src.config.config import config
from src.logging_utils.logger import logger


def build_multimodal_vectorstore_with_images(
    pdf_path: str = config.loader.get("document_path"),
    collection_name: str = config.image_description.get(
        "collection_name", "ifc_annual_report_2024_multimodal_with_tables_and_images"
    ),
    persist_directory: str = config.image_description.get(
        "persist_directory", "./chroma_multimodal_with_images"
    ),
) -> None:
    """
    Build a vector store containing text chunks, table documents, and image documents.
    Tables and images are stored with their full content in metadata.

    Args:
        pdf_path (str): Path to the PDF file
        collection_name (str): Name for the vector store collection
        persist_directory (str): Directory to persist the vector store
    """

    logger.info("=" * 80)
    logger.info("Building MultiModal Vector Store with Text, Tables, and Images")
    logger.info("=" * 80)

    # Step 1: Extract tables from PDF
    logger.info("\n[1/8] Extracting tables from PDF...")
    table_extractor = TableExtractor()
    tables = table_extractor.extract_tables_from_pdf(pdf_path)
    logger.info(f"Extracted {len(tables)} tables")

    # Step 2: Extract images from PDF
    logger.info("\n[2/8] Extracting images from PDF...")
    image_extractor = ImageExtractor()
    images = image_extractor.extract_images_from_pdf(pdf_path)
    logger.info(f"Extracted {len(images)} images")

    # Step 3: Load PDF documents for text
    logger.info("\n[3/8] Loading PDF documents...")
    documents = load_document(
        path=pdf_path,
        loader_type=config.loader.get("type", "pdfminer"),
        extract_tables=None,
    )
    logger.info(f"Loaded {len(documents)} pages")

    # Step 4: Extract sections and enrich metadata
    logger.info("\n[4/8] Processing metadata and sections...")
    documents, sections = extract_sections_and_enrich_docs(documents)
    documents = clean_metadata(documents)
    logger.info(f"Processed {len(documents)} documents with sections")

    # Step 5: Split text documents into chunks
    logger.info("\n[5/8] Splitting text into chunks...")
    text_chunks = semantic_documents_split(documents)
    logger.info(f"Created {len(text_chunks)} text chunks")

    # Step 6: Create table documents
    logger.info("\n[6/8] Creating table documents...")
    table_docs = []

    for table in tables:
        # Get section info for this table's page
        section_info = get_section_info_by_page_from_docs(
            page_num=table["page"], enriched_docs=documents
        )

        section = section_info.get("section", "Unknown") if section_info else "Unknown"
        section_number = section_info.get("section_number", 0) if section_info else 0

        # Create a Document for the table
        # Use the LLM-generated summary as the main content for retrieval
        table_doc = Document(
            page_content=table["summary"],
            metadata={
                "type": "table",
                "table_id": table["id"],
                "page": table["page"],
                "section": section,
                "section_number": section_number,
                "table_index": table["table_index"],
                "num_rows": table["num_rows"],
                "num_cols": table["num_cols"],
                # Store the actual table data in metadata
                "table_markdown": table["table_markdown"],
                "table_csv": table["table_csv"],
                "context": table["context"],
            },
        )

        table_docs.append(table_doc)
        logger.debug(f"Created document for {table['id']}")

    logger.info(f"Created {len(table_docs)} table documents")

    # Step 7: Create image documents
    logger.info("\n[7/8] Creating image documents...")
    image_docs = []

    for image in images:
        # Get section info for this image's page
        section_info = get_section_info_by_page_from_docs(
            page_num=image["page"], enriched_docs=documents
        )

        section = section_info.get("section", "Unknown") if section_info else "Unknown"
        section_number = section_info.get("section_number", 0) if section_info else 0

        # Create a Document for the image
        # Use the LLM-generated description as the main content for retrieval
        image_doc = Document(
            page_content=image["description"],
            metadata={
                "type": "image",
                "image_id": image["id"],
                "page": image["page"],
                "section": section,
                "section_number": section_number,
                "image_index": image["image_index"],
                "width": image["width"],
                "height": image["height"],
                "format": image["format"],
                # Store the actual image data in metadata
                "image_base64": image["image_base64"],
                "context": image["context"],
            },
        )

        image_docs.append(image_doc)
        logger.debug(f"Created document for {image['id']}")

    logger.info(f"Created {len(image_docs)} image documents")

    # Step 8: Combine all documents and create vector store
    logger.info("\n[8/8] Creating vector store with all documents...")

    # Combine text chunks, table documents, and image documents
    all_documents = text_chunks + table_docs + image_docs
    logger.info(
        f"Total documents to index: {len(all_documents)} "
        f"({len(text_chunks)} text + {len(table_docs)} tables + {len(image_docs)} images)"
    )

    # Create vector store
    vector_store = create_vector_store(
        collection_name=collection_name, persist_directory=persist_directory
    )

    # Add documents in batches
    ids = add_documents_to_vector_store(
        vector_store,
        all_documents,
        batch_size=config.vector_store.get("batch_size", 250),
    )

    logger.info("=" * 80)
    logger.info("MultiModal Vector Store with Images Creation Complete")
    logger.info("=" * 80)
    logger.info(f"Collection: {collection_name}")
    logger.info(f"Location: {persist_directory}")
    logger.info(f"Text chunks: {len(text_chunks)}")
    logger.info(f"Table documents: {len(table_docs)}")
    logger.info(f"Image documents: {len(image_docs)}")
    logger.info(f"Total documents: {len(all_documents)}")
    logger.info(f"Generated IDs: {len(ids)}")
    logger.info("=" * 80)
