import logging
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_vertexai import VertexAIEmbeddings

from src.config.config import config
from src.logging_utils.logger import logger


def create_vector_store(
    collection_name: str,
    embedding_model_name: str = config.rag_model.get(
        "embedding_model", "gemini-embedding-001"
    ),
    persist_directory: str = None,
    logger: logging.Logger = logger,
) -> Chroma:
    """
    Create a Chroma vector store with Vertex AI embeddings.
    Args:
        collection_name (str): Name of the collection.
        embedding_model_name (str): Name of the embedding model.
        persist_directory (str): Directory to persist the vector store.
        if_exists (bool): Whether to overwrite existing collection.
        logger (logging.Logger): Logger for logging information.
    Returns:
        Chroma: The created Chroma vector store.
    """
    try:
        embeddings = VertexAIEmbeddings(model_name=embedding_model_name)
        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_directory,
        )
        logger.info(
            f"Created Chroma vector store with collection name: {collection_name}"
        )
        return vector_store
    except Exception as e:
        logger.error(f"Error creating Chroma vector store: {e}")
        return None


def get_existing_vector_store(
    collection_name: str,
    embedding_model_name: str = config.rag_model.get(
        "embedding_model", "gemini-embedding-001"
    ),
    persist_directory: str = None,
    logger: logging.Logger = logger,
) -> Chroma:
    """
    Retrieve an existing Chroma vector store.

    Args:
        collection_name (str): Name of the collection.
        persist_directory (str): Directory where the vector store is persisted.
        logger (logging.Logger): Logger for logging information.

    Returns:
        Chroma: The retrieved Chroma vector store.
    """
    try:
        vector_store = Chroma(
            collection_name=collection_name,
            persist_directory=persist_directory,
            embedding_function=VertexAIEmbeddings(model_name=embedding_model_name),
        )
        logger.info(
            f"Retrieved existing Chroma vector store with collection name: {collection_name}"
        )
        return vector_store
    except Exception as e:
        logger.error(f"Error retrieving Chroma vector store: {e}")
        return None


def add_documents_to_vector_store(
    vector_store: Chroma,
    documents: list[Document],
    batch_size: int = config.vector_store.get("batch_size", 250),
    logger: logging.Logger = logger,
) -> list:
    """
    Add documents to the vector store with unique IDs in batches.

    Args:
        vector_store (Chroma): The Chroma vector store.
        documents (list[Document]): List of documents to add.
        batch_size (int): Number of documents to process per batch (default: 250 for Vertex AI limit).
        logger (logging.Logger): Logger for logging information.

    Returns:
        list: List of generated IDs for all added documents.
    """
    all_ids = []
    total_batches = (len(documents) + batch_size - 1) // batch_size

    logger.info(
        f"Adding {len(documents)} documents in {total_batches} batches of up to {batch_size}"
    )

    try:
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            batch_num = (i // batch_size) + 1

            logger.info(
                f"Processing batch {batch_num}/{total_batches} ({len(batch)} documents)"
            )

            ids = vector_store.add_documents(documents=batch)
            all_ids.extend(ids)

            logger.info(f"Batch {batch_num}/{total_batches} completed")

        logger.info(
            f"Successfully added all {len(documents)} documents to the vector store."
        )
        return all_ids

    except Exception as e:
        logger.error(
            f"Error adding documents at batch {batch_num}/{total_batches}: {str(e)}"
        )
        logger.info(f"Successfully added {len(all_ids)} documents before error")
        raise
