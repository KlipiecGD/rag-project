import logging
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.logging_utils.logger import logger
from src.config.config import config


def recursive_documents_split(
    documents: list,
    chunk_size: int = config.splitter.get("chunk_size", 1000),
    chunk_overlap: int = config.splitter.get("chunk_overlap", 200),
    logger: logging.Logger = logger,
) -> list[Document]:
    """
    Split documents into smaller chunks. Uses RecursiveCharacterTextSplitter.
    Args:
        documents (list): List of documents to split.
        chunk_size (int): Size of each chunk.
        chunk_overlap (int): Overlap between chunks.
        logger (logging.Logger): Logger for logging information.
    Returns:
        list: List of text chunks.
    """
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        texts = text_splitter.split_documents(documents)
        logger.info(f"Split into {len(texts)} chunks.")
        return texts
    except Exception as e:
        logger.error(f"Error splitting documents: {e}")
        raise e
