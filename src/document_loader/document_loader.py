import logging
from langchain_community.document_loaders import (
    PyPDFLoader,
    PDFMinerLoader,
    PyMuPDFLoader,
)
from langchain_core.documents import Document

from src.logging_utils.logger import logger
from src.config.config import config


def load_document(
    path: str,
    loader_type: str = config.loader.get("type", "pdfminer"),
    extract_tables: str = config.loader.get("tables_format", "markdown"),
    logger: logging.Logger = logger,
) -> list[Document]:
    """
    Load a document using the specified loader type. Can use 'pypdf', 'pdfminer' or 'pymupdf'.
    Args:
        path (str): The file path to the document.
        loader_type (str): The type of loader to use ('pypdf', 'pdfminer' or 'pymupdf').
        extract_tables (str): Whether to extract tables and in which format ('markdown', 'csv', 'html') (only for 'pymupdf').
        logger (logging.Logger): Logger for logging information.
    Returns:
        list: List of loaded documents.
    """
    try:
        if loader_type == "pypdf":
            loader = PyPDFLoader(path, mode="page")
        elif loader_type == "pdfminer":
            loader = PDFMinerLoader(path, mode="page")
        elif loader_type == "pymupdf":
            loader = PyMuPDFLoader(path, extract_tables=extract_tables, mode="page")
        else:
            logger.error(f"Unknown loader type: {loader_type}")
            raise ValueError(f"Unknown loader type: {loader_type}")

        documents = loader.load()
        logger.info(f"Loaded {len(documents)} documents from {path}")
        return documents
    except Exception as e:
        logger.error(f"Error loading documents: {e}")
        return []
