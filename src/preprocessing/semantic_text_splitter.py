from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_vertexai import VertexAIEmbeddings

from src.logging_utils.logger import logger
from src.config.config import config


def semantic_documents_split(
    documents: list,
) -> list[Document]:
    """
    Splits documents into smaller chunks using semantic text splitting.
    Args:
        documents (list): List of documents to split.
    Returns:
        list: List of text chunks.
    """
    try:
        semantic_chunker = SemanticChunker(
            embeddings=VertexAIEmbeddings(
                model=config.rag_model.get("embedding_model", "gemini-embedding-001")
            )
        )
        semantic_chunks = semantic_chunker.split_documents(documents)
        logger.info(f"Split into {len(semantic_chunks)} semantic chunks.")
        return semantic_chunks
    except Exception as e:
        logger.error(f"Error occurred while splitting documents: {e}")
        return []
