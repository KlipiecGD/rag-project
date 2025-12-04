import logging
from typing import Optional
from langchain_chroma import Chroma
from langchain_core.retrievers import BaseRetriever
from langchain_classic.retrievers.contextual_compression import (
    ContextualCompressionRetriever,
)
from langchain_community.document_compressors import FlashrankRerank

from src.llm_utils.page_numbers_handler import get_page_range
from src.logging_utils.logger import logger
from src.config.config import config


def get_retriever(
    vector_store: Chroma, k: int = config.rag_retriever.get("top_k", 5)
) -> BaseRetriever:
    """
    Create a retriever tool from the vector store.
    Args:
        vector_store (Chroma): The Chroma vector store.
        k (int): Number of documents to retrieve.
    Returns:
        BaseRetriever: The created retriever.
    """
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": k}
    )
    logger.info(f"Created retriever tool from vector store: k = {k}.")
    return retriever


def get_reranker_retriever(
    vector_store: Chroma,
    k_initial: int = config.rag_retriever.get("top_k_initial", 20),
    n_final: int = config.rag_retriever.get("top_n_final", 5),
) -> ContextualCompressionRetriever:
    """
    Create a two-stage retriever using the Chroma Bi-Encoder search followed by a Cross-Encoder reranker.
    Args:
        vector_store (Chroma): The Chroma vector store.
        k_initial (int): Number of documents to retrieve in the initial stage.
        n_final (int): Number of documents to return after reranking (Cross-Encoder output).
    Returns:
        ContextualCompressionRetriever: The created reranker retriever.
    """
    # 1. Bi-Encoder stage: retrieve top-k_initial documents
    base_retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": k_initial}
    )
    logger.info("Created reranker retriever tool from vector store.")

    # 2. Cross-Encoder stage: rerank to top_n_final documents - using FlashrankRerank
    compressor = FlashrankRerank(
        top_n=n_final,
        model=config.rag_model.get("cross_encoder_model", "ms-marco-MiniLM-L-12-v2"),
    )

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )

    logger.info(
        f"Created two-stage reranker retriever: k_initial: {k_initial}, n_final: {n_final}."
    )

    return compression_retriever


def get_retriever_with_filters(
    vector_store: Chroma,
    k: int = config.rag_retriever.get("top_k", 5),
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
    section_numbers: Optional[list[int]] = None,
) -> BaseRetriever:
    """
    Create a retriever tool from the vector store with optional metadata filters.
    Args:
        vector_store (Chroma): The Chroma vector store.
        start_page (int, optional): Start page for filtering.
        end_page (int, optional): End page for filtering.
        section_numbers (list[int], optional): Section numbers for filtering.
        k (int, optional): Number of documents to retrieve. If None, uses config value.
    Returns:
        BaseRetriever: The created retriever with or without filters.
    """
    # Build search kwargs
    search_kwargs = {"k": k}

    # Add filters if any metadata is provided
    if start_page is not None or end_page is not None or section_numbers is not None:
        page_numbers = get_page_range(start_page, end_page)
        page_filter = {"page": {"$in": page_numbers}}

        if section_numbers is not None:
            section_filter = {"section_number": {"$in": section_numbers}}
            filters = {"$and": [page_filter, section_filter]}
        else:
            filters = page_filter

        search_kwargs["filter"] = filters
        logger.info(f"Created retriever with filters: {filters}, k = {k}.")
    else:
        logger.info(f"Created retriever without filters: k = {k}.")

    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs=search_kwargs
    )

    return retriever


def get_reranker_retriever_with_filters(
    vector_store: Chroma,
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
    section_numbers: Optional[list[int]] = None,
    k_initial: Optional[int] = None,
    n_final: Optional[int] = None,
) -> ContextualCompressionRetriever:
    """
    Create a two-stage retriever using the Chroma Bi-Encoder search followed by a Cross-Encoder reranker,
    with optional metadata filters.
    Args:
        vector_store (Chroma): The Chroma vector store.
        start_page (int, optional): Start page for filtering.
        end_page (int, optional): End page for filtering.
        section_numbers (list[int], optional): Section numbers for filtering.
        k_initial (int, optional): Number of documents to retrieve in the initial stage. If None, uses config value.
        n_final (int, optional): Number of documents to return after reranking. If None, uses config value.
    Returns:
        ContextualCompressionRetriever: The created reranker retriever with or without filters.
    """
    if k_initial is None:
        k_initial = config.rag_retriever.get("top_k_initial", 20)
    if n_final is None:
        n_final = config.rag_retriever.get("top_n_final", 5)

    # Build search kwargs
    search_kwargs = {"k": k_initial}

    # Add filters if any metadata is provided
    if start_page is not None or end_page is not None or section_numbers is not None:
        page_numbers = get_page_range(start_page, end_page)
        page_filter = {"page": {"$in": page_numbers}}

        if section_numbers is not None:
            section_filter = {"section_number": {"$in": section_numbers}}
            filters = {"$and": [page_filter, section_filter]}
        else:
            filters = page_filter

        search_kwargs["filter"] = filters
        logger.info(f"Created reranker retriever with filters: {filters}.")
    else:
        logger.info("Created reranker retriever without filters.")

    # 1. Bi-Encoder stage: retrieve top-k_initial documents
    base_retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs=search_kwargs
    )

    # 2. Cross-Encoder stage: rerank to top_n_final documents - using FlashrankRerank
    compressor = FlashrankRerank(
        top_n=n_final,
        model=config.rag_model.get("cross_encoder_model", "ms-marco-MiniLM-L-12-v2"),
    )

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )

    logger.info(
        f"Created two-stage reranker retriever: k_initial: {k_initial}, n_final: {n_final}."
    )

    return compression_retriever
