import logging
from google import genai
from google.genai import types

from src.config.safety_settings import SAFETY_SETTINGS
from src.logging_utils.logger import logger
from src.config.config import config
from src.tracing.langfuse_client import trace_llm
from src.prompts.prompts_loader import prompt_loader
from src.llm_utils.build_context import build_multimodal_context


@trace_llm(name="Simple Multimodal RAG Query", check_jailbreak=False)
def query_multimodal_rag(
    google_genai_client: genai.Client,
    retriever,
    question: str,
    model: str = config.rag_model.get("name", "gemini-2.5-flash"),
    temperature: float = config.rag_generator.get("temperature", 0),
    max_output_tokens: int = config.rag_generator.get("max_output_tokens", 3000),
    table_format: str = config.table_description.get("table_format", "markdown"),
    logger: logging.Logger = logger,
) -> str:
    """
    Query documents using multimodal RAG with tables in metadata.

    Args:
        google_genai_client (genai.Client): The GenAI client
        retriever: The vector store retriever
        question (str): Question to ask
        model (str): Model to use
        temperature (float): Temperature for response generation
        max_output_tokens (int): Maximum output tokens
        table_format (str): Format for tables ('markdown', 'csv', 'natural')
        logger (logging.Logger): Logger

    Returns:
        str: The answer
    """
    logger.info(f"Multimodal query: {question}")

    try:
        # Retrieve relevant documents (text + tables)
        docs = retriever.invoke(question)

        logger.info(f"Retrieved {len(docs)} documents")

        # Count tables
        num_tables = sum(1 for doc in docs if doc.metadata.get("type") == "table")
        num_text = len(docs) - num_tables
        logger.info(f"  - Text chunks: {num_text}")
        logger.info(f"  - Tables: {num_tables}")

        # Build multimodal context
        context = build_multimodal_context(docs, table_format)

        # Create prompt
        prompt = prompt_loader.get_simple_prompt(context=context, question=question)

        # Generate response
        response = google_genai_client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                safety_settings=SAFETY_SETTINGS,
            ),
        )

        answer = response.text
        logger.info("Multimodal query completed successfully")
        return answer

    except Exception as e:
        logger.error(f"Error during multimodal query: {str(e)}")
        raise


@trace_llm(name="Multimodal RAG Query with sources", check_jailbreak=False)
def query_multimodal_with_sources(
    google_genai_client: genai.Client,
    retriever,
    question: str,
    model: str = config.rag_model.get("name", "gemini-2.5-flash"),
    temperature: float = config.rag_generator.get("temperature", 0),
    max_output_tokens: int = config.rag_generator.get("max_output_tokens", 3000),
    table_format: str = config.table_description.get("table_format", "markdown"),
    logger: logging.Logger = logger,
) -> dict:
    """
    Query documents and return answer with sources including tables.

    Args:
        google_genai_client (genai.Client): The GenAI client
        retriever: The vector store retriever
        question (str): Question to ask
        model (str): Model to use
        temperature (float): Temperature for response generation
        max_output_tokens (int): Maximum output tokens
        table_format (str): Format for tables
        logger (logging.Logger): Logger

    Returns:
        dict: {"answer": str, "text_sources": list, "table_sources": list}
    """
    logger.info(f"Multimodal query with sources: {question}")

    try:
        # Retrieve relevant documents
        docs = retriever.invoke(question)

        # Separate text and tables
        text_docs = []
        table_docs = []

        for doc in docs:
            if doc.metadata.get("type") == "table":
                table_docs.append(doc)
            else:
                text_docs.append(doc)

        logger.info(
            f"Retrieved {len(text_docs)} text chunks and {len(table_docs)} tables"
        )

        # Build context
        context = build_multimodal_context(docs, table_format)

        # Create prompt
        prompt = prompt_loader.get_simple_prompt(context=context, question=question)

        # Generate response
        response = google_genai_client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                safety_settings=SAFETY_SETTINGS,
            ),
        )

        answer = response.text

        # Prepare sources
        text_sources = [
            {"content": doc.page_content, "metadata": doc.metadata} for doc in text_docs
        ]

        table_sources = [
            {"content": doc.page_content, "metadata": doc.metadata}
            for doc in table_docs
        ]

        logger.info("Multimodal query with sources completed successfully")

        return {
            "answer": answer,
            "source_texts": text_sources,
            "table_sources": table_sources,
        }

    except Exception as e:
        logger.error(f"Error during multimodal query: {str(e)}")
        raise
