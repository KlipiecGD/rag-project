import logging
from google import genai
from google.genai import types

from src.config.safety_settings import SAFETY_SETTINGS
from src.logging_utils.logger import logger
from src.config.config import config
from src.tracing.langfuse_client import trace_llm
from src.prompts.prompts_loader import prompt_loader
from src.llm_utils.build_context import build_context


@trace_llm(name="Simple RAG Query", check_jailbreak=False)
def query_documents(
    google_genai_client: genai.Client,
    retriever,
    question: str,
    model: str = config.rag_model.get("name", "gemini-2.5-flash"),
    temperature: float = config.rag_generator.get("temperature", 0),
    max_output_tokens: int = config.rag_generator.get("max_output_tokens", 3000),
    logger: logging.Logger = logger,
) -> str:
    """
    Query documents using RAG with Google GenAI client.

    Args:
        google_genai_client (genai.Client): The GenAI client.
        retriever: The vector store retriever.
        question (str): Question to ask.
        model (str): Model to use.
        temperature (float): Temperature for response generation.
        max_output_tokens (int): Maximum output tokens for response.
        logger (logging.Logger): Logger.

    Returns:
        str: The answer.
    """
    logger.info(f"Query: {question}")

    try:
        # Retrieve relevant documents
        docs = retriever.invoke(question)

        # Build context from retrieved documents
        context = build_context(docs)

        logger.info(f"Retrieved {len(docs)} relevant documents")

        # Create prompt with context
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
        logger.info("Query completed successfully")
        return answer

    except Exception as e:
        logger.error(f"Error during query: {str(e)}")
        raise


@trace_llm(name="RAG Query with Sources", check_jailbreak=False)
def query_with_sources(
    google_genai_client: genai.Client,
    retriever,
    question: str,
    model: str = config.rag_model.get("name", "gemini-2.5-flash"),
    temperature: float = config.rag_generator.get("temperature", 0),
    max_output_tokens: int = config.rag_generator.get("max_output_tokens", 3000),
    logger: logging.Logger = logger,
) -> dict:
    """
    Query documents and return answer with source documents.

    Args:
        client (genai.Client): The GenAI client.
        retriever: The vector store retriever.
        question (str): Question to ask.
        model (str): Model to use.
        temperature (float): Temperature for response generation.
        max_output_tokens (int): Maximum output tokens for response.
        logger (logging.Logger): Logger.

    Returns:
        dict: {"answer": str, "sources": list of dicts with page_content and metadata}
    """
    logger.info(f"Query with sources: {question}")

    try:
        # Retrieve relevant documents
        docs = retriever.invoke(question)

        # Build context
        context = build_context(docs)

        logger.info(f"Retrieved {len(docs)} relevant documents")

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
        sources = [
            {"content": doc.page_content, "metadata": doc.metadata} for doc in docs
        ]

        logger.info("Query with sources completed successfully")

        return {"answer": answer, "sources": sources}

    except Exception as e:
        logger.error(f"Error during query: {str(e)}")
        raise
