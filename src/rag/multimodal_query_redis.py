from google import genai
from src.logging_utils.logger import logger
import logging
from google.genai import types

from src.config.safety_settings import SAFETY_SETTINGS
from src.config.config import config
from src.prompts.prompts_loader import prompt_loader
from src.llm_utils.prepare_multimodal_content import (
    build_multimodal_context_with_images,
    prepare_multimodal_contents,
)


def query_multimodal_rag_with_images(
    google_genai_client: genai.Client,
    retriever,
    question: str,
    model: str = config.rag_model.get("name", "gemini-2.5-flash"),
    temperature: float = config.rag_generator.get("temperature", 0),
    max_output_tokens: int = config.rag_generator.get("max_output_tokens", 3000),
    include_images: bool = True,
    logger: logging.Logger = logger,
) -> str:
    """
    Query documents using multimodal RAG with text, tables, and images.

    Args:
        google_genai_client (genai.Client): The GenAI client
        retriever: The MultiVectorRetriever
        question (str): Question to ask
        model (str): Model to use (must support vision for images)
        temperature (float): Temperature for response generation
        max_output_tokens (int): Maximum output tokens
        table_format (str): Format for tables ('markdown', 'csv', 'natural')
        include_images (bool): Whether to include actual images in the prompt
        logger (logging.Logger): Logger

    Returns:
        str: The answer
    """
    logger.info(f"Multimodal query with images: {question}")

    try:
        # Retrieve relevant documents (text + tables + images from Redis)
        docs = retriever.invoke(question)

        logger.info(f"Retrieved {len(docs)} documents")

        # Count document types
        num_tables = sum(1 for doc in docs if doc.metadata.get("type") == "table")
        num_images = sum(1 for doc in docs if doc.metadata.get("type") == "image")
        num_text = len(docs) - num_tables - num_images

        logger.info(f"  - Text chunks: {num_text}")
        logger.info(f"  - Tables: {num_tables}")
        logger.info(f"  - Images: {num_images}")

        # Prepare multimodal contents
        if include_images and num_images > 0:
            contents = prepare_multimodal_contents(docs, question)
            logger.info(f"Including {num_images} images in the request")
        else:
            # Text-only mode (just descriptions)
            context = build_multimodal_context_with_images(docs)
            prompt_text = prompt_loader.get_multimodal_prompt(
                context=context, question=question
            )
            contents = prompt_text

        # Generate response
        response = google_genai_client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                safety_settings=SAFETY_SETTINGS,
            ),
        )

        answer = response.text
        logger.info("Multimodal query with images completed successfully")
        return answer

    except Exception as e:
        logger.error(f"Error during multimodal query with images: {str(e)}")
        raise


def query_multimodal_with_images_and_sources(
    google_genai_client: genai.Client,
    retriever,
    question: str,
    model: str = config.rag_model.get("name", "gemini-2.5-flash"),
    temperature: float = config.rag_generator.get("temperature", 0),
    max_output_tokens: int = config.rag_generator.get("max_output_tokens", 3000),
    include_images: bool = True,
    logger: logging.Logger = logger,
) -> dict:
    """
    Query documents and return answer with sources including text, tables, and images.

    Args:
        google_genai_client (genai.Client): The GenAI client
        retriever: The MultiVectorRetriever
        question (str): Question to ask
        model (str): Model to use (must support vision)
        temperature (float): Temperature for response generation
        max_output_tokens (int): Maximum output tokens
        include_images (bool): Whether to include actual images in the prompt
        logger (logging.Logger): Logger

    Returns:
        dict: {
            "answer": str,
            "text_sources": list,
            "table_sources": list,
            "image_sources": list
        }
    """
    logger.info(f"Multimodal query with images and sources: {question}")

    try:
        # Retrieve relevant documents (includes full content from Redis)
        docs = retriever.invoke(question)

        # Separate by type
        text_docs = []
        table_docs = []
        image_docs = []

        for doc in docs:
            doc_type = doc.metadata.get("type", "text")
            if doc_type == "table":
                table_docs.append(doc)
            elif doc_type == "image":
                image_docs.append(doc)
            else:
                text_docs.append(doc)

        logger.info(
            f"Retrieved {len(text_docs)} text, {len(table_docs)} tables, {len(image_docs)} images"
        )

        # Prepare contents
        if include_images and image_docs:
            contents = prepare_multimodal_contents(docs, question)
        else:
            context = build_multimodal_context_with_images(docs)
            prompt_text = prompt_loader.get_multimodal_prompt(
                context=context, question=question
            )
            contents = prompt_text

        # Generate response
        response = google_genai_client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                safety_settings=SAFETY_SETTINGS,
            ),
        )

        answer = response.text

        # Prepare sources (without base64 for text representation)
        text_sources = [
            {
                "content": doc.page_content,
                "metadata": {
                    k: v
                    for k, v in doc.metadata.items()
                    if k != "image_base64"  # Exclude large data
                },
            }
            for doc in text_docs
        ]

        table_sources = [
            {
                "content": doc.page_content,  # Markdown table
                "metadata": {
                    k: v
                    for k, v in doc.metadata.items()
                    if k not in ["image_base64", "table_data"]
                },
                "table_data": doc.metadata.get("table_data"),
            }
            for doc in table_docs
        ]

        image_sources = [
            {
                "description": doc.page_content,
                "metadata": {
                    "image_id": doc.metadata.get("image_id"),
                    "page": doc.metadata.get("page"),
                    "section": doc.metadata.get("section"),
                    "width": doc.metadata.get("width"),
                    "height": doc.metadata.get("height"),
                    "format": doc.metadata.get("format"),
                },
                "has_image_data": bool(doc.metadata.get("image_base64")),
            }
            for doc in image_docs
        ]

        logger.info("Multimodal query with images and sources completed successfully")

        return {
            "answer": answer,
            "text_sources": text_sources,
            "table_sources": table_sources,
            "image_sources": image_sources,
            "stats": {
                "num_text": len(text_docs),
                "num_tables": len(table_docs),
                "num_images": len(image_docs),
            },
        }

    except Exception as e:
        logger.error(f"Error during multimodal query with images: {str(e)}")
        raise
