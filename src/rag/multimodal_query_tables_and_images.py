import logging
from google import genai
from google.genai import types

from src.config.safety_settings import SAFETY_SETTINGS
from src.logging_utils.logger import logger
from src.config.config import config
from src.tracing.langfuse_client import trace_llm
from src.prompts.prompts_loader import prompt_loader


def build_multimodal_context_with_images_metadata(
    retrieved_docs: list, table_format: str = "markdown", include_images: bool = True
) -> str:
    """
    Build context string combining text chunks, tables, and images from metadata.

    Args:
        retrieved_docs: Retrieved documents (text + tables + images)
        table_format: Format for tables ('markdown', 'csv')
        include_images: Whether to include image descriptions

    Returns:
        Formatted context string
    """
    context_parts = []
    text_count = 0
    table_count = 0
    image_count = 0

    for doc in retrieved_docs:
        doc_type = doc.metadata.get("type", "text")

        if doc_type == "table":
            # This is a table document - extract from metadata
            table_count += 1

            context_parts.append(f"\n{'=' * 60}")
            context_parts.append(f"[Table {table_count}] {doc.page_content}")
            context_parts.append(
                f"Page: {doc.metadata.get('page')}, "
                f"Section: {doc.metadata.get('section')}, "
                f"Rows: {doc.metadata.get('num_rows')}, "
                f"Columns: {doc.metadata.get('num_cols')}"
            )
            context_parts.append(f"{'=' * 60}\n")

            if table_format == "csv":
                table_str = doc.metadata.get("table_csv", "")
            elif table_format == "markdown":
                table_str = doc.metadata.get("table_markdown", "")
            else:
                table_str = doc.metadata.get("table_markdown", "")

            context_parts.append(table_str)

            # Add context if available
            if doc.metadata.get("context"):
                context_parts.append(f"\nContext: {doc.metadata['context']}")

        elif doc_type == "image" and include_images:
            # This is an image document - extract from metadata
            image_count += 1

            context_parts.append(f"\n{'=' * 60}")
            context_parts.append(f"[Image {image_count}] {doc.page_content}")
            context_parts.append(
                f"Page: {doc.metadata.get('page')}, "
                f"Section: {doc.metadata.get('section')}, "
                f"Size: {doc.metadata.get('width')}x{doc.metadata.get('height')}"
            )
            context_parts.append(f"{'=' * 60}\n")

            # Add context if available
            if doc.metadata.get("context"):
                context_parts.append(f"Context: {doc.metadata['context']}")

        else:
            # Regular text chunk
            text_count += 1
            context_parts.append(f"[Text Source {text_count}]\n{doc.page_content}")

    logger.info(
        f"Built context with {text_count} text chunks, {table_count} tables, and {image_count} images"
    )
    return "\n\n".join(context_parts)


def prepare_multimodal_contents_with_images(
    docs: list, question: str, include_actual_images: bool = True
) -> list:
    """
    Prepare contents for Gemini API including text, tables, and images.

    Args:
        docs: Retrieved documents
        question: User question
        include_actual_images: Whether to include actual image data (base64)

    Returns:
        Contents list for Gemini API with text and optionally inline images
    """
    # Build text context (text + tables + image descriptions)
    text_context = build_multimodal_context_with_images_metadata(
        docs, table_format="markdown", include_images=True
    )

    # Create prompt with context
    prompt_text = prompt_loader.get_multimodal_prompt(
        context=text_context, question=question
    )

    # Start with text content
    contents = [{"role": "user", "parts": [{"text": prompt_text}]}]

    # Add images as inline data if requested
    if include_actual_images:
        image_parts = []
        for doc in docs:
            if doc.metadata.get("type") == "image":
                image_b64 = doc.metadata.get("image_base64")
                image_format = doc.metadata.get("format", "png")

                if image_b64:
                    image_parts.append(
                        {
                            "inline_data": {
                                "mime_type": f"image/{image_format}",
                                "data": image_b64,
                            }
                        }
                    )

        # Add image parts to the user message
        if image_parts:
            contents[0]["parts"].extend(image_parts)
            logger.info(f"Added {len(image_parts)} images to the request")

    return contents


@trace_llm(name="Multimodal RAG Query with Images", check_jailbreak=False)
def query_multimodal_rag_with_tables_and_images_metadata(
    google_genai_client: genai.Client,
    retriever,
    question: str,
    model: str = config.rag_model.get("name", "gemini-2.5-flash"),
    temperature: float = config.rag_generator.get("temperature", 0),
    max_output_tokens: int = config.rag_generator.get("max_output_tokens", 3000),
    table_format: str = config.table_description.get("table_format", "markdown"),
    include_actual_images: bool = True,
    logger: logging.Logger = logger,
) -> str:
    """
    Query documents using multimodal RAG with tables and images stored in metadata.

    Args:
        google_genai_client (genai.Client): The GenAI client
        retriever: The vector store retriever
        question (str): Question to ask
        model (str): Model to use (must support vision for actual images)
        temperature (float): Temperature for response generation
        max_output_tokens (int): Maximum output tokens
        table_format (str): Format for tables ('markdown', 'csv')
        include_actual_images (bool): Whether to include actual image data
        logger (logging.Logger): Logger

    Returns:
        str: The answer
    """
    logger.info(f"Multimodal query with images (metadata): {question}")

    try:
        # Retrieve relevant documents (text + tables + images)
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
        if include_actual_images and num_images > 0:
            contents = prepare_multimodal_contents_with_images(
                docs, question, include_actual_images=True
            )
            logger.info(f"Including {num_images} actual images in the request")
        else:
            # Text-only mode (just descriptions)
            context = build_multimodal_context_with_images_metadata(
                docs, table_format=table_format, include_images=True
            )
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


@trace_llm(name="Multimodal RAG Query with Images and Sources", check_jailbreak=False)
def query_multimodal_with_tables_and_images_sources_metadata(
    google_genai_client: genai.Client,
    retriever,
    question: str,
    model: str = config.rag_model.get("name", "gemini-2.5-flash"),
    temperature: float = config.rag_generator.get("temperature", 0),
    max_output_tokens: int = config.rag_generator.get("max_output_tokens", 3000),
    table_format: str = "markdown",
    include_actual_images: bool = True,
    logger: logging.Logger = logger,
) -> dict:
    """
    Query documents and return answer with sources including text, tables, and images.

    Args:
        google_genai_client (genai.Client): The GenAI client
        retriever: The vector store retriever
        question (str): Question to ask
        model (str): Model to use
        temperature (float): Temperature for response generation
        max_output_tokens (int): Maximum output tokens
        table_format (str): Format for tables
        include_actual_images (bool): Whether to include actual image data
        logger (logging.Logger): Logger

    Returns:
        dict: {
            "answer": str,
            "text_sources": list,
            "table_sources": list,
            "image_sources": list
        }
    """
    logger.info(f"Multimodal query with images and sources (metadata): {question}")

    try:
        # Retrieve relevant documents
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
        if include_actual_images and image_docs:
            contents = prepare_multimodal_contents_with_images(
                docs, question, include_actual_images=True
            )
        else:
            context = build_multimodal_context_with_images_metadata(
                docs, table_format=table_format, include_images=True
            )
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

        # Prepare sources (without base64 in the response for readability)
        text_sources = [
            {"content": doc.page_content, "metadata": doc.metadata} for doc in text_docs
        ]

        table_sources = [
            {
                "content": doc.page_content,  # Summary
                "metadata": {
                    k: v
                    for k, v in doc.metadata.items()
                    if k not in ["table_data", "table_csv"]  # Exclude large data
                },
                "table_markdown": doc.metadata.get("table_markdown"),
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

        logger.info(
            "Multimodal query with images and sources (metadata) completed successfully"
        )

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
        logger.error(f"Error during multimodal query with images and sources: {str(e)}")
        raise
