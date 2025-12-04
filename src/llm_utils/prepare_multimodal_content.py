from src.prompts.prompts_loader import prompt_loader


def build_multimodal_context_with_images(docs: list) -> str:
    """
    Build context string from documents including text, tables, and image descriptions.

    Args:
        docs (list): Retrieved documents (text, tables, images)

    Returns:
        str: Formatted context string
    """
    context_parts = []

    for i, doc in enumerate(docs, 1):
        doc_type = doc.metadata.get("type", "text")
        page = doc.metadata.get("page", "N/A")
        section = doc.metadata.get("section", "N/A")

        if doc_type == "text":
            context_parts.append(f"[TEXT {i}] (Page {page}, Section: {section})")
            context_parts.append(doc.page_content)
            context_parts.append("")

        elif doc_type == "table":
            context_parts.append(f"[TABLE {i}] (Page {page}, Section: {section})")
            context_parts.append(doc.page_content)
            context_parts.append("")

        elif doc_type == "image":
            context_parts.append(f"[IMAGE {i}] (Page {page}, Section: {section})")
            context_parts.append(
                f"Image size: {doc.metadata.get('width')}x{doc.metadata.get('height')}"
            )
            context_parts.append(f"Description: {doc.page_content}")
            context_parts.append("")

    return "\n".join(context_parts)


def prepare_multimodal_contents(docs: list, question: str) -> list:
    """
    Prepare contents for Gemini API including text, tables, and images.

    Args:
        docs (list): Retrieved documents
        question (str): User question

    Returns:
        list: Contents list for Gemini API with text and inline images
    """
    # Build text context (text + tables + image descriptions)
    text_context = build_multimodal_context_with_images(docs)

    # Create prompt with context
    prompt_text = prompt_loader.get_multimodal_prompt(
        context=text_context, question=question
    )

    # Start with text content
    contents = [{"role": "user", "parts": [{"text": prompt_text}]}]

    # Add images as inline data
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

    return contents
