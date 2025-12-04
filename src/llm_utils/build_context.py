from langchain_core.documents import Document

from src.config.config import config
from src.logging_utils.logger import logger


def build_context(retrieved_docs: list[Document]) -> str:
    """
    Build context string for simple rag

    Args:
        retrieved_docs: List of retrieved document objects.
    Returns:
        str: Context string.
    """
    return "\n\n".join([doc.page_content for doc in retrieved_docs])


def build_multimodal_context(
    retrieved_docs: list[Document],
    table_format: str = config.table_description.get("table_format", "markdown"),
) -> str:
    """
    Build context string combining text chunks and tables from metadata.

    Args:
        retrieved_docs: Retrieved documents (text + table documents)
        table_format: Format for tables ('markdown', 'csv', 'natural')

    Returns:
        Formatted context string
    """
    context_parts = []
    text_count = 0
    table_count = 0

    for doc in retrieved_docs:
        if doc.metadata.get("type") == "table":
            # This is a table document - extract from metadata
            table_count += 1

            context_parts.append(f"\n{'=' * 60}")
            context_parts.append(f"[Table {table_count}] {doc.page_content}")
            context_parts.append(
                f"Page: {doc.metadata.get('page')}, "
                f"Rows: {doc.metadata.get('num_rows')}, "
                f"Columns: {doc.metadata.get('num_cols')}"
            )
            context_parts.append(f"{'=' * 60}\n")

            if table_format == "csv":
                table_str = doc.metadata.get("table_csv", "")
            elif table_format == "markdown":
                table_str = doc.metadata.get("table_markdown", "")
            else:  # markdown by default
                table_str = doc.metadata.get("table_markdown", "")

            context_parts.append(table_str)

            # Add context if available
            if doc.metadata.get("context"):
                context_parts.append(f"\n{doc.metadata['context']}...")
        else:
            # Regular text chunk
            text_count += 1
            context_parts.append(f"[Text Source {text_count}]\n{doc.page_content}")

    logger.info(f"Built context with {text_count} text chunks and {table_count} tables")
    return "\n\n".join(context_parts)
