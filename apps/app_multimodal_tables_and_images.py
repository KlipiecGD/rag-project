import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
from google import genai
from langchain_core.retrievers import BaseRetriever
from langchain_chroma import Chroma

from src.vectorstore.vector_store import get_existing_vector_store
from src.vectorstore.retriever import get_retriever, get_reranker_retriever
from src.vectorstore.multimodal_retriever_with_tables_and_images import (
    build_multimodal_vectorstore_with_images,
)
from src.rag.multimodal_query_tables_and_images import (
    query_multimodal_rag_with_tables_and_images_metadata,
    query_multimodal_with_tables_and_images_sources_metadata,
)
from src.config.config import config
from src.logging_utils.logger import logger
from src.tracing.langfuse_client import initialize_langfuse
from src.client.client_setup import get_client
from src.llm_utils.streaming import stream_to_streamlit

from langchain_community.document_compressors import FlashrankRerank

_compressor = FlashrankRerank(
    top_n=config.rag_retriever["top_k"],
    model=config.rag_model.get("cross_encoder_model", "ms-marco-MiniLM-L-12-v2"),
)


st.set_page_config(
    page_title="IFC Annual Report 2024 - Multimodal AI Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def initialize_client_and_vectorstore() -> tuple[genai.Client, Chroma]:
    """
    Initialize the client and multimodal vector store (text + tables + images).
    Returns:
        tuple: (google_genai_client, vector_store)
    """
    # Initialize Langfuse and Google Client
    langfuse_client = initialize_langfuse()
    google_genai_client = get_client()

    # Multimodal vector store configuration
    collection_name = config.image_description.get(
        "collection_name", "ifc_annual_report_2024_multimodal_with_tables_and_images"
    )
    persist_directory = config.image_description.get(
        "persist_directory", "./chroma_multimodal_with_tables_and_images"
    )

    # Check if vector store exists
    if not os.path.exists(persist_directory):
        logger.info(
            "Vector store not found. Building new multimodal vector store with text, tables, and images..."
        )
        # Build multimodal vector store
        build_multimodal_vectorstore_with_images(
            pdf_path=config.loader.get("document_path"),
            collection_name=collection_name,
            persist_directory=persist_directory,
        )

    # Load the vector store
    vector_store = get_existing_vector_store(
        collection_name=collection_name, persist_directory=persist_directory
    )

    return google_genai_client, vector_store


@st.cache_resource
def create_retriever(_vector_store, mode: str, k: int) -> BaseRetriever:
    """
    Create a retriever based on mode and k value.
    Cached based on mode and k parameters.

    Args:
        _vector_store: The vector store (prefixed with _ to exclude from hashing)
        mode (str): 'normal' or 'rerank'
        k (int): Number of documents to retrieve (final count)

    Returns:
        BaseRetriever: The configured retriever
    """
    if mode == "rerank":
        k_initial = config.rag_retriever.get("top_k_initial", 20)
        retriever = get_reranker_retriever(
            _vector_store, k_initial=k_initial, n_final=k
        )
    else:
        retriever = get_retriever(_vector_store, k=k)

    return retriever


def display_source_documents(sources: dict) -> None:
    """
    Display source documents including text, tables, and images.
    Args:
        sources (dict): Dictionary with 'text_sources', 'table_sources', and 'image_sources'
    """
    with st.expander("📚 View Source Documents", expanded=False):
        # Text sources
        if sources.get("text_sources"):
            st.subheader("📄 Text Sources")
            for i, source in enumerate(sources["text_sources"], 1):
                st.markdown(f"**Text Source {i}**")
                content_preview = (
                    source["content"][:500] + "..."
                    if len(source["content"]) > 500
                    else source["content"]
                )
                st.markdown(f"> {content_preview}")

                if source.get("metadata"):
                    st.caption(
                        f"Page: {source['metadata'].get('page', 'N/A')}, "
                        f"Section: {source['metadata'].get('section', 'N/A')}"
                    )

                st.markdown("---")

        # Table sources
        if sources.get("table_sources"):
            st.subheader("📊 Table Sources")
            for i, source in enumerate(sources["table_sources"], 1):
                st.markdown(f"**Table {i}**")

                # Show table metadata
                metadata = source.get("metadata", {})
                st.caption(
                    f"Page: {metadata.get('page', 'N/A')}, "
                    f"Section: {metadata.get('section', 'N/A')}"
                )

                # Display table content (markdown format)
                table_markdown = source.get("table_markdown", source["content"])
                content_preview = (
                    table_markdown[:1000] + "..."
                    if len(table_markdown) > 1000
                    else table_markdown
                )
                st.markdown(content_preview)
                st.markdown("---")

        # Image sources
        if sources.get("image_sources"):
            st.subheader("🖼️ Image Sources")
            for i, source in enumerate(sources["image_sources"], 1):
                st.markdown(f"**Image {i}**")

                # Show image metadata
                metadata = source.get("metadata", {})
                st.caption(
                    f"Page: {metadata.get('page', 'N/A')}, "
                    f"Section: {metadata.get('section', 'N/A')}, "
                    f"Size: {metadata.get('width', 'N/A')}x{metadata.get('height', 'N/A')}"
                )

                # Display image description
                st.markdown(f"> {source['description']}")
                st.markdown("---")


def process_query(
    client,
    retriever,
    prompt: str,
    model: str,
    temperature: float,
    max_output_tokens: int,
    show_sources: bool,
    include_actual_images: bool,
) -> dict:
    """
    Process a user query and return the response.

    Args:
        client (genai.Client): Google GenAI client
        retriever: Document retriever
        prompt (str): User question
        model (str): Model name
        temperature (float): Temperature setting
        max_output_tokens (int): Maximum output tokens
        show_sources (bool): Whether to include sources
        include_actual_images (bool): Whether to include actual image data

    Returns:
        dict: Response with 'content' and optional 'sources'
    """
    try:
        if show_sources:
            result = query_multimodal_with_tables_and_images_sources_metadata(
                google_genai_client=client,
                retriever=retriever,
                question=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                table_format=config.table_description.get("table_format", "markdown"),
                include_actual_images=include_actual_images,
            )
            return {
                "content": result["answer"],
                "sources": {
                    "text_sources": result["text_sources"],
                    "table_sources": result["table_sources"],
                    "image_sources": result["image_sources"],
                },
            }
        else:
            response = query_multimodal_rag_with_tables_and_images_metadata(
                google_genai_client=client,
                retriever=retriever,
                question=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                table_format=config.table_description.get("table_format", "markdown"),
                include_actual_images=include_actual_images,
            )
            return {"content": response}

    except Exception as e:
        error_msg = f"Error generating response: {str(e)}"
        logger.error(error_msg)
        raise


def main():
    # Get mode from config
    mode = config.rag_retriever.get("mode", "normal")

    # Validate mode
    if mode not in ["normal", "rerank"]:
        st.warning(
            f"Invalid mode '{mode}' in config. Using 'normal' mode. Valid options: 'normal', 'rerank'"
        )
        mode = "normal"

    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "show_sources" not in st.session_state:
        st.session_state.show_sources = False

    if "include_actual_images" not in st.session_state:
        st.session_state.include_actual_images = True

    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None

    # Header
    st.title("📊 IFC Annual Report 2024 - Multimodal RAG Assistant with Images")
    mode_display = "Reranked Retrieval" if mode == "rerank" else "Standard Retrieval"
    st.markdown(
        f"Ask questions about the IFC Annual Report 2024 with support for text, tables, and images. "
        f"**Mode: {mode_display} (Multimodal with Tables and Images)**"
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        # Display current mode
        st.info(
            f"**Retrieval Mode:** {mode_display} (Multimodal with Tables and Images)"
        )

        # Model selection
        model = st.selectbox(
            "Model",
            ["gemini-2.5-flash", "gemini-2.0-flash-exp", "gemini-1.5-pro"],
            index=0,
        )

        # Temperature
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
            help="Higher values make output more random",
        )

        # Number of documents to retrieve
        if mode == "rerank":
            k_label = "Final documents (after reranking)"
            k_help = "Number of final documents after reranking (top_n_final)"
            k_default = config.rag_retriever.get("top_n_final", 5)
            k_max = 20

            k_initial = config.rag_retriever.get("top_k_initial", 20)
            st.caption(f"ℹ️ Initial retrieval: {k_initial} documents")
        else:
            k_label = "Documents to retrieve"
            k_help = (
                "Number of relevant document chunks to retrieve (text, tables, images)"
            )
            k_default = config.rag_retriever.get("top_k", 5)
            k_max = 10

        k = st.slider(
            k_label, min_value=1, max_value=k_max, value=k_default, help=k_help
        )

        # Max output tokens
        max_output_tokens = st.slider(
            "Max output tokens",
            min_value=100,
            value=3000,
            max_value=10000,
            help="Maximum number of tokens in the generated response",
        )

        # Show sources toggle
        show_sources = st.checkbox("Show source documents", value=False)
        st.session_state.show_sources = show_sources

        # Include actual images toggle
        include_actual_images = st.checkbox(
            "Include actual images in prompt",
            value=True,
            help="Send actual image data to the model (vision capability required)",
        )
        st.session_state.include_actual_images = include_actual_images

        st.markdown("---")

        # Example questions
        st.subheader("💡 Example Questions")
        example_questions = [
            "What is IFC's mission?",
            "Show me financial highlights from tables",
            "What charts or graphs show the investment trends?",
            "Describe any images related to financial performance.",
        ]

        for question in example_questions:
            if st.button(question, key=f"example_{question}", width="stretch"):
                st.session_state.pending_query = question
                st.rerun()

        st.markdown("---")

        # Clear chat button
        if st.button("🗑️ Clear Chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()

        # Stats
        st.markdown("---")
        st.subheader("📈 Session Stats")
        st.metric("Messages", int(len(st.session_state.messages) / 2))

    # Initialize client and vector store (cached)
    client, vector_store = initialize_client_and_vectorstore()

    if client is None or vector_store is None:
        st.error(
            "Failed to initialize the RAG system. Please check your configuration."
        )
        return

    # Create retriever with current k value
    retriever = create_retriever(vector_store, mode, k)

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Display sources if available
            if message["role"] == "assistant" and "sources" in message:
                display_source_documents(message["sources"])

    # Process pending query from example button
    if st.session_state.pending_query:
        prompt = st.session_state.pending_query
        st.session_state.pending_query = None

        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate assistant response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()

            try:
                with st.spinner("Thinking..."):
                    result = process_query(
                        client,
                        retriever,
                        prompt,
                        model,
                        temperature,
                        max_output_tokens,
                        show_sources,
                        include_actual_images,
                    )

                # Display response
                stream_to_streamlit(
                    result["content"],
                    response_placeholder,
                    delay=config.streaming_char.get("delay", 0.02),
                    stream_type=config.streaming.get("default_stream_type", "char"),
                )

                # Display sources if available
                if "sources" in result:
                    display_source_documents(result["sources"])

                # Save message
                message_data = {"role": "assistant", "content": result["content"]}
                if "sources" in result:
                    message_data["sources"] = result["sources"]

                st.session_state.messages.append(message_data)

            except Exception as e:
                error_msg = f"Error generating response: {str(e)}"
                st.error(error_msg)
                logger.error(error_msg)

        st.rerun()

    # Chat input
    if prompt := st.chat_input("Ask a question about the IFC Annual Report 2024..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate assistant response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            try:
                with st.spinner("Thinking..."):
                    result = process_query(
                        client,
                        retriever,
                        prompt,
                        model,
                        temperature,
                        max_output_tokens,
                        show_sources,
                        include_actual_images,
                    )

                # Display response
                stream_to_streamlit(
                    result["content"],
                    response_placeholder,
                    delay=config.streaming_char.get("delay", 0.02),
                    stream_type=config.streaming.get("default_stream_type", "char"),
                )

                # Display sources if available
                if "sources" in result:
                    display_source_documents(result["sources"])

                # Save message
                message_data = {"role": "assistant", "content": result["content"]}
                if "sources" in result:
                    message_data["sources"] = result["sources"]

                st.session_state.messages.append(message_data)

            except Exception as e:
                error_msg = f"Error generating response: {str(e)}"
                st.error(error_msg)
                logger.error(error_msg)


if __name__ == "__main__":
    main()
