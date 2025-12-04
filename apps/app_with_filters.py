import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
from google import genai
from langchain_core.retrievers import BaseRetriever
from langchain_chroma import Chroma

from src.document_loader.document_loader import load_document
from src.preprocessing.recursive_text_splitter import recursive_documents_split
from src.vectorstore.vector_store import (
    create_vector_store,
    add_documents_to_vector_store,
    get_existing_vector_store,
)
from src.vectorstore.retriever import (
    get_retriever,
    get_reranker_retriever,
    get_retriever_with_filters,
    get_reranker_retriever_with_filters,
)
from src.rag.query import query_documents, query_with_sources
from src.llm_utils.extract_metadata_from_query import extract_metadata_from_query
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
    page_title="IFC Annual Report 2024 - AI Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
@st.cache_resource
def initialize_client_and_vectorstore() -> tuple[genai.Client, Chroma]:
    """
    Initialize the client and vector store.
    Returns:
        tuple: (google_genai_client, vector_store)
    """
    # Initialize Langfuse and Google Client
    langfuse_client = initialize_langfuse()
    google_genai_client = get_client()

    if not os.path.exists(
        config.vector_store.get("persist_directory", "./chroma_ifc_annual_report")
    ):
        logger.info("Vector store not found. Building new vector store...")
        documents = load_document(
            path=config.loader.get(
                "document_path",
            ),
            loader_type=config.loader.get("type", "pypdf"),
        )
        texts = recursive_documents_split(
            documents,
            chunk_size=config.splitter.get("chunk_size", 1000),
            chunk_overlap=config.splitter.get("chunk_overlap", 200),
        )

        vector_store = create_vector_store(
            collection_name=config.vector_store.get(
                "collection_name", "ifc_annual_report_2024"
            ),
            persist_directory=config.vector_store.get(
                "persist_directory", "./chroma_ifc_annual_report"
            ),
        )
        ids = add_documents_to_vector_store(
            vector_store, texts, batch_size=config.vector_store.get("batch_size", 250)
        )

    else:
        logger.info("Loading existing vector store...")
        vector_store = get_existing_vector_store(
            collection_name=config.vector_store.get(
                "collection_name", "ifc_annual_report_2024"
            ),
            persist_directory=config.vector_store.get(
                "persist_directory", "./chroma_ifc_annual_report"
            ),
        )

    return google_genai_client, vector_store


@st.cache_resource
def create_retriever(
    _vector_store,
    mode: str,
    k: int,
    start_page: int = None,
    end_page: int = None,
    section_numbers: list[int] = None,
) -> BaseRetriever:
    """
    Create a retriever based on mode and k value, with optional metadata filters.
    Cached based on mode, k, and filter parameters.

    Args:
        _vector_store: The vector store (prefixed with _ to exclude from hashing)
        mode (str): 'normal' or 'rerank'
        k (int): Number of documents to retrieve (final count)
        start_page (int, optional): Start page for filtering
        end_page (int, optional): End page for filtering
        section_numbers (list[int], optional): Section numbers for filtering

    Returns:
        BaseRetriever: The configured retriever
    """
    # Check if filters are provided
    has_filters = (
        start_page is not None or end_page is not None or section_numbers is not None
    )

    if mode == "rerank":
        k_initial = config.rag_retriever.get("top_k_initial", 20)
        if has_filters:
            retriever = get_reranker_retriever_with_filters(
                _vector_store,
                start_page=start_page,
                end_page=end_page,
                section_numbers=section_numbers,
                k_initial=k_initial,
                n_final=k,
            )
        else:
            retriever = get_reranker_retriever(
                _vector_store, k_initial=k_initial, n_final=k
            )
    else:
        if has_filters:
            retriever = get_retriever_with_filters(
                _vector_store,
                start_page=start_page,
                end_page=end_page,
                section_numbers=section_numbers,
                k=k,
            )
        else:
            retriever = get_retriever(_vector_store, k=k)

    return retriever


def display_source_documents(sources: list[dict]) -> None:
    """
    Display source documents in an expandable section using native Streamlit components.
    Args:
        sources (list[dict]): List of source documents with 'content' and optional 'metadata'.
    """
    with st.expander("📚 View Source Documents", expanded=False):
        for i, source in enumerate(sources, 1):
            st.markdown(f"**Source {i}**")

            content_preview = source["content"][:500] + "..."
            st.markdown(f"> {content_preview}")

            if source.get("metadata"):
                st.caption(f"Metadata: {source['metadata']}")

            st.markdown("---")


def process_query(
    client,
    vector_store,
    mode,
    k,
    prompt: str,
    model: str,
    temperature: float,
    max_output_tokens: int,
    show_sources: bool,
) -> dict:
    """
    Process a user query and return the response.
    Automatically extracts metadata filters from the query.

    Args:
        client (genai.Client): Google GenAI client
        vector_store: Vector store for retrieval
        mode (str): Retrieval mode ('normal' or 'rerank')
        k (int): Number of documents to retrieve
        prompt (str): User question
        model (str): Model name
        temperature (float): Temperature setting
        max_output_tokens (int): Maximum output tokens
        show_sources (bool): Whether to include sources

    Returns:
        dict: Response with 'content' and optional 'sources'
    """
    try:
        # Extract metadata filters from query
        start_page = None
        end_page = None
        section_numbers = None

        try:
            query_filter = extract_metadata_from_query(prompt)
            start_page = query_filter.start_page
            end_page = query_filter.end_page
            section_numbers = query_filter.section_numbers

            # Log extracted filters
            if start_page or end_page or section_numbers:
                logger.info(
                    f"Extracted filters - Start: {start_page}, End: {end_page}, Sections: {section_numbers}"
                )
        except Exception as e:
            logger.warning(f"Failed to extract metadata from query: {e}")

        # Create retriever with filters
        retriever = create_retriever(
            vector_store, mode, k, start_page, end_page, section_numbers
        )

        if show_sources:
            result = query_with_sources(
                google_genai_client=client,
                retriever=retriever,
                question=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            return {"content": result["answer"], "sources": result["sources"]}
        else:
            response = query_documents(
                google_genai_client=client,
                retriever=retriever,
                question=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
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

    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None

    # Header
    st.title("📊 IFC Annual Report 2024 - RAG AI Assistant")
    mode_display = (
        "🔄 Reranked Retrieval" if mode == "rerank" else "🎯 Standard Retrieval"
    )
    st.markdown(
        f"Ask questions about the IFC Annual Report 2024 and get AI-powered answers. **Mode: {mode_display}**"
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        # Display current mode
        st.info(f"**Retrieval Mode:** {mode_display}")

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

        # Number of documents to retrieve - label and help text depend on mode
        if mode == "rerank":
            k_label = "Final documents (after reranking)"
            k_help = "Number of final documents after reranking (top_n_final)"
            k_default = config.rag_retriever.get("top_n_final", 5)
            k_max = 20

            # Also show k_initial info
            k_initial = config.rag_retriever.get("top_k_initial", 20)
            st.caption(f"ℹ️ Initial retrieval: {k_initial} documents")
        else:
            k_label = "Documents to retrieve"
            k_help = "Number of relevant document chunks to retrieve"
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

        st.markdown("---")

        # Example questions
        st.subheader("💡 Example Questions")
        example_questions = [
            "What is IFC's mission?",
            "How many member countries does IFC have?",
            "What are IFC's main investment sectors?",
        ]

        for question in example_questions:
            if st.button(question, key=f"example_{question}", use_container_width=True):
                st.session_state.pending_query = question
                st.rerun()

        st.markdown("---")

        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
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
                        vector_store,
                        mode,
                        k,
                        prompt,
                        model,
                        temperature,
                        max_output_tokens,
                        show_sources,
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
                        vector_store,
                        mode,
                        k,
                        prompt,
                        model,
                        temperature,
                        max_output_tokens,
                        show_sources,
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
