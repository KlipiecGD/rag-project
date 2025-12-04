import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
from google import genai

from src.vectorstore.multimodal_redis_rag import MultimodalRedisRAG
from src.rag.multimodal_query_redis import (
    query_multimodal_rag_with_images,
    query_multimodal_with_images_and_sources,
)
from src.config.config import config
from src.logging_utils.logger import logger
from src.client.client_setup import get_client
from src.llm_utils.streaming import stream_to_streamlit
from src.llm_utils.extract_metadata_from_query import extract_metadata_from_query
from src.llm_utils.page_numbers_handler import get_page_range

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
def initialize_client_and_retriever() -> tuple[genai.Client, object]:
    """
    Initialize the client and multimodal retriever with Redis.
    Automatically builds system if Redis is empty.

    Returns:
        tuple: (google_genai_client, multimodal_retriever)
    """
    # Initialize Google Client
    google_genai_client = get_client()

    # Initialize MultimodalRedisRAG
    rag_system = MultimodalRedisRAG(
        redis_url=config.document_store.get("redis_url", "redis://localhost:6379"),
        collection_name=config.document_store.get(
            "collection_name", "multimodal_rag_redis_with_imagesv2"
        ),
        persist_directory=config.document_store.get(
            "persist_directory", "./chroma_multimodal_redis_with_imagesv2"
        ),
    )

    # Check if Redis has documents
    try:
        redis_keys = list(rag_system.docstore.yield_keys())
        redis_doc_count = len(redis_keys)
        logger.info(f"Redis docstore contains {redis_doc_count} documents")
    except Exception as e:
        logger.error(f"Failed to check Redis: {e}")
        redis_doc_count = 0

    # If Redis is empty, build the system
    if redis_doc_count == 0:
        logger.warning("Redis is empty! Building multimodal RAG system...")

        pdf_path = config.loader.get("document_path")

        try:
            retriever = rag_system.build_system(pdf_path)
            logger.info("✅ Successfully built multimodal RAG system")
            return google_genai_client, retriever
        except Exception as e:
            logger.error(f"Failed to build system: {e}")
            raise

    # Redis has documents - just load the retriever
    try:
        retriever = rag_system.get_existing_retriever(
            k=config.rag_retriever.get("top_k", 5)
        )
        logger.info("Loaded existing multimodal retriever from Redis")
        return google_genai_client, rag_system
    except Exception as e:
        logger.error(f"Could not load existing retriever: {e}")
        raise


def get_retriever_with_filters(
    rag_system: MultimodalRedisRAG,
    k: int,
    start_page: int = None,
    end_page: int = None,
    section_numbers: list[int] = None,
):
    """
    Get a retriever with optional metadata filters.

    Args:
        rag_system: MultimodalRedisRAG instance
        k (int): Number of documents to retrieve
        start_page (int, optional): Start page for filtering
        end_page (int, optional): End page for filtering
        section_numbers (list[int], optional): Section numbers for filtering

    Returns:
        Retriever with configured filters
    """
    # Get base retriever
    retriever = rag_system.get_existing_retriever(k=k)

    # Check if filters are provided
    has_filters = (
        start_page is not None or end_page is not None or section_numbers is not None
    )

    if has_filters:
        # Build filter dictionary
        page_numbers = get_page_range(start_page, end_page)
        page_filter = {"page": {"$in": page_numbers}}

        if section_numbers is not None:
            section_filter = {"section_number": {"$in": section_numbers}}
            filters = {"$and": [page_filter, section_filter]}
        else:
            filters = page_filter

        # Update retriever's search kwargs with filters
        retriever.search_kwargs = {"k": k, "filter": filters}
        logger.info(
            f"Applied filters: pages {start_page}-{end_page}, sections {section_numbers}"
        )
    else:
        # No filters, just update k
        retriever.search_kwargs = {"k": k}
        logger.info(f"No filters applied, k = {k}")

    return retriever


def display_source_documents(sources: dict) -> None:
    """
    Display source documents including text, tables, and images.
    Args:
        sources (dict): Dictionary with 'text_sources', 'table_sources', 'image_sources'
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
                        f"Page: {source['metadata'].get('page', 'N/A')}, Section: {source['metadata'].get('section', 'N/A')}"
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
                    f"Page: {metadata.get('page', 'N/A')}, Section: {metadata.get('section', 'N/A')}"
                )

                # Display table content (markdown format)
                content_preview = (
                    source["content"][:1000] + "..."
                    if len(source["content"]) > 1000
                    else source["content"]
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

                # Show description
                st.markdown(f"**Description:** {source['description']}")
                st.markdown("---")


def process_query(
    client: genai.Client,
    rag_system: MultimodalRedisRAG,
    k: int,
    prompt: str,
    model: str,
    temperature: float,
    max_output_tokens: int,
    show_sources: bool,
    include_images: bool,
) -> dict:
    """
    Process a user query and return the response.
    Automatically extracts metadata filters from the query.

    Args:
        client: Google GenAI client
        rag_system: MultimodalRedisRAG instance
        k: Number of documents to retrieve
        prompt: User question
        model: Model name
        temperature: Temperature setting
        max_output_tokens: Maximum output tokens
        show_sources: Whether to include sources
        include_images: Whether to include actual images in the prompt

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
        retriever = get_retriever_with_filters(
            rag_system, k, start_page, end_page, section_numbers
        )

        if show_sources:
            result = query_multimodal_with_images_and_sources(
                google_genai_client=client,
                retriever=retriever,
                question=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                include_images=include_images,
                logger=logger,
            )
            return {
                "content": result["answer"],
                "sources": {
                    "text_sources": result["text_sources"],
                    "table_sources": result["table_sources"],
                    "image_sources": result["image_sources"],
                },
                "stats": result["stats"],
            }
        else:
            response = query_multimodal_rag_with_images(
                google_genai_client=client,
                retriever=retriever,
                question=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                include_images=include_images,
                logger=logger,
            )
            return {"content": response}

    except Exception as e:
        error_msg = f"Error generating response: {str(e)}"
        logger.error(error_msg)
        import traceback

        logger.error(traceback.format_exc())
        raise


def main():
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "show_sources" not in st.session_state:
        st.session_state.show_sources = False

    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None

    # Header
    st.title("📊 IFC Annual Report 2024 - Multimodal RAG Assistant")
    st.markdown(
        "Ask questions about the IFC Annual Report 2024 with support for text, tables, and images. **Mode: 🔍 Multimodal Retrieval (Redis)**"
    )
    st.info(
        "💡 **Tip:** You can filter by page numbers (e.g., 'pages 10-20') or sections (e.g., 'Section III') in your queries!"
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        # Display current mode
        st.info("**Retrieval Mode:** Multimodal (Redis)")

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
        k = st.slider(
            "Documents to retrieve",
            min_value=1,
            max_value=15,
            value=config.rag_retriever.get("top_k", 5),
            help="Number of relevant document chunks to retrieve (includes text, tables, and images)",
        )

        # Max output tokens
        max_output_tokens = st.slider(
            "Max output tokens",
            min_value=100,
            value=3000,
            max_value=10000,
            help="Maximum number of tokens in the generated response",
        )

        # Include images toggle
        include_images = st.checkbox(
            "Include images in prompt",
            value=True,
            help="If enabled, actual images will be sent to the model (requires vision model)",
        )

        # Show sources toggle
        show_sources = st.checkbox("Show source documents", value=False)
        st.session_state.show_sources = show_sources

        st.markdown("---")

        # Example questions
        st.subheader("💡 Example Questions")
        example_questions = [
            "What is IFC's mission?",
            "Show me financial highlights from tables",
            "What's in Section III on pages 20-30?",
            "Find information in Section 2",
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

    # Initialize system (cached)
    try:
        client, rag_system = initialize_client_and_retriever()
    except Exception as e:
        st.error(f"Failed to initialize the RAG system: {str(e)}")
        st.info("Make sure Redis is running and accessible at the configured URL.")
        logger.error(f"System initialization error: {e}")
        import traceback

        st.code(traceback.format_exc())
        return

    if client is None or rag_system is None:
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

                # Display stats if available
                if "stats" in message:
                    stats = message["stats"]
                    st.caption(
                        f"📊 Retrieved: {stats['num_text']} text chunks, "
                        f"{stats['num_tables']} tables, {stats['num_images']} images"
                    )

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
                        rag_system,
                        k,
                        prompt,
                        model,
                        temperature,
                        max_output_tokens,
                        show_sources,
                        include_images,
                    )

                # Check if we got a valid result
                if not result or "content" not in result:
                    st.error("No response generated")
                    logger.error(f"Invalid result: {result}")
                else:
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

                        # Display stats
                        if "stats" in result:
                            stats = result["stats"]
                            st.caption(
                                f"📊 Retrieved: {stats['num_text']} text chunks, "
                                f"{stats['num_tables']} tables, {stats['num_images']} images"
                            )

                    # Save message
                    message_data = {"role": "assistant", "content": result["content"]}
                    if "sources" in result:
                        message_data["sources"] = result["sources"]
                    if "stats" in result:
                        message_data["stats"] = result["stats"]

                    st.session_state.messages.append(message_data)

            except Exception as e:
                error_msg = f"Error generating response: {str(e)}"
                st.error(error_msg)
                st.error(f"Details: {type(e).__name__}")
                logger.error(error_msg)
                import traceback

                logger.error(traceback.format_exc())
                st.code(traceback.format_exc())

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
                        rag_system,
                        k,
                        prompt,
                        model,
                        temperature,
                        max_output_tokens,
                        show_sources,
                        include_images,
                    )

                # Check if we got a valid result
                if not result or "content" not in result:
                    st.error("No response generated")
                    logger.error(f"Invalid result: {result}")
                else:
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

                        # Display stats
                        if "stats" in result:
                            stats = result["stats"]
                            st.caption(
                                f"📊 Retrieved: {stats['num_text']} text chunks, "
                                f"{stats['num_tables']} tables, {stats['num_images']} images"
                            )

                    # Save message
                    message_data = {"role": "assistant", "content": result["content"]}
                    if "sources" in result:
                        message_data["sources"] = result["sources"]
                    if "stats" in result:
                        message_data["stats"] = result["stats"]

                    st.session_state.messages.append(message_data)

            except Exception as e:
                error_msg = f"Error generating response: {str(e)}"
                st.error(error_msg)
                st.error(f"Details: {type(e).__name__}")
                logger.error(error_msg)
                import traceback

                logger.error(traceback.format_exc())
                st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
