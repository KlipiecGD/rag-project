from google.genai.types import GenerateContentConfig

from src.config.safety_settings import SAFETY_SETTINGS
from src.config.config import config
from src.client.client_setup import get_client
from src.structured_outputs.outputs import QueryFilter
from src.prompts.prompts_loader import prompt_loader
from src.logging_utils.logger import logger


def extract_metadata_from_query(user_query: str) -> QueryFilter:
    """
    Extracts metadata such as start_page, end_page, and section_number from the user query
    using a language model.
    Args:
        user_query (str): The user's query string.
    Returns:
        QueryFilter: An object containing the extracted metadata.
    """
    client = get_client()
    query_filter_prompt = prompt_loader.get_query_filter_prompt(user_query)
    logger.info(f"Extracting metadata from query: {user_query}")
    logger.debug(f"Using prompt: {query_filter_prompt}")

    try:
        response = client.models.generate_content(
            model=config.rag_model.get("name", "gemini-2.5-flash"),
            contents=query_filter_prompt,
            config=GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=QueryFilter.model_json_schema(),
                system_instruction=prompt_loader.get_query_filter_system_prompt(),
                safety_settings=SAFETY_SETTINGS,
            ),
        )
        response = QueryFilter.model_validate_json(response.text)
    except Exception as e:
        logger.error(f"Error extracting metadata from query: {e}")
        return {}

    return response


if __name__ == "__main__":
    # Example usage
    user_query = "Find info on pages from 10 to 20 in Section III or 4."
    metadata = extract_metadata_from_query(user_query)
    page_start = metadata.start_page
    page_end = metadata.end_page
    section_numbers = metadata.section_numbers
    print(
        f"Extracted Metadata - Start Page: {page_start}, End Page: {page_end}, Section Numbers: {section_numbers}"
    )
