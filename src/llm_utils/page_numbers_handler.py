from typing import Optional

from src.config.config import config


def get_page_range(
    start_page: Optional[int] = None, end_page: Optional[int] = None
) -> list[int]:
    """
    Get a list of page numbers based on the provided start and end pages.
    If start_page or end_page is None, use defaults from config.
    Args:
        start_page (int, optional): The starting page number.
        end_page (int, optional): The ending page number.
    Returns:
        list[int]: List of page numbers in the specified range.
    """
    if start_page is not None and end_page is not None and end_page >= start_page:
        return list(range(start_page, end_page + 1))
    if start_page is not None and end_page is None:
        return list(range(start_page, config.loader.get("end_page", 146) + 1))
    if start_page is None and end_page is not None:
        return list(range(config.loader.get("start_page", 0), end_page + 1))
    return list(
        range(
            config.loader.get("start_page", 0), config.loader.get("end_page", 146) + 1
        )
    )
