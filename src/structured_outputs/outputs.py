from pydantic import BaseModel, Field
from typing import Optional


class QueryFilter(BaseModel):
    """Extracted filters from user query for document search"""

    start_page: Optional[int] = Field(
        None, description="Starting page number if specified by user"
    )
    end_page: Optional[int] = Field(
        None, description="Ending page number if specified by user"
    )
    section_numbers: Optional[list[int]] = Field(
        None,
        description="Section numbers (Arabic numeral) if specified by user. Extract from Roman numerals (I=1, II=2, III=3, etc.) or Arabic numbers",
    )
