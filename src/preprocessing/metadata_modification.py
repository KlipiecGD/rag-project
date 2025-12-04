import re
from collections import defaultdict
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from src.config.config import config


def roman_to_arabic(roman: str) -> int:
    """
    Convert Roman numeral to Arabic number
    Args:
        roman (str): Roman numeral string
    Returns:
        int: Arabic number
    """
    roman_values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}

    roman = roman.upper()
    total = 0
    prev_value = 0

    for char in reversed(roman):
        value = roman_values.get(char, 0)
        if value >= prev_value:
            total += value
        else:
            total -= value
        prev_value = value

    return total


def extract_section_title(text: str, match_end: int, max_lines: int = 2) -> str:
    """
    Extract section title that may span multiple lines.
    Looks for capitalized text following the SECTION marker.
    Args:
        text (str): Full text of the document page.
        match_end (int): End index of the SECTION match.
        max_lines (int): Maximum number of lines to consider for the title. Set to 2 for our particular pdf structure.
    Returns:
        str: Extracted section title.
    """
    # Get text after the match
    remaining_text = text[match_end:]
    lines = remaining_text.split("\n")

    title_parts = []

    for i, line in enumerate(lines[:max_lines]):
        line = line.strip()

        # Skip empty lines
        if not line:
            continue

        # Check if line is uppercase
        if line == line.upper():
            title_parts.append(line)
        else:
            break

    # Join all title parts
    full_title = " ".join(title_parts)

    return full_title


def extract_sections_and_enrich_docs(
    docs: list[Document],
) -> tuple[list[Document], dict]:
    """
    Extract sections from IFC PDF and enrich document metadata.
    Handles multi-line section titles and multiple sections on a single page.
    Creates separate document chunks for each section found on a page.
    Args:
        docs (list[Document]): List of document pages.
    Returns:
        tuple: (List of documents with enriched metadata, Dictionary mapping section names to document indices)
    """
    # Pattern matches SECTION + Roman numerals + [. or :] at line boundaries
    pattern = r"(?:^|\n)\s*SECTION\s+([IVXLCDM]+)[.:]?"

    curr_section = "INTRODUCTION"
    curr_section_number = 0
    section_dict = defaultdict(list)
    new_docs = []

    for i, doc in enumerate(docs):
        text = doc.page_content
        page_num = doc.metadata.get("page")

        # Find all section headers on this page
        matches = list(re.finditer(pattern, text, flags=re.IGNORECASE | re.MULTILINE))

        if matches:
            # Handle content before first section on this page
            first_match_start = matches[0].start()
            if first_match_start > 0:
                pre_section_content = text[:first_match_start].strip()
                if pre_section_content:
                    # This belongs to the previous section
                    new_doc = Document(
                        page_content=pre_section_content,
                        metadata={
                            "section": curr_section,
                            "section_number": curr_section_number,
                            "page": page_num,
                        },
                    )
                    section_dict[curr_section].append(len(new_docs))
                    new_docs.append(new_doc)

            # Process each section on this page
            for idx, m in enumerate(matches):
                # Normalize Roman numeral to uppercase
                roman = m.group(1).upper()

                # Correct common OCR misreads
                if roman in ("L", "I"):
                    roman = "I"
                elif roman == "II" or roman == "ll":
                    roman = "II"

                # Convert to Arabic number
                arabic_number = roman_to_arabic(roman)

                # Extract multi-line section title
                section_title = extract_section_title(text, m.end(), max_lines=2)

                # Build full section name
                if section_title:
                    curr_section = f"SECTION {roman}. {section_title}"
                else:
                    curr_section = f"SECTION {roman}"

                curr_section_number = arabic_number

                print(
                    f"Found: {curr_section} (Section {arabic_number}) on page {page_num}"
                )

                # Extract content for this section
                start_pos = m.start()
                end_pos = (
                    matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
                )
                section_content = text[start_pos:end_pos].strip()

                if section_content:
                    # Create new document for this section
                    new_doc = Document(
                        page_content=section_content,
                        metadata={
                            "section": curr_section,
                            "section_number": curr_section_number,
                            "page": page_num,
                        },
                    )

                    section_dict[curr_section].append(len(new_docs))
                    new_docs.append(new_doc)
        else:
            # No new section on this page - entire page belongs to current section
            doc.metadata.update(
                {
                    "section": curr_section,
                    "section_number": curr_section_number,
                }
            )

            section_dict[curr_section].append(len(new_docs))
            new_docs.append(doc)

    return new_docs, section_dict


def get_section_info_by_page_from_docs(
    page_num: int, enriched_docs: list[Document]
) -> dict:
    """
    Find section name and number based on page number from enriched documents.
    Args:
        page_num (int): Page number to search for.
        enriched_docs (list[Document]): List of enriched documents.
    Returns:
        dict: Section information {'section': str, 'section_number': int} or None if not found.
    """
    for doc in enriched_docs:
        if doc.metadata.get("page") == page_num:
            return {
                "section": doc.metadata.get("section"),
                "section_number": doc.metadata.get("section_number"),
            }
    return None


def clean_metadata(
    docs: list[Document], keys: list[str] = config.vector_store.get("metadata_keys", [])
) -> list[Document]:
    """
    Clean metadata fields by keeping only relevant keys.
    Args:
        docs (list[Document]): List of documents with metadata.
        keys (list[str]): List of metadata keys to retain.
    Returns:
        list[Document]: List of documents with cleaned metadata.
    """
    relevant_keys = set(keys)
    for doc in docs:
        doc.metadata = {k: v for k, v in doc.metadata.items() if k in relevant_keys}
    return docs


# if __name__ == "__main__":
#     # Example usage
#     loader = PyMuPDFLoader(file_path="documents/ifc-annual-report-2024-financials.pdf")
#     documents = loader.load()

#     # Extract sections and enrich metadata
#     enriched_docs, sections = extract_sections_and_enrich_docs(documents)

#     # Example: Find section info for a specific page
#     page_to_search = 5
#     section_info = get_section_info_by_page_from_docs(page_to_search, enriched_docs)
#     if section_info:
#         print(f"\nPage {page_to_search} belongs to:")
#         print(f"  Section: {section_info['section']}")
#         print(f"  Section Number: {section_info['section_number']}")

#     # Clean metadata
#     cleaned_docs = clean_metadata(enriched_docs)

#     # Output results for verification
#     print("\nFirst 5 documents:")
#     for doc in cleaned_docs[:5]:
#         print(doc.metadata)

#     # Print section distribution
#     print("\nSection Distribution:")
#     for section_name, doc_indices in sections.items():
#         print(f"{section_name}: {len(doc_indices)} chunks")
