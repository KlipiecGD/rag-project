import pdfplumber
import pandas as pd
from typing import Optional
from google import genai

from src.logging_utils.logger import logger
from src.client.client_setup import get_client
from src.config.config import config
from src.prompts.prompts_loader import prompt_loader


class TableExtractor:
    """Extract tables from PDFs with context and summaries."""

    def __init__(self, llm_client: Optional[genai.Client] = None) -> None:
        """
        Initialize TableExtractor with LLM client.
        Args:
            llm_client (Optional[genai.Client]): Optional Google GenAI client for LLM interactions
        """
        self.client = llm_client or get_client()

    def extract_tables_from_pdf(self, pdf_path: str) -> list[dict]:
        """
        Extract all tables from PDF with surrounding context.

        Args:
            pdf_path (str): Path to PDF file

        Returns:
            list[dict]: List of table dictionaries with data, context, and metadata
        """
        tables = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    # Extract tables from page
                    page_tables = page.extract_tables()

                    if not page_tables:
                        continue

                    # Get full page text for context
                    page_text = page.extract_text() or ""

                    for table_idx, table_data in enumerate(page_tables):
                        if not table_data or len(table_data) < 2:
                            continue

                        try:
                            # Convert to DataFrame
                            df = self._table_to_dataframe(table_data)

                            if df.empty:
                                continue

                            # Generate table ID
                            table_id = f"table_{page_num}_{table_idx}"

                            # Extract context around table
                            context = self._extract_table_context(page_text, table_data)

                            # Generate summary using LLM
                            summary = self._generate_table_summary(df, context)

                            # Store table info with serializable data
                            table_info = {
                                "id": table_id,
                                "page": page_num,
                                "table_index": table_idx,
                                "summary": summary,
                                "context": context,
                                "num_rows": len(df),
                                "num_cols": len(df.columns),
                                "columns": df.columns.tolist(),
                                "table_data": df.to_dict(orient="records"),
                                "table_markdown": df.to_markdown(index=False),
                                "table_csv": df.to_csv(index=False),
                            }

                            tables.append(table_info)
                            logger.info(
                                f"Extracted table {table_id} from page {page_num}"
                            )

                        except Exception as e:
                            logger.warning(
                                f"Failed to process table on page {page_num}: {e}"
                            )
                            continue

            logger.info(f"Extracted {len(tables)} tables from {pdf_path}")
            return tables

        except Exception as e:
            logger.error(f"Error extracting tables: {e}")
            return []

    def _table_to_dataframe(self, table_data: list[list]) -> pd.DataFrame:
        """
        Convert raw table data to pandas DataFrame.
        Args:
            table_data (list[list]): Raw table data from pdfplumber
        Returns:
            pd.DataFrame: Cleaned DataFrame representation of the table"""
        if not table_data or len(table_data) < 2:
            return pd.DataFrame()

        # Create headers - first row is already data in most cases
        headers = [f"Column_{i}" for i in range(len(max(table_data, key=len)))]
        rows = table_data[0:]

        # Create DataFrame
        df = pd.DataFrame(rows, columns=headers)

        # Clean data
        df = df.map(lambda x: str(x).strip() if pd.notna(x) and x else "")

        # Remove completely empty rows
        df = df[df.astype(bool).any(axis=1)]

        return df

    def _extract_table_context(
        self,
        page_text: str,
        table_data: list[list],
        context_chars: int = config.table_description.get("context_chars", 300),
    ) -> str:
        """
        Extract text context around the table.
        Args:
            page_text (str): Full text of the PDF page
            table_data (list[list]): Raw table data
            context_chars (int): Number of characters to extract before the table
        Returns:
            str: Extracted context text
        """
        if not table_data or not table_data[0]:
            return "No context available"

        # Get first cell to find position
        first_cell = str(table_data[0][0])[:50] if table_data[0][0] else ""

        if first_cell:
            pos = page_text.find(first_cell)

            if pos > 0:
                # Get text before table
                start = max(0, pos - context_chars)
                context_before = page_text[start:pos].strip()

                return f"Context: {context_before}"

        return "No context available"

    def _generate_table_summary(
        self,
        df: pd.DataFrame,
        context: str,
        num_rows: int = config.table_description.get("num_rows", 30),
    ) -> str:
        """
        Generate natural language summary of table using LLM.
        Args:
            df (pd.DataFrame): DataFrame of the table
            context (str): Surrounding context text
        Returns:
            str: Generated summary of the table
        """
        try:
            # Convert table to markdown for LLM
            table_markdown = df.head(num_rows).to_markdown(index=False)

            prompt = prompt_loader.get_table_description_prompt(
                context=context, table_markdown=table_markdown
            )

            response = self.client.models.generate_content(
                model=config.rag_model.get("vision_model", "gemini-2.5-flash"),
                contents=prompt,
            )

            summary = response.text.strip()
            return summary

        except Exception as e:
            logger.warning(f"Failed to generate table summary: {e}")
            # Fallback summary
            return f"Table with {len(df)} rows and {len(df.columns)} columns: {', '.join(df.columns.tolist()[:5])}"


# if __name__ == "__main__":
#     # Test extraction
#     extractor = TableExtractor()
#     pdf_path = config.loader.get("document_path")
#     tables = extractor.extract_tables_from_pdf(pdf_path)

#     print(f"\nExtracted {len(tables)} tables")
#     for table in tables[:3]:
#         print(f"\n{table['id']}:")
#         print(f"  Page: {table['page']}")
#         print(f"  Summary: {table['summary']}")
#         print(f"  Shape: {table['num_rows']} x {table['num_cols']}")
#         print(f"  Columns: {table['columns']}")
