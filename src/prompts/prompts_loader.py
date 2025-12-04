import yaml
from pathlib import Path
from typing import Any


class PromptLoader:
    """Loads and manages prompts from YAML configuration file."""

    def __init__(self, yaml_path: str = "src/prompts/prompts.yaml") -> None:
        """
        Initialize the prompt loader.

        Args:
            yaml_path (str): Path to the prompts YAML file
        """
        self.yaml_path = Path(yaml_path)
        self._prompts = self._load_yaml()

    def _load_yaml(self) -> dict[str, Any]:
        """
        Load the YAML file and return its contents.
        Returns:
            dict: Parsed YAML content
        """
        try:
            with open(self.yaml_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompts file not found: {self.yaml_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML file: {e}")

    def get_simple_prompt(self, context: str, question: str) -> str:
        """
        Get the simple prompt for a given context and question.

        Args:
            context (str): The context to include in the prompt.
            question (str): The question to include in the prompt.

        Returns:
            str: Formatted simple prompt
        """
        return self._prompts["simple_prompt"].format(context=context, question=question)

    def get_query_filter_system_prompt(self) -> str:
        """
        Get the query filter extraction prompt.

        Args:
            user_query (str): The user's query.

        Returns:
            str: Formatted query filter prompt
        """
        return self._prompts["query_filter_system_prompt"]

    def get_query_filter_prompt(self, user_query: str) -> str:
        """
        Get the query filter extraction prompt.

        Args:
            user_query (str): The user's query.

        Returns:
            str: Formatted query filter prompt
        """
        return self._prompts["query_filter_prompt"].format(user_query=user_query)

    def get_table_description_prompt(self, context: str, table_markdown: str) -> str:
        """
        Get the table description prompt

        Args:
            context (str): Surrounding context text
            table_markdown (str): Table in markdown format
        Returns:

        """
        return self._prompts["table_description_prompt"].format(
            context=context, table_markdown=table_markdown
        )

    def get_image_description_prompt(self, context: str) -> str:
        """
        Get the image description prompt

        Args:
            context (str): Surrounding context text
        Returns:

        """
        return self._prompts["image_description_prompt"].format(context=context)

    def get_multimodal_prompt(self, context: str, question: str) -> str:
        """
        Get the multimodal prompt for a given context and question.

        Args:
            context (str): The context to include in the prompt.
            question (str): The question to include in the prompt.

        Returns:
            str: Formatted multimodal prompt
        """
        return self._prompts["multimodal_prompt"].format(
            context=context, question=question
        )

    def get_colpali_prompt(self, question: str) -> str:
        """
        Args:
            question (str): The question to include in the prompt.
        Returns:
            str: Formatted prompt for vision model
        """
        return self._prompts["colpali_prompt"].format(question=question)


# Global instance for easy access
prompt_loader = PromptLoader()
