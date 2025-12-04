import yaml
from pathlib import Path
from typing import Any, Optional


class Config:
    """Configuration class that loads and provides access to config values."""

    def __init__(self, config_path: str = "src/config/config.yaml") -> None:
        """
        Initialize configuration from YAML file.

        Args:
            config_path (str): Path to the config YAML file, defaults to "src/config/config.yaml"
        """
        config_file = Path(config_path)

        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_file, "r") as f:
            self._config = yaml.safe_load(f)

    def get(self, key_path: str, default: Optional[Any] = None) -> Optional[Any]:
        """
        Get a configuration value using dot notation.

        Args:
            key_path (str): Dot-separated path to config value (e.g., 'gcp.project_id')
            default: Default value if key not found

        Returns:
                Configuration value or default

        Example:
            >>> config.get('rag.model.name')
            "gemini-2.5-flash"
        """
        keys = key_path.split(".")
        value = self._config

        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default

    @property
    def loader(self) -> dict[str, Any]:
        """
        Document loader configuration.
        Returns:
            dict: Document loader configuration dictionary.
        """
        return self._config.get("loader", {})

    @property
    def splitter(self) -> dict[str, Any]:
        """
        Document splitter configuration.
        Returns:
            dict: Document splitter configuration dictionary.
        """
        return self._config.get("splitter", {})

    @property
    def vector_store(self) -> dict[str, Any]:
        """
        Vector store configuration.
        Returns:
            dict: Vector store configuration dictionary.
        """
        return self._config.get("vector_store", {})

    @property
    def rag(self) -> dict[str, Any]:
        """
        RAG configuration.
        Returns:
            dict: RAG configuration dictionary.
        """
        return self._config.get("rag", {})

    @property
    def rag_model(self) -> dict[str, Any]:
        """
        RAG model configuration.
        Returns:
            dict: RAG model configuration dictionary.
        """
        return self.rag.get("model", {})

    @property
    def rag_retriever(self) -> dict[str, Any]:
        """
        RAG retriever configuration.
        Returns:
            dict: RAG retriever configuration dictionary.
        """
        return self.rag.get("retriever", {})

    @property
    def rag_generator(self) -> dict[str, Any]:
        """
        RAG generator configuration.
        Returns:
            dict: RAG generator configuration dictionary.
        """
        return self.rag.get("generator", {})

    @property
    def evaluation(self) -> dict[str, Any]:
        """
        RAG evaluation configuration.
        Returns:
            dict: RAG evaluation configuration dictionary.
        """
        return self._config.get("evaluation", {})

    @property
    def evaluation_model(self) -> dict[str, Any]:
        """
        Evaluation model configuration.
        Returns:
            dict: Evaluation model configuration dictionary.
        """
        return self.evaluation.get("model", {})

    @property
    def evaluation_paths(self) -> dict[str, Any]:
        """
        Evaluation paths configuration.
        Returns:
            dict: Evaluation paths configuration dictionary.
        """
        return self.evaluation.get("paths", {})

    @property
    def evaluation_generator(self) -> dict[str, Any]:
        """
        Evaluation generator configuration.
        Returns:
            dict: Evaluation generator configuration dictionary.
        """
        return self.evaluation.get("generator", {})

    @property
    def tracing(self) -> dict[str, Any]:
        """
        Tracing configuration.
        Returns:
            dict: Tracing configuration dictionary.
        """
        return self._config.get("tracing", {})

    @property
    def streaming(self) -> dict[str, Any]:
        """
        Streaming configuration.
        Returns:
            dict: Streaming configuration dictionary.
        """
        return self._config.get("streaming", {})

    @property
    def streaming_char(self) -> dict[str, Any]:
        """
        Streaming character configuration.
        Returns:
            dict: Streaming character configuration dictionary.
        """
        return self.streaming.get("char", {})

    @property
    def streaming_word(self) -> dict[str, Any]:
        """
        Streaming word configuration.
        Returns:
            dict: Streaming word configuration dictionary.
        """
        return self.streaming.get("word", {})

    @property
    def streaming_chunk(self) -> dict[str, Any]:
        """
        Streaming chunk configuration.
        Returns:
            dict: Streaming chunk configuration dictionary.
        """
        return self.streaming.get("chunk", {})

    @property
    def streaming_adaptive(self) -> dict[str, Any]:
        """
        Streaming adaptive configuration.
        Returns:
            dict: Streaming adaptive configuration dictionary.
        """
        return self.streaming.get("adaptive", {})

    @property
    def evaluation(self) -> dict[str, Any]:
        """
        Evaluation configuration.
        Returns:
            dict: Evaluation configuration dictionary.
        """
        return self._config.get("evaluation", {})

    @property
    def table_description(self) -> dict[str, Any]:
        """
        Table description configuration.
        Returns:
            dict: Table description configuration dictionary.
        """
        return self._config.get("multimodal", {}).get("tables", {})

    @property
    def image_description(self) -> dict[str, Any]:
        """
        Image description configuration.
        Returns:
            dict: Image description configuration dictionary.
        """
        return self._config.get("multimodal", {}).get("images", {})

    @property
    def document_store(self) -> dict[str, Any]:
        """
        Document store configuration.
        Returns:
            dict: Document store configuration dictionary.
        """
        return self._config.get("document_store", {})

    @property
    def colpali(self) -> dict[str, Any]:
        """
        ColPali configuration.
        Returns:
            dict: ColPali configuration dictionary.
        """
        return self._config.get("colpali", {})


# Create a global config instance
config = Config()
