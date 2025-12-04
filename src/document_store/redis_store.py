import pickle
from typing import Optional

from langchain_core.documents import Document
from langchain_community.storage import RedisStore

from src.logging_utils.logger import logger
from src.config.config import config


class PickleRedisStore(RedisStore):
    """
    Redis store that automatically serializes/deserializes Documents using pickle.
    Extends LangChain's RedisStore to handle Document objects properly.
    """

    def __init__(
        self,
        redis_url: str = config.document_store.get(
            "redis_url", "redis://localhost:6379"
        ),
        namespace: str = config.document_store.get("namespace", "langchain"),
        **kwargs,
    ) -> None:
        """
        Initialize PickleRedisStore.

        Args:
            redis_url (str): Redis connection URL
            namespace (str): Namespace for keys
            **kwargs: Additional arguments for RedisStore
        """
        # Force decode_responses=False to handle bytes
        if "client_kwargs" not in kwargs:
            kwargs["client_kwargs"] = {}
        kwargs["client_kwargs"]["decode_responses"] = False

        super().__init__(redis_url=redis_url, namespace=namespace, **kwargs)

    def mset(self, key_value_pairs: list[tuple[str, Document]]) -> None:
        """
        Set multiple key-value pairs, serializing Documents.

        Args:
            key_value_pairs (list[tuple[str, Document]]): List of (key, Document) tuples
        """
        # Serialize Documents to bytes
        pipe = self.client.pipeline()
        for key, value in key_value_pairs:
            serialized_value = pickle.dumps(value)
            pipe.set(self._get_prefixed_key(key), serialized_value, ex=self.ttl)
        pipe.execute()

    def mget(self, keys: list[str]) -> list[Optional[Document]]:
        """
        Get multiple values by keys, deserializing to Documents.

        Args:
            keys (list[str]): List of keys to retrieve

        Returns:
            List of Documents (or None for missing keys)
        """
        # Get prefixed keys
        prefixed_keys = [self._get_prefixed_key(key) for key in keys]

        # Get values from Redis
        values = self.client.mget(prefixed_keys)

        # Deserialize Documents
        results = []
        for value in values:
            if value is None:
                results.append(None)
            else:
                try:
                    results.append(pickle.loads(value))
                except Exception as e:
                    logger.warning(f"Failed to deserialize document: {e}")
                    results.append(None)

        return results
