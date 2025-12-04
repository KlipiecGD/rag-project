import time
from typing import Generator

from src.config.config import config


def stream_text_by_char(
    text: str, delay: float = config.streaming_char.get("delay", 0.02)
) -> Generator[str, None, None]:
    """
    Stream text character by character with a delay.

    Args:
        text (str): The complete text to stream.
        delay (float): Delay in seconds between each character.

    Yields:
        str: Characters of the text one by one.
    """
    for char in text:
        yield char
        time.sleep(delay)


def stream_text_by_word(
    text: str, delay: float = config.streaming_word.get("delay", 0.05)
) -> Generator[str, None, None]:
    """
    Stream text word by word with a delay.

    Args:
        text (str): The complete text to stream.
        delay (float): Delay in seconds between each word.

    Yields:
        str: Words of the text one by one.
    """
    words = text.split()
    for i, word in enumerate(words):
        if i == 0:
            yield word
        else:
            yield " " + word
        time.sleep(delay)


def stream_text_by_chunk(
    text: str,
    chunk_size: int = config.streaming_chunk.get("chunk_size", 3),
    delay: float = config.streaming_chunk.get("delay", 0.03),
) -> Generator[str, None, None]:
    """
    Stream text in chunks with a delay.

    Args:
        text (str): The complete text to stream.
        chunk_size (int): Number of characters per chunk.
        delay (float): Delay in seconds between each chunk.

    Yields:
        str: Chunks of text.
    """
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]
        time.sleep(delay)


def adaptive_stream_text(
    text: str, base_delay: float = config.streaming_adaptive.get("base_delay", 0.02)
) -> Generator[str, None, None]:
    """
    Stream text with adaptive delay based on punctuation for more natural effect.
    Pauses longer after punctuation marks.

    Args:
        text (str): The complete text to stream.
        base_delay (float): Base delay between characters.

    Yields:
        str: Characters of the text one by one with adaptive delays.
    """
    punctuation_delays = {
        ".": base_delay * config.streaming_adaptive.get("dot_delay_factor", 15),
        "!": base_delay * config.streaming_adaptive.get("exclamation_delay_factor", 15),
        "?": base_delay * config.streaming_adaptive.get("question_delay_factor", 15),
        ",": base_delay * config.streaming_adaptive.get("comma_delay_factor", 8),
        ";": base_delay * config.streaming_adaptive.get("semicolon_delay_factor", 10),
        ":": base_delay * config.streaming_adaptive.get("colon_delay_factor", 10),
        "\n": base_delay * config.streaming_adaptive.get("newline_delay_factor", 12),
    }

    for char in text:
        yield char
        delay = punctuation_delays.get(char, base_delay)
        time.sleep(delay)


def stream_to_streamlit(
    text: str,
    container,
    delay: float = config.streaming_char.get("delay", 0.02),
    stream_type: str = config.streaming.get("default_stream_type", "char"),
) -> None:
    """
    Stream text to a Streamlit container with typing effect.

    Args:
        text (str): The complete text to stream.
        container: Streamlit container (e.g., st.empty()).
        delay (float): Delay between updates.
        stream_type (str): Type of streaming - "char", "word", "chunk", or "adaptive".
    """
    displayed_text = ""

    if stream_type == "char":
        generator = stream_text_by_char(text, delay)
    elif stream_type == "word":
        generator = stream_text_by_word(text, delay)
    elif stream_type == "chunk":
        generator = stream_text_by_chunk(text, chunk_size=3, delay=delay)
    elif stream_type == "adaptive":
        generator = adaptive_stream_text(text, base_delay=delay)
    else:
        raise ValueError(f"Invalid stream_type: {stream_type}")

    for chunk in generator:
        displayed_text += chunk
        container.markdown(displayed_text)
