
from typing import Optional

from langchain_core.language_models import BaseChatModel

from deep_citation_rag.core.config import settings


class ModelFactory:
    """
    Factory for creating chat models from different providers.

    Supported providers:
        - Gemini
        - OpenAI
        - Ollama
    """

    @staticmethod
    def get_chat_model(
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        api_key: Optional[str] = None,
    ) -> BaseChatModel:

        # Select provider
        selected_provider = (
            provider or settings.LLM_PROVIDER
        ).lower().strip()

        # Select temperature
        selected_temperature = (
            temperature
            if temperature is not None
            else settings.LLM_TEMPERATURE
        )

        # ======================================
        # GEMINI
        # ======================================

        if selected_provider == "gemini":

            selected_model = (
                model or settings.GEMINI_MODEL
            )

            selected_api_key = (
                api_key or settings.GEMINI_API_KEY
            )

            if not selected_api_key:
                raise ValueError(
                    "GEMINI_API_KEY is missing. "
                    "Add it to your .env file."
                )

            from langchain_google_genai import (
                ChatGoogleGenerativeAI
            )

            return ChatGoogleGenerativeAI(
                model=selected_model,
                google_api_key=selected_api_key,
                temperature=selected_temperature,
            )

        # ======================================
        # OPENAI
        # ======================================

        elif selected_provider == "openai":

            selected_model = (
                model or settings.OPENAI_MODEL
            )

            selected_api_key = (
                api_key or settings.OPENAI_API_KEY
            )

            if not selected_api_key:
                raise ValueError(
                    "OPENAI_API_KEY is missing. "
                    "Add it to your .env file."
                )

            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=selected_model,
                api_key=selected_api_key,
                temperature=selected_temperature,
            )

        # ======================================
        # OLLAMA
        # ======================================

        elif selected_provider == "ollama":

            selected_model = (
                model or settings.OLLAMA_MODEL
            )

            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=selected_model,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=selected_temperature,
            )

        # ======================================
        # INVALID PROVIDER
        # ======================================

        else:

            raise ValueError(
                f"Unsupported LLM provider: "
                f"{selected_provider}. "
                f"Supported providers: "
                f"gemini, openai, ollama."
            )
