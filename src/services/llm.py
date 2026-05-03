from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_openai import AzureChatOpenAI

from config import get_settings


def get_llm() -> BaseChatModel:
    """Build the chat model from Azure OpenAI settings.

    `use_responses_api=True` matches the `/openai/responses` Azure endpoint path.
    Temperature is intentionally not set — gpt-5 class deployments may reject
    non-default values; the deployment default applies.
    """
    s = get_settings()
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.azure_openai_api_version,
        azure_deployment=s.azure_openai_chat_deployment_name,
        use_responses_api=True,
    )
