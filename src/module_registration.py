# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
import logging
from enum import Enum
from typing import Callable
from agents import AGENT_REGISTRY


AGENT_ALIASES = {"geak_v4": "geak", "forge_operator2flydsl": "forge"}


class AgentType(Enum):
    """Enumeration of supported agent types."""
    CURSOR = "cursor"
    GROK_BUILD = "grok_build"
    CLAUDE_CODE = "claude_code"
    CODEX = "codex"
    DEEPSEEK_HARNESS = "deepseek_harness"
    QWEN_CODE = "qwen_code"
    QA_AUDITOR = "qa_auditor"
    GEAK = "geak"
    FORGE = "forge"
    EVAL_ONLY = "eval_only"

    @classmethod
    def from_string(cls, agent_string: str) -> 'AgentType':
        """
        Convert string to AgentType enum.

        Args:
            agent_string: String representation of agent name

        Returns:
            AgentType enum

        Raises:
            ValueError: If agent_string is not a valid agent type
        """
        normalized = agent_string.lower().replace("-", "_")
        normalized = AGENT_ALIASES.get(normalized, normalized)

        for agent_type in cls:
            if agent_type.value == normalized:
                return agent_type

        # If no match found, raise error with available options
        valid_options = [agent.value for agent in cls]
        raise ValueError(f"Invalid agent type: '{agent_string}'. Valid options are: {valid_options}")



def load_agent_launcher(agent_type: AgentType, logger: logging.Logger) -> Callable[..., str]:
    """
    Dynamically load agent launcher function from agent registry.

    Args:
        agent_type: AgentType enum
        logger: Logger instance

    Returns:
        Agent launcher function
    """
    agent_name = agent_type.value

    # Import all agent modules to trigger registration
    try:
        if agent_type == AgentType.CURSOR:
            from agents.cursor import launch_agent  # noqa: F401
        elif agent_type == AgentType.GROK_BUILD:
            from agents.grok_build import launch_agent  # noqa: F401
        elif agent_type == AgentType.CLAUDE_CODE:
            from agents.claude_code import launch_agent  # noqa: F401
        elif agent_type == AgentType.CODEX:
            from agents.codex import launch_agent  # noqa: F401
        elif agent_type == AgentType.DEEPSEEK_HARNESS:
            from agents.deepseek_harness import launch_agent  # noqa: F401
        elif agent_type == AgentType.QWEN_CODE:
            from agents.qwen_code import launch_agent  # noqa: F401
        elif agent_type == AgentType.QA_AUDITOR:
            from agents.qa_auditor import launch_agent  # noqa: F401
        elif agent_type == AgentType.GEAK:
            from agents.geak import launch_agent  # noqa: F401
        elif agent_type == AgentType.FORGE:
            from agents.forge import launch_agent  # noqa: F401
        elif agent_type == AgentType.EVAL_ONLY:
            from agents.eval_only import launch_agent  # noqa: F401
    except ImportError as e:
        logger.error(f"Failed to import agent {agent_name}: {e}")
        raise

    # Get agent from registry
    if agent_name not in AGENT_REGISTRY:
        raise ValueError(f"Agent '{agent_name}' not found in registry. Available agents: {list(AGENT_REGISTRY.keys())}")

    logger.info(f"Loaded agent: {agent_name}")
    return AGENT_REGISTRY[agent_name]


def load_post_processing_handler(agent_type: AgentType, logger: logging.Logger) -> Callable[[list, logging.Logger], None]:
    """
    Dynamically load post-processing function based on agent type.

    Args:
        agent_type: AgentType enum
        logger: Logger instance

    Returns:
        Post-processing function for the agent

    Raises:
        NotImplementedError: If agent doesn't have post-processing support
    """
    from src.postprocessing import general_post_processing

    agent_name = agent_type.value

    # Map agents to their post-processing functions
    if agent_type == AgentType.QA_AUDITOR:
        from agents.qa_auditor.postprocessing import audit_post_processing
        logger.info(f"Using audit_post_processing for agent: {agent_name}")
        return audit_post_processing
    elif agent_type in [AgentType.CURSOR, AgentType.GROK_BUILD, AgentType.CLAUDE_CODE, AgentType.CODEX,
                        AgentType.DEEPSEEK_HARNESS, AgentType.QWEN_CODE, AgentType.GEAK, AgentType.FORGE,
                        AgentType.EVAL_ONLY]:
        logger.info(f"Using general_post_processing for agent: {agent_name}")
        return general_post_processing
    else:
        raise NotImplementedError(f"Post-processing not implemented for agent: {agent_name}")


def load_prompt_builder(agent_type: AgentType, logger: logging.Logger) -> Callable:
    """
    Dynamically load prompt builder function based on agent type.

    Args:
        agent_type: AgentType enum
        logger: Logger instance

    Returns:
        Prompt builder function

    Raises:
        NotImplementedError: If agent doesn't have prompt builder support
    """
    from src.prompt_builder import prompt_builder

    agent_name = agent_type.value

    # Map agents to their prompt builder functions
    if agent_type in [AgentType.CURSOR, AgentType.GROK_BUILD, AgentType.CLAUDE_CODE, AgentType.CODEX,
                      AgentType.DEEPSEEK_HARNESS, AgentType.QWEN_CODE]:
        logger.info(f"Using standard prompt_builder for agent: {agent_name}")
        return prompt_builder
    else:
        raise NotImplementedError(f"Prompt builder not implemented for agent: {agent_name}")
