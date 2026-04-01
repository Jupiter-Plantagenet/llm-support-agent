"""Unit tests for the support agent."""

from unittest.mock import MagicMock, patch

import pytest

from app.agent import SupportAgent, _format_docs
from app.vectorstore import VectorStoreManager


@pytest.fixture
def mock_vsm():
    vsm = MagicMock(spec=VectorStoreManager)
    vsm.is_ready = True
    retriever = MagicMock()
    vsm.as_retriever.return_value = retriever
    return vsm


def test_format_docs():
    doc1 = MagicMock(page_content="First document content.")
    doc2 = MagicMock(page_content="Second document content.")
    result = _format_docs([doc1, doc2])
    assert "First document content." in result
    assert "Second document content." in result
    assert "\n\n" in result


@patch("app.agent.ChatOpenAI")
def test_agent_answer(mock_llm_cls, mock_vsm):
    # Setup retriever mock
    retriever = MagicMock()
    source_doc = MagicMock(page_content="NovaPay currently supports merchants in 45 countries.")
    retriever.invoke.return_value = [source_doc]
    mock_vsm.as_retriever.return_value = retriever

    agent = SupportAgent(mock_vsm)

    # Mock the chain
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "NovaPay supports 45 countries."
    agent._chain = mock_chain
    agent._retriever = retriever

    result = agent.answer("Which countries does NovaPay support?")

    assert "45 countries" in result["answer"]
    assert len(result["sources"]) == 1
    retriever.invoke.assert_called_once()


@patch("app.agent.ChatOpenAI")
def test_agent_returns_empty_sources_when_none(mock_llm_cls, mock_vsm):
    retriever = MagicMock()
    retriever.invoke.return_value = []
    mock_vsm.as_retriever.return_value = retriever

    agent = SupportAgent(mock_vsm)

    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "I don't have information about that."
    agent._chain = mock_chain
    agent._retriever = retriever

    result = agent.answer("What is the meaning of life?")

    assert result["sources"] == []
    assert "don't have" in result["answer"]
