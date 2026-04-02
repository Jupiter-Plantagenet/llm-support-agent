"""LangChain-based customer support agent with RAG using Gemini."""

import logging
import time

from app.config import settings

logger = logging.getLogger(__name__)

# Gemini free tier: 15 RPM, 1500 RPD
_MIN_REQUEST_INTERVAL = 4.1  # seconds between requests (safe under 15 RPM)
_last_request_time = 0.0


def _rate_limit():
    """Enforce rate limiting to stay under Gemini free tier."""
    global _last_request_time
    now = time.time()
    elapsed = now - _last_request_time
    if elapsed < _MIN_REQUEST_INTERVAL:
        time.sleep(_MIN_REQUEST_INTERVAL - elapsed)
    _last_request_time = time.time()


def _format_docs(docs: list) -> str:
    """Format retrieved documents into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


class DemoAgent:
    """Canned-response agent for portfolio demos without an API key."""

    RESPONSES = {
        "fee": "Standard fees are 2.9% + $0.30 per card transaction. Bank transfers are 1.0% with a $5 cap. Crypto payments are 1.5% flat.",
        "country": "NovaPay currently supports merchants in 45 countries across North America, Europe, and Asia-Pacific.",
        "currency": "NovaPay supports over 120 fiat currencies and 15 major cryptocurrencies including BTC, ETH, USDC, and USDT.",
        "refund": "Refunds can be issued from the dashboard under Transactions > select transaction > Refund. API refunds use POST /v1/refunds. Processed within 5-10 business days.",
        "payout": "Standard payouts arrive in 2 business days (T+2). Express payouts on Pro plans arrive within 30 minutes for an additional 0.5% fee.",
        "api": "Official SDKs are available for Python, Node.js, Ruby, Go, PHP, and Java. Full API reference at docs.novapay.io.",
        "webhook": "Navigate to Settings > Webhooks > Add Endpoint. Provide your URL and select the events. All webhooks include a signature header.",
        "plan": "Plans: Starter (free, 2.9% + $0.30), Pro ($49/month, lower fees + express payouts), Enterprise (custom pricing, dedicated support).",
        "pci": "Yes, NovaPay is PCI DSS Level 1 certified. Using our hosted checkout minimizes your PCI scope to SAQ-A.",
        "fraud": "NovaPay Radar uses machine learning to score every transaction in real-time. Configure custom rules in Risk > Rules.",
        "support": "Email support@novapay.io, live chat in your dashboard, or call +1-888-NOVAPAY (Mon-Fri 9AM-6PM EST).",
        "account": "Visit app.novapay.io/signup, provide your business details, and complete KYC verification. Most accounts approved within 24 hours.",
        "rate limit": "Standard plans: 100 requests/second. Pro: 1,000 req/s. Enterprise: custom limits.",
        "test": "Use test API keys (prefixed sk_test_). Test card: 4242424242424242 (success), 4000000000000002 (decline).",
    }

    DEFAULT = "I'm running in demo mode. In production, I use LangChain RAG with FAISS and Gemini to answer from a live knowledge base. Try asking about fees, payouts, refunds, API, plans, or webhooks."

    def answer(self, query: str) -> dict:
        query_lower = query.lower()
        for keyword, response in self.RESPONSES.items():
            if keyword in query_lower:
                return {
                    "answer": response,
                    "sources": [f"[DEMO MODE] Matched keyword: '{keyword}'"],
                }
        return {"answer": self.DEFAULT, "sources": ["[DEMO MODE] No keyword match"]}


class SupportAgent:
    """Autonomous customer support agent powered by LangChain RAG + Gemini."""

    SYSTEM_PROMPT = (
        "You are a helpful customer support agent. Answer questions accurately "
        "using only the provided context. If the context does not contain the "
        "answer, say so honestly. Be concise and professional.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}"
    )

    def __init__(self, vector_store_manager) -> None:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnablePassthrough
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.vsm = vector_store_manager
        self.llm = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            temperature=0.1,
            google_api_key=settings.gemini_api_key,
        )
        self._chain = None
        self._StrOutputParser = StrOutputParser
        self._ChatPromptTemplate = ChatPromptTemplate
        self._RunnablePassthrough = RunnablePassthrough

    def _get_chain(self):
        """Lazily build the LCEL RAG chain."""
        if self._chain is None:
            retriever = self.vsm.as_retriever(k=4)
            prompt = self._ChatPromptTemplate.from_template(self.SYSTEM_PROMPT)

            self._chain = (
                {"context": retriever | _format_docs, "question": self._RunnablePassthrough()}
                | prompt
                | self.llm
                | self._StrOutputParser()
            )
            self._retriever = retriever
        return self._chain

    def answer(self, query: str) -> dict:
        """Answer a customer query using RAG with rate limiting."""
        _rate_limit()
        chain = self._get_chain()
        source_docs = self._retriever.invoke(query)

        # Extract clean section titles from source chunks
        sources = []
        seen = set()
        for doc in source_docs:
            text = doc.page_content.strip()
            # Try to extract the section header (## Section or Q: Question)
            label = None
            for line in text.split("\n"):
                line = line.strip()
                if line.startswith("## "):
                    label = line[3:].strip()
                    break
                elif line.startswith("Q: "):
                    label = line[3:].strip()
                    break
            if not label:
                # Fallback: first meaningful line, truncated
                for line in text.split("\n"):
                    line = line.strip()
                    if line and not line.startswith("#"):
                        label = line[:60] + ("..." if len(line) > 60 else "")
                        break
            if label and label not in seen:
                seen.add(label)
                sources.append(label)

        result = chain.invoke(query)
        logger.info("Answered query: %s", query[:80])
        return {"answer": result, "sources": sources}
