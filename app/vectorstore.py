"""FAISS vector store management for document retrieval."""

import logging
import os

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages the FAISS vector store lifecycle."""

    def __init__(self) -> None:
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.gemini_api_key,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.store: FAISS | None = None

    def load_or_create(self) -> None:
        """Load existing FAISS index from disk, or create a new one from the knowledge base."""
        index_path = settings.vector_store_path
        if os.path.exists(index_path):
            logger.info("Loading existing FAISS index from %s", index_path)
            self.store = FAISS.load_local(
                index_path, self.embeddings, allow_dangerous_deserialization=True
            )
        else:
            logger.info("No existing index found. Building from knowledge base.")
            self._build_from_knowledge_base()

    def _build_from_knowledge_base(self) -> None:
        """Build the vector store from the default knowledge base file."""
        kb_path = settings.knowledge_base_path
        if not os.path.exists(kb_path):
            logger.warning("Knowledge base file not found at %s", kb_path)
            return

        with open(kb_path, encoding="utf-8") as f:
            content = f.read()

        chunks = self.text_splitter.split_text(content)
        if not chunks:
            logger.warning("No content chunks extracted from knowledge base.")
            return

        self.store = FAISS.from_texts(chunks, self.embeddings)
        self.save()
        logger.info("Built FAISS index with %d chunks.", len(chunks))

    def add_texts(self, content: str, metadata: dict | None = None) -> int:
        """Split and add new content to the vector store."""
        chunks = self.text_splitter.split_text(content)
        metadatas = [metadata or {}] * len(chunks) if metadata else None

        if self.store is None:
            self.store = FAISS.from_texts(chunks, self.embeddings, metadatas=metadatas)
        else:
            self.store.add_texts(chunks, metadatas=metadatas)

        self.save()
        return len(chunks)

    def save(self) -> None:
        """Persist the FAISS index to disk."""
        if self.store:
            os.makedirs(os.path.dirname(settings.vector_store_path), exist_ok=True)
            self.store.save_local(settings.vector_store_path)

    @property
    def is_ready(self) -> bool:
        return self.store is not None

    def as_retriever(self, k: int = 4):
        """Return a LangChain retriever interface."""
        if not self.store:
            raise RuntimeError("Vector store not initialized. Call load_or_create() first.")
        return self.store.as_retriever(search_kwargs={"k": k})
