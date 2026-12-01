"""Document ingestion pipeline: parent-child splitting, Qdrant dense indexing, and BM25 sparse indexing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.retrieval.docstore import ParentDocumentStore
from configs.settings import Settings


class DocumentIngestor:
    """Handles splitting documents into parent/child chunks and indexing into Qdrant + BM25."""

    def __init__(self, settings: Settings, parent_store: Optional[ParentDocumentStore] = None) -> None:
        self.settings = settings
        self.parent_store = parent_store or ParentDocumentStore(settings.docstore_path)

        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.parent_chunk_size,
            chunk_overlap=settings.parent_chunk_overlap,
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.child_chunk_size,
            chunk_overlap=settings.child_chunk_overlap,
        )

        self._qdrant_client: Optional[QdrantClient] = None
        self._vector_store: Optional[QdrantVectorStore] = None
        self._bm25_retriever: Optional[BM25Retriever] = None
        self._child_docs_cache: List[Document] = []

    def _get_qdrant_client(self) -> QdrantClient:
        if self._qdrant_client is None:
            if self.settings.qdrant_url and self.settings.qdrant_url != ":local:":
                self._qdrant_client = QdrantClient(
                    url=self.settings.qdrant_url,
                    api_key=self.settings.qdrant_api_key or None,
                )
            else:
                self._qdrant_client = QdrantClient(path=self.settings.qdrant_local_path)
        return self._qdrant_client

    def _get_vector_store(self) -> QdrantVectorStore:
        if self._vector_store is None:
            client = self._get_qdrant_client()
            embeddings = OpenAIEmbeddings(
                model=self.settings.openai_embedding_model,
                api_key=self.settings.openai_api_key or None,
            )
            collection = self.settings.qdrant_collection_name
            if not client.collection_exists(collection):
                # text-embedding-3-small produces 1536-dim vectors
                client.create_collection(
                    collection_name=collection,
                    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
                )
            self._vector_store = QdrantVectorStore(
                client=client,
                collection_name=collection,
                embedding=embeddings,
            )
        return self._vector_store

    def split_parent_child(self, documents: List[Document]) -> tuple[List[tuple[str, Document]], List[Document]]:
        """Split raw documents into parent nodes and linked child chunks."""
        parent_pairs: List[tuple[str, Document]] = []
        child_chunks: List[Document] = []

        for doc in documents:
            parents = self.parent_splitter.split_documents([doc])
            for idx, parent_doc in enumerate(parents):
                raw_key = f"{parent_doc.metadata.get('source', 'doc')}::{idx}::{parent_doc.page_content[:80]}"
                parent_id = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
                parent_meta = dict(parent_doc.metadata)
                parent_meta["parent_id"] = parent_id
                enriched_parent = Document(page_content=parent_doc.page_content, metadata=parent_meta)
                parent_pairs.append((parent_id, enriched_parent))

                children = self.child_splitter.split_documents([enriched_parent])
                for child_idx, child_doc in enumerate(children):
                    child_meta = dict(child_doc.metadata)
                    child_meta["parent_id"] = parent_id
                    child_meta["child_index"] = child_idx
                    child_chunks.append(Document(page_content=child_doc.page_content, metadata=child_meta))

        return parent_pairs, child_chunks

    def ingest_documents(self, documents: List[Document], index_dense: bool = True) -> dict:
        """Persist parent nodes, build BM25 sparse index, and optionally index child chunks in Qdrant."""
        parent_pairs, child_chunks = self.split_parent_child(documents)
        self.parent_store.mset(parent_pairs)

        self._child_docs_cache.extend(child_chunks)
        if self._child_docs_cache:
            self._bm25_retriever = BM25Retriever.from_documents(self._child_docs_cache)

        if index_dense and child_chunks and self.settings.openai_api_key:
            vector_store = self._get_vector_store()
            vector_store.add_documents(child_chunks)

        return {
            "parents_indexed": len(parent_pairs),
            "children_indexed": len(child_chunks),
        }

    def ingest_directory(self, directory: str | Path, index_dense: bool = True) -> dict:
        """Load .txt and .md files from a directory and ingest them."""
        dir_path = Path(directory)
        if not dir_path.exists():
            return {"parents_indexed": 0, "children_indexed": 0}

        docs: List[Document] = []
        for file_path in sorted(dir_path.rglob("*")):
            if file_path.suffix.lower() in {".md", ".txt"} and file_path.is_file():
                content = file_path.read_text(encoding="utf-8")
                docs.append(Document(page_content=content, metadata={"source": file_path.name}))

        if not docs:
            return {"parents_indexed": 0, "children_indexed": 0}
        return self.ingest_documents(docs, index_dense=index_dense)

    def dense_search(self, query: str, k: int = 20) -> List[Document]:
        """Run dense vector similarity search in Qdrant."""
        if not self.settings.openai_api_key:
            return []
        vector_store = self._get_vector_store()
        return vector_store.similarity_search(query, k=k)

    def sparse_search(self, query: str, k: int = 20) -> List[Document]:
        """Run BM25 lexical keyword search over child chunks."""
        if self._bm25_retriever is None:
            return []
        self._bm25_retriever.k = k
        return self._bm25_retriever.invoke(query)
