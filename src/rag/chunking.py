"""Versioned chunking options shared by ingestion and re-indexing."""

from typing import Literal

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field, model_validator
from tokenizers.pre_tokenizers import ByteLevel

_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)


class Chunking(BaseModel):
    strategy: Literal["recursive", "token", "section", "parent_child"] = "recursive"
    size: int = Field(default=1000, ge=40, le=4000)
    overlap: int = Field(default=150, ge=0, le=1000)
    parent_size: int = Field(default=1800, ge=100, le=8000)

    @model_validator(mode="after")
    def valid_sizes(self):
        if self.overlap >= self.size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")
        if self.strategy == "parent_child" and self.parent_size <= self.size:
            raise ValueError("Parent size must be larger than child size.")
        return self


def token_chunks(page, config):
    spans = [span for _, span in _tokenizer.pre_tokenize_str(page.page_content)]
    stride = config.size - config.overlap
    for start in range(0, len(spans), stride):
        end = min(start + config.size, len(spans))
        text = page.page_content[spans[start][0]:spans[end - 1][1]].strip()
        if text:
            yield Document(page_content=text, metadata=page.metadata.copy())
        if end == len(spans):
            break


def configured_chunks(pages, config):
    separators = ["\n#", "\n\n", "\n", ". ", " ", ""] if config.strategy == "section" else None
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.size, chunk_overlap=config.overlap,
                                             separators=separators)
    if config.strategy == "token":
        chunks = [chunk for page in pages for chunk in token_chunks(page, config)]
    elif config.strategy == "parent_child":
        parents = RecursiveCharacterTextSplitter(chunk_size=config.parent_size, chunk_overlap=0)
        chunks = []
        for number, parent in enumerate(parents.split_documents(pages)):
            parent.metadata.update({
                "parent_id": f"{parent.metadata['document_id']}:{parent.metadata.get('generation', 'legacy')}:{number}",
                "parent_text": parent.page_content,
            })
            chunks.extend(splitter.split_documents([parent]))
    elif config.strategy == "section":
        merged = []
        for page in pages:
            if merged and page.metadata == merged[-1].metadata and page.metadata.get("section"):
                merged[-1].page_content += "\n\n" + page.page_content
            else:
                merged.append(page.model_copy())
        chunks = splitter.split_documents(merged)
    else:
        chunks = splitter.split_documents(pages)
    for chunk in chunks:
        chunk.metadata["chunking"] = {"version": 1, **config.model_dump()}
    return chunks
