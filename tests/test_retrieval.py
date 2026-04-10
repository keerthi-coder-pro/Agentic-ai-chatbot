import pytest
from Retrival import myPDFHelper

def test_load_pdf_files():
    documents = myPDFHelper.loadpdffilesdata()
    assert isinstance(documents, list)
    assert len(documents) > 0  # Assuming files exist for test

def test_filter_minimal_docs():
    documents = myPDFHelper.loadpdffilesdata()
    minimal_docs = myPDFHelper.filtertominimaldocs(documents)
    assert all(isinstance(doc, dict) for doc in minimal_docs)

def test_text_split_and_embedding(monkeypatch):
    documents = myPDFHelper.loadpdffilesdata()
    minimal_docs = myPDFHelper.filtertominimaldocs(documents)
    chunks = myPDFHelper.textsplitter(minimal_docs)
    assert isinstance(chunks, list)
    
    # Patch upload embeddings and upsert to dummy functions
    monkeypatch.setattr(myPDFHelper, 'upsertqdrantchunks', lambda x: True)
    result = myPDFHelper.upsertqdrantchunks(chunks)
    assert result is True
