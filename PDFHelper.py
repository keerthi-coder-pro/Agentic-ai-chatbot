from importlib import metadata
import uuid
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai.types import embedding
from pypdf import PdfReader
from langchain.schema import Document
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from typing import List

print("*" * 40)
print("...MODEL DOWNLOADING...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
print("*" * 40)
print("QDRANT CLINET")
client = QdrantClient(host="localhost", port=6333)
index_name = "neua_dynamics_medical_book"

# if this index name is not created then create
if not client.collection_exists(index_name):
    print("*"*40)
    print(f"CREATING COLLECTION FOR INDEX: {index_name}")
    client.create_collection(
        collection_name=index_name,
        vectors_config=VectorParams(
            size = 384,
            distance = Distance.COSINE
        )
    )

def download_embeddings():
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name = model_name
    )

    return embeddings

class PDFHelper:
    # load the pdf files
    """
    Note: Make sure add only the path where the pdf content is present to add into our RAG.
    """
    def load_pdf_files(self, path: str) -> List[Document]:
        try:
            loader = DirectoryLoader(
                path,
                glob = "*.pdf",
                loader_cls = PyPDFLoader
            )

            docuements = loader.load()
            return docuements
        except Exception as ex:
            print(f"File not found: {ex}")

    def filter_to_minimal_docs(self, docs: list[Document]) -> List[Document]:
        minimal_docs: List[Document] = []

        for doc in docs:
            src = doc.metadata.get("source")
            minimal_docs.append(
                Document(
                    page_content=doc.page_content,
                    metadata = {"source" : src}
                )
            )
        return minimal_docs

    def text_splitter(self, docs: List[Document]) -> List[str]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = 600,
            chunk_overlap = 60
        )

        text_chunks = text_splitter.split_documents(docs)
        texts = []
        for text_chunk in text_chunks:
            texts.append(text_chunk.page_content)

        return texts

    def upsert_qdrant(self, chunks: List[str]):
        try:
            for chunk in chunks:
                # generate embeddings for the texts.
                chunk_embedding = model.encode(chunk)

                # create a points struct
                points = [
                    PointStruct(id = str(uuid.uuid4()), vector = chunk_embedding.tolist(), payload = {"chunk" : chunk})
                ]
                print("*"*70)
                print("CHUNK")
                print("*"*70)
                print(f"{chunk}")
                client.upsert(collection_name=index_name, points = points)
        except Exception as ex:
            print(f"Exection occurs: {ex}")
    
    def search_qdrant(self, input_text: str):
        top_k_results = []
        input_embeddings = model.encode([input_text])[0]
        # search the input embeddings.

        results  = client.search(
            collection_name=index_name,
            query_vector=input_embeddings.tolist(),
            limit=5
        )

        for result in results:
            top_k_results.append(result.payload['chunk'])
        
        return top_k_results
     