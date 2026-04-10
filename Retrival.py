from PDFHelper import PDFHelper
from PDFHelper import download_embeddings

myPDFHelper = PDFHelper()

# fetch the documents.
print("*" * 40)
print("LOADING PDF FILES")
documents = myPDFHelper.load_pdf_files("data/")
print("*" * 40)

print("*" * 40)
print("FILTER THE MINIMAL DOCS")
# filter the minimal docs.
my_minimal_docs = myPDFHelper.filter_to_minimal_docs(documents)
print("*" * 40)

print("*" * 40)
print("SPLIT INTO CHUNKS")
# use text split
chunks = myPDFHelper.text_splitter(my_minimal_docs)
print(chunks)
print("*" * 40)

# embeddings..
embeddings = download_embeddings()

# upsert into Qdrant
myPDFHelper.upsert_qdrant(chunks)




