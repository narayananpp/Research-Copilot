"""
Naive RAG - Implementation Example

"""
import os.path
import shutil
from traceback import print_exc

from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from core.data.load_data import load_data_metadata


DB_CHROMA_PATH = r"/Users/narayanan/PycharmProjects/LLM Experiments/core/rag/vector_stores/db_chroma"
# EMBEDDINGS_MODEL = "thenlper/gte-large"
EMBEDDINGS_MODEL = "mixedbread-ai/mxbai-embed-large-v1"


def get_docs(data, metadata):
    """
    Accepts the content and its metadata as arguments and creates a langchain Document object
    :param data:
    :param metadata:
    :return:
    """
    docs = [Document(page_content=d, metadata=md) for d, md in zip(data, metadata)]
    print(len(docs))

    return docs


def get_chunks(docs, chunk_size=512, chunk_overlap=50):
    """
    Given a sequence of langchain document objects (docs), splits them into chunks
    :param data:
    :param metadata:
    :return:
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(docs)

    return chunks


def get_embeddings_model(model_name=None):
    if model_name is None:
        model_name = EMBEDDINGS_MODEL
    embeddings_model = HuggingFaceEmbeddings(model_name=model_name)

    return embeddings_model


def create_vector_store(texts, embedding_model, db_path, use_db="chroma"):
    """
    Given the chunks, their embeddings and path to save the db, save and persist the data in the data store
    :param texts: chunks for which we are constructing the data store
    :param embedding_model: embedding model
    :param db_path: storage path
    :param use_db: type of data store to use
    :return: None
    """
    flag = True
    try:
        if use_db == "chroma":
            db = Chroma.from_documents(texts, embedding_model, persist_directory=db_path)
        else:
            print("Unknown db type, exiting!")
            db = None
            import sys
            sys.exit(-1)
        db.persist()
    except:
        flag = False
        print_exc()
        print("Exception when creating data store: ", db_path, use_db)

    return flag


def reset_vector_stores(pth=DB_CHROMA_PATH):
    print("Clearing vector stores: ")
    if os.path.exists(pth):
        shutil.rmtree(pth)
    else:
        print(f"{pth} doesn't exist and so nothing to delete!")

    return


def ingest(year=2022, chunk_size=2048, overlap=100):
    """
    Ingest data from the given data source if the year of the datapoint > "year".
    :param
    :return:
    """
    reset_vector_stores()
    # Load the data from the data source
    data, metadata = load_data_metadata(year)
    docs = get_docs(data, metadata)

    # Chunk the documents
    texts = get_chunks(docs, chunk_size=chunk_size, chunk_overlap=overlap)
    print(len(texts))

    # Get the embedding model
    embs_model = get_embeddings_model()

    # Use the embedding model to vectorize and save it in db
    flag = create_vector_store(texts[:], embs_model, DB_CHROMA_PATH, use_db="chroma")
    if flag:
        print("Vector Store Created!")

    return



if __name__ == '__main__':
    chunk_size = 4000
    overlap = 0
    ingest(year=2023, chunk_size=chunk_size, overlap=overlap)

