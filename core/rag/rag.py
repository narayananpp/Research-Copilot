from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from core.rag.ingest import EMBEDDINGS_MODEL, DB_CHROMA_PATH
from typing import Sequence, Any, Tuple, Dict, LiteralString


def format_docs(docs):
    """
    This is a function that is executed after retriever is invoked. The docs returned by the retriever are
    processed to extract the page_content strings and concatenated to construct the context variable.
    The output of this function is typically placed in a prompt, along with input query
    and sent to an LLM for final answer.
    :param docs: list of Langchain's document objects, each has metadata and page_content attributes.
    :return: string that is obtained by concatening page_content.
    """

    context_string = "\n\n".join([d.page_content for d in docs])
    metadata = [d.metadata for d in docs]

    return context_string, metadata


def get_retriever():
    """
    after texts are ingested in vectordb, get it as a retriever
    :return:
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)
    vectordb = Chroma(persist_directory=DB_CHROMA_PATH, embedding_function=embeddings)

    return vectordb


def do_rag(my_input: str, k: int = 5) -> tuple[str, list[Dict[str, Any]]]:
    """
    Given an input to the RAG chain, run the RAG and return the results
    :param k: top k results to return
    :param my_input: input text, this is the topic to be queried for RAG
    :return: formatted_context
    """
    vectordb = get_retriever()
    retriever = vectordb.as_retriever(search_kwargs={"k": k})

    context_top_k = retriever.invoke(my_input)
    print(context_top_k)

    context_string, metadata = format_docs(context_top_k)

    return context_string, metadata


if __name__ == '__main__':
    while True:
        prompt = input("Your Query: ")
        results, metadata = do_rag(prompt)
        print(results)
        print(metadata)

