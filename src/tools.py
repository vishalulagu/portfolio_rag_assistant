import datetime
from chromadb.errors import NotFoundError
from langchain.tools import tool
from src.vectorstore import get_retriever, get_vectorstore
@tool
def get_current_time():
    """Get the current date and time in '%Y-%m-%d; %H:%M:%S' format."""
    return datetime.datetime.now().strftime("%Y-%m-%d; %H:%M:%S")

@tool
def search_db(query: str) -> str:
    """
    Search the vector database to get the details about Vishal.
    
    Args: 
        query: The specific question or keyword to get the details about Vishal.
    """
    try:
        retrieved_results = get_retriever(k=4).invoke(query)
    except Exception as exc:
        if not isinstance(exc, NotFoundError) and "does not exist" not in str(exc).lower():
            raise
        get_vectorstore(force_reindex=True)
        retrieved_results = get_retriever(k=4).invoke(query)
    
    if not retrieved_results:
        return "No specific data or detail found for this query."

    formatted_results = []
    for i, result in enumerate(retrieved_results, 1):
        source = result.metadata.get("source_file")
        formatted_results.append(f" --- Document Source [{source}] Result {i} ---\n{result.page_content.strip()}")
    return "\n\n".join(formatted_results)


tools = [get_current_time, search_db]