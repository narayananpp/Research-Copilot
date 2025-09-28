from langchain_tavily import TavilySearch
from typing import Dict
import requests
from bs4 import BeautifulSoup
import trafilatura

TAVILY_API = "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"


def get_search_results(query: str) -> Dict[str, str]:
    """
    The tavily web search tool accepts a query and returns a dictionary with the search results of the following format:
        {
            "query": "user query",
            "follow_up_qeustions": None (by default),
            "answer": None (by default),
            "images": [] (by default),
            "results":
            [
                {
                'url': ,
                'title': ,
                'content': ,
                'score': ,
                'raw_content': ,
                }, ...
            ]
        }

    :param query:
    :return:
    """

    search_tool = TavilySearch(
        tavily_api_key=TAVILY_API,
        max_results=5,
        topic="general",
        include_raw_content=True,
    )
    results = search_tool.invoke(query)
    return results


def fetch_clean_content(url: str) -> str:
    """
    Trafilatura web search tool extracts the main content of a search result and filters noise like ads
    :param url:
    :return:
    """
    downloaded = trafilatura.fetch_url(url)

    return trafilatura.extract(downloaded)


def fetch_page_content(url):
    """
    Uses beautiful soup to extract the content of a search result but may contain noise
    :param url:
    :return:
    """
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    html = response.text

    # Parse HTML
    soup = BeautifulSoup(html, "html.parser")

    # Extract main text
    paragraphs = soup.find_all("p")
    text = "\n".join(p.get_text() for p in paragraphs)

    return text


if __name__ == '__main__':
    query = input("Enter search query: ")
    results = get_search_results(query)
    url = results["results"][0]["url"]
    raw_content = results["results"][0]["raw_content"]
    content = fetch_clean_content(url)
    print("-------trafilatura-------- \n\n", content)
    print("-------travily raw content--------\n\n", raw_content)


