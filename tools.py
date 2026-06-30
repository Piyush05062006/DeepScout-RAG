from langchain_core.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from rich import print #use to print most nicely
from dotenv import load_dotenv
load_dotenv()
tavily=TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic. Returns Titles, URL and snippets."""
    # Tavily returns a dictionary; we cast it to a string to match the tool's return type hint
    results = tavily.search(query=query, max_results=5)
    return str(results)
@tool
def scrape_url(url:str)->str:
    """Scrape and return clean text content from a given url for deep reading"""
    try:
        resp=requests.get(url,timeout=8,headers={"User-Agent":"Piyush"})
        soup=BeautifulSoup(resp.text,"html.parser")
        tags=["script","style","nav","footer"]
        for tag in tags:
            for element in soup.find_all(tag):
                element.decompose()
        return soup.get_text(separator=" ",strip=True)[:3000] #return only 3000 char
    except Exception as e:
        return f"could not scrape URL:{str(e)}"


#just for testing
if __name__ == "__main__":
    print(web_search.invoke("What are the recent news of war?"))
