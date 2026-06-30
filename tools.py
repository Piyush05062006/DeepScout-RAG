import os
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage  
from dotenv import load_dotenv

load_dotenv()
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str, tool_call_id: str) -> ToolMessage:
    """Search the web for recent and reliable information on a topic. Returns Titles, URL and snippets."""
    try:
        results = tavily.search(query=query, max_results=3)
        return ToolMessage(content=str(results), tool_call_id=tool_call_id)
    except Exception as e:
        return ToolMessage(content=f"Search failed: {str(e)}", tool_call_id=tool_call_id)

@tool
def scrape_url(url: str, tool_call_id: str) -> ToolMessage:
    """Scrape and return clean text content from a given url for deep reading"""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Piyush"})
        soup = BeautifulSoup(resp.text, "html.parser")
        tags = ["script", "style", "nav", "footer"]
        for tag in tags:
            for element in soup.find_all(tag):
                element.decompose()
        clean_text = soup.get_text(separator=" ", strip=True)[:3000]        
        return ToolMessage(content=clean_text, tool_call_id=tool_call_id)
    except Exception as e:
        return ToolMessage(content=f"could not scrape URL: {str(e)}", tool_call_id=tool_call_id)