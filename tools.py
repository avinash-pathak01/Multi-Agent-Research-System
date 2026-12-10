import os
import requests

from dotenv import load_dotenv
from tavily import TavilyClient
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from langchain_core.tools import tool


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY not found in .env file")


# ==========================================
# 2. INITIALIZE TAVILY CLIENT
# ==========================================

tavily = TavilyClient(api_key=TAVILY_API_KEY)


# ==========================================
# 3. TOOL: WEB SEARCH
# ==========================================

@tool
def web_search(query: str) -> str:
    """
    Search the internet using Tavily API
    and return the top search result.
    """

    try:
        if not query or not query.strip():
            return "Please provide a valid search query."

        # Perform web search
        response = tavily.search(query=query)

        results = response.get("results", [])

        if not results:
            return "No search results found."

        # Get top search result
        top_result = results[0]

        title = top_result.get("title", "No title available")
        url = top_result.get("url", "No URL available")

        content = (
            top_result.get("content")
            or top_result.get("snippet")
            or "No content available"
        )

        return (
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Content: {content[:4000]}"
        )

    except Exception as e:
        return f"Web search error: {str(e)}"


# ==========================================
# 4. TOOL: WEB SCRAPER
# ==========================================

@tool
def web_scraper(url: str) -> str:
    """
    Extract meaningful textual content from
    a webpage using Requests and BeautifulSoup.
    """

    try:
        # Validate URL
        parsed_url = urlparse(url)

        if (
            parsed_url.scheme not in ("http", "https")
            or not parsed_url.netloc
        ):
            return "Invalid URL. Provide a valid HTTP or HTTPS URL."

        # Send HTTP request
        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=15
        )

        response.raise_for_status()

        # Check HTML response
        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        if "html" not in content_type:
            return "The provided URL does not contain an HTML webpage."

        # Parse HTML
        soup = BeautifulSoup(
            response.content,
            "html.parser"
        )

        # Remove unnecessary HTML elements
        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript",
            "svg",
            "form"
        ]):
            tag.decompose()

        # Find main webpage content
        main_content = (
            soup.find("main")
            or soup.find("article")
            or soup.body
            or soup
        )

        # Extract readable text
        lines = [
            line.strip()
            for line in main_content.get_text(
                separator="\n"
            ).splitlines()
            if line.strip()
        ]

        text = "\n".join(lines)

        if not text:
            return "No readable content found."

        # Limit extracted content
        return text[:3000]

    except requests.exceptions.RequestException as e:
        return f"Web scraping error: {str(e)}"

    except Exception as e:
        return f"Unexpected error: {str(e)}"


# ==========================================
# 5. AVAILABLE TOOLS
# ==========================================

tools = [
    web_search,
    web_scraper
]