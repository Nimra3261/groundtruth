"""Server-side tool declarations.

Both tools run on Anthropic's infrastructure — no client-side search API key
to manage, no scraping code to maintain.
"""

WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}
WEB_FETCH_TOOL = {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 3}

RESEARCH_TOOLS = [WEB_SEARCH_TOOL, WEB_FETCH_TOOL]
