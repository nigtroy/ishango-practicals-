"""Lecture 14: a tiny MCP server exposing two tools.

Try it in the MCP Inspector (needs Node.js):
    uv run --group mcp mcp dev lectures/lec14_systems/03_mcp_server.py
Or add it to Claude Desktop / any MCP host with the command:
    uv run --group mcp python lectures/lec14_systems/03_mcp_server.py
"""

# MCP Python SDK v2: the server class is MCPServer (it was called FastMCP in v1).
from mcp.server.mcpserver import MCPServer

server = MCPServer("ishango-tools")


@server.tool()
def count_words(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


@server.tool()
def cedis_to_usd(amount_ghs: float) -> float:
    """Convert Ghana cedis to US dollars at a fixed demo rate."""
    return round(amount_ghs / 12.4, 2)


@server.resource("course://syllabus")
def syllabus() -> str:
    """The course outline, exposed as a read-only resource."""
    return "Lecture 12: LLM fundamentals. Lecture 13: agents. Lecture 14: RAG, LangGraph, MCP, evaluation."


if __name__ == "__main__":
    server.run()  # speaks MCP over stdin/stdout

# Discuss: function calling = how ONE model asks for a tool.
#          MCP = a standard way to PACKAGE and SERVE tools so ANY host app can use them.
