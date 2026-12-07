"""HOAH: the MCP tool that supplies situations for character matches.

contract.py  tool name, input schema, payload checks
server.py    the MCP server (stdio JSON-RPC), backed by the card library
render.py    speech and low-coherency embedding packets for an emotional query
client.py    stdio and in-process clients
source.py    what a match calls: HOAH first, the card library as fallback
skill_cards.py  new Bayesian situation-card kinds built from skills HOAH returns
"""
