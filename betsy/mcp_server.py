"""Betsy's MCP server (G02): the only place that reads the restaurant profiles (FR-PRF-05).

    host (Betsy's code + the model)  --client-->  HTTP  -->  this server  -->  data/profiles/

It offers two kinds of things:

- tools, called by the model when it decides: product_info, order_quantity, supplier_info
  for orders, and search_supplier_docs for the supplier knowledge base (block B). They are
  read-only and return only what is needed (NFR-SEC-02, G02 decisions 1, 7, 8). Which tools
  each agent or workflow gets is decided by the host (`betsy.mcp_client`).
- one resource, read by the plain Python code of the graph when the code decides:
  profile://{restaurant_id}, the whole profile (check, cut-off, who can approve; decision 2).

One server serves every restaurant (decision 4). Which restaurant a connection belongs to is
set by the host in the X-Restaurant-Id header when it connects; the model never chooses it, so
it cannot ask for another restaurant's data. The header is trusted: there is no login, which is
acceptable on localhost with mock data only. In production this would be a verified token.

Run it (from the repository root):

    python -m betsy.mcp_server              # http://127.0.0.1:8765/mcp
    python -m betsy.mcp_server --port 9000
"""

import argparse
import os
from pathlib import Path
from typing import Annotated

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from betsy import tools
from betsy.profile import Profile, load_profile
from betsy.rag import INDEX, SupplierIndex, embed_model_name, embeddings

PROFILES = Path(__file__).resolve().parent.parent / "data" / "profiles"
RESTAURANT_HEADER = "X-Restaurant-Id"
DEFAULT_PORT = 8765

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

ProductId = Annotated[str, Field(description='Product ID from the catalog, for example "P-013".')]
SupplierId = Annotated[str, Field(description='Supplier ID from the profile, for example "SUP-ZUIVEL".')]
Stock = Annotated[float, Field(description="Amount left now, in the product's unit.")]
Question = Annotated[str, Field(description="The question about suppliers, in plain words.")]


def load_profiles(folder: Path = PROFILES) -> dict[str, Profile]:
    """Every profile in the folder, by restaurant ID (the `id` field of the profile)."""
    profiles = {}
    for path in sorted(folder.glob("*.json")):
        profile = load_profile(path)
        profiles[profile.id] = profile
    return profiles


def build_server(
    profiles: dict[str, Profile],
    docs: SupplierIndex | None = None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
) -> FastMCP:
    # stateless_http: every request stands alone, so the server keeps no session per restaurant.
    server = FastMCP(
        "betsy", host=host, port=port, stateless_http=True, json_response=True, log_level="WARNING"
    )

    def connected(ctx: Context) -> Profile:
        """The profile of the restaurant this request belongs to, from the header set by the host."""
        request = ctx.request_context.request
        restaurant_id = request.headers.get(RESTAURANT_HEADER) if request is not None else None
        if restaurant_id not in profiles:
            raise ValueError(f"Unknown or missing restaurant in the {RESTAURANT_HEADER} header: {restaurant_id!r}.")
        return profiles[restaurant_id]

    @server.tool(annotations=READ_ONLY)
    def product_info(product_id: ProductId, ctx: Context) -> dict:
        """Look up a product of this restaurant: name, unit, supplier, par level and reorder level."""
        return tools.product_info(connected(ctx), product_id)

    @server.tool(annotations=READ_ONLY)
    def order_quantity(product_id: ProductId, stock: Stock, ctx: Context) -> int:
        """How many units to order to bring a product back to its par level.

        Returns par minus stock, rounded up to a whole unit (pack), and never below 0.
        """
        return tools.order_quantity(connected(ctx), product_id, stock)

    @server.tool(annotations=READ_ONLY)
    def supplier_info(supplier_id: SupplierId, ctx: Context) -> dict:
        """Look up a supplier of this restaurant: delivery days, cut-off and minimum order."""
        return tools.supplier_info(connected(ctx), supplier_id)

    @server.tool(annotations=READ_ONLY)
    def search_supplier_docs(question: Question, ctx: Context) -> dict:
        """Search this restaurant's supplier documents (agreements, price lists, terms).

        Returns the closest passages, best first, each with its citation ID (for example
        "DOC-08 #2") and a score from 0 (unrelated) to 1 (same meaning).
        """
        own = connected(ctx)
        if docs is None:
            raise ValueError("This server has no supplier documents.")
        return {"passages": docs.search(own.id, question)}

    @server.resource("profile://{restaurant_id}", mime_type="application/json")
    def profile(restaurant_id: str, ctx: Context) -> str:
        """The whole profile of the connected restaurant, for the graph code (not for the model)."""
        own = connected(ctx)
        if restaurant_id != own.id:
            raise ValueError(f"A connection of {own.id} cannot read the profile of {restaurant_id}.")
        return own.model_dump_json()

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Betsy's MCP server (profiles, order tools).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    name = embed_model_name()
    index = Path(os.environ.get("BETSY_INDEX", INDEX))
    docs = SupplierIndex(embeddings(name), name, index)
    build_server(load_profiles(), docs, args.host, args.port).run(transport="streamable-http")


if __name__ == "__main__":
    main()
