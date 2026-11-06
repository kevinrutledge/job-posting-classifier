"""The request and response shapes of /embed and /embed/query, the contract a client of the service is written against.

A change to a field name, a type, or a required field fails here, before a client sees it. The schema titles pydantic
adds are left out, since no client reads them.
"""

from serve.app import create_app

POSTING = {"type": "object", "required": ["title", "description"],
           "properties": {"title": {"type": "string"}, "description": {"type": "string"}}}

EMBEDDINGS = {"type": "object", "required": ["model", "embeddings"],
              "properties": {"model": {"type": "string"},
                             "embeddings": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}}}

CONTRACT = {
    "/embed": (
        {"type": "object", "required": ["postings"],
         "properties": {"postings": {"type": "array", "items": POSTING}}},
        EMBEDDINGS,
    ),
    "/embed/query": (
        {"type": "object", "required": ["queries"],
         "properties": {"queries": {"type": "array", "items": {"type": "string"}}}},
        EMBEDDINGS,
    ),
}


def resolve(schema, components):
    """Inline each $ref and drop each schema's title, keeping a property named title."""
    if "$ref" in schema:
        return resolve(components[schema["$ref"].rsplit("/", 1)[1]], components)
    resolved = {key: value for key, value in schema.items() if key != "title"}
    if "properties" in schema:
        resolved["properties"] = {name: resolve(value, components) for name, value in schema["properties"].items()}
    if "items" in schema:
        resolved["items"] = resolve(schema["items"], components)
    return resolved


def test_the_embed_shapes_match_the_contract():
    spec = create_app(None, None).openapi()
    components = spec["components"]["schemas"]
    for path, (request, response) in CONTRACT.items():
        operation = spec["paths"][path]["post"]
        assert resolve(operation["requestBody"]["content"]["application/json"]["schema"], components) == request
        assert resolve(operation["responses"]["200"]["content"]["application/json"]["schema"], components) == response
