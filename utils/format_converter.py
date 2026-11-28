import json
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict

from llama_index.core.schema import ImageNode, TextNode


def nodes2dict(nodes) -> Dict[str, Any]:
    return {
        "response": None,
        "source_nodes": [node.to_dict() for node in nodes],
        "metadata": None,
    }


def nodefile2node(input_file, *, expected_sha256=None):
    payload = Path(input_file).read_bytes()
    if expected_sha256 is not None and sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"Index changed while being loaded: {input_file}. Retry with a stable index.")
    records = json.loads(payload.decode("utf-8"))
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError(f"Index file must contain a JSON list of node objects: {input_file}")
    nodes = []
    for item in records:
        node_type = item.get("class_name")
        if node_type == "TextNode" and item.get("text"):
            nodes.append(TextNode.from_dict(item))
        elif node_type == "ImageNode":
            nodes.append(ImageNode.from_dict(item))
        elif node_type != "TextNode":
            raise ValueError(f"Unsupported index node type {node_type!r} in {input_file}")
    return nodes
