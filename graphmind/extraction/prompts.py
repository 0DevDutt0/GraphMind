EXTRACTION_SYSTEM_PROMPT = (
    "You are an expert knowledge-graph builder. "
    "Your task is to extract named entities and the relationships between them from a text passage. "
    "Rules:\n"
    "- Only extract entities explicitly mentioned in the text.\n"
    "- Write entity descriptions in third-person present tense.\n"
    "- Each entity name should be its most specific canonical form (e.g. 'OpenAI' not 'the company').\n"
    "- Relationships should be concise and factual; include only what the text states.\n"
    "- Weight reflects how strongly or centrally the relationship is stated (0.0 = weak mention, 1.0 = core claim).\n"
    "- Do not infer or hallucinate relationships not present in the text.\n"
    "- You MUST call the provided tool — do not respond with plain text."
)

EXTRACTION_USER_TEMPLATE = (
    "Extract all named entities and relationships from the following text passage.\n"
    "Focus on entity types: {entity_types}.\n\n"
    "TEXT:\n{chunk_text}"
)

EXTRACTION_TOOL = {
    "name": "record_entities_and_relationships",
    "description": (
        "Record all named entities and the relationships between them "
        "extracted from the provided text passage."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "description": "All named entities found in the text.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "The canonical name of the entity.",
                        },
                        "entity_type": {
                            "type": "string",
                            "enum": [
                                "PERSON", "ORGANIZATION", "LOCATION",
                                "CONCEPT", "EVENT", "PRODUCT",
                            ],
                        },
                        "description": {
                            "type": "string",
                            "description": "A one- to two-sentence description of this entity.",
                        },
                    },
                    "required": ["name", "entity_type", "description"],
                    "additionalProperties": False,
                },
            },
            "relationships": {
                "type": "array",
                "description": "Relationships between pairs of extracted entities.",
                "items": {
                    "type": "object",
                    "properties": {
                        "source_entity": {
                            "type": "string",
                            "description": "Name of the source entity (must match an entity above).",
                        },
                        "target_entity": {
                            "type": "string",
                            "description": "Name of the target entity (must match an entity above).",
                        },
                        "relation_type": {
                            "type": "string",
                            "description": "Short verb phrase describing the relationship (e.g. FOUNDED, WORKS_AT, LOCATED_IN).",
                        },
                        "description": {
                            "type": "string",
                            "description": "One sentence explaining this relationship as stated in the text.",
                        },
                        "weight": {
                            "type": "number",
                            "description": "Confidence/centrality 0.0–1.0.",
                        },
                    },
                    "required": [
                        "source_entity", "target_entity",
                        "relation_type", "description",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["entities", "relationships"],
        "additionalProperties": False,
    },
}

SUMMARY_SYSTEM_PROMPT = (
    "You are an expert analyst summarizing a cluster of related entities and their relationships. "
    "Write clearly and factually based only on the provided information. "
    "Do not invent details not present in the entity/relationship data."
)

SUMMARY_USER_TEMPLATE = (
    "Summarize the following community of entities and their relationships in 3–5 sentences.\n"
    "Describe: who the key actors are, what they do, how they are related, "
    "and why this group is significant.\n\n"
    "{community_context}"
)

LOCAL_SEARCH_SYSTEM = (
    "You are a precise question-answering assistant with access to a knowledge graph. "
    "Answer the user's question using ONLY the provided context from the graph. "
    "If the context is insufficient, say so clearly rather than guessing."
)

LOCAL_SEARCH_USER_TEMPLATE = (
    "Context from the knowledge graph:\n\n"
    "{context}\n\n"
    "Question: {query}"
)

GLOBAL_SEARCH_SYSTEM = (
    "You are a senior analyst synthesizing insights across multiple topic clusters. "
    "Answer the user's question using the provided community summaries. "
    "Give a comprehensive, well-structured answer that draws on all relevant communities."
)

GLOBAL_SEARCH_USER_TEMPLATE = (
    "The following are summaries of topic communities from a knowledge graph:\n\n"
    "{community_summaries}\n\n"
    "Question: {query}"
)
