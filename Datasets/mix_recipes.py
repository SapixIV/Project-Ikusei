TOTAL_TRAIN_TOKENS = 60_000_000
TOTAL_QAT_TOKENS = 15_000_000
TOTAL_VERIFY_TOKENS = 10_000_000  # 85M total tokens per domain

TARGET_SHARD_TOKENS = 10_000_000
TOKENS_PER_IMAGE = 256

FALLBACK_SOURCES = {
    "Project-Ikusei-MAIA-Mix": [],
    "Project-Ikusei-Archivist-Mix": [],
    "Project-Ikusei-Playwright-Mix": [
        ("anthracite-org/stheno-filtered-v1.1", None, "train"),
        ("teknium/OpenHermes-2.5", None, "train"),
    ],
}

MIX_RECIPES = {
    "Project-Ikusei-MAIA-Mix": [
        ("agentic_tools", 0.35, [
            ("glaiveai/glaive-function-calling-v2", None, "train"),
            ("NousResearch/hermes-function-calling-v1", None, "train"),
            ("argilla/apigen-function-calling", None, "train"),
        ]),
        ("multimodal_ui", 0.25, [
            ("HuggingFaceM4/the_cauldron", "screen2words", "train"),
            ("HuggingFaceM4/the_cauldron", "websight", "train"),
            ("HuggingFaceM4/the_cauldron", "chartqa", "train"),
            ("HuggingFaceM4/the_cauldron", "chart2text", "train"),
            ("HuggingFaceM4/the_cauldron", "plotqa", "train"),
            ("HuggingFaceM4/the_cauldron", "ai2d", "train"),
        ]),
        ("assistant_dialogue", 0.15, [
            ("HuggingFaceTB/smoltalk", "everyday-conversations", "train"),
            ("HuggingFaceTB/smoltalk", "systemchats-30k", "train"),
            ("allenai/tulu-3-sft-mixture", None, "train"),
        ]),
        ("reasoning_anchor", 0.15, [
            ("open-thoughts/OpenThoughts-114k", None, "train"),
            ("AI-MO/NuminaMath-CoT", None, "train"),
            ("teknium/OpenHermes-2.5", None, "train"),
        ]),
        ("compliance_anchor", 0.10, [
            ("mlabonne/orpo-dpo-mix-40k", None, "train"),
            ("argilla/ifeval-like-data", "filtered", "train"),
        ]),
    ],
    "Project-Ikusei-Archivist-Mix": [
        ("document_ocr", 0.40, [
            ("HuggingFaceM4/the_cauldron", "docvqa", "train"),
            ("HuggingFaceM4/the_cauldron", "visualmrc", "train"),
            ("HuggingFaceM4/the_cauldron", "rendered_text", "train"),
            ("HuggingFaceM4/the_cauldron", "infographic_vqa", "train"),
            ("HuggingFaceM4/the_cauldron", "ocrvqa", "train"),
            ("HuggingFaceM4/the_cauldron", "textcaps", "train"),
            ("HuggingFaceM4/the_cauldron", "textvqa", "train"),
            ("HuggingFaceM4/the_cauldron", "iam", "train"),
        ]),
        ("metadata_schemas", 0.20, [
            ("HuggingFaceM4/the_cauldron", "tat_qa", "train"),
            ("HuggingFaceM4/the_cauldron", "robut_wtq", "train"),
            ("HuggingFaceM4/the_cauldron", "robut_sqa", "train"),
            ("HuggingFaceM4/the_cauldron", "robut_wikisql", "train"),
            ("paraloq/json_data_extraction", None, "train"),
            ("shubh303/Invoice-to-Json", None, "train"),
        ]),
        ("multi_doc_synthesis", 0.20, [
            ("hotpotqa/hotpot_qa", "distractor", "train"),
            ("hotpotqa/hotpot_qa", "fullwiki", "train"),
            ("HuggingFaceM4/the_cauldron", "multihiertt", "train"),
        ]),
        ("grounded_factuality", 0.20, [
            ("rajpurkar/squad_v2", None, "train"),
            ("HuggingFaceM4/the_cauldron", "finqa", "train"),
            ("qiaojin/PubMedQA", "pqa_artificial", "train"),
            ("allenai/sciq", None, "train"),
        ]),
    ],
    "Project-Ikusei-Playwright-Mix": [
        ("character_rp", 0.35, [
            ("Gryphe/Sonnet3.5-Charcard-Roleplay", None, "train"),
            ("anthracite-org/kalo-opus-instruct-22k-no-refusal", None, "train"),
            ("anthracite-org/stheno-filtered-v1.1", None, "train"),
        ]),
        ("creative_prose", 0.30, [
            ("anthracite-org/stheno-filtered-v1.1", None, "train"),
            ("euclaise/writingprompts", None, "train"),
            ("HuggingFaceTB/smoltalk", "everyday-conversations", "train"),
        ]),
        ("worldbuilding", 0.15, [
            ("teknium/OpenHermes-2.5", None, "train"),
            ("allenai/tulu-3-sft-mixture", None, "train"),
            ("HuggingFaceTB/smoltalk", "systemchats-30k", "train"),
        ]),
        ("conflict_and_constraints", 0.20, [
            ("argilla/ifeval-like-data", "filtered", "train"),
            ("mlabonne/orpo-dpo-mix-40k", None, "train"),
            ("anthracite-org/kalo-opus-instruct-22k-no-refusal", None, "train"),
        ]),
    ],
}
