DATASETS = [
    {
        "repo_name": "Project-Ikusei-MAIA-Mix",
        "emoji": "🤖",
        "subtitle": "Multi-Source Interleaved Corpus (85M Tokens: 60M Train / 15M QAT / 10M Verify) | Agentic PA &amp; Multimodal Companion",
        "task_categories": "- text-generation\n- image-text-to-text",
        "extra_tags": "- maia\n- agentic\n- function-calling",
        "other_links": [
            ("Archivist Mix", "/datasets/Project-Ikusei/Project-Ikusei-Archivist-Mix"),
            ("Playwright Mix", "/datasets/Project-Ikusei/Project-Ikusei-Playwright-Mix"),
        ],
        "overview_p1": (
            '<b style="color: #ffffff;">Project-Ikusei-MAIA-Mix</b> is an 85-million-token, batch-interleaved '
            "multimodal and text corpus engineered to train and calibrate the 32 fine-grained routed experts, router, and "
            'Multi-Token Prediction (MTP) heads for the <b style="color: #ffffff;">MAIA</b> '
            "(<i>Multimodal Artificial Intelligence Assistant</i>) model family."
        ),
        "overview_p2": (
            'Partitioned into <b style="color: #ffffff;">60M MoE training tokens, 15M 4-bit QAT tokens, and 10M verification tokens</b> '
            'around a <b style="color: #ffffff;">75% Domain Core / 25% Shared Anchor Backbone</b> ratio, '
            "this mix prevents MoE router collapse while equipping models for multi-step tool orchestration, "
            "OS/UI screen comprehension, and proactive personal assistant dialogue."
        ),
        "rows": [
            ("Agentic Tool Use &amp; Function Calling", "35%", "29.75M", "Verified JSON tool schemas, parallel API calls, and multi-turn tool orchestration", "glaiveai/glaive-function-calling-v2, NousResearch/hermes-function-calling-v1, argilla/apigen-function-calling"),
            ("Multimodal Screen, UI &amp; Visual Grounding", "25%", "21.25M", "Interleaved UI screenshots, webpage layouts, chart/diagram Q&amp;A, and visual grounding", "HuggingFaceM4/the_cauldron (screen2words, websight, chartqa, chart2text, plotqa, ai2d)"),
            ("Personal Assistant &amp; Companion Dialogue", "15%", "12.75M", "Natural, non-preachy assistant turns, system prompt adherence, and task planning", "HuggingFaceTB/smoltalk (everyday-conversations, systemchats-30k), allenai/tulu-3-sft-mixture"),
            ("General Reasoning &amp; Math Anchor", "15%", "12.75M", "Chain-of-thought logic, STEM reasoning, and coding sanity checks for MTP head stability", "open-thoughts/OpenThoughts-114k, AI-MO/NuminaMath-CoT, teknium/OpenHermes-2.5"),
            ("Anti-Refusal &amp; Nuanced Compliance", "10%", "8.50M", "Benign edge-case queries answered directly to reinforce Heretic refusal ablation", "mlabonne/orpo-dpo-mix-40k, argilla/ifeval-like-data (filtered)"),
        ],
        "models": [
            ("🌱", "Tane-MAIA-Gemma-4-9B-A3B-PLE-QAT"),
            ("🌿", "Naegi-MAIA-Gemma-4-21B-A6B-PLE-QAT"),
            ("🌳", "Jumoku-MAIA-Gemma-4-46B-A15B-QAT"),
            ("🌸", "Sakura-MAIA-Gemma-4-114B-A39B-QAT"),
        ],
        "changelog": "85M-token batch-interleaved multimodal corpus (60M train / 15M QAT / 10M verification) across 5 weighted buckets (75% agentic/multimodal PA core, 25% reasoning &amp; compliance anchor).",
    },
    {
        "repo_name": "Project-Ikusei-Archivist-Mix",
        "emoji": "📜",
        "subtitle": "Multi-Source Interleaved Corpus (85M Tokens: 60M Train / 15M QAT / 10M Verify) | Archival Digitization &amp; Research",
        "task_categories": "- text-generation\n- image-text-to-text",
        "extra_tags": "- archivist\n- ocr\n- document-parsing",
        "other_links": [
            ("MAIA Mix", "/datasets/Project-Ikusei/Project-Ikusei-MAIA-Mix"),
            ("Playwright Mix", "/datasets/Project-Ikusei/Project-Ikusei-Playwright-Mix"),
        ],
        "overview_p1": (
            '<b style="color: #ffffff;">Project-Ikusei-Archivist-Mix</b> is an 85-million-token, batch-interleaved '
            "multimodal and text corpus engineered to train and calibrate the 32 fine-grained routed experts, router, and "
            'Multi-Token Prediction (MTP) heads for the <b style="color: #ffffff;">Archivist</b> model family.'
        ),
        "overview_p2": (
            'Partitioned into <b style="color: #ffffff;">60M MoE training tokens, 15M 4-bit QAT tokens, and 10M verification tokens</b>, '
            "this corpus balances full-page document/book OCR and structured metadata cataloging (80%) with strict source-grounded QA "
            "anchors (20%) to eliminate hallucination on primary sources for teachers, librarians, historians, and managers."
        ),
        "rows": [
            ("Full-Page Document &amp; Scene OCR", "40%", "34.00M", "Scanned documents, handwriting, infographics, multi-region layouts, and scene text mapped to clean text", "HuggingFaceM4/the_cauldron (docvqa, visualmrc, rendered_text, infographic_vqa, ocrvqa, textcaps, textvqa, iam)"),
            ("Metadata &amp; Schema Structuring", "20%", "17.00M", "Complex tables, invoices, and unstructured records converted to strict JSON schemas and tabular answers", "HuggingFaceM4/the_cauldron (tat_qa, robut_wtq, robut_sqa, robut_wikisql), paraloq/json_data_extraction, shubh303/Invoice-to-Json"),
            ("Multi-Document Synthesis &amp; Educator Q&amp;A", "20%", "17.00M", "Cross-referencing multiple primary sources, multi-hop reasoning, and hierarchical table synthesis", "hotpotqa/hotpot_qa (distractor, fullwiki), HuggingFaceM4/the_cauldron (multihiertt)"),
            ("Strict Grounded Factuality Anchor", "20%", "17.00M", "Evidence-anchored scientific, financial, and unanswerable QA to prevent fabricating missing archive details", "rajpurkar/squad_v2, HuggingFaceM4/the_cauldron (finqa), qiaojin/PubMedQA (pqa_artificial), allenai/sciq"),
        ],
        "models": [
            ("🌱", "Tane-Archivist-Gemma-4-9B-A3B-PLE-QAT"),
            ("🌿", "Naegi-Archivist-Gemma-4-21B-A6B-PLE-QAT"),
            ("🌳", "Jumoku-Archivist-Gemma-4-46B-A15B-QAT"),
            ("🌸", "Sakura-Archivist-Gemma-4-114B-A39B-QAT"),
        ],
        "changelog": "85M-token batch-interleaved multimodal corpus (60M train / 15M QAT / 10M verification) across 4 weighted buckets (80% full-page OCR, schema extraction, and multi-doc synthesis; 20% strict grounded factuality anchor).",
    },
    {
        "repo_name": "Project-Ikusei-Playwright-Mix",
        "emoji": "🎭",
        "subtitle": "Multi-Source Interleaved Corpus (85M Tokens: 60M Train / 15M QAT / 10M Verify) | Roleplay, Fiction &amp; Worldbuilding",
        "task_categories": "- text-generation",
        "extra_tags": "- playwright\n- roleplay\n- creative-writing",
        "other_links": [
            ("MAIA Mix", "/datasets/Project-Ikusei/Project-Ikusei-MAIA-Mix"),
            ("Archivist Mix", "/datasets/Project-Ikusei/Project-Ikusei-Archivist-Mix"),
        ],
        "overview_p1": (
            '<b style="color: #ffffff;">Project-Ikusei-Playwright-Mix</b> is an 85-million-token, batch-interleaved '
            "creative writing and roleplay corpus engineered to train and calibrate the 32 fine-grained routed experts, router, "
            'and Multi-Token Prediction (MTP) heads for the <b style="color: #ffffff;">Playwright</b> model family.'
        ),
        "overview_p2": (
            'Partitioned into <b style="color: #ffffff;">60M MoE training tokens, 15M 4-bit QAT tokens, and 10M verification tokens</b> '
            'and curated to eliminate repetitive assistant clichés ("GPT-isms") and false-positive moralizing, '
            "this mix pairs long-context character sheet adherence and de-slopped literary prose (80%) with "
            "unfiltered dramatic conflict and complex constraint-following anchors (20%)."
        ),
        "rows": [
            ("Modern Character RP &amp; Card Adherence", "35%", "29.75M", "System-prompt character sheets, lorebook injections, persona tracking, and multi-turn scenes", "Gryphe/Sonnet3.5-Charcard-Roleplay, anthracite-org/kalo-opus-instruct-22k-no-refusal, anthracite-org/stheno-filtered-v1.1"),
            ("De-Slopped Creative Fiction &amp; Prose", "30%", "25.50M", "High-variance human and filtered narrative prose stripped of repetitive AI clichés", "anthracite-org/stheno-filtered-v1.1, euclaise/writingprompts, HuggingFaceTB/smoltalk"),
            ("Worldbuilding, Plotting &amp; Co-Authoring", "15%", "12.75M", "Outlining, magic/tech system design, character backstories, and iterative scene rewriting", "teknium/OpenHermes-2.5, allenai/tulu-3-sft-mixture, HuggingFaceTB/smoltalk"),
            ("Unfiltered Conflict &amp; Constraint Anchor", "20%", "17.00M", "Dramatic/villain perspectives without preachy disclaimers plus strict negative-constraint following", "argilla/ifeval-like-data, mlabonne/orpo-dpo-mix-40k, anthracite-org/kalo-opus-instruct-22k-no-refusal"),
        ],
        "models": [
            ("🌱", "Tane-Playwright-Gemma-4-9B-A3B-PLE-QAT"),
            ("🌿", "Naegi-Playwright-Gemma-4-21B-A6B-PLE-QAT"),
            ("🌳", "Jumoku-Playwright-Gemma-4-46B-A15B-QAT"),
            ("🌸", "Sakura-Playwright-Gemma-4-114B-A39B-QAT"),
        ],
        "changelog": "85M-token batch-interleaved corpus (60M train / 15M QAT / 10M verification) across 4 weighted buckets (80% character card RP, de-slopped prose, and worldbuilding; 20% unfiltered conflict &amp; constraint anchor).",
    },
]
