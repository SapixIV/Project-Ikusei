from pathlib import Path

HF_NAMESPACE = "Project-Ikusei"
DATASET_VERSION = "v1.0"
OUTPUT_DIR = Path("model_cards")

DATASET_REPOS = {
    "MAIA": f"{HF_NAMESPACE}/Project-Ikusei-MAIA-Mix",
    "Archivist": f"{HF_NAMESPACE}/Project-Ikusei-Archivist-Mix",
    "Playwright": f"{HF_NAMESPACE}/Project-Ikusei-Playwright-Mix",
}

TIERS = [
    {
        "key": "tane",
        "name": "Tane",
        "emoji": "🌱",
        "tier_label": "Seed / E2B Tier",
        "base_repo": "google/gemma-4-E2B-it",
        "heretic_repo": f"{HF_NAMESPACE}/Tane-Heretic-Gemma-4-E2B",
        "backbone_label": "Gemma 4 E2B",
        "arch_suffix": "Gemma-4-9B-A3B-PLE-QAT",
        "total_params": "9.07B",
        "active_params": "2.67B",
        "q4_size": "~5.1 GiB",
        "dims": "35L / 1,536 / 6,144 / 768",
        "ple": "Included (5.10B base w/ PLE; 2.30B effective)",
        "modalities": "Text, Image & Audio",
        "supports_audio": True,
    },
    {
        "key": "naegi",
        "name": "Naegi",
        "emoji": "🌿",
        "tier_label": "Sapling / E4B Tier",
        "base_repo": "google/gemma-4-E4B-it",
        "heretic_repo": f"{HF_NAMESPACE}/Naegi-Heretic-Gemma-4-E4B",
        "backbone_label": "Gemma 4 E4B",
        "arch_suffix": "Gemma-4-21B-A6B-PLE-QAT",
        "total_params": "21.22B",
        "active_params": "5.74B",
        "q4_size": "~11.9 GiB",
        "dims": "42L / 2,560 / 10,240 / 1,280",
        "ple": "Included (8.00B base w/ PLE; 4.50B effective)",
        "modalities": "Text, Image & Audio",
        "supports_audio": True,
    },
    {
        "key": "jumoku",
        "name": "Jumoku",
        "emoji": "🌳",
        "tier_label": "Tree / 12B Tier",
        "base_repo": "google/gemma-4-12B-it",
        "heretic_repo": f"{HF_NAMESPACE}/Jumoku-Heretic-Gemma-4-12B",
        "backbone_label": "Gemma 4 12B",
        "arch_suffix": "Gemma-4-46B-A15B-QAT",
        "total_params": "45.93B",
        "active_params": "15.14B",
        "q4_size": "~25.7 GiB",
        "dims": "48L / 3,840 / 15,360 / 1,920",
        "ple": "None",
        "modalities": "Text & Image",
        "supports_audio": False,
    },
    {
        "key": "sakura",
        "name": "Sakura",
        "emoji": "🌸",
        "tier_label": "Flagship Bloom / 31B Tier",
        "base_repo": "google/gemma-4-31B-it",
        "heretic_repo": f"{HF_NAMESPACE}/Sakura-Heretic-Gemma-4-31B",
        "backbone_label": "Gemma 4 31B",
        "arch_suffix": "Gemma-4-114B-A39B-QAT",
        "total_params": "113.95B",
        "active_params": "38.51B",
        "q4_size": "~63.8 GiB",
        "dims": "60L / 5,376 / 21,504 / 2,688",
        "ple": "None",
        "modalities": "Text & Image",
        "supports_audio": False,
    },
]

VARIANTS = [
    {
        "key": "maia",
        "name": "MAIA",
        "full_title": "Multimodal Artificial Intelligence Assistant",
        "overview_focus": (
            "tuned for multimodal personal assistance, daily task management, "
            "tool calling, and agentic companion workflows"
        ),
        "intended_use": [
            ("Agentic Personal Assistant:", "Multi-step task execution, scheduling, and JSON tool orchestration."),
            ("Multimodal Companion:", "Contextual reasoning across text, UI screenshots, and visual inputs."),
            ("General Problem Solving:", "High-efficiency assistant workflows with low active-parameter latency."),
        ],
    },
    {
        "key": "archivist",
        "name": "Archivist",
        "full_title": "Archival Digitization &amp; Research Specialist",
        "overview_focus": (
            "specialized in digitizing and structuring historical records, journals, "
            "scanned images, and physical archives for educators, librarians, historians, and managers"
        ),
        "intended_use": [
            ("Document &amp; Image Digitization:", "Transcribing handwritten journals, historical manuscripts, and multi-column scans."),
            ("Dataset Structuring:", "Extracting clean metadata, tables, Dublin Core, BibTeX, and JSON/CSV schemas."),
            ("Institutional Research:", "Supporting librarians, teachers, historians, and records managers with grounded synthesis."),
        ],
    },
    {
        "key": "playwright",
        "name": "Playwright",
        "full_title": "Interactive Fiction, Roleplay &amp; Creative Writing Specialist",
        "overview_focus": (
            "engineered for long-form creative writing, dynamic character roleplay, "
            "worldbuilding, and uncensored interactive storytelling"
        ),
        "intended_use": [
            ("Roleplay &amp; Character Consistency:", "Maintaining distinct character voices, lorebooks, and persona state over long contexts."),
            ("Creative Writing &amp; Co-Authoring:", "Drafting narrative fiction, dialogue, scripts, and richly detailed settings."),
            ("Interactive Storytelling:", "Unfiltered narrative exploration without repetitive clichés or moralizing refusals."),
        ],
    },
]
