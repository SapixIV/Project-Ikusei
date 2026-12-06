import sys
from config import DATASET_REPOS, DATASET_VERSION, HF_NAMESPACE, OUTPUT_DIR, TIERS, VARIANTS

def preflight_check() -> bool:
    failures = []
    if len(TIERS) != 4 or len(VARIANTS) != 3:
        failures.append(f"Expected 4 tiers and 3 variants (12 models), got {len(TIERS)} tiers x {len(VARIANTS)} variants.")
    for t in TIERS:
        for req in ("base_repo", "heretic_repo", "arch_suffix"):
            if not t.get(req):
                failures.append(f"Tier '{t.get('name')}' missing '{req}'.")
    if failures:
        print("MODEL CARD PREFLIGHT FAILED:")
        for f in failures:
            print("  - " + f)
        return False
    return True

def get_repo_name(tier: dict, variant: dict) -> str:
    return f"{tier['name']}-{variant['name']}-{tier['arch_suffix']}"

def build_html_matrix(current_tier_key: str, current_variant_key: str) -> str:
    rows = []
    for idx, t in enumerate(TIERS):
        bg = "#151e19" if idx % 2 == 0 else "#121a15"
        cells = []
        for v in VARIANTS:
            repo_name = get_repo_name(t, v)
            href = f"/{HF_NAMESPACE}/{repo_name}"
            label = f"{t['name']}-{v['name']}"
            if t["key"] == current_tier_key and v["key"] == current_variant_key:
                cells.append(
                    f'<td style="padding: 10px; border: 1px solid #2a3f32; background-color: #1f3327;">'
                    f'<a href="{href}" style="color: #f3c65f; font-weight: 700; text-decoration: none;">★ {label}</a></td>'
                )
            else:
                cells.append(
                    f'<td style="padding: 10px; border: 1px solid #2a3f32;">'
                    f'<a href="{href}" style="color: #f48fb1; text-decoration: none;">{label}</a></td>'
                )

        rows.append(
            f'    <tr style="background-color: {bg};">\n'
            f'      <td style="padding: 10px; border: 1px solid #2a3f32;">{t["emoji"]} <b style="color: #ffffff;">{t["name"]}</b></td>\n'
            f'      <td style="padding: 10px; border: 1px solid #2a3f32;">{t["backbone_label"]}</td>\n'
            f'      <td style="padding: 10px; border: 1px solid #2a3f32;">{t["total_params"]} / {t["active_params"]}</td>\n'
            f'      <td style="padding: 10px; border: 1px solid #2a3f32;">{t["q4_size"]}</td>\n'
            f'      {cells[0]}\n      {cells[1]}\n      {cells[2]}\n'
            f'    </tr>'
        )

    return "\n".join([
        '<table style="width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 13px; color: #e2e8e4;">',
        '  <thead>',
        '    <tr style="background-color: #1a2920; color: #f3c65f; text-align: left;">',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Growth Stage</th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Backbone</th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Total / Active</th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Est. Q4_K_M</th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">MAIA <i>(Agentic PA)</i></th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Archivist <i>(Research)</i></th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Playwright <i>(Creative)</i></th>',
        '    </tr>',
        '  </thead>',
        '  <tbody>',
        "\n".join(rows),
        '  </tbody>',
        '</table>',
    ])

def render_model_card(tier: dict, variant: dict) -> str:
    repo_name = get_repo_name(tier, variant)
    dataset_repo = DATASET_REPOS[variant["name"]]
    dataset_href = f"/datasets/{dataset_repo}"
    heretic_repo = tier["heretic_repo"]
    heretic_short = heretic_repo.split("/")[-1]
    matrix_html = build_html_matrix(tier["key"], variant["key"])
    code_style = 'background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;'
    apache_url = "https" + "://www.apache.org/licenses/LICENSE-2.0"

    tag_list = [
        "project-ikusei",
        "gemma4",
        "moe",
        "sparse-upcycling",
        "mtp",
        "multi-token-prediction",
        "vision",
    ]
    if tier.get("supports_audio"):
        tag_list.append("audio")
    tag_list.extend([
        "abliterated",
        "heretic",
        "qat",
        variant["key"],
        tier["key"],
    ])
    tags_yaml = "tags:\n" + "\n".join(f"- {tag}" for tag in tag_list)

    intended_items = "\n".join(
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">{head}</b> {body}</li>'
        for head, body in variant["intended_use"]
    )
    lines = [
        "---",
        "license: apache-2.0",
        "language:\n- en",
        "library_name: transformers",
        "pipeline_tag: image-text-to-text",
        f"base_model:\n- {tier['base_repo']}\n- {heretic_repo}",
        "base_model_relation: finetune",
        f"datasets:\n- {dataset_repo}",
        tags_yaml,
        "---\n",
        '<div style="background-color: #111814; color: #e2e8e4; padding: 28px; border-radius: 12px; border: 1px solid #26382d; font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; line-height: 1.6;">\n',
        f'<h1 style="color: #f3c65f; margin: 0 0 8px 0; font-size: 26px;">{tier["emoji"]} {repo_name}</h1>\n',
        '<div style="border-left: 4px solid #f3c65f; padding: 8px 14px; background-color: #17211b; color: #f4f7f5; font-weight: 600; margin-bottom: 16px; border-radius: 0 6px 6px 0;">',
        'Project Ikusei &nbsp;|&nbsp; Sparse-Upcycled Fine-Grained MoE &nbsp;|&nbsp; Multi-Token Prediction (MTP) &nbsp;|&nbsp; Heretic Abliterated &nbsp;|&nbsp; QAT 4-Bit Ready',
        '</div>\n',
        '<p style="margin-bottom: 20px;">',
        f'  <a href="/{HF_NAMESPACE}" style="color: #f3c65f; font-weight: 600; text-decoration: none;">Project Ikusei Hub</a> &nbsp;•&nbsp;',
        f'  <a href="{dataset_href}" style="color: #f48fb1; font-weight: 600; text-decoration: none;">{variant["name"]} Dataset ({DATASET_VERSION})</a> &nbsp;•&nbsp;',
        f'  <a href="/{heretic_repo}" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Heretic Rootstock ({heretic_short})</a> &nbsp;•&nbsp;',
        f'  <a href="/{tier["base_repo"]}" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Upstream Base ({tier["backbone_label"]})</a>',
        '</p>\n',
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        '<h3 style="color: #f3c65f; margin-bottom: 8px;">Overview</h3>',
        '<p style="color: #e2e8e4;">',
        '  <b style="color: #ffffff;">Project Ikusei</b> (<i>cultivation</i>) is a series of sparse-upcycled, fine-grained Mixture-of-Experts (MoE) language models with integrated <b style="color: #ffffff;">Multi-Token Prediction (MTP)</b> heads and <b style="color: #ffffff;">orthogonalized refusal-direction ablation</b>, derived from <b style="color: #ffffff;">Google\'s Gemma 4</b>.',
        '</p>',
        '<p style="color: #e2e8e4;">',
        f'  <b style="color: #ffffff;">{tier["name"]}-{variant["name"]}</b> ({variant["full_title"]}) is the <b style="color: #ffffff;">{tier["backbone_label"]}-derived ({tier["total_params"]} total / {tier["active_params"]} active)</b> model in the Ikusei lineup, {variant["overview_focus"]}.',
        '</p>\n',
        f'<h3 style="color: #f3c65f; margin-bottom: 8px;">Intended Use ({variant["name"]} Series)</h3>',
        '<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">',
        intended_items,
        '</ul>\n',
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        '<h3 style="color: #f3c65f; margin-bottom: 10px;">Cultivation &amp; Upcycling Pipeline</h3>',
        '<ol style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">',
        f'  <li style="margin-bottom: 8px;"><b style="color: #ffffff;">Orthogonalized Refusal-Direction Ablation (Heretic):</b> Removes refusal responses from <a href="/{tier["base_repo"]}" style="color: #f48fb1; text-decoration: none;"><code style="{code_style}">{tier["base_repo"]}</code></a> without degrading baseline intelligence, producing the <a href="/{heretic_repo}" style="color: #f48fb1; text-decoration: none;"><code style="{code_style}">{heretic_repo}</code></a> rootstock.</li>',
        f'  <li style="margin-bottom: 8px;"><b style="color: #ffffff;">Sparse MoE Upcycling &amp; MTP Integration:</b> Retains the intact dense backbone as 1 full-width shared expert, adds 32 fine-grained routed experts (<code style="{code_style}">1/8</code> FFN width), and attaches Multi-Token Prediction heads.</li>',
        f'  <li style="margin-bottom: 8px;"><b style="color: #ffffff;">Domain &amp; Router Training (60M Tokens):</b> Trains the router, experts, and MTP heads on <b style="color: #ffffff;">60 million tokens</b> of multi-source interleaved data from <a href="{dataset_href}" style="color: #f48fb1; text-decoration: none;"><code style="{code_style}">{dataset_repo}</code></a> (<code style="{code_style}">{DATASET_VERSION}</code>).</li>',
        f'  <li style="margin-bottom: 8px;"><b style="color: #ffffff;">4-Bit QAT &amp; Verification (25M Tokens):</b> Finalizes weights with <b style="color: #ffffff;">15 million tokens</b> of Quantization-Aware Training for 4-bit formats (<code style="{code_style}">Q4_K_M</code>, <code style="{code_style}">AWQ</code>, <code style="{code_style}">EXL2</code>), followed by a <b style="color: #ffffff;">10 million token</b> verification pass.</li>',
        '</ol>\n',
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        '<h3 style="color: #f3c65f; margin-bottom: 12px;">Project Ikusei Model Matrix</h3>',
        matrix_html,
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        f'<h3 style="color: #f3c65f; margin-bottom: 8px;">Architecture Specs ({tier["name"]} / {tier["tier_label"]})</h3>',
        '<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Topology:</b> 32 Routed Experts (<code style="{code_style}">1/8</code> FFN width) + 1 Full-Width Shared Backbone Expert + MTP Heads</li>',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Input Modalities:</b> {tier["modalities"]}</li>',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Dimensions (L / H / I / Expert I):</b> <code style="{code_style}">{tier["dims"]}</code></li>',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Active Compute / Token:</b> ~{tier["active_params"]} parameters</li>',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Total Parameters:</b> ~{tier["total_params"]} parameters</li>',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Per-Layer Embeddings (PLE):</b> {tier["ple"]}</li>',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Quantization:</b> 4-bit QAT (<code style="{code_style}">Q4_K_M</code> {tier["q4_size"]} text-only)</li>',
        '</ul>\n',
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        '<h3 style="color: #f3c65f; margin-bottom: 8px;">License, Attribution &amp; Responsibility</h3>',
        '<p style="color: #e2e8e4; margin-bottom: 10px;">',
        f'  This model is a modified derivative of <b style="color: #ffffff;">Google\'s Gemma 4</b> (<a href="/{tier["base_repo"]}" style="color: #f48fb1; text-decoration: none;"><code style="{code_style}">{tier["base_repo"]}</code></a>) via <a href="/{heretic_repo}" style="color: #f48fb1; text-decoration: none;"><code style="{code_style}">{heretic_repo}</code></a> and is distributed under the <a href="{apache_url}" style="color: #f3c65f; font-weight: 600; text-decoration: none;">Apache License 2.0</a>.',
        '</p>',
        '<div style="background-color: #17211b; color: #a8b8ae; padding: 12px 14px; border-radius: 6px; border: 1px solid #2a3f32; font-family: monospace; font-size: 12px; line-height: 1.5; margin-bottom: 12px;">',
        '  Copyright 2026 Project Ikusei (Derived from Google Gemma 4)<br /><br />',
        f'  Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at <code style="color: #f3c65f;">www.apache.org/licenses/LICENSE-2.0</code><br /><br />',
        '  Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.',
        '</div>',
        '<p style="color: #e2e8e4; margin-bottom: 0;">',
        '  <b style="color: #ffffff;">Uncensored Weights Notice:</b> Because refusal directions have been ablated via the Heretic technique, this model will not refuse sensitive or controversial prompts out of the box. Deployers and end users are solely responsible for implementing appropriate application-level guardrails and complying with all applicable laws.',
        '</p>\n',
        '</div>',
    ]
    return "\n".join(lines)

def main():
    if not preflight_check():
        sys.exit(1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for tier in TIERS:
        for variant in VARIANTS:
            repo_name = get_repo_name(tier, variant)
            repo_dir = OUTPUT_DIR / repo_name
            repo_dir.mkdir(parents=True, exist_ok=True)
            readme = repo_dir / "README.md"
            readme.write_text(render_model_card(tier, variant), encoding="utf-8")
            print(f"Created {readme}")

if __name__ == "__main__":
    main()
