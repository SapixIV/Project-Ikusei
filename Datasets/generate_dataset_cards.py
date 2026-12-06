import sys
from pathlib import Path
from dataset_config import DATASETS

def preflight_check() -> bool:
    """Verifies dataset_config.py structure and cross-checks against mix_recipes.py if present."""
    failures = []
    if not DATASETS:
        failures.append("DATASETS list in dataset_config.py is empty.")

    try:
        from mix_recipes import MIX_RECIPES
        cfg_names = {d["repo_name"] for d in DATASETS}
        recipe_names = set(MIX_RECIPES.keys())
        if cfg_names != recipe_names:
            failures.append(f"Repo mismatch between dataset_config.py ({cfg_names}) and mix_recipes.py ({recipe_names}).")
        for ds in DATASETS:
            repo = ds["repo_name"]
            if repo in MIX_RECIPES and len(ds["rows"]) != len(MIX_RECIPES[repo]):
                failures.append(f"{repo}: {len(ds['rows'])} README rows vs {len(MIX_RECIPES[repo])} recipe buckets.")
    except ImportError:
        pass

    if failures:
        print("PREFLIGHT FAILED:")
        for f in failures:
            print("  - " + f)
        return False
    return True

def build_card(ds: dict) -> str:
    code_style = "background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;"
    nav_links = '<a href="/Project-Ikusei" style="color: #f3c65f; font-weight: 600; text-decoration: none;">Project Ikusei Hub</a>'
    for label, path in ds["other_links"]:
        nav_links += f' &nbsp;•&nbsp; <a href="{path}" style="color: #f48fb1; font-weight: 600; text-decoration: none;">{label}</a>'

    table_rows = []
    for idx, (cat, share, tokens, desc, seeds) in enumerate(ds["rows"]):
        bg = "#151e19" if idx % 2 == 0 else "#121a15"
        seed_html = ", ".join(f'<code style="color: #f48fb1;">{s.strip()}</code>' for s in seeds.split(","))
        table_rows.append(
            f'    <tr style="background-color: {bg};">\n'
            f'      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">{cat}</b></td>\n'
            f'      <td style="padding: 10px; border: 1px solid #2a3f32;">{share}</td>\n'
            f'      <td style="padding: 10px; border: 1px solid #2a3f32;">{tokens}</td>\n'
            f'      <td style="padding: 10px; border: 1px solid #2a3f32;">{desc}</td>\n'
            f'      <td style="padding: 10px; border: 1px solid #2a3f32;">{seed_html}</td>\n'
            f'    </tr>'
        )

    model_items = "\n".join(
        f'  <li>{emoji} <a href="/Project-Ikusei/{m}" style="color: #f48fb1; text-decoration: none;">{m}</a></li>'
        for emoji, m in ds["models"]
    )

    lines = [
        "---",
        "license: apache-2.0",
        "language:\n- en",
        f"task_categories:\n{ds['task_categories']}",
        f"tags:\n- project-ikusei\n- interleaved\n- moe-training\n{ds['extra_tags']}",
        "size_categories:\n- 10K<n<100K",
        "---\n",
        '<div style="background-color: #111814; color: #e2e8e4; padding: 28px; border-radius: 12px; border: 1px solid #26382d; font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; line-height: 1.6;">\n',
        f'<h1 style="color: #f3c65f; margin: 0 0 8px 0; font-size: 26px;">{ds["emoji"]} {ds["repo_name"]} (<code style="background-color: #1c2922; color: #f48fb1; padding: 2px 8px; border-radius: 6px; font-size: 20px;">v1.0</code>)</h1>\n',
        '<div style="border-left: 4px solid #f3c65f; padding: 8px 14px; background-color: #17211b; color: #f4f7f5; font-weight: 600; margin-bottom: 16px; border-radius: 0 6px 6px 0;">',
        ds["subtitle"],
        "</div>\n",
        f'<p style="margin-bottom: 20px;">{nav_links}</p>\n',
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        '<h3 style="color: #f3c65f; margin-bottom: 8px;">Dataset Overview</h3>',
        f'<p style="color: #e2e8e4;">{ds["overview_p1"]}</p>',
        f'<p style="color: #e2e8e4;">{ds["overview_p2"]}</p>\n',
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        f'<h3 style="color: #f3c65f; margin-bottom: 12px;">Source Composition (<code style="{code_style}">v1.0</code> — 85M Tokens)</h3>',
        '<table style="width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 13px; color: #e2e8e4;">',
        '  <thead>',
        '    <tr style="background-color: #1a2920; color: #f3c65f; text-align: left;">',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Category</th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Share</th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Tokens</th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Target Data Format &amp; Content</th>',
        '      <th style="padding: 10px; border: 1px solid #2a3f32;">Verified Seed Recipes</th>',
        '    </tr>',
        '  </thead>',
        '  <tbody>',
        "\n".join(table_rows),
        '  </tbody>',
        '</table>\n',
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        '<h3 style="color: #f3c65f; margin-bottom: 8px;">Dataset Architecture &amp; Splits</h3>',
        '<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Parquet Schema:</b> Stores multi-turn Gemma 4 chat conversations (<code style="{code_style}">messages</code>), RGB JPEG-compressed images (<code style="{code_style}">images</code>, max 1024px @ Q85), and exact token counts (<code style="{code_style}">num_tokens</code>, including 256 visual tokens/image).</li>',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Two-Level Interleaving:</b> Round-robin sampled across sources per bucket with a shuffle buffer, followed by a global cross-bucket shuffle (<code style="{code_style}">seed=42</code>) so every batch sees balanced domain and anchor ratios.</li>',
        f'  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Disjoint Pipeline Splits:</b> Partitioned into <code style="{code_style}">train</code> (60M tokens for MoE/MTP training), <code style="{code_style}">qat</code> (15M tokens for 4-bit QAT calibration), and <code style="{code_style}">verify</code> (10M tokens for post-QAT verification).</li>',
        '  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Hygiene Filtering:</b> Automated regex filtering strips residual assistant refusals and repetitive AI clichés while preserving natural dialogue.</li>',
        '</ul>\n',
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        '<h3 style="color: #f3c65f; margin-bottom: 8px;">Models Trained on This Dataset</h3>',
        '<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">',
        model_items,
        '</ul>\n',
        '<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />\n',
        '<h3 style="color: #f3c65f; margin-bottom: 8px;">Version Changelog</h3>',
        '<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 0;">',
        f'  <li><b style="color: #ffffff;"><code>v1.0</code> (Initial Release):</b> {ds["changelog"]}</li>',
        '</ul>\n',
        '</div>',
    ]
    return "\n".join(lines)

def main():
    if not preflight_check():
        sys.exit(1)
    for ds in DATASETS:
        out_dir = Path(ds["repo_name"])
        out_dir.mkdir(parents=True, exist_ok=True)
        readme = out_dir / "README.md"
        readme.write_text(build_card(ds), encoding="utf-8")
        print(f"Created {readme}")

if __name__ == "__main__":
    main()
