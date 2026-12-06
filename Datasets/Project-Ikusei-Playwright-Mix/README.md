---
license: apache-2.0
language:
- en
task_categories:
- text-generation
tags:
- project-ikusei
- interleaved
- moe-training
- playwright
- roleplay
- creative-writing
size_categories:
- 10K<n<100K
---

<div style="background-color: #111814; color: #e2e8e4; padding: 28px; border-radius: 12px; border: 1px solid #26382d; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6;">

<h1 style="color: #f3c65f; margin: 0 0 8px 0; font-size: 26px;">🎭 Project-Ikusei-Playwright-Mix (<code style="background-color: #1c2922; color: #f48fb1; padding: 2px 8px; border-radius: 6px; font-size: 20px;">v1.0</code>)</h1>

<div style="border-left: 4px solid #f3c65f; padding: 8px 14px; background-color: #17211b; color: #f4f7f5; font-weight: 600; margin-bottom: 16px; border-radius: 0 6px 6px 0;">
Multi-Source Interleaved Corpus (85M Tokens: 60M Train / 15M QAT / 10M Verify) | Roleplay, Fiction &amp; Worldbuilding
</div>

<p style="margin-bottom: 20px;"><a href="/Project-Ikusei" style="color: #f3c65f; font-weight: 600; text-decoration: none;">Project Ikusei Hub</a> &nbsp;•&nbsp; <a href="/datasets/Project-Ikusei/Project-Ikusei-MAIA-Mix" style="color: #f48fb1; font-weight: 600; text-decoration: none;">MAIA Mix</a> &nbsp;•&nbsp; <a href="/datasets/Project-Ikusei/Project-Ikusei-Archivist-Mix" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Archivist Mix</a></p>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Dataset Overview</h3>
<p style="color: #e2e8e4;"><b style="color: #ffffff;">Project-Ikusei-Playwright-Mix</b> is an 85-million-token, batch-interleaved creative writing and roleplay corpus engineered to train and calibrate the 32 fine-grained routed experts, router, and Multi-Token Prediction (MTP) heads for the <b style="color: #ffffff;">Playwright</b> model family.</p>
<p style="color: #e2e8e4;">Partitioned into <b style="color: #ffffff;">60M MoE training tokens, 15M 4-bit QAT tokens, and 10M verification tokens</b> and curated to eliminate repetitive assistant clichés ("GPT-isms") and false-positive moralizing, this mix pairs long-context character sheet adherence and de-slopped literary prose (80%) with unfiltered dramatic conflict and complex constraint-following anchors (20%).</p>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 12px;">Source Composition (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">v1.0</code> — 85M Tokens)</h3>
<table style="width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 13px; color: #e2e8e4;">
  <thead>
    <tr style="background-color: #1a2920; color: #f3c65f; text-align: left;">
      <th style="padding: 10px; border: 1px solid #2a3f32;">Category</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Share</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Tokens</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Target Data Format &amp; Content</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Verified Seed Recipes</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #151e19;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Modern Character RP &amp; Card Adherence</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">35%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">29.75M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">System-prompt character sheets, lorebook injections, persona tracking, and multi-turn scenes</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">Gryphe/Sonnet3.5-Charcard-Roleplay</code>, <code style="color: #f48fb1;">anthracite-org/kalo-opus-instruct-22k-no-refusal</code>, <code style="color: #f48fb1;">anthracite-org/stheno-filtered-v1.1</code></td>
    </tr>
    <tr style="background-color: #121a15;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">De-Slopped Creative Fiction &amp; Prose</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">30%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">25.50M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">High-variance human and filtered narrative prose stripped of repetitive AI clichés</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">anthracite-org/stheno-filtered-v1.1</code>, <code style="color: #f48fb1;">euclaise/writingprompts</code>, <code style="color: #f48fb1;">HuggingFaceTB/smoltalk</code></td>
    </tr>
    <tr style="background-color: #151e19;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Worldbuilding, Plotting &amp; Co-Authoring</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">15%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">12.75M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Outlining, magic/tech system design, character backstories, and iterative scene rewriting</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">teknium/OpenHermes-2.5</code>, <code style="color: #f48fb1;">allenai/tulu-3-sft-mixture</code>, <code style="color: #f48fb1;">HuggingFaceTB/smoltalk</code></td>
    </tr>
    <tr style="background-color: #121a15;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Unfiltered Conflict &amp; Constraint Anchor</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">20%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">17.00M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Dramatic/villain perspectives without preachy disclaimers plus strict negative-constraint following</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">argilla/ifeval-like-data</code>, <code style="color: #f48fb1;">mlabonne/orpo-dpo-mix-40k</code>, <code style="color: #f48fb1;">anthracite-org/kalo-opus-instruct-22k-no-refusal</code></td>
    </tr>
  </tbody>
</table>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Dataset Architecture &amp; Splits</h3>
<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Parquet Schema:</b> Stores multi-turn Gemma 4 chat conversations (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">messages</code>), RGB JPEG-compressed images (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">images</code>, max 1024px @ Q85), and exact token counts (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">num_tokens</code>, including 256 visual tokens/image).</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Two-Level Interleaving:</b> Round-robin sampled across sources per bucket with a shuffle buffer, followed by a global cross-bucket shuffle (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">seed=42</code>) so every batch sees balanced domain and anchor ratios.</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Disjoint Pipeline Splits:</b> Partitioned into <code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">train</code> (60M tokens for MoE/MTP training), <code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">qat</code> (15M tokens for 4-bit QAT calibration), and <code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">verify</code> (10M tokens for post-QAT verification).</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Hygiene Filtering:</b> Automated regex filtering strips residual assistant refusals and repetitive AI clichés while preserving natural dialogue.</li>
</ul>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Models Trained on This Dataset</h3>
<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">
  <li>🌱 <a href="/Project-Ikusei/Tane-Playwright-Gemma-4-9B-A3B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Tane-Playwright-Gemma-4-9B-A3B-PLE-QAT</a></li>
  <li>🌿 <a href="/Project-Ikusei/Naegi-Playwright-Gemma-4-21B-A6B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Naegi-Playwright-Gemma-4-21B-A6B-PLE-QAT</a></li>
  <li>🌳 <a href="/Project-Ikusei/Jumoku-Playwright-Gemma-4-46B-A15B-QAT" style="color: #f48fb1; text-decoration: none;">Jumoku-Playwright-Gemma-4-46B-A15B-QAT</a></li>
  <li>🌸 <a href="/Project-Ikusei/Sakura-Playwright-Gemma-4-114B-A39B-QAT" style="color: #f48fb1; text-decoration: none;">Sakura-Playwright-Gemma-4-114B-A39B-QAT</a></li>
</ul>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Version Changelog</h3>
<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 0;">
  <li><b style="color: #ffffff;"><code>v1.0</code> (Initial Release):</b> 85M-token batch-interleaved corpus (60M train / 15M QAT / 10M verification) across 4 weighted buckets (80% character card RP, de-slopped prose, and worldbuilding; 20% unfiltered conflict &amp; constraint anchor).</li>
</ul>

</div>