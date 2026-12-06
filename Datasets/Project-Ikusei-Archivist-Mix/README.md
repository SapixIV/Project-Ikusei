---
license: apache-2.0
language:
- en
task_categories:
- text-generation
- image-text-to-text
tags:
- project-ikusei
- interleaved
- moe-training
- archivist
- ocr
- document-parsing
size_categories:
- 10K<n<100K
---

<div style="background-color: #111814; color: #e2e8e4; padding: 28px; border-radius: 12px; border: 1px solid #26382d; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6;">

<h1 style="color: #f3c65f; margin: 0 0 8px 0; font-size: 26px;">📜 Project-Ikusei-Archivist-Mix (<code style="background-color: #1c2922; color: #f48fb1; padding: 2px 8px; border-radius: 6px; font-size: 20px;">v1.0</code>)</h1>

<div style="border-left: 4px solid #f3c65f; padding: 8px 14px; background-color: #17211b; color: #f4f7f5; font-weight: 600; margin-bottom: 16px; border-radius: 0 6px 6px 0;">
Multi-Source Interleaved Corpus (85M Tokens: 60M Train / 15M QAT / 10M Verify) | Archival Digitization &amp; Research
</div>

<p style="margin-bottom: 20px;"><a href="/Project-Ikusei" style="color: #f3c65f; font-weight: 600; text-decoration: none;">Project Ikusei Hub</a> &nbsp;•&nbsp; <a href="/datasets/Project-Ikusei/Project-Ikusei-MAIA-Mix" style="color: #f48fb1; font-weight: 600; text-decoration: none;">MAIA Mix</a> &nbsp;•&nbsp; <a href="/datasets/Project-Ikusei/Project-Ikusei-Playwright-Mix" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Playwright Mix</a></p>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Dataset Overview</h3>
<p style="color: #e2e8e4;"><b style="color: #ffffff;">Project-Ikusei-Archivist-Mix</b> is an 85-million-token, batch-interleaved multimodal and text corpus engineered to train and calibrate the 32 fine-grained routed experts, router, and Multi-Token Prediction (MTP) heads for the <b style="color: #ffffff;">Archivist</b> model family.</p>
<p style="color: #e2e8e4;">Partitioned into <b style="color: #ffffff;">60M MoE training tokens, 15M 4-bit QAT tokens, and 10M verification tokens</b>, this corpus balances full-page document/book OCR and structured metadata cataloging (80%) with strict source-grounded QA anchors (20%) to eliminate hallucination on primary sources for teachers, librarians, historians, and managers.</p>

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
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Full-Page Document &amp; Scene OCR</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">40%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">34.00M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Scanned documents, handwriting, infographics, multi-region layouts, and scene text mapped to clean text</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">HuggingFaceM4/the_cauldron (docvqa</code>, <code style="color: #f48fb1;">visualmrc</code>, <code style="color: #f48fb1;">rendered_text</code>, <code style="color: #f48fb1;">infographic_vqa</code>, <code style="color: #f48fb1;">ocrvqa</code>, <code style="color: #f48fb1;">textcaps</code>, <code style="color: #f48fb1;">textvqa</code>, <code style="color: #f48fb1;">iam)</code></td>
    </tr>
    <tr style="background-color: #121a15;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Metadata &amp; Schema Structuring</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">20%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">17.00M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Complex tables, invoices, and unstructured records converted to strict JSON schemas and tabular answers</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">HuggingFaceM4/the_cauldron (tat_qa</code>, <code style="color: #f48fb1;">robut_wtq</code>, <code style="color: #f48fb1;">robut_sqa</code>, <code style="color: #f48fb1;">robut_wikisql)</code>, <code style="color: #f48fb1;">paraloq/json_data_extraction</code>, <code style="color: #f48fb1;">shubh303/Invoice-to-Json</code></td>
    </tr>
    <tr style="background-color: #151e19;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Multi-Document Synthesis &amp; Educator Q&amp;A</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">20%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">17.00M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Cross-referencing multiple primary sources, multi-hop reasoning, and hierarchical table synthesis</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">hotpotqa/hotpot_qa (distractor</code>, <code style="color: #f48fb1;">fullwiki)</code>, <code style="color: #f48fb1;">HuggingFaceM4/the_cauldron (multihiertt)</code></td>
    </tr>
    <tr style="background-color: #121a15;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Strict Grounded Factuality Anchor</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">20%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">17.00M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Evidence-anchored scientific, financial, and unanswerable QA to prevent fabricating missing archive details</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">rajpurkar/squad_v2</code>, <code style="color: #f48fb1;">HuggingFaceM4/the_cauldron (finqa)</code>, <code style="color: #f48fb1;">qiaojin/PubMedQA (pqa_artificial)</code>, <code style="color: #f48fb1;">allenai/sciq</code></td>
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
  <li>🌱 <a href="/Project-Ikusei/Tane-Archivist-Gemma-4-9B-A3B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Tane-Archivist-Gemma-4-9B-A3B-PLE-QAT</a></li>
  <li>🌿 <a href="/Project-Ikusei/Naegi-Archivist-Gemma-4-21B-A6B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Naegi-Archivist-Gemma-4-21B-A6B-PLE-QAT</a></li>
  <li>🌳 <a href="/Project-Ikusei/Jumoku-Archivist-Gemma-4-46B-A15B-QAT" style="color: #f48fb1; text-decoration: none;">Jumoku-Archivist-Gemma-4-46B-A15B-QAT</a></li>
  <li>🌸 <a href="/Project-Ikusei/Sakura-Archivist-Gemma-4-114B-A39B-QAT" style="color: #f48fb1; text-decoration: none;">Sakura-Archivist-Gemma-4-114B-A39B-QAT</a></li>
</ul>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Version Changelog</h3>
<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 0;">
  <li><b style="color: #ffffff;"><code>v1.0</code> (Initial Release):</b> 85M-token batch-interleaved multimodal corpus (60M train / 15M QAT / 10M verification) across 4 weighted buckets (80% full-page OCR, schema extraction, and multi-doc synthesis; 20% strict grounded factuality anchor).</li>
</ul>

</div>