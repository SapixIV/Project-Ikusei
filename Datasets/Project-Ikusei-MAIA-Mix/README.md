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
- maia
- agentic
- function-calling
size_categories:
- 10K<n<100K
---

<div style="background-color: #111814; color: #e2e8e4; padding: 28px; border-radius: 12px; border: 1px solid #26382d; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6;">

<h1 style="color: #f3c65f; margin: 0 0 8px 0; font-size: 26px;">🤖 Project-Ikusei-MAIA-Mix (<code style="background-color: #1c2922; color: #f48fb1; padding: 2px 8px; border-radius: 6px; font-size: 20px;">v1.0</code>)</h1>

<div style="border-left: 4px solid #f3c65f; padding: 8px 14px; background-color: #17211b; color: #f4f7f5; font-weight: 600; margin-bottom: 16px; border-radius: 0 6px 6px 0;">
Multi-Source Interleaved Corpus (85M Tokens: 60M Train / 15M QAT / 10M Verify) | Agentic PA &amp; Multimodal Companion
</div>

<p style="margin-bottom: 20px;"><a href="/Project-Ikusei" style="color: #f3c65f; font-weight: 600; text-decoration: none;">Project Ikusei Hub</a> &nbsp;•&nbsp; <a href="/datasets/Project-Ikusei/Project-Ikusei-Archivist-Mix" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Archivist Mix</a> &nbsp;•&nbsp; <a href="/datasets/Project-Ikusei/Project-Ikusei-Playwright-Mix" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Playwright Mix</a></p>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Dataset Overview</h3>
<p style="color: #e2e8e4;"><b style="color: #ffffff;">Project-Ikusei-MAIA-Mix</b> is an 85-million-token, batch-interleaved multimodal and text corpus engineered to train and calibrate the 32 fine-grained routed experts, router, and Multi-Token Prediction (MTP) heads for the <b style="color: #ffffff;">MAIA</b> (<i>Multimodal Artificial Intelligence Assistant</i>) model family.</p>
<p style="color: #e2e8e4;">Partitioned into <b style="color: #ffffff;">60M MoE training tokens, 15M 4-bit QAT tokens, and 10M verification tokens</b> around a <b style="color: #ffffff;">75% Domain Core / 25% Shared Anchor Backbone</b> ratio, this mix prevents MoE router collapse while equipping models for multi-step tool orchestration, OS/UI screen comprehension, and proactive personal assistant dialogue.</p>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 12px;">Source Composition (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">v1.0</code> — 85M Tokens)</h3>
<table style="width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 13px; color: #e2e8e4;">
  <thead>
    <tr style="background-color: #1a2920; color: #f3c65f; text-align: left;">
      <th style="padding: 10px; border: 1px solid #2a3f32;">Category</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Share</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Tokens</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Target Data Format &amp; Content</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Upgraded Seed Recipes</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #151e19;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Agentic Tool Use &amp; Function Calling</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">35%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">29.75M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Verified JSON tool schemas, parallel API calls, and multi-turn tool orchestration</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">Salesforce/xlam-function-calling-60k</code>, <code style="color: #f48fb1;">NousResearch/hermes-function-calling-v1</code>, <code style="color: #f48fb1;">argilla/apigen-function-calling</code></td>
    </tr>
    <tr style="background-color: #121a15;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Multimodal Screen, UI &amp; Visual Grounding</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">25%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">21.25M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Interleaved UI screenshots, widget captioning, chart/document Q&amp;A, and visual grounding</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">HuggingFaceM4/the_cauldron</code>, <code style="color: #f48fb1;">OS-Copilot/OS-Atlas-data</code>, <code style="color: #f48fb1;">rootsautomation/ScreenSpot</code></td>
    </tr>
    <tr style="background-color: #151e19;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Personal Assistant &amp; Companion Dialogue</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">15%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">12.75M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Natural, non-preachy assistant turns, system prompt adherence, and task planning</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">HuggingFaceTB/smoltalk</code>, <code style="color: #f48fb1;">allenai/tulu-3-sft-mixture (filtered)</code></td>
    </tr>
    <tr style="background-color: #121a15;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">General Reasoning &amp; Math Anchor</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">15%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">12.75M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Chain-of-thought logic, STEM reasoning, and coding sanity checks for MTP head stability</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">open-thoughts/OpenThoughts-114k</code>, <code style="color: #f48fb1;">AI-MO/NuminaMath-CoT</code></td>
    </tr>
    <tr style="background-color: #151e19;">
      <td style="padding: 10px; border: 1px solid #2a3f32;"><b style="color: #ffffff;">Anti-Refusal &amp; Nuanced Compliance</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">10%</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">8.50M</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Benign edge-case queries answered directly to reinforce Heretic refusal ablation</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><code style="color: #f48fb1;">mlabonne/orpo-dpo-mix-40k (chosen</code>, <code style="color: #f48fb1;">filtered)</code></td>
    </tr>
  </tbody>
</table>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Models Trained on This Dataset</h3>
<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">
  <li>🌱 <a href="/Project-Ikusei/Tane-MAIA-Gemma-4-9B-A3B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Tane-MAIA-Gemma-4-9B-A3B-PLE-QAT</a></li>
  <li>🌿 <a href="/Project-Ikusei/Naegi-MAIA-Gemma-4-21B-A6B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Naegi-MAIA-Gemma-4-21B-A6B-PLE-QAT</a></li>
  <li>🌳 <a href="/Project-Ikusei/Jumoku-MAIA-Gemma-4-46B-A15B-QAT" style="color: #f48fb1; text-decoration: none;">Jumoku-MAIA-Gemma-4-46B-A15B-QAT</a></li>
  <li>🌸 <a href="/Project-Ikusei/Sakura-MAIA-Gemma-4-114B-A39B-QAT" style="color: #f48fb1; text-decoration: none;">Sakura-MAIA-Gemma-4-114B-A39B-QAT</a></li>
</ul>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Version Changelog</h3>
<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 0;">
  <li><b style="color: #ffffff;"><code>v1.0</code> (Initial Release):</b> 85M-token batch-interleaved corpus (60M train / 15M QAT / 10M verification) packed at 16K context across 5 weighted buckets (75% agentic/multimodal PA core, 25% reasoning &amp; compliance anchor).</li>
</ul>

</div>