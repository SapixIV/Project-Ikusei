---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: image-text-to-text
base_model:
- google/gemma-4-E4B-it
- Project-Ikusei/Naegi-Heretic-Gemma-4-E4B
base_model_relation: finetune
datasets:
- Project-Ikusei/Project-Ikusei-Playwright-Mix
tags:
- project-ikusei
- gemma4
- moe
- sparse-upcycling
- mtp
- multi-token-prediction
- vision
- audio
- abliterated
- heretic
- qat
- playwright
- naegi
---

<div style="background-color: #111814; color: #e2e8e4; padding: 28px; border-radius: 12px; border: 1px solid #26382d; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6;">

<h1 style="color: #f3c65f; margin: 0 0 8px 0; font-size: 26px;">🌿 Naegi-Playwright-Gemma-4-21B-A6B-PLE-QAT</h1>

<div style="border-left: 4px solid #f3c65f; padding: 8px 14px; background-color: #17211b; color: #f4f7f5; font-weight: 600; margin-bottom: 16px; border-radius: 0 6px 6px 0;">
Project Ikusei &nbsp;|&nbsp; Sparse-Upcycled Fine-Grained MoE &nbsp;|&nbsp; Multi-Token Prediction (MTP) &nbsp;|&nbsp; Heretic Abliterated &nbsp;|&nbsp; QAT 4-Bit Ready
</div>

<p style="margin-bottom: 20px;">
  <a href="/Project-Ikusei" style="color: #f3c65f; font-weight: 600; text-decoration: none;">Project Ikusei Hub</a> &nbsp;•&nbsp;
  <a href="/datasets/Project-Ikusei/Project-Ikusei-Playwright-Mix" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Playwright Dataset (v1.0)</a> &nbsp;•&nbsp;
  <a href="/Project-Ikusei/Naegi-Heretic-Gemma-4-E4B" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Heretic Rootstock (Naegi-Heretic-Gemma-4-E4B)</a> &nbsp;•&nbsp;
  <a href="/google/gemma-4-E4B-it" style="color: #f48fb1; font-weight: 600; text-decoration: none;">Upstream Base (Gemma 4 E4B)</a>
</p>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Overview</h3>
<p style="color: #e2e8e4;">
  <b style="color: #ffffff;">Project Ikusei</b> (<i>cultivation</i>) is a series of sparse-upcycled, fine-grained Mixture-of-Experts (MoE) language models with integrated <b style="color: #ffffff;">Multi-Token Prediction (MTP)</b> heads and <b style="color: #ffffff;">orthogonalized refusal-direction ablation</b>, derived from <b style="color: #ffffff;">Google's Gemma 4</b>.
</p>
<p style="color: #e2e8e4;">
  <b style="color: #ffffff;">Naegi-Playwright</b> (Interactive Fiction, Roleplay &amp; Creative Writing Specialist) is the <b style="color: #ffffff;">Gemma 4 E4B-derived (21.22B total / 5.74B active)</b> model in the Ikusei lineup, engineered for long-form creative writing, dynamic character roleplay, worldbuilding, and uncensored interactive storytelling.
</p>

<h3 style="color: #f3c65f; margin-bottom: 8px;">Intended Use (Playwright Series)</h3>
<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Roleplay &amp; Character Consistency:</b> Maintaining distinct character voices, lorebooks, and persona state over long contexts.</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Creative Writing &amp; Co-Authoring:</b> Drafting narrative fiction, dialogue, scripts, and richly detailed settings.</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Interactive Storytelling:</b> Unfiltered narrative exploration without repetitive clichés or moralizing refusals.</li>
</ul>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 10px;">Cultivation &amp; Upcycling Pipeline</h3>
<ol style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">
  <li style="margin-bottom: 8px;"><b style="color: #ffffff;">Orthogonalized Refusal-Direction Ablation (Heretic):</b> Removes refusal responses from <a href="/google/gemma-4-E4B-it" style="color: #f48fb1; text-decoration: none;"><code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">google/gemma-4-E4B-it</code></a> without degrading baseline intelligence, producing the <a href="/Project-Ikusei/Naegi-Heretic-Gemma-4-E4B" style="color: #f48fb1; text-decoration: none;"><code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">Project-Ikusei/Naegi-Heretic-Gemma-4-E4B</code></a> rootstock.</li>
  <li style="margin-bottom: 8px;"><b style="color: #ffffff;">Sparse MoE Upcycling &amp; MTP Integration:</b> Retains the intact dense backbone as 1 full-width shared expert, adds 32 fine-grained routed experts (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">1/8</code> FFN width), and attaches Multi-Token Prediction heads.</li>
  <li style="margin-bottom: 8px;"><b style="color: #ffffff;">Domain &amp; Router Training (60M Tokens):</b> Trains the router, experts, and MTP heads on <b style="color: #ffffff;">60 million tokens</b> of multi-source interleaved data from <a href="/datasets/Project-Ikusei/Project-Ikusei-Playwright-Mix" style="color: #f48fb1; text-decoration: none;"><code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">Project-Ikusei/Project-Ikusei-Playwright-Mix</code></a> (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">v1.0</code>).</li>
  <li style="margin-bottom: 8px;"><b style="color: #ffffff;">4-Bit QAT &amp; Verification (25M Tokens):</b> Finalizes weights with <b style="color: #ffffff;">15 million tokens</b> of Quantization-Aware Training for 4-bit formats (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">Q4_K_M</code>, <code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">AWQ</code>, <code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">EXL2</code>), followed by a <b style="color: #ffffff;">10 million token</b> verification pass.</li>
</ol>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 12px;">Project Ikusei Model Matrix</h3>
<table style="width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 13px; color: #e2e8e4;">
  <thead>
    <tr style="background-color: #1a2920; color: #f3c65f; text-align: left;">
      <th style="padding: 10px; border: 1px solid #2a3f32;">Growth Stage</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Backbone</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Total / Active</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Est. Q4_K_M</th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">MAIA <i>(Agentic PA)</i></th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Archivist <i>(Research)</i></th>
      <th style="padding: 10px; border: 1px solid #2a3f32;">Playwright <i>(Creative)</i></th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #151e19;">
      <td style="padding: 10px; border: 1px solid #2a3f32;">🌱 <b style="color: #ffffff;">Tane</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Gemma 4 E2B</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">9.07B / 2.67B</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">~5.1 GiB</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Tane-MAIA-Gemma-4-9B-A3B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Tane-MAIA</a></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Tane-Archivist-Gemma-4-9B-A3B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Tane-Archivist</a></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Tane-Playwright-Gemma-4-9B-A3B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Tane-Playwright</a></td>
    </tr>
    <tr style="background-color: #121a15;">
      <td style="padding: 10px; border: 1px solid #2a3f32;">🌿 <b style="color: #ffffff;">Naegi</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Gemma 4 E4B</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">21.22B / 5.74B</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">~11.9 GiB</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Naegi-MAIA-Gemma-4-21B-A6B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Naegi-MAIA</a></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Naegi-Archivist-Gemma-4-21B-A6B-PLE-QAT" style="color: #f48fb1; text-decoration: none;">Naegi-Archivist</a></td>
      <td style="padding: 10px; border: 1px solid #2a3f32; background-color: #1f3327;"><a href="/Project-Ikusei/Naegi-Playwright-Gemma-4-21B-A6B-PLE-QAT" style="color: #f3c65f; font-weight: 700; text-decoration: none;">★ Naegi-Playwright</a></td>
    </tr>
    <tr style="background-color: #151e19;">
      <td style="padding: 10px; border: 1px solid #2a3f32;">🌳 <b style="color: #ffffff;">Jumoku</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Gemma 4 12B</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">45.93B / 15.14B</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">~25.7 GiB</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Jumoku-MAIA-Gemma-4-46B-A15B-QAT" style="color: #f48fb1; text-decoration: none;">Jumoku-MAIA</a></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Jumoku-Archivist-Gemma-4-46B-A15B-QAT" style="color: #f48fb1; text-decoration: none;">Jumoku-Archivist</a></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Jumoku-Playwright-Gemma-4-46B-A15B-QAT" style="color: #f48fb1; text-decoration: none;">Jumoku-Playwright</a></td>
    </tr>
    <tr style="background-color: #121a15;">
      <td style="padding: 10px; border: 1px solid #2a3f32;">🌸 <b style="color: #ffffff;">Sakura</b></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">Gemma 4 31B</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">113.95B / 38.51B</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;">~63.8 GiB</td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Sakura-MAIA-Gemma-4-114B-A39B-QAT" style="color: #f48fb1; text-decoration: none;">Sakura-MAIA</a></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Sakura-Archivist-Gemma-4-114B-A39B-QAT" style="color: #f48fb1; text-decoration: none;">Sakura-Archivist</a></td>
      <td style="padding: 10px; border: 1px solid #2a3f32;"><a href="/Project-Ikusei/Sakura-Playwright-Gemma-4-114B-A39B-QAT" style="color: #f48fb1; text-decoration: none;">Sakura-Playwright</a></td>
    </tr>
  </tbody>
</table>
<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">Architecture Specs (Naegi / Sapling / E4B Tier)</h3>
<ul style="color: #e2e8e4; padding-left: 20px; margin-bottom: 20px;">
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Topology:</b> 32 Routed Experts (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">1/8</code> FFN width) + 1 Full-Width Shared Backbone Expert + MTP Heads</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Input Modalities:</b> Text, Image & Audio</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Dimensions (L / H / I / Expert I):</b> <code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">42L / 2,560 / 10,240 / 1,280</code></li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Active Compute / Token:</b> ~5.74B parameters</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Total Parameters:</b> ~21.22B parameters</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Per-Layer Embeddings (PLE):</b> Included (8.00B base w/ PLE; 4.50B effective)</li>
  <li style="margin-bottom: 6px;"><b style="color: #ffffff;">Quantization:</b> 4-bit QAT (<code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">Q4_K_M</code> ~11.9 GiB text-only)</li>
</ul>

<hr style="border: 0; border-top: 1px solid #26382d; margin: 22px 0;" />

<h3 style="color: #f3c65f; margin-bottom: 8px;">License, Attribution &amp; Responsibility</h3>
<p style="color: #e2e8e4; margin-bottom: 10px;">
  This model is a modified derivative of <b style="color: #ffffff;">Google's Gemma 4</b> (<a href="/google/gemma-4-E4B-it" style="color: #f48fb1; text-decoration: none;"><code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">google/gemma-4-E4B-it</code></a>) via <a href="/Project-Ikusei/Naegi-Heretic-Gemma-4-E4B" style="color: #f48fb1; text-decoration: none;"><code style="background-color: #1c2922; color: #f3c65f; padding: 2px 6px; border-radius: 4px;">Project-Ikusei/Naegi-Heretic-Gemma-4-E4B</code></a> and is distributed under the <a href="https://www.apache.org/licenses/LICENSE-2.0" style="color: #f3c65f; font-weight: 600; text-decoration: none;">Apache License 2.0</a>.
</p>
<div style="background-color: #17211b; color: #a8b8ae; padding: 12px 14px; border-radius: 6px; border: 1px solid #2a3f32; font-family: monospace; font-size: 12px; line-height: 1.5; margin-bottom: 12px;">
  Copyright 2026 Project Ikusei (Derived from Google Gemma 4)<br /><br />
  Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at <code style="color: #f3c65f;">www.apache.org/licenses/LICENSE-2.0</code><br /><br />
  Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.
</div>
<p style="color: #e2e8e4; margin-bottom: 0;">
  <b style="color: #ffffff;">Uncensored Weights Notice:</b> Because refusal directions have been ablated via the Heretic technique, this model will not refuse sensitive or controversial prompts out of the box. Deployers and end users are solely responsible for implementing appropriate application-level guardrails and complying with all applicable laws.
</p>

</div>