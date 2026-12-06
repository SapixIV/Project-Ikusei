<div style="background-color: #111814; color: #e8edea; padding: 28px; border-radius: 12px; border: 1px solid #26382d; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">

![Project Ikusei Banner](./banner.jpg)

# 🌸 <span style="color: #f3c65f;">Project Ikusei (育成)</span>
> **Sparse-Upcycled Fine-Grained MoE Suite | Multi-Token Prediction (MTP) | Heretic Abliterated | 4-Bit QAT**

[**MAIA Mix**](https://huggingface.co/datasets/Project-Ikusei/Project-Ikusei-MAIA-Mix) • [**Archivist Mix**](https://huggingface.co/datasets/Project-Ikusei/Project-Ikusei-Archivist-Mix) • [**Playwright Mix**](https://huggingface.co/datasets/Project-Ikusei/Project-Ikusei-Playwright-Mix) • [**Hugging Face Hub**](https://huggingface.co/Project-Ikusei)

---

### What is Project Ikusei?
**Project Ikusei** (*cultivation*) is a 12-model family of sparse-upcycled, fine-grained Mixture-of-Experts (MoE) language models with integrated **Multi-Token Prediction (MTP)** heads and **orthogonalized refusal-direction ablation**, derived from **Google's Gemma 4**.

Designed to scale seamlessly from edge devices to workstation-class hardware, every model pairs a full-width shared backbone expert with **32 fine-grained routed experts** (`1/8` FFN width) and MTP heads for faster speculative decoding.

---

### The Four Cultivation Tiers

| Tier | Growth Stage | Base Backbone | Total / Active Params | Est. `Q4_K_M` Size | Target Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 🌱 **Tane** | *Seed* | Gemma 4 E2B *(w/ PLE)* | 9.07B / 2.67B | ~5.1 GiB | Phones, laptops, 8GB VRAM GPUs |
| 🌿 **Naegi** | *Sapling* | Gemma 4 E4B *(w/ PLE)* | 21.22B / 5.74B | ~11.9 GiB | Mid-range consumer GPUs (12–16GB VRAM) |
| 🌳 **Jumoku** | *Tree* | Gemma 4 12B | 45.93B / 15.14B | ~25.7 GiB | Enthusiast GPUs (24–32GB VRAM) / Unified RAM |
| 🌸 **Sakura** | *Full Bloom* | Gemma 4 31B | 113.95B / 38.51B | ~63.8 GiB | Multi-GPU rigs & high-memory workstations |

---

### The Three Specialties & Training Corpora
Every growth tier is cultivated into three specialized variants trained on distinct multi-source interleaved datasets (`v1.0`):

* 🤖 **MAIA** *(Multimodal Artificial Intelligence Assistant)* — Built for daily personal assistance, tool calling, multimodal screen/image reasoning, and agentic companion workflows.
  * **Dataset:** [`Project-Ikusei/Project-Ikusei-MAIA-Mix`](https://huggingface.co/datasets/Project-Ikusei/Project-Ikusei-MAIA-Mix) (`v1.0`)
* 📜 **Archivist** — Built for digitizing and structuring handwritten journals, historical manuscripts, scanned images, and physical archives for teachers, librarians, historians, and records managers.
  * **Dataset:** [`Project-Ikusei/Project-Ikusei-Archivist-Mix`](https://huggingface.co/datasets/Project-Ikusei/Project-Ikusei-Archivist-Mix) (`v1.0`)
* 🎭 **Playwright** — Built for long-form creative writing, dynamic character roleplay, worldbuilding, and unfiltered interactive storytelling.
  * **Dataset:** [`Project-Ikusei/Project-Ikusei-Playwright-Mix`](https://huggingface.co/datasets/Project-Ikusei/Project-Ikusei-Playwright-Mix) (`v1.0`)

---

### Complete Model Matrix

| Tier | MAIA *(Agentic PA)* | Archivist *(Digitization & Research)* | Playwright *(Roleplay & Creative)* |
| :--- | :--- | :--- | :--- |
| 🌱 **Tane** | [Tane-MAIA-Gemma-4-9B-A3B-PLE-QAT](https://huggingface.co/Project-Ikusei/Tane-MAIA-Gemma-4-9B-A3B-PLE-QAT) | [Tane-Archivist-Gemma-4-9B-A3B-PLE-QAT](https://huggingface.co/Project-Ikusei/Tane-Archivist-Gemma-4-9B-A3B-PLE-QAT) | [Tane-Playwright-Gemma-4-9B-A3B-PLE-QAT](https://huggingface.co/Project-Ikusei/Tane-Playwright-Gemma-4-9B-A3B-PLE-QAT) |
| 🌿 **Naegi** | [Naegi-MAIA-Gemma-4-21B-A6B-PLE-QAT](https://huggingface.co/Project-Ikusei/Naegi-MAIA-Gemma-4-21B-A6B-PLE-QAT) | [Naegi-Archivist-Gemma-4-21B-A6B-PLE-QAT](https://huggingface.co/Project-Ikusei/Naegi-Archivist-Gemma-4-21B-A6B-PLE-QAT) | [Naegi-Playwright-Gemma-4-21B-A6B-PLE-QAT](https://huggingface.co/Project-Ikusei/Naegi-Playwright-Gemma-4-21B-A6B-PLE-QAT) |
| 🌳 **Jumoku** | [Jumoku-MAIA-Gemma-4-46B-A15B-QAT](https://huggingface.co/Project-Ikusei/Jumoku-MAIA-Gemma-4-46B-A15B-QAT) | [Jumoku-Archivist-Gemma-4-46B-A15B-QAT](https://huggingface.co/Project-Ikusei/Jumoku-Archivist-Gemma-4-46B-A15B-QAT) | [Jumoku-Playwright-Gemma-4-46B-A15B-QAT](https://huggingface.co/Project-Ikusei/Jumoku-Playwright-Gemma-4-46B-A15B-QAT) |
| 🌸 **Sakura** | [Sakura-MAIA-Gemma-4-114B-A39B-QAT](https://huggingface.co/Project-Ikusei/Sakura-MAIA-Gemma-4-114B-A39B-QAT) | [Sakura-Archivist-Gemma-4-114B-A39B-QAT](https://huggingface.co/Project-Ikusei/Sakura-Archivist-Gemma-4-114B-A39B-QAT) | [Sakura-Playwright-Gemma-4-114B-A39B-QAT](https://huggingface.co/Project-Ikusei/Sakura-Playwright-Gemma-4-114B-A39B-QAT) |

---

### Cultivation & Upcycling Pipeline
1. **Orthogonalized Refusal-Direction Ablation (Heretic):** Removes refusal responses from the Gemma 4 base weights without degrading baseline reasoning or intelligence.
2. **Sparse MoE Upcycling & MTP Integration:** Retains the intact dense backbone as 1 full-width shared expert, adds 32 fine-grained routed experts (`1/8` FFN width), and attaches Multi-Token Prediction heads.
3. **Domain & Router Training (60M Tokens):** Trains the router, experts, and MTP heads on **60 million tokens** of multi-source interleaved data (`v1.0`).
4. **4-Bit QAT & Verification (25M Tokens):** Finalizes weights with **15 million tokens** of Quantization-Aware Training for 4-bit formats (`Q4_K_M`, `AWQ`, `EXL2`), followed by a **10 million token** verification pass.

---

### License & Responsibility
All models in Project Ikusei are derived from Google's Gemma 4 and distributed under the **Apache License 2.0**. Because refusal directions have been ablated via Heretic, deployers are responsible for implementing appropriate application-level guardrails and complying with applicable laws .

</div>
