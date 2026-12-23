# Research report: AI module for the AgriDialogue chatbot

Phase 1 deliverable (D1). Sources opened 23 December 2026. Status: for review at Checkpoint 1.

**How to read the labels.** *Confirmed*: two independent sources, or the official source. *Single source*: one source. *Unclear*: conflicting or weak. *Own estimate*: our calculation or judgement. A tick (✓) means the wording or figure was checked a second time in the source text, not only by the first reader. Other figures were read once, some through a tool that summarises web pages, and should be rechecked before they are quoted outside the project.

## 1. Summary

**The main constraint is approved content, not the model.** Version 0.1.0 can search 1,840 documents, but only 5 are expert-agreed or field-approved. The most useful outside sources, the Ministry of Agriculture (MoA) manuals in Amharic, state no licence, so written permission is needed. The one substantial openly licensed production book found is about malt barley, and barley is 39 of the 5,971 cases.

**Recommended design**

1. Route the message. Pesticide questions, unidentified products and fertilizer rates never reach a language model. Possible poisoning gets a fixed urgent message at once.
2. Ask for a missing detail only when the answer would change the advice, or HaFAS or safety needs it. One question at a time, three at most.
3. If an expert-agreed answer matches, return it word for word.
4. Otherwise a local model drafts in English from approved passages only. Code checks every quote and number, and a small checker tests each claim. Drafts go to an expert, not to a farmer.
5. If anything fails, ask or escalate to a named person with a time limit.

**Component choices**

| Component | First choice | Fallback |
|---|---|---|
| Router (4b) | Multilingual embeddings plus a simple classifier, with an "unsure" result | The 0.1.0 model |
| Question planner (4c) | Checklist per decision type, choosing the detail that best separates the candidate answers | Same checklist in fixed order |
| Search (4d) | Word search plus `AfriE5-Large-instruct` | `multilingual-e5-large-instruct`, or word search alone |
| Knowledge base (4e) | Expert-agreed Q&A, plus MoA manuals once permitted | Q&A and Creative Commons items only |
| Drafting (4f) | Gemma 4 31B, 4-bit, English, expert review only | No drafting: return approved text or escalate |
| Amharic output | Text written or checked by a person | Escalate |
| Grounding checks (4f, 4g) | Quote and number checks in code, plus MiniCheck | Code checks only |
| Evaluation | Paired differences with scenario-clustered t intervals | Scenario bootstrap, stated as slightly too narrow |

**What can be claimed.** In PRMS: Innovation Development, readiness level 4. Not deployment, use, better yields, or Amharic quality. The deadline for pooled funding is **31 January 2027**.

**What the evidence does not show.** No source tested this design as a whole. None measured an open model writing Amharic farm advice, or the benefit to farmers of clarifying questions.

## 2. Answers

### R1. Farmer advisory chatbots: what worked, failed or caused harm?

**Answer: keep the scope narrow.** We found no published evidence that a generative farmer chatbot raises yields.

- One trial with 1,935 rice farmers found small practice changes (about 0.1 standard deviations) and no significant effect on yield or cost. *Single source, third-party summary; the paper itself did not open* [1].
- The Farmer.Chat trial in Kenya reports 3 to 4 points more practice change at midline, reported by the co-implementer [2]. The trial registry lists no results yet and an end date of March 2027. *Confirmed* [3].
- Older phone and SMS advice did better in pooled studies: yields about 4% higher and 22% higher odds of adopting inputs. *Confirmed* [4].
- Answer quality is mostly measured by the builders. In outside tests, ChatGPT was preferred to extension agents on rice questions but was worse on planting time, seed rate and fertilizer [5]. Four chatbots scored 51 to 60% on weed questions and much lower on herbicide labels [6]. *Single source each*.
- Self-reports overstate. In a check of 392 Ethiopian farmers, crop adoption was 89% reported and 78% verified; livestock practices were 76% and 50%. *Single source* [7].
- Reported failures include invented profile details, and self-harm messages handled safely in some languages but not others. *Confirmed as self-report* [2].
- No verified harm from a deployed farmer chatbot was found. No published harm audit was found either, so this is not evidence of safety.

**Decision.** No generated rates, doses, seed rates or planting dates. Extension agents and experts are the first users. Ask for a missing crop or place; never fill it silently.

### R2. When to ask a clarifying question, and which one?

**Answer: use a rule-based checklist with a test of whether the answer matters.** Do not let a small language model decide freely.

- Prompted models ask too much or too little. *Confirmed* [8, 9].
- Free questioning can hurt. On medical cases, Llama-3-8B scored 52.0% from the opening information alone and 33.0% when it asked questions with basic prompting. *Single source* ✓ [10].
- Choosing questions by how much they narrow the options gave better coverage with fewer questions, using simulated users. *Single source* [11].
- Copying experts from little data is weak: with 175 training dialogues, predicting a doctor's next action reached F1 0.24. *Single source* [12].
- Agricultural systems already use required details per intent, but none reports what the asking step adds [13].

| Option | Evidence | Hardware | Amharic | Risk |
|---|---|---|---|---|
| Fixed checklist | Used in agriculture, gain not measured | CPU | Checked templates | Asks things that change nothing |
| **Checklist plus separation of candidate answers** | Indirect | CPU | Same templates | Needs tagged answers; few exist now |
| Trained classifier | Mixed on small data | Small GPU | Untested | Bench must not be used for training |
| Model prompting | Unstable | GPU | Untested | Hard to audit |

**Decision.** Build the fixed checklist first. Add the separation step where enough tagged approved answers exist. With 5 approved documents, most turns will use the fixed order.

### R3. Which open-weight model can draft in Amharic?

**Answer: none is proven.** Gemma 4 31B is the best candidate, for English drafting now. Amharic drafting must first pass a native-speaker test.

- No direct Amharic writing score was found for Gemma 4. The nearest evidence is an automated round-trip test through four languages: 74.8, below the paper's own threshold of 80 for skipping human review. *Single source* [14].
- Reading is not writing. Qwen3-14B scored 36.9 translating Amharic to English and 9.0 in the other direction. *Single source* [15].
- On health documents, NLLB-200 3.3B scored 53.0 into Amharic and MADLAD-400 3B 36.5. *Single source* ✓ [16]. NLLB's licence is non-commercial, and its card says it is not for production ✓ (licence) [17].
- Even a strong commercial translator made some life-threatening errors into Amharic in a medical study. *Single source* [18].

| Model | Download | Licence | Fit | Amharic evidence | Risk |
|---|---|---|---|---|---|
| **`google/gemma-4-31B-it-qat-q4_0-gguf`** | 17.65 GB ✓ | Apache 2.0 ✓ | One L4, about 21.3 of 23 GB (own estimate) | Indirect only | Tight memory; one user at a time |
| `google/gemma-4-12B-it-qat-q4_0-gguf` | 6.98 GB ✓ | Apache 2.0 ✓ | One L4 or T4 | None found | Unknown quality |
| `facebook/nllb-200-3.3B` (translation) | 17.6 GB ✓ | CC BY-NC 4.0 ✓ | One L4 or T4 | Best score above | Non-commercial; not for production |
| `tencent/Hy-MT3-7B` (translation) | 15.0 GB ✓ | Apache 2.0 ✓ | One L4 | No Amharic score published | Unknown quality |

Speed: at least 27 seconds for a 150-word Amharic answer on one L4 (*own estimate*, not measured).

**Decision.** Drafting is an experiment for expert review. Amharic drafting stays off until two native speakers have rated at least 50 grounded items, with no errors in meaning, number, crop or pest and at least 90% acceptable (*own proposal*). Even zero errors in 50 allows a true error rate of about 6%.

### R4. Which embedding and reranking models support Amharic and English?

**Answer: combine word search with a multilingual E5 model, and let our own folds decide.**

- On an African-language retrieval benchmark, AfriE5 scored 83.3 for Amharic against 81.1 for multilingual E5. *Single source, by AfriE5's authors* ✓ [19].
- Word search (BM25) is a serious baseline. On Amharic news it scored 0.612, against 0.603 for multilingual E5 and 0.774 for an Amharic-only model that cannot serve English. *Single source* [20].
- Searching across languages is weak. On health claims against an 11-language collection, the best open model tested scored 0.235. *Single source* [21]. **Keep expert answers in both languages.**
- No Amharic test of combined search could be opened. It helped in Sinhala [22]; in Arabic, unweighted combination did worse than embeddings alone [23]. The weight needs tuning.

| Model | Download | Licence | Role |
|---|---|---|---|
| **`McGill-NLP/AfriE5-Large-instruct`** | 2.24 GB ✓ | MIT ✓ | First choice. Skip the 4.47 GB optimizer file |
| `intfloat/multilingual-e5-large-instruct` | 1.12 GB ✓ | MIT ✓ | Comparison and fallback |
| `BAAI/bge-reranker-v2-m3` | 2.27 GB ✓ | Apache 2.0 ✓ | Later, only if ranking errors appear. No Amharic score found |
| Jina embeddings and rerankers | not needed | CC BY-NC 4.0 | Excluded on licence |

**Decision.** Treat Amharic spelling variants as equal inside the word index only; show users the original text.

### R5. What Amharic speech-to-text options exist? (research only)

**Answer: usable starting points exist, but none is ready for farmers' speech.** No published result on farmer or real call audio was found. *Not found*.

| Speech tested | Word error rate | Comparable? |
|---|---|---|
| Prompted by images (WAXAL), fine-tuned models | about 22 to 35% [24, 25] | Closest available |
| Telecom scripts, simulated phone channels | 40 to 79% (Ethio-ASR) [26] | Partly |
| Read sentences (FLEURS) | about 13 to 30% [24, 25] | No |

If voice is added later, start from `badrex/Ethio-ASR-amharic` (2.42 GB, CC BY 4.0 ✓), collect consented audio, and confirm the transcribed text with the user before any rule or search acts on it.

### R6. How should advice be tied to sources, and how should the system decline?

**Answer: attach sources in code, check each claim, and decline by rule and not by model confidence.**

- Model-written citations are unreliable. In a 2023 audit of AI search tools, 51.5% of sentences were fully supported. *Confirmed* [27].
- No tool that checks an Amharic draft against a passage was found. The nearest is sentence-level: 78.5% accuracy with chance at 33%. *Confirmed* ✓ [28].
- Small English checkers help but miss errors: about 51 to 55% on a hard test. *Confirmed* [29].
- Checking doses in code caught 114 of 118 planted errors in a Bengali system. *Single source* [30].
- Model confidence is a poor guide. Held to its English error rate, a model could answer only 7.6% of African-language questions (multiple choice). *Single source* ✓ [31].
- Escalation can stall. In a health-worker service, 92.8% of escalated questions got no consensus answer. *Single source* ✓ [32].

**Decision.** Decline when the category is blocked, no approved passage is close enough, a needed detail is still missing after three questions, or any check fails. Say what happens next and by when. Checker: `lytang/MiniCheck-Flan-T5-Large` (3.13 GB ✓, MIT ✓).

### R7. How to evaluate reliably with 65 dialogues in 20 scenarios?

**Answer: treat it as 20 observations, compare systems on the same dialogues, and expect to see only large differences.**

- Related items need clustered errors. *Confirmed* [33, 34].
- *Own simulation* with the real sizes (six scenarios of 4, thirteen of 3, one of 2). The target false-positive rate is 5%:

| Method | False positives |
|---|---|
| Resampling dialogues | 4 to 19% |
| Resampling whole scenarios (the plan's method) | 6 to 8% |
| Scenario-clustered t interval | 4 to 5% |

- *Own calculation*: the smallest difference detectable with 80% power is about 16 to 32 points. It depends on how often the two systems disagree. If they disagree on only 10% of dialogues, no difference is detectable.
- Two agronomists rating 30 outputs can reveal gross disagreement but cannot certify agreement. In one simulated case, kappa ranged from 0.23 to 0.75.
- Open-weight judges matched people poorly on farming questions (correlation 0.18 to 0.49). *Single source* [35]. Hosted judges agreed with people on 57 to 63% of Amharic safety labels. *Single source* [36].

**Decision.** Report the clustered t interval next to the plan's bootstrap. Choose at most three main measures in advance. Call the bench a **development set**: it was already used while 0.1.0 was built. A sealed test needs new scenarios. No model judge decides a pass or fail.

The 0.1.0 planner matched the expert's first question 32% of the time against 21% for a fixed order. A gap that size is below what this bench can reliably detect.

### R8. Which Ethiopian agronomy sources can be used?

**Answer: MoA manuals are the most useful, but permission is needed.** Publisher licences vary by item, so each file must be checked.

| Source | Licence stated | Use in the index |
|---|---|---|
| MoA Amharic manuals: crop package 2018, teff 2024, sorghum 2024, maize 2023, pulses 2024 [37] | None in the files; the website says all rights reserved | **Ask first** |
| EIAR manuals [38] | Page says all rights reserved; files did not open | Ask first |
| ICARDA malt barley book, 2021 [39] | CC BY-SA 4.0 | Yes, same licence for adaptations |
| ICARDA and ARARI community seed production, 2023 [40] | CC BY 4.0 | Yes |
| FAO fall armyworm guide, 2018 [41] | FAO terms, non-commercial | Ask before translating; pest content goes to an expert |
| CIMMYT quality protein maize guide, 2015 [42] | All rights reserved, fair use encouraged | Ask first |

- No openly licensed teff, wheat, sorghum or maize production manual was found.
- Most useful documents contain fertilizer rates or pesticide doses in Amharic. The filter must recognise Amharic units and product names before indexing.
- Some MoA copies uploaded in December 2024 have unreadable text. Use the August 2024 copies.
- The full 23-document table is in the research notes.

### R9. What is public about HaFAS, and was it fitted on field trials?

**Answer: yes for wheat, confirmed. For teff, maize and sorghum, only the developers say so.**

- HaFAS is Ethiopia's national fertilizer advisory system, led by MoA and EIAR with CGIAR centres. The full name varies between sources. *Confirmed* [43, 44].
- Wheat: "a large dataset of 6585 wheat (Triticum aestivum) field trials", covering 1986 to 2017 and 179 locations. *Confirmed* ✓ [45].
- All four crops: "The focus crops were maize, wheat, tef, and sorghum, selected based on ... the availability of robust DST calibration datasets." *Single source* ✓ [46]. The same report says later tuning also used "expert judgment" ✓.
- No independent evaluation was found.
- An API exists for partners. No public documentation, input list or terms were found.
- Barley and pulses are not covered. Those rate questions go to a person.

**The plan and the sources differ.** The plan sends maize to an expert, but HaFAS covers maize. Keep the plan's rule until its owner decides.

**Safe wording:** "Fertilizer rates come from HaFAS, which its developers report is calibrated on Ethiopian field experiments." This does not show that *this module* uses field experimentation data. **On current evidence, that part of the indicator is at most partly met**, and only once HaFAS is really connected. A mock does not count.

### R10. What does CGIAR ask for?

**Answer: claim Innovation Development at readiness level 4, with evidence covering 2026 work.**

- The indicator is an ICRISAT target for Ethiopia under SP02, Sustainable Farming, AoW01: one innovation, USD 16,000, budgeted under pooled funding. *Confirmed* ✓ [47, pp. 12 and 92].
- Pooled results are due by **31 January 2027**, a "hard deadline". *Confirmed* ✓ [48].
- Results should include "at least one piece of evidence produced in 2026 or covering activities/data from 2026". *Confirmed* ✓ [49].
- An AI-suggested readiness score within one point of ours is accepted; otherwise an assessor decides. Unsupported scores become 0. *Confirmed* ✓ [49].
- Evidence can be private if uploaded and marked not public. Links must be public. *Confirmed* [50].

| Level | Official wording | Can we claim it? |
|---|---|---|
| 3 | Key concepts have been validated | Yes, as a fallback |
| **4** | Being tested under fully controlled conditions | **Yes, with a test protocol and results** |
| 5 | Validated under fully controlled conditions | Only if pass criteria are fixed first and then met |
| 7 | Validated under semi-controlled conditions; its short name is "Prototype" | No |

**Wording risk.** The plan calls the module a "tested prototype". Always add "readiness level 4", because CGIAR uses "Prototype" for level 7.

**Data and law**
- CGIAR expects consent, de-identification and open licences (CC BY or CC0 for data, MIT or GNU for code). *Confirmed* [51, 52].
- Ethiopia's Proclamation 1321/2024 lists "communications data, including content and metadata" as sensitive, requires personal data collected locally to be stored on a server in Ethiopia, and requires prior approval to send sensitive data abroad. *Confirmed* ✓ [53]. Telegram messages leave the country. **Take legal advice before any live pilot, and on where the current data is stored.** This report is not legal advice.
- PRMS sends uploaded content to an AI service in the United States [54]. Never upload farmer dialogues as evidence.

## 3. Proposed changes to the plan

| Plan | Proposed change | Why |
|---|---|---|
| Phase 6: run the bench once as the final test | Call it a development figure | The bench was already used |
| Phase 6: intervals from resampling scenarios | Add a scenario-clustered t interval | Slightly too narrow with 20 scenarios |
| 4f: draft replies | English only, for expert review, off by default | No proof for Amharic; little to cite |
| 4h: maize goes to an expert | Owner to decide | HaFAS covers maize |
| Phase 7: "tested prototype" | Add "readiness level 4" | "Prototype" means level 7 |
| 4g: safety rules | Add a fixed urgent message for poisoning and self-harm | These cannot wait for an expert |

## 4. Open questions

1. Will MoA and EIAR permit storing, quoting and translating their manuals?
2. Can project documents name HaFAS as the rate source, and what are its API inputs and terms?
3. Who answers escalations, and how quickly?
4. Who are the two native speakers for the Amharic check?
5. Is there already a PRMS entry for this chatbot? CGIAR asks teams to update an entry, not duplicate it.
6. Where is the server that holds the farmer data, and what did the consent form cover?

## 5. Limits of this research

- Not opened, so not relied on: the rice trial paper, EIAR's manual files, CIMMYT's repository, an Amharic study of combined search, and a study of ChatGPT errors on cassava.
- Several sources were read as abstracts only: [27] and some works listed in the notes.
- No model was downloaded or run. Memory and speed are estimates.
- ICRISAT's own data, ethics and intellectual property policies were not researched.

## 6. References

All opened 23 December 2026. "n.d." means no date shown.

1. Summary of an AI rice advisory trial. OpenRouter for Progress, n.d. https://openrouter.ai/for-progress/entry/119
2. Usage isn't proof. Digital Green, 11 Dec 2026. https://www.digitalgreen.org/insights/usage-isnt-proof
3. Trial 17035. AEA RCT Registry, updated 27 Jul 2026. https://www.socialscienceregistry.org/trials/17035
4. Fabregas, Kremer, Schilbach. Agricultural advice. Science, 2019. https://economics.mit.edu/sites/default/files/2022-09/agricultural-advice-science.pdf
5. Ibrahim, Senthilkumar, Saito. ChatGPT on rice in Nigeria. Scientific Reports, 2024. https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10858882/fullTextXML
6. Battle of the bots. GROW, 31 Mar 2026. https://growiwm.org/battle-of-the-bots-ai-takes-on-weed-management-questions/
7. What farmers do after they ask. Digital Green, 2026. https://www.digitalgreen.org/insights/what-farmers-do-after-they-ask
8. Khebour, Krishnaswamy. When to Ask, When to Answer. arXiv, Nov 2026. https://arxiv.org/pdf/2611.05517
9. He et al. A Small Model Asks Better. arXiv, Oct 2026. https://arxiv.org/html/2610.28686v1
10. Li et al. MediQ. arXiv, 2024. https://arxiv.org/html/2406.00922v3
11. Suri et al. Structured Uncertainty guided Clarification. arXiv, Nov 2025. https://arxiv.org/html/2511.08798v1
12. Saley et al. MediTOD. EMNLP 2024. https://aclanthology.org/2024.emnlp-main.936.pdf
13. Vijayvargia et al. Multi-Turn Agricultural QA. arXiv, Jul 2025. https://arxiv.org/pdf/2508.03719
14. Skorobogat et al. Round-Trip Translation Reveals. arXiv, Apr 2026. https://arxiv.org/html/2604.12911
15. AfriqueLLM. arXiv, v3 Jun 2026. https://arxiv.org/html/2601.06395
16. Alabi et al. AFRIDOC-MT. arXiv, 2025. https://arxiv.org/html/2501.06374
17. NLLB-200-3.3B model card. Meta, n.d. https://huggingface.co/facebook/nllb-200-3.3B
18. Nigatu et al. Machine translation for healthcare. EMNLP 2025. https://aclanthology.org/2025.emnlp-main.535.pdf
19. Uemura, Zhang, Adelani. AfriMTEB and AfriE5. arXiv, Oct 2025. https://arxiv.org/html/2510.23896
20. Alemneh, Mekonnen, de Rijke. The Multilingual Curse at the Retrieval Layer. arXiv, May 2026. https://arxiv.org/html/2605.24556
21. Azime et al. AfrIFact. arXiv, Apr 2026. https://arxiv.org/html/2604.00706
22. Mahabaduge, de Silva. RAG for Sinhala QA. arXiv, Dec 2026. https://arxiv.org/html/2612.01982
23. Albishre. Arabic normalisation asymmetry. Symmetry, Oct 2026. https://www.mdpi.com/2073-8994/18/10/1703
24. Abdullah et al. Ethio-ASR. arXiv, Mar 2026. https://arxiv.org/html/2603.23654
25. Olufemi et al. WaxalNet. arXiv, Jun 2026. https://arxiv.org/html/2606.02375
26. Marilign et al. TeleASR-Amharic. arXiv, Oct 2026. https://arxiv.org/html/2610.26448
27. Liu, Zhang, Liang. Verifiability in generative search engines (abstract). arXiv, 2023. https://arxiv.org/abs/2304.09848
28. Adelani et al. IrokoBench. arXiv, 2024. https://arxiv.org/html/2406.03368
29. Bao et al. FaithBench. arXiv, Oct 2024. https://arxiv.org/html/2410.13210
30. Reza et al. KrishokTech. arXiv, Oct 2026. https://arxiv.org/html/2610.32817
31. Grimbly. Calibration and abstention in African languages. arXiv, Nov 2026. https://arxiv.org/html/2611.39022
32. Ramjee et al. ASHABot. arXiv, 2025. https://arxiv.org/html/2409.10913
33. Miller. Adding Error Bars to Evals. arXiv, Nov 2024. https://arxiv.org/pdf/2411.00640
34. MacKinnon, Nielsen, Webb. Cluster-Robust Inference. arXiv, 2022. https://arxiv.org/pdf/2205.03285
35. Kaur et al. Synthetic data for agricultural QA. arXiv, Jul 2025. https://arxiv.org/html/2507.16974v2
36. Akinode et al. TukaBench. arXiv, May 2026. https://arxiv.org/html/2606.01322
37. Manuals and guidelines. Ministry of Agriculture, Ethiopia. https://www.moa.gov.et/manuals-and-guidelines/
38. Manuals and guidelines. EIAR. https://www.eiar.gov.et/manuals-guidelines/
39. Deployment of Malt Barley Technologies in Ethiopia. ICARDA, 2021. https://repo.mel.cgiar.org/items/f0c0162e-85e1-4b54-8c48-d6f6473d2715/full
40. Community seed production, North Shoa. ICARDA and ARARI, Dec 2023. https://cgspace.cgiar.org/items/137c30e4-95aa-4a6b-b25f-8056ac6e6d7a/full
41. Integrated management of the Fall Armyworm on maize. FAO, 2018. https://openknowledge.fao.org/server/api/core/bitstreams/c43afcac-6262-4152-afd4-70cd4ac46584/content
42. Quality Protein Maize guide. CIMMYT, 2015. https://nume.cimmyt.org/wp-content/uploads/sites/15/2015/12/QPM-Ethiopia-2015-manual-web.pdf
43. HaFAS Ethiopia leaflet. Alliance Bioversity-CIAT, 2026. https://cgspace.cgiar.org/items/7a879f72-c0f1-40f8-bd07-01ff066d7ca8
44. How Ethiopia built a national digital fertilizer advisory system. CGIAR, 8 Jun 2026. https://www.cgiar.org/news-events/news/how-ethiopia-built-national-digital-fertilizer-advisory-system
45. Abera et al. Site-specific fertilizer response functions for wheat. Experimental Agriculture, 2022. https://iris.santannapisa.it/retrieve/1543efa6-73cf-424e-ae34-6b0f1625156f/a-data-mining-approach-for-developing-site-specific-fertilizer-response-functions-across-the-wheat-growing-environments-in-ethiopia.pdf
46. Mesfin, Ibrahim, Abera. Technical Report: LAFA/HaFAS in 2025. Dec 2025. https://cgspace.cgiar.org/server/api/core/bitstreams/b093adbb-558e-4bc0-81ba-8b06999225fe/content
47. Plan of Results and Budget 2026 - Adapt, Sustainable Farming. CGIAR, Jun 2026. https://hdl.handle.net/10568/183473
48. Technical Reporting Guidance, 2026 cycle, v3. CGIAR, Jul 2026. https://docs.google.com/document/d/1ggMg-KHXP5duo8Gb5OrfsVL7aO5b3AbN
49. Quality Assurance Guidance, V2. CGIAR, Nov 2026. https://drive.google.com/file/d/1tQL7c43j0IXWjj_qSVY69q2Uwlkhpyfw/view
50. 2026 PRMS reporting workbook. CGIAR, 2026. https://docs.google.com/spreadsheets/d/1oXZs7dRHdWcCf95lBjXx-o8ClUaAQ1gK
51. Open and FAIR Data Assets Policy. CGIAR, Apr 2021. https://hdl.handle.net/10568/113623
52. Research Ethics Code. CGIAR, Nov 2020. https://cgspace.cgiar.org/bitstream/handle/10568/113003/CGIAR-Research-Ethics-Code-Approved-3Nov2020.pdf
53. Personal Data Protection Proclamation 1321/2024. Federal Negarit Gazette, 24 Jul 2024 (third-party copy). https://www.dataguidance.com/sites/default/files/personal_data_protection_proclamation_1321-2024.pdf
54. PRMS AI processing with Amazon Bedrock, v3.0. CGIAR PRMS team, 19 Aug 2026. https://docs.google.com/document/d/1QGu-PxMkOaNug_ITNj4k0VqGBadDHsrG
