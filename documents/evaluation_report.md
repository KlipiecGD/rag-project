# RAG Evaluation Report

## Selected RAG Evaluation Metrics

### 1. Faithfulness

| Metric Type | Input Components | Score Range | Focus |
| :--- | :--- | :--- | :--- |
| **Groundedness (Generation Quality)** | `response`, `retrieved context` | 0 to 1 | Fact-checking the answer against the source context. |

#### Description and Rationale
**Faithfulness** measures how factually consistent the **generated response** is with the **retrieved context**. It is arguably important  metric for RAG, as the core purpose of a RAG system is to **prevent the LLM from hallucinating** by grounding its answers in provided source material.

* **Why we chose it:** A high Faithfulness score confirms that the system is *actually using* the retrieved documents and not inventing facts. A low score indicates the LLM is making claims unsupported by the context, defeating the primary advantage of RAG.
* **Calculation:** The score is calculated by identifying the claims in the response and checking how many of those claims can be inferred from the retrieved context.
    $$
    \text{Faithfulness Score} = \frac{\text{Number of claims in the response supported by the retrieved context}}{\text{Total number of claims in the response}}
    $$

---

### 2. Context Recall

| Metric Type | Input Components | Score Range | Focus |
| :--- | :--- | :--- | :--- |
| **Retrieval Quality** | `reference (ground truth)`, `retrieved context` | 0 to 1 | Ensuring all necessary facts are retrieved. |

#### Description and Rationale
**Context Recall** measures how many of the claims/facts necessary for a correct answer (as identified in the **reference/ground truth**) were successfully present in the **retrieved context**. 

* **Why we chose it:** This metric directly evaluates the **effectiveness of the retrieval component**. If the key information is not retrieved (low Context Recall), the LLM cannot possibly generate a complete and correct answer, regardless of its generative capabilities. It acts as a necessary prerequisite for a high-quality answer.
* **Calculation:** The LLM-based Ragas metric uses the ground truth reference answer to extract claims and then checks which of those claims are supported by the retrieved context.
    $$
    \text{Context Recall} = \frac{\text{Number of claims in the reference supported by the retrieved context}}{\text{Total number of claims in the reference}}
    $$

---

### 3. Answer Relevancy

| Metric Type | Input Components | Score Range | Focus |
| :--- | :--- | :--- | :--- |
| **Generation Quality (User Focus)** | `user input`, `response` | $\sim 0$ to $1$ | Assessing if the answer directly and appropriately addresses the question. |

#### Description and Rationale
**Answer Relevancy** measures how relevant the **generated response** is to the **user input** (the question). It assesses whether the answer directly and appropriately addresses the original question's intent.

* **Why we chose it:** This metric evaluates the **user experience**. An answer can be perfectly factual (High Faithfulness) and based on fully retrieved context (High Context Recall), but still be considered a bad answer if it's too vague, incomplete, or contains excessive irrelevant details. This metric penalizes those shortcomings.
* **Calculation:** The system reverse-engineers a set of artificial questions from the generated answer and calculates the average **cosine similarity** between the embeddings of these generated questions and the original user input.
    $$
    \text{Answer Relevancy} = \frac{1}{N} \sum_{i=1}^{N} \frac{E_{g_i} \cdot E_o}{\|E_{g_i}\| \|E_o\|}
    $$
    

---

### Why These Three Together?

These three metrics are selected because they ensure a comprehensive check across the entire RAG pipeline:

| Metric | Checks... | Pipeline Component | Problem it Detects |
| :--- | :--- | :--- | :--- |
| **Context Recall** | Did we retrieve *all* the necessary facts? | **Retrieval** | Missing key information. |
| **Faithfulness** | Did the answer *stick* to the retrieved facts? | **Grounded Generation** | Hallucinations/Fabricated facts. |
| **Answer Relevancy** | Did the answer *actually* answer the question? | **Final Output/UX** | Verbose, vague, or incomplete answers. |

A high score across all three indicates that the RAG system **retrieved all necessary facts (Context Recall)**, **grounded the answer in only those facts (Faithfulness)**, and **produced a concise, direct answer to the user's question (Answer Relevancy)**.

## Approaches tried

### Temperature


- `temperature = 0.0` (deterministic generation)
- `temperature = 0.2` (slightly creative generation)

### Document Loaders

Generally, all loaders load documents in similar fashion. We will check later whether extracting tables as markdown/csv/html makes a difference. As for baseline we will use:

- `PDFMiner`

### Text Splitters

- `RecursiveCharacterTextSplitter`

- `SemanticChunker` 

### Retrievers

- `Simple Retriever` with embedding model `gemini-embedding-001`

- `Reranker Retriever` with embedding model `gemini-embedding-001` and Cross-Encoder model `ms-marco-MiniLM-L-12-v2`

### Final k for retrieval

- `top_k = 5`
- `top_k = 3`

### Initial k for reranking
- `top_k_initial = 20`
- `top_k_initial = 30`

### Other configurations

- Max output tokens for LLM generation: `3000`
- Prompt template for LLM generation:

```
You are an AI assistant answering questions about the IFC Annual Report 2024.
    
    Instructions:
    - Answer only using the provided context from the report
    - Keep answers concise (1-3 sentences) unless greater detail is necessary
    - If information is absent from the context, state: "This information is absent from the provided context"
    
    Context:
    {context}
    
    Question: {question}
```

## Results - RAG System Performance Comparison

Results folder: `model_evaluation_results/base_models`

The following tables summarize the evaluation results for different RAG configurations, varying the text splitter, retriever type, and retrieval parameters. Each configuration was assessed using the three key metrics: Faithfulness, Answer Relevancy, and Context Recall. The Average Score is computed as the mean of these three metrics. The final score is a weighted average of Answer Relevancy (40%) and Context Recall (60%) as they are more critical for RAG performance. The weights were set based on domain knowledge and some initial experiments.
### Results for Temperature = 0.0

| SplitterRetriever | Final k | Initial k | Faithfulness | Answer Relevancy | Context Recall | **Final Score** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SemanticChunkerSimpleRetriever** | **5** | NaN | 0.983333 | **0.868527** | **0.794118** | **0.823881** |
| SemanticChunkerRerankerRetriever | 5 | 30.0 | 0.950980 | 0.796678 | 0.794118 | 0.795142 |
| SemanticChunkerRerankerRetriever | 5 | 20.0 | 0.984477 | 0.796673 | 0.779412 | 0.786316 |
| RecursiveCharacterTextSplitterSimpleRetriever | 5 | NaN | 0.954132 | 0.839613 | 0.735294 | 0.777021 |
| RecursiveCharacterTextSplitterRerankerRetriever | 5 | 30.0 | 0.970588 | 0.769247 | 0.764706 | 0.766522 |
| SemanticChunkerRerankerRetriever | 3 | 20.0 | 0.987908 | 0.735383 | 0.750000 | 0.744153 |
| SemanticChunkerRerankerRetriever | 3 | 30.0 | 0.993464 | 0.742657 | 0.735294 | 0.738239 |
| RecursiveCharacterTextSplitterRerankerRetriever | 3 | 20.0 | 0.921569 | 0.748695 | 0.720588 | 0.731831 |
| SemanticChunkerSimpleRetriever | 3 | NaN | **0.996732** | 0.769219 | 0.705882 | 0.731217 |
| RecursiveCharacterTextSplitterRerankerRetriever | 5 | 20.0 | 0.960784 | 0.745619 | 0.720588 | 0.730600 |
| RecursiveCharacterTextSplitterSimpleRetriever | 3 | NaN | 0.946569 | 0.637919 | 0.691176 | 0.669873 |
| RecursiveCharacterTextSplitterRerankerRetriever | 3 | 30.0 | 0.929412 | 0.689706 | 0.647059 | 0.664118 |




#### Visualizations

##### Final Score by Configuration

![Final Score by Configuration](./model_evaluation_results/base_models/temp_00/plots/final_score_by_configuration.png)

##### Average Faithfulness by Configuration

![Average Faithfulness by Configuration](./model_evaluation_results/base_models/temp_00/plots/faithfulness_score_by_configuration.png)

##### Average Answer Relevancy by Configuration

![Average Answer Relevancy by Configuration](./model_evaluation_results/base_models/temp_00/plots/answer_relevancy_score_by_configuration.png)

##### Average Context Recall by Configuration

![Average Context Recall by Configuration](./model_evaluation_results/base_models/temp_00/plots/context_recall_score_by_configuration.png)


### Results for Temperature = 0.2
| SplitterRetriever | Final k | Initial k | Faithfulness | Answer Relevancy | Context Recall | **Final Score** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SemanticChunkerRerankerRetriever** | **5** | 20.0 | 0.941993 | 0.793558 | **0.838235** | **0.820364** |
| SemanticChunkerSimpleRetriever | 5 | NaN | 0.952941 | **0.823017** | 0.794118 | 0.805677 |
| SemanticChunkerRerankerRetriever | 5 | 30.0 | 0.976716 | 0.793675 | 0.794118 | 0.793941 |
| SemanticChunkerSimpleRetriever | 3 | NaN | **0.992647** | 0.767726 | 0.764706 | 0.765914 |
| RecursiveCharacterTextSplitterRerankerRetriever | 5 | 30.0 | 0.969697 | 0.768602 | 0.750000 | 0.757441 |
| RecursiveCharacterTextSplitterSimpleRetriever | 5 | NaN | 0.946779 | 0.763627 | 0.735294 | 0.746627 |
| RecursiveCharacterTextSplitterRerankerRetriever | 5 | 20.0 | 0.970588 | 0.692863 | 0.779412 | 0.744792 |
| SemanticChunkerRerankerRetriever | 3 | 30.0 | 0.937500 | 0.713176 | 0.735294 | 0.726447 |
| SemanticChunkerRerankerRetriever | 3 | 20.0 | 0.986239 | 0.711388 | 0.735294 | 0.725732 |
| RecursiveCharacterTextSplitterRerankerRetriever | 3 | 30.0 | 0.941176 | 0.758462 | 0.647059 | 0.691620 |
| RecursiveCharacterTextSplitterRerankerRetriever | 3 | 20.0 | 0.924837 | 0.717225 | 0.661765 | 0.683949 |
| RecursiveCharacterTextSplitterSimpleRetriever | 3 | NaN | 0.910205 | 0.691188 | 0.632353 | 0.655887 |

#### Visualizations

##### Final Score by Configuration

![Final Score by Configuration](./model_evaluation_results/base_models/temp_02/plots/final_score_by_configuration.png)

##### Average Faithfulness by Configuration

![Average Faithfulness by Configuration](./model_evaluation_results/base_models/temp_02/plots/faithfulness_score_by_configuration.png)

##### Average Answer Relevancy by Configuration

![Average Answer Relevancy by Configuration](./model_evaluation_results/base_models/temp_02/plots/answer_relevancy_score_by_configuration.png)

##### Average Context Recall by Configuration

![Average Context Recall by Configuration](./model_evaluation_results/base_models/temp_02/plots/context_recall_score_by_configuration.png)

## Summary of Model Comparisons

Based on a comparative analysis of temperatures (`0.0` vs `0.2`), splitters, retrievers, and retrieval parameters, the following conclusions define the optimal RAG architecture for this specific dataset.

The configuration utilizing **`SemanticChunker`** with **`SimpleRetriever` ($k=5$)** and a **Temperature of 0.0** represents the most effective balance between performance and system complexity.

* **Global Winner:** This setup achieved the highest **Final Score (0.8239)** across all experiments, narrowly outperforming the best Reranker configuration at Temperature 0.2 (0.8204).
* **Superior Answer Quality:** It achieved the highest **Answer Relevancy (0.8685)** of any configuration. The lower temperature (`0.0`) likely contributed to this stability, reducing variance in the generation step and allowing the model to adhere strictly to the high-quality chunks provided by the Semantic Splitter.
* **Efficiency:** By achieving top-tier performance without the need for a cross-encoder reranking step, this architecture significantly reduces query latency and infrastructure costs.

The choice of text splitter remains the single most impactful factor in overall system performance, regardless of temperature. 

* **Semantic Dominance:** Architectures using **`SemanticChunker`** consistently outperformed those using `RecursiveCharacterTextSplitter`. In both temperature tests, the top positions are dominated by Semantic Chunking configurations.
* **Rationale:** Semantic chunking creates contextually coherent segments rather than arbitrary splits. This ensures that when a "chunk" is retrieved, it contains a complete thought or data point, leading to the significantly higher Faithfulness scores observed (consistently >0.95 for top semantic models vs ~0.92-0.94 for recursive models).

Retrieval Depth and the Role of Rerankers:
* **Retrieval Count ($k$):** A retrieval depth of **$k=5$** consistently outperformed $k=3$. The data shows that the LLM benefits from the slightly broader context window to synthesize accurate answers without getting overwhelmed.
* **The Reranker Trade-off:** The `RerankerRetriever` (Initial $k=20$, Temp 0.2) did achieve the highest **Context Recall (0.838)** across all tests. 


## Analyze low faithfulness/answer relevancy/context recall questions for best model

### Low faithfulness

Only 2 questions with faithfulness smaller than 1.

| user_input | response | reference (ground truth) | faithfulness | answer_relevancy | context_recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 29. What is the core mission of the International Finance Corporation, and what are its main types of investment products? | IFC's core mission is to help developing countries achieve sustainable growth by financing private sector investment, mobilizing capital in international financial markets, and providing advisory services to businesses and governments. Its principal investment products are loans, equity investme... | IFC's mission is to end extreme poverty and boost shared prosperity on a livable planet. Its principal investment products are loans, equity investments, debt securities, and guarantees. | 0.600000 | 0.828985 | 0.5 |
| 30. How does IFC define "Capital Available" for the purpose of its Capital Utilization Ratio calculations? | Capital Available, for the purpose of IFC's Capital Utilization Ratio, is defined as resources available to absorb potential losses. It is calculated as IFC’s balance sheets capital minus designated retained earnings, minus pension surplus of each pension plan, and minus PCRF assets. | Capital Available refers to resources available to absorb potential losses, calculated as IFC's balance sheet capital minus designated retained earnings, minus the pension surplus of each pension plan, minus PCRF assets. | 0.833333 | 0.898060 | 1.0 |

### Low answer relevancy

There are 5 questions with notably lower answer relevancy.

| user_input | response | reference | faithfulness | answer_relevancy | context_recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 20. Which industry sector within IFC's portfolio had disbursed investments amounting to $2,332 million in 2024? | In 2024, the Construction and Real Estate industry sector had disbursed investments amounting to $2,332 million. | The "Transportation and Warehousing" sector had disbursed investments of $2,332 million in 2024. | 1.0 | 0.735236 | 1.0 |
| 14. Under what conditions might IFC take on a mandated advisory role to directly design and facilitate an investment transaction? | IFC mobilizes private capital through its public-private partnerships (PPP) transaction advisory work. In this role, IFC helps governments structure PPPs to improve people’s access to high-quality infrastructure and basic services. | IFC may play a mandated advisory role to directly design a transaction and facilitate a successful investment in the same transaction. | 1.0 | 0.737837 | 1.0 |
| 7. What was the approximate value of IFC's outstanding borrowings as of June 2022? | This information is absent from the provided context. The report provides total outstanding borrowings for June 30, 2024, and June 30, 2023, but not for June 30, 2022. | Figure 6 shows borrowings at approximately $50 billion as of June 2022. | 1.0 | 0.788634 | 0.0 |
| 31. Following the commitment and disbursement stages in IFC's Investment Project Cycle, what supervisory actions does IFC undertake as described in its Client Services section? | IFC supervises its investments by closely monitoring project performance and ensuring compliance with contractual obligations and IFC’s internal policies and procedures. | After commitment and disbursement, as indicated by the "Project Management" stage in Figure 8, IFC supervises its investments by closely monitoring project performance and ensuring compliance with contractual obligations and its internal policies and procedures. | 1.0 | 0.804626 | 0.0 |
| 11. How is the Capital Utilization Ratio (CUR) defined within IFC's financial reporting? | The Capital Utilization Ratio (CUR) is defined as Capital Required divided by Capital Available. It is a primary measure of IFC's capital adequacy, indicating the ratio of Capital Required for the current portfolio to the Capital Available to support future commitments. | CUR is defined as Capital Required divided by Capital Available. | 1.0 | 0.808637 | 1.0 |

### Low context recall

There are 8 questions in total where recall is smaller than 1.

| user_input | response | reference | faithfulness | answer_relevancy | context_recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 9. What was the value attributed to "PCRF Income" in the reconciliation to Income Available for Designations for the year ended June 30, 2024? | The value attributed to "PCRF Income" in the reconciliation to Income Available for Designations for the year ended June 30, 2024, was $0 (indicated by "–"). | For the year ended June 30, 2024, the PCRF Income was $(30) million. | 1.0 | 0.903423 | 0.0 |
| 31. Following the commitment and disbursement stages in IFC's Investment Project Cycle, what supervisory actions does IFC undertake as described in its Client Services section? | IFC supervises its investments by closely monitoring project performance and ensuring compliance with contractual obligations and IFC’s internal policies and procedures. | After commitment and disbursement, as indicated by the "Project Management" stage in Figure 8, IFC supervises its investments by closely monitoring project performance and ensuring compliance with contractual obligations and its internal policies and procedures. | 1.0 | 0.804626 | 0.0 |
| 2. What was the total value of IFC's assets as of June 30, 2023? | The total value of IFC's assets at fair value as of June 30, 2023, was $60,801 million. | Total assets as of June 30, 2023, were $110,547 million. | 1.0 | 0.890316 | 0.0 |
| 6. What were IFC's total "disbursements, excluding guarantees," in FY24? | In FY24, IFC disbursed $19.1 billion, excluding guarantees. | Figure 3 illustrates disbursements in US$ billions, showing $19.1 billion in FY24. | 1.0 | 0.894553 | 0.0 |
| 7. What was the approximate value of IFC's outstanding borrowings as of June 2022? | This information is absent from the provided context. The report provides total outstanding borrowings for June 30, 2024, and June 30, 2023, but not for June 30, 2022. | Figure 6 shows borrowings at approximately $50 billion as of June 2022. | 1.0 | 0.788634 | 0.0 |
| 10. What were IFC's total "Charges on borrowings" for the fiscal year ended June 30, 2023? | IFC's charges on borrowings for the fiscal year ended June 30, 2023, were $2.6 billion. | For the year ended June 30, 2023, the Charges on borrowings were $(2,598) million. | 1.0 | 0.909083 | 0.0 |
| 32. What were IFC's "Total Long-Term Finance Own Account Commitments" in FY24, and what was the corresponding "Total disbursed investment portfolio" for the Africa region as of June 30, 2024, based on investment portfolio details? | In FY24, IFC's "Total Long-Term Finance Own Account Commitments" were $16,677 million. The "Total disbursed investment portfolio" for the Africa region as of June 30, 2024, was $12.1 billion. | Total Long-Term Finance Own Account Commitments in FY24 were $16,677 million. The total disbursed investment portfolio for Africa as of June 30, 2024, was $12,080 million. | 1.0 | 0.881446 | 0.5 |
| 29. What is the core mission of the International Finance Corporation, and what are its main types of investment products? | IFC's core mission is to help developing countries achieve sustainable growth by financing private sector investment, mobilizing capital in international financial markets, and providing advisory services to businesses and governments. Its principal investment products are loans, equity investme... | IFC's mission is to end extreme poverty and boost shared prosperity on a livable planet. Its principal investment products are loans, equity investments, debt securities, and guarantees. | 0.6 | 0.828985 | 0.5 |

## Experiments with extracting tables and images

As next steps, I ran experiments with extracting tables and images from the PDF document and adding them to the vector store in different ways. For all approaches, I used the best RAG configuration identified above: `Simple Retriever` with `top_k=5`, `SemanticChunker` and `temperature=0.0`.

### Extracting tables as csv/markdown/html and adding them to already existing document chunks

Results folder: `model_evaluation_results/simple_tables_extraction`

| Table Format | Faithfulness | Answer Relevancy | Context Recall | Final Score |
| :--- | :--- | :--- | :--- | :--- |
| HTML | 0.983193 | 0.843042 | 0.808824 | 0.822511 |
| Markdown | 0.914216 | 0.818921 | 0.808824 | 0.812862 |
| CSV | 0.963235 | 0.796153 | 0.779412 | 0.786108 |
| No Table Extraction | 0.983333 | 0.868527 | 0.794118 | 0.823881 |

We can see that none of these approaches outperform the baseline without table extraction. But both markdown and html formats give better recall than the baseline.

We can take a look at the questions where baseline model achieved low recall and see if for example html table extraction helps.



| Index | Response (Truncated) | Reference (Truncated) | Faithfulness | Answer Relevancy | Context Recall |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **9** | For the year ended June 30, 2024, the value attributed to "PCRF Income" in the reconciliation to Income Available for Designations was $(30) million. | For the year ended June 30, 2024, the PCRF Income was $(30) million. | 1.000000 | 0.874967 | 1.00 |
| **31** | IFC supervises its investments by closely monitoring project performance and ensuring compliance with contractual obligations and IFC’s internal policies and procedures. | After commitment and disbursement, as indicated by the "Project Management" stage in Figure 8, IFC supervises its investments by closely monitoring project performance and ensuring compliance with contractual obligations and its internal policies and procedures. | 1.000000 | 0.804626 | 0.00 |
| **2** | The total fair value of IFC's financial assets as of June 30, 2023, was $105,164 million. This includes cash and due from banks, time deposits, trading securities, securities purchased under resale agreements, total investments, total derivative assets, and other investment-related financial ass... | Total assets as of June 30, 2023, were $110,547 million. | 1.000000 | 0.866260 | 0.00 |
| **6** | IFC disbursed $19.1 billion in FY24, excluding guarantees. | Figure 3 illustrates disbursements in US$ billions, showing $19.1 billion in FY24. | 1.000000 | 0.894553 | 1.00 |
| **7** | This information is absent from the provided context. | Figure 6 shows borrowings at approximately $50 billion as of June 2022. | 1.000000 | 0.000000 | 0.00 |
| **10** | IFC's charges on borrowings for the fiscal year ended June 30, 2023, were $2.6 billion. | For the year ended June 30, 2023, the Charges on borrowings were $(2,598) million. | 1.000000 | 0.909083 | 0.00 |
| **32** | IFC's Total Long-Term Finance Own Account Commitments in FY24 were $21,458 million. The Total disbursed investment portfolio for the Africa region as of June 30, 2024, was $12.1 billion. | Total Long-Term Finance Own Account Commitments in FY24 were $16,677 million. The total disbursed investment portfolio for Africa as of June 30, 2024, was $12,080 million. | 1.000000 | 0.883167 | 0.00 |
| **29** | IFC's core mission is to further economic development in its member countries by encouraging the growth of private enterprise and helping developing countries achieve sustainable growth. Its principal investment products are loans, equity investments, debt securities, and guarantees. | IFC's mission is to end extreme poverty and boost shared prosperity on a livable planet. Its principal investment products are loans, equity investments, debt securities, and guarantees. | 0.428571 | 0.826122 | 0.50 |

---

We can see that for some questions that require table data, html table extraction helps improve recall. 

### Generating tables summaries with Gemini and adding them to vector store - full table in markdown as metadata

Results folder: `model_evaluation_results/tables_as_metadata`

| Configuration | Faithfulness | Answer Relevancy | Context Recall | Final Score |
| :--- | :---: | :---: | :---: | :---: |
| multimodal\_pymupdf\_semantic\_simple\_k5 | 0.8971 | 0.8516 | 0.8235 | 0.8347 |

We can see an improvement in recall compared to the baseline. Let's look at the examples with low recall.

| Index | Response (Truncated) | Reference (Truncated) | Faithfulness | Answer Relevancy | Context Recall |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **2** | The total value of IFC's assets as of June 30, 2023, was $110,547 million. | Total assets as of June 30, 2023, were $110,547 million. | 0.000000 | 0.910629 | 0.00 |
| **6** | IFC disbursed $19.1 billion in FY24, excluding guarantees. | Figure 3 illustrates disbursements in US$ billions, showing $19.1 billion in FY24. | 1.000000 | 0.872870 | 0.00 |
| **7** | This information is absent from the provided context. | Figure 6 shows borrowings at approximately $50 billion as of June 2022. | 1.000000 | 0.000000 | 0.00 |
| **10** | IFC's total "Charges on borrowings" for the fiscal year ended June 30, 2023, were $2.6 billion. | For the year ended June 30, 2023, the Charges on borrowings were $(2,598) million. | 1.000000 | 0.911706 | 0.00 |
| **29** | IFC's core mission is to help developing countries achieve sustainable growth by financing private sector investment, mobilizing capital in international financial markets, and providing advisory services to businesses and governments. Its principal investment products are loans, equity investme... | IFC's mission is to end extreme poverty and boost shared prosperity on a livable planet. Its principal investment products are loans, equity investments, debt securities, and guarantees. | 1.000000 | 0.828985 | 0.50 |
| **31** | Following the commitment and disbursement stages, IFC supervises its investments by closely monitoring project performance and ensuring compliance with contractual obligations and IFC’s internal policies and procedures. | After commitment and disbursement, as indicated by the "Project Management" stage in Figure 8, IFC supervises its investments by closely monitoring project performance and ensuring compliance with contractual obligations and its internal policies and procedures. | 0.666667 | 0.804626 | 0.00 |
| **32** | IFC's Total Long-Term Finance Own Account Commitments in FY24 were $16,677 million. The total disbursed investment portfolio for the Africa region as of June 30, 2024, was $12.1 billion. | Total Long-Term Finance Own Account Commitments in FY24 were $16,677 million. The total disbursed investment portfolio for Africa as of June 30, 2024, was $12,080 million. | 1.000000 | 0.883486 | 0.50 |

Many of them is very nice. It only totally fails on questions that require images.

After looking at all the answers manualy, we can see that this model wasn't able to answer only for one question and rest of the answers were correct or very similar to ground truth answers.

### Generating tables and images summaries with Gemini and adding them to vector store - full table in markdown and image base64 as metadata

Results folder: `model_evaluation_results/tables_and_images_as_metadata`

| Configuration | Faithfulness | Answer Relevancy | Context Recall | Final Score |
| :--- | :---: | :---: | :---: | :---: |
| multimodal\_pymupdf\_semantic\_simple\_k5 | 0.9941 | 0.8443 | 0.8529 | 0.8495 |

We can see that adding images as metadata to document chunks with table summaries helps further improve recall and achieves best final score so far. Looking at the questions and answers we can see that they are even better than for previous model, but still fails on one question that requires image.

### Extracting images and tables, generating summaries with Gemini, adding documents to document store - Redis - and adding summaries to vector store with ids that match the ones in document store

Results folder: `model_evaluation_results/tables_and_images_redis`

---
| Configuration | Faithfulness | Answer Relevancy | Context Recall | Final Score |
| :--- | :---: | :---: | :---: | :---: |
| multimodal\_redis\_pymupdf\_semantic\_simple\_k5 | 0.9491 | 0.7974 | 0.7500 | 0,7690 |
---



We can see that this approach does not outperform the baseline either. But when we look at the examples with low recall, we can see that some of them improved, even though recall is small.

---

| Index | Response (Truncated) | Reference (Truncated) | Faithfulness | Answer Relevancy | Context Recall |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 12 | The initial stage of IFC's Investment Project Cycle is Business Development, as depicted in Figure 8. | The first stage shown in IFC's Investment Project Cycle (Figure 8) is Business Development. | 0.500000 | 0.890584 | 0.00 |

---

We can see that recall is still 0 for this question, but answer is based on the proper image from the report and is correct. However even witout image extraction, the model was able to answer it correctly. 

The main problem with images is that they are extracted without titles and exact surrounding text. So the model cannot identify what each image is about.

## Additional experiments 

### Other vector stores

Results folder: `model_evaluation_results/other_vector_stores_tables_as_metadata`

#### FAISS

| Model Name | Faithfulness | Answer Relevancy | Context Recall | Final Score |
| :--- | :--- | :--- | :--- | :--- |
| **multimodal_faiss_simple_k5** | 0.8938 | 0.8501 | 0.7647 | 0.7989 |

#### Qdrant

| Model Name | Faithfulness | Answer Relevancy | Context Recall | Final Score |
| :--- | :--- | :--- | :--- | :--- |
| **multimodal_qdrant_simple_k5** | 0.9244 | 0.8470 | 0.7941 | 0.8153 |

Neither of these vector stores outperform the baseline with Chroma.

### ColPali approach

Results folder: `model_evaluation_results/colpali_models`

For this implementation, I leveraged the **ColPali** model to bypass traditional OCR. Unlike standard dense retrieval (which compresses a document into a single vector), ColPali outputs a **multivector** representation—essentially a "bag of vectors" corresponding to visual patches of the document page.

To handle this architecture, I utilized **Qdrant**, which natively supports multivector storage and late-interaction retrieval. My experiments focused on two specific model versions:
* `vidore/colpali-v1.2`
* `vidore/colpali-v1.3` (newer, optimized version)

I also benchmarked the use of **vector compression** (specifically Binary Quantization) to optimize storage and reduce retrieval latency, achieving significantly faster query speeds with minimal accuracy loss.



**Evaluation Metrics Strategy**
I deviated from standard RAG metrics for this specific pipeline:
* **Excluded:** *Faithfulness* and *Context Recall*. These standard metrics typically rely on comparing retrieved *text chunks* against a ground truth. Since ColPali retrieves **entire visual page layouts** (images) rather than text strings, these text-based component metrics were technically inapplicable without an additional (and potentially error-prone) VLM-as-a-judge step.
* **Selected:** *Answer Relevancy* and *Answer Similarity*. I focused exclusively on these end-to-end metrics, as they evaluate the final generated answer against the query and ground truth, bypassing the need to parse the intermediate visual context.

#### ColPali Results

| Model Name | Answer Relevancy | Answer Similarity |
| :--- | :--- | :--- | 
| colpali_v1.2_uncompressed | 0.8087 | 0.9015 |
| colpali_v1.2_compressed | 0.8040 | 0.9084 |
| colpali_v1.3_uncompressed | 0.8497 | 0.9134 |
| colpali_v1.3_compressed | 0.7980 | 0.9084 |

In order to analyze the performance I manually checked the answers for `colpali_v1.3_uncompressed` which achieved best results. We can see that many of them are not correct. These models can capture some info from visual in better way but in overall it doesn outperform for example the model with table extraction

## Final Conclusions

After extensive experimentation with various RAG configurations, including text splitters, retrievers, temperature settings, and advanced document processing techniques (table/image extraction and ColPali multivector retrieval), the version which stores tables and images as metadata to tables descriptions docs performed best. It achieved 0.8443 answer relevancy and 0.8529 context recall, leading to a final score of 0.8495
