import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()

from typing import Any
from ragas import evaluate, SingleTurnSample, EvaluationDataset
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_recall,
)

from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings

from src.config.config import config
from src.logging_utils.logger import logger
from src.client.client_setup import get_client
from src.vectorstore.vector_store import get_existing_vector_store
from src.vectorstore.retriever import get_retriever, get_reranker_retriever
from src.rag.query import query_with_sources
from src.rag.multimodal_query_tables import query_multimodal_with_sources
from src.rag.multimodal_query_tables_and_images import (
    query_multimodal_with_tables_and_images_sources_metadata,
)
from src.rag.multimodal_query_redis import query_multimodal_with_images_and_sources


# JSONS instead of pandas
class RAGEvaluator:
    """
    Evaluates RAG system performance using RAGAS metrics.
    """

    def __init__(
        self,
        retriever_type: str = config.evaluation_generator.get(
            "retriever_type", "basic"
        ),
        dataset_path: str = config.evaluation.get(
            "dataset_path", "./documents/RAG_evaluation_dataset.csv"
        ),
        collection_name: str = config.vector_store.get(
            "collection_name", "ifc_annual_report_2024"
        ),
        persist_directory: str = config.vector_store.get(
            "persist_directory", "./chroma_ifc_annual_report"
        ),
        initial_k: int = config.rag_retriever.get("top_k_initial", 20),
        k: int = config.rag_retriever.get("top_k", 5),
        rag_model: str = config.rag_model.get("name", "gemini-2.5-flash"),
        temperature: float = config.rag_generator.get("temperature", 0.0),
        max_output_tokens: int = config.rag_generator.get("max_output_tokens", 3000),
    ) -> None:
        """
        Initialize the RAG evaluator.

        Args:
            retriever_type (str): Type of retriever to use ('basic' or 'reranker')
            dataset_path (str): Path to evaluation dataset CSV
            collection_name (str): Vector store collection name
            persist_directory (str): Vector store persistence directory
            initial_k (int): Initial number of documents to retrieve (for reranker)
            k (int): Number of documents to retrieve
            rag_model (str): RAG model name
            temperature (float): Generation temperature
            max_output_tokens (int): Maximum tokens in response
        """
        self.dataset_path = dataset_path
        self.k = k
        self.rag_model = rag_model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.ragas_evaluation_dataset: EvaluationDataset | None = None
        self.llm_evaluator: Any = None

        # Initialize components
        self.client = get_client()

        self.vector_store = get_existing_vector_store(
            collection_name=collection_name, persist_directory=persist_directory
        )

        if not self.vector_store:
            raise ValueError("Vector store not found. Please initialize it first.")

        if retriever_type == "reranker":
            self.retriever = get_reranker_retriever(
                self.vector_store, k_initial=initial_k, n_final=k
            )
            logger.info(
                f"Using {retriever_type} retriever for evaluation: initial_k = {initial_k}, n_final = {k}."
            )
        else:
            self.retriever = get_retriever(self.vector_store, k=k)
            logger.info(f"Using {retriever_type} retriever for evaluation: k = {k}.")

    def load_evaluation_dataset(self) -> pd.DataFrame:
        """
        Load evaluation dataset from CSV.

        Returns:
            pd.DataFrame: Dataframe with evaluation questions and ground truth
        """
        try:
            df = pd.read_csv(self.dataset_path)
            logger.info(f"Loaded {len(df)} evaluation samples")
            return df
        except Exception as e:
            logger.error(f"Error loading dataset: {str(e)}")
            raise

    def generate_answers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate answers for all questions in the dataset.

        Args:
            df (pd.DataFrame): DataFrame with questions

        Returns:
            pd.DataFrame: DataFrame with generated answers and retrieved contexts
        """
        answers = []
        contexts = []

        logger.info("Generating answers for evaluation dataset...")

        for idx, row in df.iterrows():
            question = row["Question"]

            try:
                # Query the RAG system
                result = query_with_sources(
                    google_genai_client=self.client,
                    retriever=self.retriever,
                    question=question,
                    model=self.rag_model,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                )

                answer = result["answer"]
                # Extract context from retrieved documents
                context = [doc["content"] for doc in result["sources"]]

                answers.append(answer)
                contexts.append(context)

                logger.info(
                    f"Processed question {idx + 1}/{len(df)}: {question[:50]}..."
                )

            except Exception as e:
                logger.error(f"Error processing question {idx + 1}: {str(e)}")
                answers.append("")
                contexts.append([])

        df["answer"] = answers
        df["contexts"] = contexts

        return df

    def generate_answers_multimodal(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate answers for all questions in the dataset.

        Args:
            df (pd.DataFrame): DataFrame with questions

        Returns:
            pd.DataFrame: DataFrame with generated answers and retrieved contexts
        """
        answers = []
        contexts = []

        logger.info("Generating answers for evaluation dataset...")

        for idx, row in df.iterrows():
            question = row["Question"]

            try:
                # Query the RAG system
                result = query_multimodal_with_sources(
                    google_genai_client=self.client,
                    retriever=self.retriever,
                    question=question,
                    model=self.rag_model,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                )

                answer = result["answer"]
                # Extract context from retrieved documents
                context = [doc["content"] for doc in result["source_texts"]]
                context += [table["content"] for table in result["table_sources"]]

                answers.append(answer)
                contexts.append(context)

                logger.info(
                    f"Processed question {idx + 1}/{len(df)}: {question[:50]}..."
                )

            except Exception as e:
                logger.error(f"Error processing question {idx + 1}: {str(e)}")
                answers.append("")
                contexts.append([])

        df["answer"] = answers
        df["contexts"] = contexts

        return df

    def generate_answers_multimodal_with_images(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate answers for all questions in the dataset using multimodal RAG with tables and images.

        Args:
            df (pd.DataFrame): DataFrame with questions

        Returns:
            pd.DataFrame: DataFrame with generated answers and retrieved contexts
        """
        answers = []
        contexts = []

        logger.info(
            "Generating answers for evaluation dataset using multimodal RAG with tables and images..."
        )

        for idx, row in df.iterrows():
            question = row["Question"]

            try:
                # Query the multimodal RAG system with tables and images
                result = query_multimodal_with_tables_and_images_sources_metadata(
                    google_genai_client=self.client,
                    retriever=self.retriever,
                    question=question,
                    model=self.rag_model,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                    table_format="markdown",
                    include_actual_images=False,  # For evaluation, use descriptions only
                )

                answer = result["answer"]

                # Extract context from all sources (text + tables + images)
                context = []

                # Text sources
                for doc in result["text_sources"]:
                    context.append(doc["content"])

                # Table sources (use markdown content)
                for table in result["table_sources"]:
                    # Use the summary/content + table markdown
                    context.append(table["content"])
                    if table.get("table_markdown"):
                        context.append(table["table_markdown"])

                # Image sources (use descriptions)
                for img in result["image_sources"]:
                    context.append(img["description"])

                answers.append(answer)
                contexts.append(context)

                logger.info(
                    f"Processed question {idx + 1}/{len(df)}: {question[:50]}..."
                )
                logger.info(
                    f"  Retrieved: {result['stats']['num_text']} text, "
                    f"{result['stats']['num_tables']} tables, "
                    f"{result['stats']['num_images']} images"
                )

            except Exception as e:
                logger.error(f"Error processing question {idx + 1}: {str(e)}")
                import traceback

                logger.error(traceback.format_exc())
                answers.append("")
                contexts.append([])

        df["answer"] = answers
        df["contexts"] = contexts

        return df

    def generate_answers_multimodal_redis(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate answers for all questions in the dataset using Redis multimodal retriever.

        Args:
            df (pd.DataFrame): DataFrame with questions

        Returns:
            pd.DataFrame: DataFrame with generated answers and retrieved contexts
        """

        answers = []
        contexts = []

        logger.info(
            "Generating answers for evaluation dataset using Redis multimodal RAG..."
        )

        for idx, row in df.iterrows():
            question = row["Question"]

            try:
                # Query the multimodal Redis RAG system
                result = query_multimodal_with_images_and_sources(
                    google_genai_client=self.client,
                    retriever=self.retriever,  # This is MultiVectorRetriever
                    question=question,
                    model=self.rag_model,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                    include_images=True,
                )

                answer = result["answer"]

                # Extract context from all sources (text + tables + images)
                context = []

                # Text sources
                for doc in result["text_sources"]:
                    context.append(doc["content"])

                # Table sources (use markdown content)
                for table in result["table_sources"]:
                    context.append(table["content"])

                # Image sources (use descriptions)
                for img in result["image_sources"]:
                    context.append(img["description"])

                answers.append(answer)
                contexts.append(context)

                logger.info(
                    f"Processed question {idx + 1}/{len(df)}: {question[:50]}..."
                )
                logger.info(
                    f"  Retrieved: {result['stats']['num_text']} text, "
                    f"{result['stats']['num_tables']} tables, "
                    f"{result['stats']['num_images']} images"
                )

            except Exception as e:
                logger.error(f"Error processing question {idx + 1}: {str(e)}")
                import traceback

                logger.error(traceback.format_exc())
                answers.append("")
                contexts.append([])

        df["answer"] = answers
        df["contexts"] = contexts

        return df

    def save_answers(
        self,
        df: pd.DataFrame,
        path: str = config.evaluation_paths.get(
            "answers_path", "./documents/generated_answers.json"
        ),
    ) -> None:
        """
        Save generated answers DataFrame to json format.

        Args:
            df (pd.DataFrame): DataFrame with generated answers
            path (str): Path to save the JSON
        """
        try:
            df.to_json(path)
            logger.info(f"Generated answers saved to {path}")
        except Exception as e:
            logger.error(f"Error saving generated answers: {str(e)}")
            raise

    def prepare_ragas_evaluation_dataset(self, df: pd.DataFrame) -> EvaluationDataset:
        """
        Prepare dataset in RAGAS format.

        Args:
            df (pd.DataFrame): DataFrame with questions, answers, contexts, and ground truth

        Returns:
            EvaluationDataset: RAGAS evaluation dataset
        """
        # RAGAS expects specific column names
        samples = []
        for _, row in df.iterrows():
            sample = SingleTurnSample(
                user_input=row["Question"],
                retrieved_contexts=row["contexts"],
                response=row["answer"],
                reference=row["Ground_Truth_Answer"],
            )
            samples.append(sample)
            logger.debug(f"Prepared RAGAS sample")
            logger.debug(f"Sample details: {sample}")

        dataset = EvaluationDataset(samples=samples)

        logger.info("RAGAS dataset prepared")

        self.ragas_evaluation_dataset = dataset
        return dataset

    def save_ragas_evaluation_dataset(
        self,
        dataset: EvaluationDataset,
        path: str = config.evaluation_paths.get(
            "evaluation_dataset_path", "./documents/ragas_evaluation_dataset"
        ),
    ) -> None:
        """
        Save RAGAS evaluation dataset to disk as jsonl file.

        Args:
            dataset (EvaluationDataset): RAGAS dataset to save
            path (str): Directory path to save the dataset
        """
        dataset.to_jsonl(path)
        logger.info(f"RAGAS evaluation dataset saved to {path}")

    def load_ragas_evaluation_dataset(self, path: str) -> EvaluationDataset:
        """
        Load RAGAS evaluation jsonl dataset from disk.

        Args:
            path (str): Path to the saved RAGAS evaluation dataset

        Returns:
            EvaluationDataset: Loaded RAGAS evaluation dataset
        """
        dataset = EvaluationDataset.from_jsonl(path)
        logger.info(f"Loaded RAGAS evaluation dataset from {path}")
        self.ragas_evaluation_dataset = dataset
        return dataset

    def evaluate_with_ragas(
        self,
        dataset: EvaluationDataset,
        evaluation_model_name: str = config.evaluation_model.get(
            "name", "gemini-2.5-flash"
        ),
        gcp_project: str = os.getenv("GCP_PROJECT_ID"),
        gcp_location: str = os.getenv("GCP_LOCATION"),
        embedding_model: str = config.evaluation_model.get(
            "embedding_model", "gemini-embedding-001"
        ),
        temperature: float = config.evaluation_generator.get("temperature", 0.0),
        metrics: list = None,
    ) -> dict[str, Any]:
        """
        Evaluate RAG system using RAGAS metrics.
        Args:
            dataset (EvaluationDataset): RAGAS evaluation dataset
            evaluation_model_name (str): LLM model name for evaluation
            gcp_project (str): GCP project ID
            gcp_location (str): GCP location
            embedding_model (str): Embedding model name
            temperature (float): Temperature for evaluation LLM
            metrics (list): List of RAGAS metrics to compute
        Returns:
            dict: RAGAS evaluation results
        """

        if self.ragas_evaluation_dataset is None:
            raise ValueError(
                "RAGAS evaluation dataset not prepared. Please run prepare_ragas_dataset() first."
            )
        if self.llm_evaluator is None:
            self.llm_evaluator = ChatVertexAI(
                model_name=evaluation_model_name,
                project=gcp_project,
                location=gcp_location,
                temperature=temperature,
            )

        embeddings = VertexAIEmbeddings(
            client=self.client,
            model_name=embedding_model,
        )

        if metrics is None:
            metrics = [faithfulness, answer_relevancy, context_recall]
        logger.info(f"Evaluating with {len(metrics)} RAGAS metrics...")

        try:
            results = evaluate(
                dataset=dataset,
                metrics=metrics,
                show_progress=True,
                llm=self.llm_evaluator,
                embeddings=embeddings,
            )

            logger.info("RAGAS evaluation completed")
            logger.info(f"RAGAS Results: {results}")
            df = results.to_pandas()
            return df

        except Exception as e:
            logger.error(f"Error during RAGAS evaluation: {str(e)}")
            raise

    def run_full_evaluation(
        self,
        answers_path: str = config.evaluation_paths.get(
            "answers_path", "./documents/generated_answers.json"
        ),
        evaluation_dataset_path: str = config.evaluation_paths.get(
            "evaluation_dataset_path", "./documents/ragas_evaluation_dataset"
        ),
        evaluation_model_name: str = config.evaluation_model.get(
            "name", "gemini-2.5-flash"
        ),
        embedding_model: str = config.evaluation_model.get(
            "embedding_model", "gemini-embedding-001"
        ),
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run complete evaluation pipeline.
        Args:
            answers_path (str): Path to save generated answers
            evaluation_dataset_path (str): Path to save RAGAS evaluation dataset
            evaluation_model_name (str): LLM model name for evaluation
            embedding_model (str): Embedding model name for evaluation

        Returns:
            tuple: Tuple of (results DataFrame, RAGAS scores DataFrame)
        """
        logger.info("Starting full RAG evaluation pipeline...")

        # Load dataset
        df = self.load_evaluation_dataset()

        # Generate answers
        answers_df = self.generate_answers(df)

        # Save generated answers
        self.save_answers(answers_df, answers_path)

        # Prepare for RAGAS
        dataset = self.prepare_ragas_evaluation_dataset(answers_df)
        self.ragas_evaluation_dataset = dataset

        # Save RAGAS dataset
        self.save_ragas_evaluation_dataset(dataset, path=evaluation_dataset_path)

        # Evaluate with RAGAS
        ragas_results_df = self.evaluate_with_ragas(
            dataset,
            evaluation_model_name=evaluation_model_name,
            embedding_model=embedding_model,
            temperature=self.temperature,
            metrics=None,
        )

        logger.info("Full evaluation pipeline completed")

        return answers_df, ragas_results_df

    def run_full_evaluation_multimodal(
        self,
        answers_path: str = config.evaluation_paths.get(
            "answers_path", "./documents/generated_answers.json"
        ),
        evaluation_dataset_path: str = config.evaluation_paths.get(
            "evaluation_dataset_path", "./documents/ragas_evaluation_dataset"
        ),
        evaluation_model_name: str = config.evaluation_model.get(
            "name", "gemini-2.5-flash"
        ),
        embedding_model: str = config.evaluation_model.get(
            "embedding_model", "gemini-embedding-001"
        ),
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run complete evaluation pipeline.
        Args:
            answers_path (str): Path to save generated answers
            evaluation_dataset_path (str): Path to save RAGAS evaluation dataset
            evaluation_model_name (str): LLM model name for evaluation
            embedding_model (str): Embedding model name for evaluation

        Returns:
            tuple: Tuple of (results DataFrame, RAGAS scores DataFrame)
        """
        logger.info("Starting full RAG evaluation pipeline...")

        # Load dataset
        df = self.load_evaluation_dataset()

        # Generate answers
        answers_df = self.generate_answers_multimodal(df)

        # Save generated answers
        self.save_answers(answers_df, answers_path)

        # Prepare for RAGAS
        dataset = self.prepare_ragas_evaluation_dataset(answers_df)
        self.ragas_evaluation_dataset = dataset

        # Save RAGAS dataset
        self.save_ragas_evaluation_dataset(dataset, path=evaluation_dataset_path)

        # Evaluate with RAGAS
        ragas_results_df = self.evaluate_with_ragas(
            dataset,
            evaluation_model_name=evaluation_model_name,
            embedding_model=embedding_model,
            temperature=self.temperature,
            metrics=None,
        )

        logger.info("Full evaluation pipeline completed")

        return answers_df, ragas_results_df

    def run_full_evaluation_multimodal_with_images(
        self,
        answers_path: str = config.evaluation_paths.get(
            "answers_path", "./documents/generated_answers.json"
        ),
        evaluation_dataset_path: str = config.evaluation_paths.get(
            "evaluation_dataset_path", "./documents/ragas_evaluation_dataset"
        ),
        evaluation_model_name: str = config.evaluation_model.get(
            "name", "gemini-2.5-flash"
        ),
        embedding_model: str = config.evaluation_model.get(
            "embedding_model", "gemini-embedding-001"
        ),
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run complete evaluation pipeline for multimodal RAG with tables and images.

        Args:
            answers_path (str): Path to save generated answers
            evaluation_dataset_path (str): Path to save RAGAS evaluation dataset
            evaluation_model_name (str): LLM model name for evaluation
            embedding_model (str): Embedding model name for evaluation

        Returns:
            tuple: Tuple of (results DataFrame, RAGAS scores DataFrame)
        """
        logger.info(
            "Starting full multimodal RAG evaluation pipeline (with tables and images)..."
        )

        # Load dataset
        df = self.load_evaluation_dataset()

        # Generate answers using multimodal RAG with tables and images
        answers_df = self.generate_answers_multimodal_with_images(df)

        # Save generated answers
        self.save_answers(answers_df, answers_path)

        # Prepare for RAGAS
        dataset = self.prepare_ragas_evaluation_dataset(answers_df)
        self.ragas_evaluation_dataset = dataset

        # Save RAGAS dataset
        self.save_ragas_evaluation_dataset(dataset, path=evaluation_dataset_path)

        # Evaluate with RAGAS
        ragas_results_df = self.evaluate_with_ragas(
            dataset,
            evaluation_model_name=evaluation_model_name,
            embedding_model=embedding_model,
            temperature=self.temperature,
            metrics=None,
        )

        logger.info(
            "Full multimodal evaluation pipeline (with tables and images) completed"
        )

        return answers_df, ragas_results_df

    def run_full_evaluation_multimodal_redis(
        self,
        answers_path: str = config.evaluation_paths.get(
            "answers_path", "./documents/generated_answers.json"
        ),
        evaluation_dataset_path: str = config.evaluation_paths.get(
            "evaluation_dataset_path", "./documents/ragas_evaluation_dataset"
        ),
        evaluation_model_name: str = config.evaluation_model.get(
            "name", "gemini-2.5-flash"
        ),
        embedding_model: str = config.evaluation_model.get(
            "embedding_model", "gemini-embedding-001"
        ),
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run complete evaluation pipeline for multimodal Redis RAG.

        Args:
            answers_path (str): Path to save generated answers
            evaluation_dataset_path (str): Path to save RAGAS evaluation dataset
            evaluation_model_name (str): LLM model name for evaluation
            embedding_model (str): Embedding model name for evaluation

        Returns:
            tuple: Tuple of (results DataFrame, RAGAS scores DataFrame)
        """
        logger.info("Starting full Redis multimodal RAG evaluation pipeline...")

        # Load dataset
        df = self.load_evaluation_dataset()

        # Generate answers using Redis multimodal retriever
        answers_df = self.generate_answers_multimodal_redis(df)

        # Save generated answers
        self.save_answers(answers_df, answers_path)

        # Prepare for RAGAS
        dataset = self.prepare_ragas_evaluation_dataset(answers_df)
        self.ragas_evaluation_dataset = dataset

        # Save RAGAS dataset
        self.save_ragas_evaluation_dataset(dataset, path=evaluation_dataset_path)

        # Evaluate with RAGAS
        ragas_results_df = self.evaluate_with_ragas(
            dataset,
            evaluation_model_name=evaluation_model_name,
            embedding_model=embedding_model,
            temperature=self.temperature,
            metrics=None,
        )

        logger.info("Full Redis multimodal evaluation pipeline completed")

        return answers_df, ragas_results_df

    def save_results(
        self,
        ragas_results_df: pd.DataFrame,
        output_path: str = config.evaluation_paths.get(
            "results_path", "./documents/evaluation_results.jsonl"
        ),
    ) -> None:
        """
        Save evaluation results to JSONL file.

        Args:
            ragas_results_df (pd.DataFrame): RAGAS evaluation scores
            output_path (str): Path to save detailed results JSONL
        """
        try:
            ragas_results_df.to_json(output_path, orient="records", lines=True)
            logger.info(f"Evaluation results saved to {output_path}")

        except Exception as e:
            logger.error(f"Error saving results: {str(e)}")
            raise
