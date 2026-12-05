"""Ragas 主要メトリクスを 1 サンプルで動かす最小例。

Faithfulness / AnswerRelevancy / LLMContextRecall / LLMContextPrecisionWithReference
の 4 メトリクスを順番にスコアリングする。
"""

import warnings

# ragas 0.4 では `ragas.metrics` からの import が DeprecationWarning を出すため抑制
warnings.filterwarnings("ignore", category=DeprecationWarning)

import litellm
from langchain_litellm import ChatLiteLLM
from langchain_openai import OpenAIEmbeddings
from ragas.dataset_schema import SingleTurnSample

# gpt-5 系は temperature=0.01 などの一部パラメータを未対応のため、未対応パラメータを自動で落とす
litellm.drop_params = True
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)

# Ragas の judge モデルとして ChatLiteLLM を LangchainLLMWrapper でラップする
evaluator_llm = LangchainLLMWrapper(
    ChatLiteLLM(model="openai/gpt-5-mini"),
)

# AnswerRelevancy には embeddings が必要
evaluator_embeddings = LangchainEmbeddingsWrapper(
    OpenAIEmbeddings(model="text-embedding-3-small"),
)

# 評価対象のサンプル
sample = SingleTurnSample(
    user_input="リモートワークのルールを教えてください",
    response="リモートワークは週3日まで可能です。事前申請は不要ですが、勤怠システムへの記録が必要です。",
    retrieved_contexts=[
        "リモートワークは週3日まで可能です。事前申請は不要ですが、勤怠システムへの記録が必要です。",
    ],
    reference="リモートワークは週3日まで可能で、勤怠システムへの記録が必要。",
)

metrics = [
    Faithfulness(llm=evaluator_llm),
    AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
    LLMContextRecall(llm=evaluator_llm),
    LLMContextPrecisionWithReference(llm=evaluator_llm),
]

print("=== Ragas 主要メトリクス ===")
for metric in metrics:
    score = metric.single_turn_score(sample)
    print(f"  {metric.__class__.__name__:>40s}: {score:.3f}")
