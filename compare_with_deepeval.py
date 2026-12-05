"""Ragas と DeepEval の Faithfulness メトリクスを同じデータで走らせて並列表示する。

両者ともに「LLM-as-judge」だが、内部プロンプト・チャンク化戦略・スコア定義が
異なるためスコアに差が出る。実プロジェクトでは両者を並べて運用すると相補的になる。
"""

import logging
import sys
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

# `Task exception was never retrieved` は asyncio ロガー経由で出るため unraisablehook では握り潰せない。
logging.getLogger("asyncio").setLevel(logging.CRITICAL)


def _suppress_loop_closed(unraisable):
    """プロセス終了時の `RuntimeError: Event loop is closed` は httpx の接続クリーンアップ由来で無害なため握り潰す。"""
    exc = unraisable.exc_value
    if isinstance(exc, RuntimeError) and "Event loop is closed" in str(exc):
        return
    sys.__unraisablehook__(unraisable)


sys.unraisablehook = _suppress_loop_closed

import litellm
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from langchain_litellm import ChatLiteLLM

litellm.drop_params = True
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness as RagasFaithfulness

# Ragas judge: ChatLiteLLM 経由
ragas_evaluator_llm = LangchainLLMWrapper(ChatLiteLLM(model="openai/gpt-5-mini"))
ragas_metric = RagasFaithfulness(llm=ragas_evaluator_llm)

# DeepEval judge: 条件を Ragas と揃えるため model を明示指定（OPENAI_API_KEY が必要）
deepeval_metric = FaithfulnessMetric(threshold=0.7, model="gpt-5-mini")

# 同じデータを Ragas SingleTurnSample / DeepEval LLMTestCase の両形式で持つ
RAW_SAMPLES = [
    {
        "input": "有給休暇は何日付与されますか？",
        "actual_output": "入社6ヶ月後に10日付与されます。",
        "context": ["有給休暇は入社6ヶ月後に10日付与されます。"],
    },
    {
        "input": "リモートワークは週何日まで可能ですか？",
        "actual_output": "週5日まで可能で、特に申請は不要です。",  # ハルシネーション
        "context": ["リモートワークは週3日まで可能です。"],
    },
    {
        "input": "経費精算の支払いタイミングは？",
        "actual_output": "月末締め、翌月15日払いです。",
        "context": ["経費精算は月末締め、翌月15日払いです。"],
    },
]

print("=== Ragas vs DeepEval (Faithfulness) ===")
print(f"{'input':35s} | {'Ragas':>8s} | {'DeepEval':>8s}")
print("-" * 60)

for raw in RAW_SAMPLES:
    # Ragas でスコアリング
    ragas_sample = SingleTurnSample(
        user_input=raw["input"],
        response=raw["actual_output"],
        retrieved_contexts=raw["context"],
    )
    ragas_score = ragas_metric.single_turn_score(ragas_sample)

    # DeepEval でスコアリング
    deepeval_test_case = LLMTestCase(
        input=raw["input"],
        actual_output=raw["actual_output"],
        retrieval_context=raw["context"],
    )
    deepeval_metric.measure(deepeval_test_case)
    deepeval_score = deepeval_metric.score

    print(f"{raw['input'][:33]:35s} | {ragas_score:8.3f} | {deepeval_score:8.3f}")
