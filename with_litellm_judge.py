"""LangchainLLMWrapper(ChatLiteLLM(...)) で judge をプロバイダー横断で切り替えるサンプル。

同じ評価データを 2 つの judge（OpenAI gpt-5-mini と Anthropic claude-sonnet-4-6）で
スコアリングし、judge ごとのスコアの揺らぎを観測する。
"""

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import litellm
from langchain_litellm import ChatLiteLLM
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness

# Anthropic judge を使う際の安定化と、gpt-5 系の未対応パラメータ自動落としの保険
litellm.modify_params = True
litellm.drop_params = True

# 3 件のサンプル: 良い回答 / ハルシネーション / 一部正解
samples = [
    SingleTurnSample(
        user_input="有給休暇は何日付与されますか？",
        response="入社6ヶ月後に10日付与されます。",
        retrieved_contexts=["有給休暇は入社6ヶ月後に10日付与されます。"],
    ),
    SingleTurnSample(
        user_input="リモートワークは週何日まで可能ですか？",
        response="週5日まで可能で、特に申請は不要です。",
        retrieved_contexts=["リモートワークは週3日まで可能です。"],
    ),
    SingleTurnSample(
        user_input="経費精算の支払いタイミングは？",
        response="月末締め、翌月15日払いです。月末締めなのでスケジュール調整が大事です。",
        retrieved_contexts=["経費精算は月末締め、翌月15日払いです。"],
    ),
]

JUDGES = [
    ("openai/gpt-5-mini", ChatLiteLLM(model="openai/gpt-5-mini")),
    ("anthropic/claude-sonnet-4-6", ChatLiteLLM(model="anthropic/claude-sonnet-4-6")),
]

# 列ヘッダ: |   user_input(短縮)   | judge1 | judge2 |
header = f"{'user_input':30s} | " + " | ".join(f"{name:30s}" for name, _ in JUDGES)
print("=== Faithfulness を judge ごとに比較 ===")
print(header)
print("-" * len(header))

for sample in samples:
    row = [f"{sample.user_input[:28]:30s}"]
    for _, llm in JUDGES:
        evaluator_llm = LangchainLLMWrapper(llm)
        metric = Faithfulness(llm=evaluator_llm)
        score = metric.single_turn_score(sample)
        row.append(f"{score:.3f}".rjust(30))
    print(" | ".join(row))
