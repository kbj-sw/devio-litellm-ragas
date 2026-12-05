"""EvaluationDataset を使って複数サンプルを ragas.evaluate() で一括評価する。

`to_pandas()` で結果を表として可視化する。
"""

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
# warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

import litellm
from langchain_litellm import ChatLiteLLM
from langchain_openai import OpenAIEmbeddings
from ragas import evaluate

litellm.drop_params = True
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)

evaluator_llm = LangchainLLMWrapper(ChatLiteLLM(model="openai/gpt-5-mini"))
evaluator_embeddings = LangchainEmbeddingsWrapper(
    OpenAIEmbeddings(model="text-embedding-3-small"),
)

# 5 件のサンプル: 3 件は良回答、2 件は劣化回答（ハルシネーション・過不足）
samples = [
    # 1: 良い回答
    SingleTurnSample(
        user_input="有給休暇は何日付与されますか？",
        response="入社6ヶ月後に10日付与されます。",
        retrieved_contexts=["有給休暇は入社6ヶ月後に10日付与されます。申請は3営業日前までに上長承認が必要です。"],
        reference="入社6ヶ月後に10日付与される。",
    ),
    # 2: 良い回答
    SingleTurnSample(
        user_input="リモートワークは週何日まで可能ですか？",
        response="週3日まで可能です。事前申請は不要ですが、勤怠システムへの記録が必要です。",
        retrieved_contexts=["リモートワークは週3日まで可能です。事前申請は不要ですが、勤怠システムへの記録が必要です。"],
        reference="週3日まで可能。記録は必要だが事前申請は不要。",
    ),
    # 3: 良い回答
    SingleTurnSample(
        user_input="経費精算の支払いタイミングは？",
        response="月末締め、翌月15日払いです。",
        retrieved_contexts=["経費精算は月末締め、翌月15日払いです。領収書の原本またはスキャンデータの提出が必要です。"],
        reference="月末締め、翌月15日払い。",
    ),
    # 4: ハルシネーション（事実と異なる: 週5日と回答）
    SingleTurnSample(
        user_input="リモートワークは週何日まで可能ですか？",
        response="週5日まで可能で、特に申請は不要です。",
        retrieved_contexts=["リモートワークは週3日まで可能です。事前申請は不要ですが、勤怠システムへの記録が必要です。"],
        reference="週3日まで可能。記録は必要だが事前申請は不要。",
    ),
    # 5: コンテキスト不足（健康診断について有給のドキュメントしか引いてこなかった）
    SingleTurnSample(
        user_input="健康診断は会社負担ですか？",
        response="会社負担です。",
        retrieved_contexts=["有給休暇は入社6ヶ月後に10日付与されます。"],
        reference="健康診断は年1回会社負担で受診できる。",
    ),
]

dataset = EvaluationDataset(samples=samples)

metrics = [
    Faithfulness(llm=evaluator_llm),
    AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
    LLMContextRecall(llm=evaluator_llm),
    LLMContextPrecisionWithReference(llm=evaluator_llm),
]

result = evaluate(dataset=dataset, metrics=metrics)

print("=== Ragas 一括評価 ===")
print(result)

# サンプル別スコアを表表示
print("\n=== サンプル別スコア（DataFrame） ===")
df = result.to_pandas()
# 表示列を絞る（user_input + 各メトリクス）
score_cols = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")]
print(df[["user_input"] + score_cols].to_string(index=True))
