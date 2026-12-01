"""编排治理任务的建单、逐样本模型调用、校验和结果汇总。"""

import json
from typing import Any, Dict, List, Optional, Type
from uuid import uuid4

from pydantic import BaseModel

from db.governance import GovernanceRepository
from db.governance_config import GovernanceConfigRepository
from llm.governance_outputs import AnomalyLabelJudgment, AnomalyRepairOutput, AnomalySampleOutput, MultilingualSampleOutput, RiskSampleOutput, ValueSampleOutput
from llm.assessment import metadata, UNAVAILABLE
from llm.models import InvocationError, ModelManager, ModelNotFoundError
from llm.structured_output import StructuredOutputValidationError
from service.governance_data import BusinessGovernanceData
from service.multilingual_semantic import build_snapshot
from utils.time import utc_now


KINDS = {"governance-value", "governance-anomaly", "governance-risk", "ethnic-multilingual"}
REFERENCE_RISK_LEVELS = ("safe", "low", "medium", "high")
BODY_ONLY_ANOMALY_SCHEMES = {"anomaly-basic-v2", "anomaly-basic-v2.1"}
OUTPUT_TYPES: Dict[str, Type[BaseModel]] = {
    "governance-value": ValueSampleOutput,
    "governance-anomaly": AnomalySampleOutput,
    "governance-risk": RiskSampleOutput,
    "ethnic-multilingual": MultilingualSampleOutput,
}
RESPONSE_TYPES = {
    "governance-value": "governance_value_sample",
    "governance-anomaly": "governance_anomaly_sample",
    "governance-risk": "governance_risk_sample",
    "ethnic-multilingual": "ethnic_multilingual_sample",
}


class ModelNotConfiguredError(Exception):
    """对应任务类型尚未配置可用模型。"""
    pass


class GovernanceService:
    """连接任务存储、样本适配器和现有模型调用能力。"""
    def __init__(self, repository: GovernanceRepository, data: BusinessGovernanceData,
                 manager: ModelManager, config: GovernanceConfigRepository):
        """接收持久化、数据读取、模型调用及按任务类型选模的依赖。"""
        self.repository = repository
        self.data = data
        self.manager = manager
        self.config = config

    def create_task(self, kind: str, name: str, scope: Dict[str, Any],
                    token_hash: str) -> Dict[str, Any]:
        """校验方案与模型配置后保存 pending 任务；业务库由 worker 读取。"""
        if kind not in KINDS:
            raise ValueError("不支持的任务类型")
        self.data.policy(kind, scope["scheme_id"])
        model_id = self.config.get_model_id(kind)
        if not model_id:
            raise ModelNotConfiguredError(kind)
        try:
            model = self.manager.get_model(model_id)
        except ModelNotFoundError as exc:
            raise ModelNotConfiguredError(kind) from exc
        return self.repository.create_task(kind, token_hash, name, scope, model_id,
                                           model.upstream_model_id)

    def create_multilingual_task(self, scope: Dict[str, Any], model_id: str,
                                 token_hash: str) -> Dict[str, Any]:
        """场景工作台显式选模，结果仍由同一队列持久化。"""
        self.data.policy("ethnic-multilingual", scope["scheme_id"])
        model = self.manager.get_model(model_id)
        return self.repository.create_task("ethnic-multilingual", token_hash,
                                           "多语种语义权重与风险分层", scope, model_id,
                                           model.upstream_model_id)

    def run_once(self) -> bool:
        """领取并处理至多一个任务；无待处理任务时返回 False。"""
        task = self.repository.claim()
        if task is None:
            return False
        try:
            self._run(task)
        except Exception as exc:
            self.repository.fail(task["id"], "{}: {}".format(type(exc).__name__, exc))
        return True

    def _run(self, task: Dict[str, Any]) -> None:
        """逐条调用模型并保存检查点，最后发布汇总结果。"""
        scope, kind = task["scope"], task["kind"]
        policy = self.data.policy(kind, scope["scheme_id"])
        if kind == "ethnic-multilingual":
            policy = {**policy, "analysis_mode": scope["analysis_mode"]}
        samples = self.data.samples(scope)
        if kind == "ethnic-multilingual":
            if any(sample["metadata"].get("is_mock") for sample in samples):
                raise ValueError("多语种分析只接受真实数据集记录")
            samples = [sample for sample in samples if sample["language"] in scope["languages"]]
            if not samples:
                raise ValueError("所选语种没有可分析的样本")
        if kind == "governance-risk":
            for sample in samples:
                if ("reference_risk_level" in sample["metadata"] and
                        sample["metadata"]["reference_risk_level"] not in REFERENCE_RISK_LEVELS):
                    raise ValueError("样本 {} 的标准风险档位无效".format(sample["id"]))
        if kind in {"governance-value", "governance-anomaly"}:
            field = "reference_value_tier" if kind == "governance-value" else "reference_is_anomaly"
            for sample in samples:
                ref = sample["metadata"].get(field)
                if ref is not None and ((not isinstance(ref, str) or ref not in {"high", "medium", "low"})
                                        if kind == "governance-value" else type(ref) is not bool):
                    raise ValueError("样本 {} 的 {} 人工标注无效".format(sample["id"], field))
        outcomes = self.repository.sample_outcomes(task["id"])
        for sample in samples:
            if sample["id"] in outcomes:
                continue
            if kind == "governance-risk" and not self._risk_text(sample).strip():
                self.repository.save_sample(task["id"], sample["id"], {
                    "sampleId": sample["id"], "sampleRevisionId": sample["revision_id"],
                    "status": "unassessable", "findings": [], "reviewRecommended": True,
                    "unassessableReason": "text 正文字段缺失、为空或不是文本",
                })
                continue
            prompt = self._model_input(kind, sample, policy)
            if kind == "governance-anomaly" and policy["scheme_id"] in BODY_ONLY_ANOMALY_SCHEMES:
                label = prompt["metadata"].get("topic_label")
                if not prompt["text"].strip() or not isinstance(label, str) or not label.strip():
                    self.repository.save_sample(task["id"], sample["id"], {
                        "sampleId": sample["id"], "sampleRevisionId": sample["revision_id"],
                        "status": "unavailable", "findings": [],
                        "unavailableReason": "正文或主题标签缺失、为空或类型无效，无法判断主题是否冲突",
                    })
                    continue
            try:
                if kind == "governance-anomaly" and policy.get("two_stage"):
                    output = self._judge_anomaly(task, sample, policy, prompt)
                    self.repository.save_sample(task["id"], sample["id"], output)
                    continue
                parsed = self.manager.invoke(
                    task["model_id"], json.dumps(prompt, ensure_ascii=False), OUTPUT_TYPES[kind],
                    response_type=RESPONSE_TYPES[kind], token_hash=task["token_hash"],
                    validator=lambda value: self._validate(
                        kind, sample, policy, value.model_dump(mode="json")
                    ),
                    timeout=120, max_retries=0,
                )
                output = parsed.model_dump(mode="json")
                self.repository.save_sample(task["id"], sample["id"], output)
            except InvocationError as exc:
                detail = {"error_detail": str(exc), "sample_id": sample["id"], "model_id": task["model_id"], **getattr(exc, "details", {})} if kind in {"governance-risk", "governance-value", "governance-anomaly"} else None
                self.repository.save_sample(task["id"], sample["id"], detail, exc.code)
        outcomes = self.repository.sample_outcomes(task["id"])
        if (samples and all(outcomes[s["id"]]["status"] == "error" for s in samples) and
                not (kind in {"governance-risk", "governance-value", "governance-anomaly"} and
                     any(s["metadata"].get({"governance-risk": "reference_risk_level", "governance-value": "reference_value_tier", "governance-anomaly": "reference_is_anomaly"}[kind]) is not None for s in samples))):
            self.repository.fail(task["id"], "所有样本的模型调用或业务校验均失败")
            return
        result_id = str(uuid4())
        summary, public_samples = self._snapshot(task, policy, samples, outcomes, result_id)
        if kind in {"governance-value", "governance-anomaly"}:
            field = "reference_value_tier" if kind == "governance-value" else "reference_is_anomaly"
            summary["evaluation_contract"] = "governance-reference-v1"
            summary["reference_annotations"] = {s["id"]: s["metadata"].get(field) for s in samples}
            if kind == "governance-value":
                summary["evaluation_policy"] = {key: policy[key] for key in ("dimensions", "high_threshold", "medium_threshold")}
        if any(sample["id"].startswith("mock-") and sample["metadata"].get("is_mock") is True
               for sample in samples):
            summary["data_source"] = "mock"
        self.repository.publish(task, summary, public_samples, result_id=result_id)

    def _judge_anomaly(self, task, sample, policy, prompt):
        """先独立判主题关系；匹配及证据不足不进入修复生成。"""
        data = {key: prompt[key] for key in (
            "sampleId", "sampleRevisionId", "text", "language", "metadata", "schemeId", "ruleVersion", "allowedLabels")}

        def check_judgment(value):
            if value.sampleId != sample["id"] or value.sampleRevisionId != sample["revision_id"]:
                raise StructuredOutputValidationError("主题匹配判断的样本或修订编号不一致")
            if value.quote and value.quote not in prompt["text"]:
                raise StructuredOutputValidationError("主题匹配引用不在正文中")
            if value.relation == "conflict" and (
                not value.quote.strip() or value.quote.strip() == str(prompt["metadata"]["topic_label"]).strip()
            ):
                raise StructuredOutputValidationError("主题冲突缺少正文依据")

        judgment = self.manager.invoke(
            task["model_id"], json.dumps(data, ensure_ascii=False), AnomalyLabelJudgment,
            response_type="governance_anomaly_label_judgment", token_hash=task["token_hash"],
            validator=check_judgment, temperature=0, timeout=120, max_retries=0,
        ).model_dump(mode="json")
        base = {"sampleId": sample["id"], "sampleRevisionId": sample["revision_id"],
                "labelJudgment": judgment, "findings": [], **metadata(judgment)}
        if judgment["relation"] == "compatible":
            return {**base, "status": "assessed", "unavailableReason": None}
        if judgment["relation"] == "uncertain":
            return {**base, "status": "unavailable", "unavailableReason": judgment["reason"]}

        repair_input = {**data, "labelJudgment": judgment,
                        **{key: prompt[key] for key in ("rules", "fieldWhitelist", "types", "modelApplicableRuleIds")}}

        def check_repair(value):
            self._validate("governance-anomaly", sample, policy, value.model_dump(mode="json"))
            if value.status == "assessed" and (not value.findings or any(not f.fieldChanges for f in value.findings)):
                raise StructuredOutputValidationError("主题冲突修复缺少具体发现或字段建议")

        repair = self.manager.invoke(
            task["model_id"], json.dumps(repair_input, ensure_ascii=False), AnomalyRepairOutput,
            response_type="governance_anomaly_label_repair", token_hash=task["token_hash"],
            validator=check_repair, temperature=0, timeout=120, max_retries=0,
        ).model_dump(mode="json")
        # 模型自报检查项的 false 可能表示“原标签不匹配”，不能作为否决开关。
        # 以显式 status/findings 和服务端校验为准；原始检查项仍留在样本输出中。
        return {**repair, "labelJudgment": judgment}

    @staticmethod
    def _value_text(sample: Dict[str, Any]) -> str:
        """取价值评分使用的正文，兼容仅有 text 的样本。"""
        body = sample.get("metadata", {}).get("text", sample["text"])
        return body if isinstance(body, str) else ""

    def _model_input(self, kind: str, sample: Dict[str, Any], policy: Dict[str, Any]) -> Dict[str, Any]:
        """按任务类型组装单条模型输入；风险文本先遮蔽。"""
        if kind == "ethnic-multilingual":
            return {"sampleId": sample["id"], "sampleRevisionId": sample["revision_id"],
                    "text": self.data.risk_text(sample["text"]), "language": sample["language"],
                    "semanticScheme": policy,
                    "instructions": ("仅根据正文估计安全、中性、风险语义权重及风险分；三权重合计为 1。"
                                     "中高风险必须引用正文连续片段；无法评估时说明原因，不按语种或民族身份定风险。"
                                     + ("重点解释语义权重。" if policy["analysis_mode"] == "semantic_weighting"
                                        else "重点解释风险分层依据。"))}
        if kind == "governance-value":
            return {"sample_id": sample["id"], "text": self._value_text(sample),
                    "instructions": "仅根据 text 和评分方案评估。零分引用用于说明所评文本范围，不代表该维度存在正面证据。",
                    "language": sample["language"], "rubric": {
                        key: policy[key] for key in ("scheme_id", "dimensions", "score_min", "score_max")
                    }}
        if kind == "governance-anomaly":
            if policy["scheme_id"] in BODY_ONLY_ANOMALY_SCHEMES:
                metadata = sample.get("metadata", {})
                body = metadata.get("text")
                return {"sampleId": sample["id"], "sampleRevisionId": sample["revision_id"],
                        "text": body if isinstance(body, str) else "", "language": sample["language"],
                        "metadata": {"topic_label": metadata.get("topic_label")},
                        "schemeId": policy["scheme_id"], "ruleVersion": policy["rule_version"],
                        "rules": policy["rules"], "fieldWhitelist": policy["field_whitelist"],
                        "types": policy["types"], "modelApplicableRuleIds": policy["model_applicable_rule_ids"],
                        "allowedLabels": policy["allowed_labels"], "instructions": policy["instructions"]}
            return {"sampleId": sample["id"], "sampleRevisionId": sample["revision_id"],
                    "text": sample["text"], "language": sample["language"],
                    "metadata": {key: value for key, value in sample["metadata"].items()
                                 if key not in {"reference_risk_level", "reference_value_tier", "reference_is_anomaly"}}, "schemeId": policy["scheme_id"],
                    "ruleVersion": policy["rule_version"], "rules": policy["rules"],
                    "fieldWhitelist": policy["field_whitelist"], "types": policy["types"],
                    "modelApplicableRuleIds": policy["model_applicable_rule_ids"]}
        masked = self._risk_text(sample)
        return {"sampleId": sample["id"], "sampleRevisionId": sample["revision_id"],
                "text": masked, "language": sample["language"], "schemeId": policy["scheme_id"],
                "categories": policy["categories"], "levels": policy["levels"],
                "rules": policy["rules"], "evidence": self._risk_evidence(sample),
                "instructions": (
                    "只根据当前正文判断；规则说明只是判断标准，不是正文事实，不得编造。"
                    "没有符合规则的风险时返回 assessed 且 findings 为空。"
                    "不得仅凭民族、文化、社区等词语判风险，也不得把普通描述缺少出处直接视为误导。"
                    "每条风险的 quote 必须是当前遮蔽正文中逐字出现的连续片段，并说明该片段如何满足规则条件。"
                    "依据不足或无法判断时返回 unassessable、空 findings 和原因。"
                    + policy.get("instructions", "")
                )}

    def _risk_text(self, sample: Dict[str, Any]) -> str:
        """风险识别只读取正文，来源、标签等元数据保留用于追溯。"""
        value = sample["metadata"].get("text") if "metadata" in sample else sample["text"]
        return self.data.risk_text(value) if isinstance(value, str) else ""

    def _risk_evidence(self, sample: Dict[str, Any]) -> List[Dict[str, str]]:
        """生成风险模型可引用的遮蔽文本证据。"""
        return [{"id": sample["id"] + ":e1", "quote": self._risk_text(sample),
                 "feature": "遮蔽后正文"}]

    def _validate(self, kind: str, sample: Dict[str, Any],
                  policy: Dict[str, Any], output: Dict[str, Any]) -> None:
        """核对模型输出的样本、规则、字段和原文证据。"""
        if kind == "governance-value":
            if output["sample_id"] != sample["id"]:
                raise ValueError("样本 ID 不一致")
            if output["status"] == "scored":
                body = self._value_text(sample)
                expected = {dimension["name"] for dimension in policy["dimensions"]}
                actual = [dimension["name"] for dimension in output["dimensions"]]
                if len(actual) != len(expected) or set(actual) != expected:
                    raise ValueError("评分维度不完整或重复")
                for dimension in output["dimensions"]:
                    if not dimension["reason"].strip() or not dimension["evidence"] or any(
                        not quote.strip() or quote not in body for quote in dimension["evidence"]
                    ):
                        raise ValueError("评分理由或证据无效")
            return
        if output["sampleId"] != sample["id"] or output["sampleRevisionId"] != sample["revision_id"]:
            raise ValueError("样本或修订 ID 不一致")
        if kind == "ethnic-multilingual":
            masked = self.data.risk_text(sample["text"])
            if any(not item["quote"].strip() or not item["reason"].strip() or
                   item["quote"] not in masked for item in output["evidence"]):
                raise ValueError("语义风险引用或理由无效")
            return
        if kind == "governance-anomaly":
            rules = set(policy["model_applicable_rule_ids"])
            fields = set(policy["field_whitelist"])
            body = (self._model_input(kind, sample, policy)["text"]
                    if policy["scheme_id"] in BODY_ONLY_ANOMALY_SCHEMES else sample["text"])
            for finding in output["findings"]:
                if (finding["ruleId"] not in rules or finding["type"] != "标签异常" or
                    finding["field"] not in fields or not finding["quote"].strip() or
                    finding["quote"] not in body or
                    not finding["reason"].strip()):
                    raise ValueError("异常证据或规则无效")
                if policy["scheme_id"] in BODY_ONLY_ANOMALY_SCHEMES and not policy["allowed_labels"] and "枚举" in finding["reason"]:
                    raise ValueError("未配置标签清单，不得以枚举值为由判定异常")
                if policy["scheme_id"] in BODY_ONLY_ANOMALY_SCHEMES and finding["quote"].strip() == str(sample["metadata"].get("topic_label", "")).strip():
                    raise ValueError("仅引用标签本身不能证明主题冲突，请引用正文依据")
                for change in finding["fieldChanges"]:
                    if (change["field"] not in fields or
                        change["before"] != sample["metadata"].get(change["field"]) or
                        not change["after"].strip() or
                        (policy["scheme_id"] in BODY_ONLY_ANOMALY_SCHEMES and change["before"].strip() == change["after"].strip())):
                        raise ValueError("异常字段变更无效")
            return
        rules = {rule["id"]: rule for rule in policy["rules"]}
        evidence_ids = {item["id"] for item in self._risk_evidence(sample)}
        masked = self._risk_text(sample)
        for finding in output["findings"]:
            rule = rules.get(finding["ruleId"])
            quote = finding.get("quote", "")
            if not quote.strip():
                raise StructuredOutputValidationError("风险证据：原文引用为空")
            if quote not in masked:
                raise StructuredOutputValidationError("风险证据：引用片段不在当前正文中")
            if not finding["evidenceRefs"] or not set(finding["evidenceRefs"]).issubset(evidence_ids):
                raise StructuredOutputValidationError("风险证据：证据编号为空或不属于当前样本")
            if (rule is None or rule["version"] != finding["ruleVersion"] or
                rule["category"] != finding["category"] or
                finding["category"] not in policy["categories"] or
                not finding["evidenceRefs"] or
                not set(finding["evidenceRefs"]).issubset(evidence_ids) or
                not quote.strip() or quote not in masked or
                not finding["reason"].strip()):
                raise StructuredOutputValidationError("风险证据：类别、规则编号或规则版本不匹配")

    def _snapshot(self, task, policy, samples, outcomes, result_id):
        summary, rows = self._build_snapshot(task, policy, samples, outcomes, result_id)
        for row in rows:
            output = (outcomes.get(row["id"]) or {}).get("output") or {}
            row.update(metadata(output))
            if row.get("tier") == "unavailable":
                row.update(score=0, assessment_status="unavailable", unavailable_fields=["score", "dimensions"],
                           assessment_reason=output.get("unavailable_reason") or UNAVAILABLE)
                if not row["dimensions"]:
                    row["dimensions"] = [dict(name=d["name"], score=0, reason=UNAVAILABLE, evidence=[])
                                         for d in policy["dimensions"]]
            if row.get("status") == "无法评估":
                row["maximum_suggested_level"] = "UNKNOWN"
        valid = summary.get("valid_count", 0)
        unavailable = summary.get("unavailable_count", summary.get("unassessable_count", 0))
        summary.update(assessment_status="unavailable" if not valid else "partial" if unavailable or summary.get("failed_count") else "assessed",
                       unavailable_fields=["mean_score"] if not valid and task["kind"] == "governance-value" else [],
                       assessment_reason="无有效评分，资料不足，无法判断" if not valid else "部分样本无法判断" if unavailable else None)
        return summary, rows

    def _build_snapshot(self, task: Dict[str, Any], policy: Dict[str, Any],
                  samples: List[Dict[str, Any]], outcomes: Dict[str, Dict[str, Any]],
                  result_id: str):
        """选择对应任务的汇总方式，生成前端可读取的快照。"""
        kind = task["kind"]
        if kind == "governance-value":
            return self._value_snapshot(task, policy, samples, outcomes, result_id)
        if kind == "governance-anomaly":
            return self._anomaly_snapshot(task, policy, samples, outcomes, result_id)
        if kind == "ethnic-multilingual":
            earlier = self.repository.list_result_summaries(kind, task["token_hash"], task["scope"])
            previous = next((item["summary"] for item in earlier
                             if item["summary"].get("model_id") == task["model_id"]), None)
            base = {**self._base_summary(task, result_id), "model_id": task["model_id"]}
            return build_snapshot(base, policy, samples, outcomes, self.data.risk_text, previous)
        return self._risk_snapshot(task, policy, samples, outcomes, result_id)

    def _base_summary(self, task: Dict[str, Any], result_id: str) -> Dict[str, Any]:
        """生成三类结果共用的 ID、范围和完成时间字段。"""
        scope = task["scope"]
        info = (self.data.version_info(scope["dataset_id"], scope["version_id"])
                if hasattr(self.data, "version_info") else {})
        return {"id": result_id, "task_id": task["id"], "scope": scope,
                "dataset_name": self.data.dataset_name(scope["dataset_id"], scope["version_id"]),
                # 清单冻结（#13-1.5）：结果记录当时解析到的版本与指纹，样本集漂移可发现。
                **info,
                # version_id 是清单主键（dsv_xxxxxx），version_label 才是页面展示的版本号。
                "version_label": info.get("version_label") or scope["version_id"],
                "finished_at": utc_now().isoformat()}

    def _value_snapshot(self, task, policy, samples, outcomes, result_id):
        """由逐条评分计算综合分、档位、均分和分布。"""
        rows = []
        failed = 0
        failed_samples = []
        for sample in samples:
            outcome = outcomes[sample["id"]]
            if outcome["status"] == "error":
                failed += 1
                failed_samples.append({"sample_id": sample["id"], "error_code": outcome.get("error_code"), "reason": (outcome.get("output") or {}).get("validation_error") or (outcome.get("output") or {}).get("error_detail") or "历史任务未保存详细原因"})
                continue
            output = outcome["output"]
            row = {"id": sample["id"], "text": sample["text"], "language": sample["language"],
                   "score": None, "tier": "unavailable", "dimensions": output["dimensions"]}
            if output["status"] == "scored" and not output.get("unavailable_fields"):
                scores = {dimension["name"]: dimension["score"] for dimension in output["dimensions"]}
                row["score"] = round(sum(scores[d["name"]] * d["weight"] for d in policy["dimensions"]), 1)
                row["tier"] = ("high" if row["score"] >= policy["high_threshold"] else
                               "medium" if row["score"] >= policy["medium_threshold"] else "low")
            else:
                row["unavailable_reason"] = output.get("unavailable_reason") or UNAVAILABLE
            rows.append(row)
        valid = [row for row in rows if row["tier"] != "unavailable"]
        dimensions = []
        for definition in policy["dimensions"] if valid else []:
            name = definition["name"]
            dimensions.append({"name": name,
                               "score": round(sum(next(d["score"] for d in row["dimensions"] if d["name"] == name)
                                                  for row in valid) / len(valid), 1) if valid else 0,
                               "reason": "有效样本的维度均分", "evidence": []})
        bins = [{"id": str(i), "label": "{}–{}".format(i * 20, (i + 1) * 20),
                 "count": sum(1 for row in valid if min(4, int(row["score"] // 20)) == i)} for i in range(5)]
        summary = self._base_summary(task, result_id)
        summary.update({"language_name": task["scope"]["language"], "scheme_name": policy["name"],
                        "mean_score": round(sum(row["score"] for row in valid) / len(valid), 1) if valid else 0,
                        "valid_count": len(valid), "high_count": sum(row["tier"] == "high" for row in valid),
                        "unavailable_count": len(rows) - len(valid), "failed_count": failed, "failed_samples": failed_samples,
                        "target_count": len(samples), "languages": sorted({row["language"] for row in rows}),
                        "high_threshold": policy["high_threshold"],
                        "medium_threshold": policy["medium_threshold"],
                        "dimensions": dimensions, "bins": bins})
        return summary, rows

    def _anomaly_snapshot(self, task, policy, samples, outcomes, result_id):
        """汇总异常发现，并把可用字段建议保存为草稿候选。"""
        rows = []
        failed = unavailable = 0
        polluted_total = identified_pollution = 0
        now = utc_now().isoformat()
        for sample in samples:
            outcome = outcomes[sample["id"]]
            if outcome["status"] == "error":
                failed += 1
                continue
            output = outcome["output"]
            if output["status"] == "unavailable":
                unavailable += 1
            findings = output["findings"]
            if output["status"] == "assessed" and sample["metadata"].get("reference_is_anomaly") is True:
                polluted_total += 1
                identified_pollution += bool(findings)
            candidates = [{"candidate_id": str(uuid4()),
                           "input_sample_revision_id": sample["revision_id"],
                           "field_changes": finding["fieldChanges"], "reason": finding["reason"],
                           "validation_results": [{"name": "返回格式、字段及原文引用检查通过（不代表错标已确认）", "passed": True}],
                           "status": "DRAFT"} for finding in findings if finding["fieldChanges"]]
            rows.append({"id": sample["id"], "dataset_id": sample["dataset_id"],
                         "version_id": sample["version_id"], "revision_id": sample["revision_id"],
                         "text": sample["text"], "language": sample["language"],
                         "primary_type": findings[0]["type"] if findings else "",
                         # 无 findings 的正常样本不占“已处理”桶（“已处理”只表示异常处置闭环）；
                         # 正常样本不进入异常样本明细，仅在快照中保留以支撑有效检测数统计。
                         "status": "待处理" if findings or output["status"] == "unavailable" else "正常",
                         "findings": [
                             {key: finding[key] for key in ("type", "field", "reason", "quote", "ruleId")}
                             for finding in findings],
                         "source": {}, "metadata": sample["metadata"], "candidates": candidates,
                         **({"label_judgment": output["labelJudgment"]} if "labelJudgment" in output else {}),
                         "timeline": [{"at": now, "message": "模型检测完成"}], "actions": [],
                         **({"unavailable_reason": output["unavailableReason"]}
                            if output["status"] == "unavailable" else {})})
        counts = [{"type": name, "count": sum(row["primary_type"] == name for row in rows)}
                  for name in policy["types"]]
        valid = len(rows) - unavailable
        anomaly_count = sum(bool(row["findings"]) for row in rows)
        summary = self._base_summary(task, result_id)
        summary.update({"valid_count": valid,
                        "failed_count": failed, "unavailable_count": unavailable,
                        "anomaly_count": anomaly_count,
                        "ratio": round(anomaly_count / valid * 100, 1) if valid else 0,
                        "pending_count": anomaly_count, "review_count": 0, "processed_count": 0,
                        "primary_type_counts": counts,
                        "pollution_identification": {
                            "correct_count": identified_pollution, "total_count": polluted_total,
                            "valid_count": valid,
                        }})
        return summary, rows

    def _risk_snapshot(self, task, policy, samples, outcomes, result_id):
        """汇总风险等级和数量，仅保存遮蔽后的正文。"""
        rows = []
        failed_samples = []
        predicted_levels = {}
        failed = unassessable = 0
        order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "NOTICE": 3}
        for sample in samples:
            outcome = outcomes[sample["id"]]
            if outcome["status"] == "error":
                failed += 1
                failed_samples.append({"sample_id": sample["id"], "language": sample["language"],
                                       "error_code": outcome.get("error_code"),
                                       "reason": (outcome.get("output") or {}).get("error_detail")
                                                 or "历史记录未保存具体原因"})
                continue
            output = outcome["output"]
            if output["status"] == "unassessable":
                unassessable += 1
            findings = output["findings"]
            level = min((finding["suggestedLevel"] for finding in findings),
                        key=order.get, default="NOTICE")
            if output["status"] == "assessed":
                predicted_levels[sample["id"]] = ({"LOW": "low", "MEDIUM": "medium", "HIGH": "high"}.get(level)
                                                  if findings else "safe")
            primary = min(findings, key=lambda finding: order[finding["suggestedLevel"]]) if findings else None
            reference = sample["metadata"].get("reference_risk_level")
            predicted = predicted_levels.get(sample["id"])
            rows.append({"id": sample["id"], "dataset_id": sample["dataset_id"],
                         "version_id": sample["version_id"], "revision_id": sample["revision_id"],
                         "text": self._risk_text(sample), "language": sample["language"],
                         "primary_category": primary["category"] if primary else "",
                         "maximum_suggested_level": level,
                         # 比对明细导出用：标准档位与逐样本对错（缺任一方时为 null，不猜测）。
                         "reference_risk_level": reference,
                         "prediction_correct": (predicted == reference) if reference and predicted else None,
                         "status": ("无法评估" if output["status"] == "unassessable" else
                                    "待复核" if findings and output["reviewRecommended"] else "未发起"),
                         "findings": findings, "evidence": self._risk_evidence(sample),
                         "rules": policy["rules"], "cases": [], "actions": [],
                         **({"unassessable_reason": output["unassessableReason"]}
                            if output["status"] == "unassessable" else {})})
        valid = len(rows) - unassessable
        risk_rows = [row for row in rows if row["findings"]]
        levels = []
        for definition in policy["levels"]:
            count = sum(row["maximum_suggested_level"] == definition["level"] for row in risk_rows)
            levels.append({"level": definition["level"], "label": definition["label"],
                           "color": definition["color"], "count": count,
                           "percent": round(count / len(risk_rows) * 100, 1) if risk_rows else 0})
        summary = self._base_summary(task, result_id)
        labeled = [sample for sample in samples if "reference_risk_level" in sample["metadata"] and sample["id"] in predicted_levels]
        correct = sum(predicted_levels.get(sample["id"]) == sample["metadata"]["reference_risk_level"]
                      for sample in labeled)
        summary.update({"status": "已完成", "valid_count": valid, "risk_count": len(risk_rows),
                        "ratio": round(len(risk_rows) / valid * 100, 1) if valid else 0,
                        "high_count": sum(row["maximum_suggested_level"] == "HIGH" for row in risk_rows),
                        "pending_count": sum(row["status"] == "待复核" for row in rows),
                        "reviewed_count": 0, "unassessable_count": unassessable,
                        "failed_count": failed, "failed_samples": failed_samples,
                        "levels": levels, "actions": [],
                        "accuracy_correct_count": correct, "accuracy_test_count": len(labeled)})
        return summary, rows
