"""Release admission, product-specific exports and verification receipts."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from medha_local_llm.prepare_1b import prepare

from .pool import atomic, jsonlines
from .pool_checks import check, inspect_text, replay, verify_binding
from .pool_exclusion import decisions, protected
from .pool_products import body_hash, enforce_mixture, validate
from .pool_sources import CATALOG, LICENSE, canonical, catalog, digest


def source_item(src: dict) -> dict:
    return dict(
        src,
        record_id="book:" + src["sha256"],
        source=src["book"],
        family=src["book"],
        product="pretraining",
        synthetic=False,
        language="en",
    )


def product_row(item: dict, pipeline: str) -> dict:
    native = item["product"]
    synthetic = item["synthetic"]
    p = dict(
        source_dataset=item["source"],
        source_record_id=item["record_id"],
        source_split="original",
        source_revision=item["template_sha256"] if synthetic else item["sha256"],
        underlying_license="original synthetic candidate; review pending" if synthetic else "CC BY 4.0",
        pipeline_version=pipeline,
        usage_status="hold" if synthetic else "approved_with_attribution",
        duplicate_cluster_id=item["family"],
        transformation_version="paragraph-whitespace-v1" if not synthetic else item["generator"],
    )
    p["hash_format"] = "typed-body-v1" if synthetic else "text-sha256"
    p["declared_license"] = p["underlying_license"]
    meta = dict(dataset_split=item["split"], synthetic=synthetic)
    row = dict(schema_version="1.0.0", record_id=item["record_id"], source_metadata=meta, provenance=p)
    if not synthetic:
        p.update(
            attribution_text=f"{item['credit']}. {item['url']}. {LICENSE} Selected paragraph, whitespace normalized.",
            source_url=item["url"],
            acquired_at=item["acquired_at"],
            source_config=item["book"],
            source_metadata=dict(
                rights_evidence=item["url"],
                review_method="catalogue approval and pinned publisher selection",
                catalog_sha256=digest(CATALOG.read_bytes()),
                decision=catalog()[item["book"]]["rights_status"],
            ),
        )
        row.update(
            text=item["text"],
            content_type="text",
            domain_tags=[item["domain"]],
            language="en",
            dataset_split=item["split"],
        )
    else:
        meta.update(
            generator=item["generator"],
            parameters=item["parameters"],
            seed=item["seed"],
            template_sha256=item["template_sha256"],
            candidate_sha256=digest(canonical(item)),
        )
        user = dict(role="user", content=item["prompt"])
        if native == "sft":
            row.update(
                messages=[user, dict(role="assistant", content=item["answer"])],
                synthetic=True,
                domain_tags=[item["domain"]],
                task_type="debugging" if item["family"] in {"boundary-debug", "numeric-sort-debug"} else "instruction",
                quality_checks=dict(
                    human_reviewed=False, safety_reviewed=False, factuality_pass=None, training_eligible=False
                ),
            )
            if item["trace"]:
                meta["trajectory"] = dict(
                    version="1.0",
                    events=item["trace"],
                    origin=item["trace_origin"],
                    artifact_refs=[],
                    final_answer=item["answer"],
                    verification=check(item)["status"],
                )
        elif native == "preference":
            row.update(
                prompt_messages=[user],
                chosen=item["answer"],
                rejected=item["rejected"],
                preference_reason=item["criteria"],
                source_split=item["split"],
            )
        elif native == "evaluation":
            row["task_id"] = row.pop("record_id")
            row.update(
                category="engineering",
                prompt_messages=[user],
                reference_answer=item["answer"],
                split="test",
                rubric=[
                    dict(
                        criterion="value_and_unit",
                        description="Exact value in joules under stated assumptions.",
                        weight=1,
                    )
                ],
            )
    p["content_sha256"] = body_hash(row)
    validate(row, native)
    return row


def files(root: Path) -> dict:
    hashed = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError("symlink in release")
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel not in {"release.json", "release.sha256"}:
            hashed[rel] = digest(p.read_bytes())
    return hashed


def verify_release(root: Path) -> dict:
    data = (root / "release.json").read_bytes()
    manifest = json.loads(data)
    if digest(data) != (root / "release.sha256").read_text().strip() or manifest["files"] != files(root):
        raise ValueError("release integrity failure")
    for input_path in root.glob("*/*/*/inputs.jsonl"):
        inputs = input_path.read_text().splitlines()
        checks = input_path.with_name("verification.jsonl").read_text().splitlines()
        for data, receipt in zip(inputs, checks, strict=True):
            verify_binding(json.loads(data), json.loads(receipt), manifest["verification_images"])
    return manifest


def finish(root, config, mode, pipeline, sources, candidates, deadline, receipt_dir=None):
    items = [source_item(x) for x in sources] + candidates
    bank, scope = protected()
    blocked = decisions(items, bank)
    groups = defaultdict(list)
    ledger = []
    approved = []
    for item in items:
        if time.monotonic() > deadline:
            raise TimeoutError("processing deadline")
        key = item["record_id"]
        product = item["product"]
        split = item["split"]
        reason = inspect_text(item) or blocked.get(key)
        evidence = (
            check(item)
            if item["synthetic"]
            else dict(
                status="pass",
                method="publisher_selection_digest_and_page_license",
                candidate_sha256=digest(canonical(item)),
            )
        )
        if config.get("verify_code") and not reason and evidence["status"] == "not_run":
            receipt = receipt_dir / (evidence["candidate_sha256"] + ".json") if receipt_dir else None
            if receipt and receipt.exists():
                evidence = json.loads(receipt.read_bytes())
            else:
                evidence = replay(
                    item, config["verification_images"], max(1, min(10, int((deadline - time.monotonic()) / 3)))
                )
                if receipt and evidence["status"] == "pass":
                    atomic(receipt, canonical(evidence))
            verify_binding(item, evidence, config["verification_images"])
        outcome = "rejected" if reason or evidence["status"] == "fail" else "quarantined"
        reason = reason or ("verification_failed" if evidence["status"] == "fail" else None)
        if not reason and evidence["status"] == "inconclusive":
            reason = "inconclusive_verification"
        if not reason:
            if product == "evaluation":
                outcome = "sealed"
            elif product == "pretraining" and split in {"train", "validation"}:
                outcome = "accepted"
            else:
                reason = (
                    "execution_and_review_required"
                    if evidence["status"] == "not_run"
                    else "human_factuality_and_safety_reviews_required"
                )
        report = dict(
            record_id=key,
            source=item["source"],
            domain=item["domain"],
            language=item["language"],
            product=product,
            split=split,
            family=item["family"],
            synthetic=item["synthetic"],
            deterministic=evidence["status"],
            privacy_check="fail"
            if reason in {"credential", "personal_contact", "corrupt_text", "empty_or_minified"}
            else "pass",
            model_review="not_run",
            human_review="not_run",
            quality_score=None,
            factuality_review="not_run",
            lint_check="not_run",
            type_check="not_run",
            safety_review="not_run",
            source_eligibility="pending" if item["synthetic"] else "catalogue_approved",
            decision=outcome,
            reason=reason,
        )
        ledger.append(report)
        area = "sealed" if split == "test" or product == "evaluation" else "candidates"
        # A privacy rejection stores identifiers only. Held-out references live exclusively under sealed/.
        if reason in {"credential", "personal_contact", "corrupt_text", "empty_or_minified"}:
            continue
        groups[f"{area}/{product}/{split}/inputs"].append(item)
        groups[f"{area}/{product}/{split}/verification"].append(evidence)
        record = product_row(item, pipeline)
        groups[f"{area}/{product}/{split}/normalized"].append(record)
        if outcome == "sealed":
            groups["sealed/eligible/evaluation"].append(record)
        if outcome == "accepted":
            approved.append(record)
            groups[f"exports/{product}/{split}"].append(record)
    enforce_mixture(approved, config["synthetic_max_fraction"])
    for path, rows in groups.items():
        jsonlines(root / (path + ".jsonl"), rows)
    jsonlines(
        root / "lineage.jsonl",
        [
            dict(
                source=r["source"],
                source_family=r["family"],
                record_id=r["record_id"],
                decision=r["decision"],
                product=r["product"],
                split=r["split"],
            )
            for r in ledger
        ],
    )
    jsonlines(root / "decisions.jsonl", ledger)
    jsonlines(root / "quarantine/index.jsonl", [r for r in ledger if r["decision"] == "quarantined"])
    jsonlines(root / "rejections.jsonl", [r for r in ledger if r["decision"] == "rejected"])
    tokens = {}
    if any(r["dataset_split"] == "train" for r in approved) and any(
        r["dataset_split"] == "validation" for r in approved
    ):
        inputs = sorted((root / "exports/pretraining").glob("*.jsonl"))
        tokens = prepare(inputs, root / "native", 280, 64000)["splits"]
    tally = lambda field: dict(Counter(r[field] for r in ledger))
    stats = {
        field: tally(field)
        for field in ("decision", "source", "domain", "language", "split", "product", "deterministic", "reason")
    }
    stats["reason"] = {k: v for k, v in stats["reason"].items() if k}
    ratios = {}
    for r in ledger:
        label = f"{r['product']}/{r['domain']}"
        entry = ratios.setdefault(label, [0, 0])
        entry[0] += int(r["synthetic"])
        entry[1] += 1
    counts = dict(
        original_candidates=len(candidates),
        real_source_records=len(sources),
        fixture_records=0,
        accepted_engineering_examples=0,
        exported=len(approved),
        families=len({r["family"] for r in candidates}),
    )
    card = f"# Medha Data Pool v1\n\n{mode} pilot. {len(candidates)} synthetic development candidates and {len(sources)} publisher passages. {len(approved)} pretraining records exported. Human review pending for supervised and preference candidates. This release measures data preparation only. See decisions.jsonl for individual gates.\n"
    card += "\nFor educational pretraining and offline pipeline development. Publisher credits and passage digests accompany each export. Template variations are related. Coverage is limited to the local capability bank and sealed pilot. Deterministic checks and simulated tool events do not substitute for human review or physical validation. See the factory runbook for reproduction and review requirements.\n"
    atomic(root / "DATASET_CARD.md", card.encode())
    source_credits = [
        {k: row[k] for k in ("book", "url", "credit", "sha256", "acquired_at", "split", "bytes")} for row in sources
    ]
    data_files = files(root)
    coverage = Counter()
    for path, records in groups.items():
        if path.endswith("/verification"):
            for receipt in records:
                if receipt.get("method") == "isolated_base_build_fix" and receipt["status"] == "pass":
                    coverage[receipt["runs"]["fix"]["image"]] += 1
    per_stage = {}
    for r in ledger:
        label = "/".join([r["decision"], r["product"], r["domain"]])
        pair = per_stage.setdefault(label, [0, 0])
        pair[0] += int(r["synthetic"])
        pair[1] += 1
    manifest = dict(
        version="1.0.0",
        mode=mode,
        pipeline_sha256=pipeline,
        config_sha256=digest(canonical(config)),
        counts=counts,
        breakdown=stats,
        synthetic_by_product_domain=ratios,
        protected=scope,
        native_tokens=tokens,
        generation_cost_usd=0,
        verification_images=config["verification_images"],
        verified_debug_cases_by_image=dict(coverage),
        projections=dict(verified_frameworks=0, human_reviewed=0, model_reviewed=0, safety_reviewed=0),
        synthetic_by_decision_product_domain=per_stage,
        source_credits=source_credits,
        release_data_bytes=sum((root / p).stat().st_size for p in data_files),
        license_url=LICENSE,
        reproduce=f"python -m backend.medha_data_factory pool --mode {mode}"
        + (" --verify-code" if config.get("verify_code") else ""),
        files=data_files,
    )
    atomic(root / "release.json", canonical(manifest))
    atomic(root / "release.sha256", digest(canonical(manifest)).encode())
