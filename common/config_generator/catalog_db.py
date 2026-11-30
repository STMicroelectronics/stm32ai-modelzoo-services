# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2026 STMicroelectronics.
#  * All rights reserved.
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

"""Read YAML templates and model metadata from the local catalog snapshot."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import yaml
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULT_SQLITE_PATH_ENV = "MODELZOO_CATALOG_SQLITE_PATH"
DEFAULT_SQLITE_PATH = (
    Path(__file__).resolve().parents[1] / "catalog" / "modelzoo_catalog.sqlite"
)


class CatalogDatabaseError(RuntimeError):
    """Raised when the YAML generator catalog DB cannot be queried."""


def is_catalog_db_configured(database_url: str | None = None) -> bool:
    """Return whether the configured SQLite catalog snapshot exists."""

    del database_url
    return _sqlite_catalog_path().exists()


def _sqlite_catalog_path() -> Path:
    """Resolve the catalog snapshot path from the environment or default."""

    configured_path = os.environ.get(DEFAULT_SQLITE_PATH_ENV)
    return Path(configured_path) if configured_path else DEFAULT_SQLITE_PATH


def _sqlite_query(query: str) -> str:
    """Translate the limited PostgreSQL syntax used here into SQLite syntax."""

    return (
        query.replace("%s", "?")
        .replace("btrim(", "trim(")
        .replace(" NULLS LAST", "")
    )


def _framework_filter_clause(
    column: str,
    framework_values: list[str],
    params: list[Any],
    database_url: str | None = None,
) -> str:
    """Append framework aliases to query parameters and return a SQL clause."""

    del database_url
    if not framework_values:
        return ""
    placeholders = ", ".join("?" for _ in framework_values)
    params.extend(framework_values)
    return f"AND lower(trim({column})) IN ({placeholders})"


def _jsonb_to_data(value: Any) -> Any:
    """Decode a JSON column value while preserving non-JSON values."""

    if isinstance(value, str):
        stripped_value = value.strip()
        if not stripped_value:
            return None
        try:
            return json.loads(stripped_value)
        except json.JSONDecodeError:
            return value
    return value


@lru_cache(maxsize=1024)
def _parse_yaml_text(value: str) -> Any:
    """Parse cached YAML text and return mappings only."""

    if not value.strip():
        return None
    try:
        loaded = yaml.safe_load(value)
    except yaml.YAMLError:
        return None
    return loaded if isinstance(loaded, dict) else None


def _yaml_text_to_data(value: Any) -> Any:
    """Parse YAML text when the supplied catalog value is a string."""

    if not isinstance(value, str):
        return None
    return _parse_yaml_text(value)


def _fetch_all(
    query: str,
    params: tuple[Any, ...] = (),
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """Execute a catalog query and return all rows as dictionaries."""

    del database_url
    sqlite_path = _sqlite_catalog_path()
    if not sqlite_path.exists():
        raise CatalogDatabaseError(
            "Missing catalog database. Provide SQLite snapshot at "
            f"{sqlite_path} or set MODELZOO_CATALOG_SQLITE_PATH."
        )

    with sqlite3.connect(sqlite_path) as connection:
        connection.row_factory = sqlite3.Row
        cursor = connection.execute(_sqlite_query(query), params)
        return [dict(row) for row in cursor.fetchall()]


def _fetch_one(
    query: str,
    params: tuple[Any, ...] = (),
    database_url: str | None = None,
) -> dict[str, Any] | None:
    """Execute a catalog query and return its first row, if any."""

    rows = _fetch_all(query, params, database_url)
    return rows[0] if rows else None


def table_exists(table_name: str, database_url: str | None = None) -> bool:
    """Return whether a named table exists in the SQLite catalog."""

    row = _fetch_one(
        """
        SELECT 1 AS table_found
        FROM sqlite_master
        WHERE type = 'table'
        AND name = %s
        LIMIT 1
        """,
        (table_name,),
        database_url,
    )
    return bool(row and row.get("table_found"))


@lru_cache(maxsize=32)
def get_ui_catalog(
    use_case: str,
    database_url: str | None = None,
) -> dict[str, Any] | None:
    """Return an embedded use-case catalog used to populate UI options."""

    if not table_exists("ui_catalogs", database_url):
        return None
    row = _fetch_one(
        """
        SELECT yaml_content
        FROM ui_catalogs
        WHERE use_case = %s
        LIMIT 1
        """,
        (use_case,),
        database_url,
    )
    if not row:
        return None
    catalog_data = _jsonb_to_data(row.get("yaml_content"))
    if isinstance(catalog_data, str):
        catalog_data = _yaml_text_to_data(catalog_data)
    return catalog_data if isinstance(catalog_data, dict) else None


@lru_cache(maxsize=32)
def get_ui_catalog_checkpoint_frameworks(
    use_case: str,
    database_url: str | None = None,
) -> dict[str, str]:
    """Map checkpoint filenames to frameworks declared by UI variants."""

    catalog = get_ui_catalog(use_case, database_url)
    models = catalog.get("models") if isinstance(catalog, dict) else None
    if not isinstance(models, dict):
        return {}

    checkpoint_frameworks: dict[str, str] = {}
    for model_entry in models.values():
        variants = (
            model_entry.get("variants")
            if isinstance(model_entry, dict)
            else None
        )
        if not isinstance(variants, list):
            continue
        for variant in variants:
            if not isinstance(variant, dict):
                continue
            framework = normalize_framework(variant.get("framework"))
            checkpoints = variant.get("checkpoints")
            if not framework or not isinstance(checkpoints, dict):
                continue
            for checkpoint in checkpoints.values():
                if not isinstance(checkpoint, dict):
                    continue
                filename = str(checkpoint.get("file") or "").strip()
                if filename:
                    checkpoint_frameworks[filename] = framework
    return checkpoint_frameworks


def list_use_cases(
    database_url: str | None = None,
) -> list[dict[str, str]]:
    """List use cases that have at least one active checkpoint configuration."""

    rows = _fetch_all(
        """
        SELECT DISTINCT
            u.name,
            COALESCE(u.display_name, u.name) AS display_name
        FROM checkpoint_configs c
        JOIN use_cases u ON u.id = c.use_case_id
        WHERE c.deleted_at IS NULL
        ORDER BY display_name, name
        """,
        database_url=database_url,
    )
    return [
        {
            "name": str(row.get("name") or ""),
            "display_name": str(
                row.get("display_name") or row.get("name") or ""
            ),
        }
        for row in rows
        if row.get("name")
    ]


def list_use_case_names(database_url: str | None = None) -> list[str]:
    """Return the catalog use-case identifiers without display metadata."""

    return [item["name"] for item in list_use_cases(database_url)]


def normalize_framework(value: Any) -> str | None:
    """Map known framework aliases to canonical catalog names."""

    normalized = str(value or "").strip().lower()
    if normalized in {"pytorch", "torch", "pt"}:
        return "pytorch"
    if normalized in {"tensorflow", "tf", "keras"}:
        return "tensorflow"
    return None


def infer_framework_from_catalog_text(value: Any) -> str | None:
    """Infer a framework from framework tokens embedded in catalog text."""

    tokens = set(re.split(r"[^a-z0-9]+", str(value or "").lower()))
    if tokens.intersection({"pytorch", "torch", "pt"}):
        return "pytorch"
    if tokens.intersection({"tensorflow", "tf", "keras"}):
        return "tensorflow"
    return None


def infer_framework_from_checkpoint_row(
    row: dict[str, Any],
) -> str | None:
    """Infer a checkpoint framework from metadata, YAML, then path tokens."""

    row_framework = normalize_framework(row.get("framework"))
    if row_framework:
        return row_framework

    yaml_content = row.get("yaml_content")
    if isinstance(yaml_content, dict):
        model_config = yaml_content.get("model")
        if isinstance(model_config, dict):
            yaml_framework = normalize_framework(
                model_config.get("framework")
            )
            if yaml_framework:
                return yaml_framework

    for key in ("relative_path", "filename", "model_name"):
        inferred_framework = infer_framework_from_catalog_text(row.get(key))
        if inferred_framework:
            return inferred_framework

    if row.get("relative_path") or row.get("filename"):
        return "tensorflow"
    return None


def list_frameworks_for_use_case(
    use_case: str,
    database_url: str | None = None,
) -> list[str]:
    """List canonical frameworks available for a use case."""

    catalog = get_ui_catalog(use_case, database_url)
    filters = catalog.get("filters") if isinstance(catalog, dict) else None
    catalog_frameworks = (
        filters.get("frameworks") if isinstance(filters, dict) else None
    )
    if isinstance(catalog_frameworks, list):
        normalized_frameworks: list[str] = []
        for value in catalog_frameworks:
            framework = normalize_framework(value)
            if framework and framework not in normalized_frameworks:
                normalized_frameworks.append(framework)
        if normalized_frameworks:
            return normalized_frameworks

    rows = _fetch_all(
        """
        SELECT DISTINCT c.framework
        FROM checkpoint_configs c
        JOIN use_cases u ON u.id = c.use_case_id
        WHERE u.name = %s
        AND c.deleted_at IS NULL
        AND c.framework IS NOT NULL
        AND btrim(c.framework) <> ''
        ORDER BY c.framework
        """,
        (use_case,),
        database_url,
    )
    frameworks: list[str] = []
    for row in rows:
        framework = normalize_framework(row.get("framework"))
        if framework and framework not in frameworks:
            frameworks.append(framework)
    return frameworks


def _framework_aliases(framework: str) -> list[str]:
    """Return all catalog spellings accepted for a framework."""

    normalized = normalize_framework(framework)
    if not normalized:
        return []

    aliases = {
        "tensorflow": ["tensorflow", "tf", "keras"],
        "pytorch": ["pytorch", "torch", "pt"],
    }
    return aliases.get(normalized, [normalized])


def list_operation_modes_for_use_case(
    use_case: str,
    framework: str | None = None,
    database_url: str | None = None,
) -> list[str]:
    """List active operation modes, optionally restricted by framework."""

    if framework and get_ui_catalog_checkpoint_frameworks(
        use_case,
        database_url,
    ):
        rows = list_checkpoint_configs(
            use_case=use_case,
            framework=framework,
            limit=10000,
            database_url=database_url,
        )
        return sorted(
            {
                str(row["operation_mode"])
                for row in rows
                if row.get("operation_mode")
            }
        )

    params: list[Any] = [use_case]
    framework_clause = ""
    if framework:
        framework_values = _framework_aliases(framework)
        framework_clause = _framework_filter_clause(
            "c.framework",
            framework_values,
            params,
            database_url,
        )

    rows = _fetch_all(
        f"""
        SELECT DISTINCT c.operation_mode
        FROM checkpoint_configs c
        JOIN use_cases u ON u.id = c.use_case_id
        WHERE u.name = %s
        {framework_clause}
        AND c.deleted_at IS NULL
        AND c.operation_mode IS NOT NULL
        ORDER BY c.operation_mode
        """,
        tuple(params),
        database_url,
    )
    return [
        str(row["operation_mode"])
        for row in rows
        if row.get("operation_mode")
    ]


def list_checkpoint_configs(
    use_case: str | None = None,
    framework: str | None = None,
    operation_mode: str | None = None,
    model_name: str | None = None,
    dataset_name: str | None = None,
    limit: int = 200,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """List checkpoint configurations matching optional catalog filters.

    The requested positive result limit is honored and structured text
    columns are decoded before rows are returned.
    """

    clauses = [
        "c.deleted_at IS NULL",
    ]
    params: list[Any] = []
    catalog_checkpoint_frameworks = (
        get_ui_catalog_checkpoint_frameworks(use_case, database_url)
        if use_case
        else {}
    )
    filter_framework_after_query = bool(
        framework and catalog_checkpoint_frameworks
    )

    if use_case:
        clauses.append("u.name = %s")
        params.append(use_case)
    if framework and not filter_framework_after_query:
        framework_values = _framework_aliases(framework)
        if framework_values:
            placeholders = ", ".join("?" for _ in framework_values)
            clauses.append(f"lower(trim(c.framework)) IN ({placeholders})")
            params.extend(framework_values)
    if operation_mode:
        clauses.append("c.operation_mode = %s")
        params.append(operation_mode)
    if model_name:
        clauses.append("c.model_name = %s")
        params.append(model_name)
    if dataset_name:
        clauses.append("c.dataset_name = %s")
        params.append(dataset_name)

    params.append(10000 if filter_framework_after_query else max(1, limit))
    rows = _fetch_all(
        f"""
        SELECT
            u.name AS use_case,
            u.display_name AS use_case_display_name,
            c.relative_path,
            c.filename,
            c.operation_mode,
            c.framework,
            c.model_type,
            c.model_name,
            c.model_precision,
            c.pretrained_dataset_name,
            c.dataset_name,
            c.dataset_format,
            c.dataset_subsetname,
            c.input_shape,
            c.class_names,
            c.board,
            c.yaml_text,
            c.yaml_content
        FROM checkpoint_configs c
        JOIN use_cases u ON u.id = c.use_case_id
        WHERE {' AND '.join(clauses)}
        ORDER BY
            u.name,
            c.framework NULLS LAST,
            c.model_name NULLS LAST,
            c.relative_path
        LIMIT %s
        """,
        tuple(params),
        database_url,
    )

    for row in rows:
        row["yaml_content"] = _jsonb_to_data(
            row.get("yaml_content")
        ) or _yaml_text_to_data(row.get("yaml_text"))
        row["input_shape"] = _jsonb_to_data(row.get("input_shape"))
        row["class_names"] = _jsonb_to_data(row.get("class_names"))
        catalog_framework = catalog_checkpoint_frameworks.get(
            str(row.get("filename") or "")
        )
        if catalog_framework:
            row["framework"] = catalog_framework
        if str(row.get("operation_mode") or "").strip().lower() == (
            "benchmark"
        ):
            row["operation_mode"] = "benchmarking"
    if filter_framework_after_query:
        requested_framework = normalize_framework(framework)
        rows = [
            row
            for row in rows
            if normalize_framework(row.get("framework"))
            == requested_framework
        ][:max(1, limit)]
    return rows


def get_checkpoint_yaml_by_path(
    relative_path: str,
    database_url: str | None = None,
) -> dict[str, Any] | None:
    """Load an active checkpoint YAML mapping by repository-relative path."""

    row = _fetch_one(
        """
        SELECT yaml_text, yaml_content
        FROM checkpoint_configs
        WHERE relative_path = %s
        AND deleted_at IS NULL
        """,
        (relative_path,),
        database_url,
    )
    if not row:
        return None

    yaml_content = _jsonb_to_data(row.get("yaml_content"))
    if not isinstance(yaml_content, dict):
        yaml_content = _yaml_text_to_data(row.get("yaml_text"))
    return yaml_content if isinstance(yaml_content, dict) else None


def get_first_checkpoint_yaml(
    use_case: str,
    framework: str | None = None,
    operation_mode: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any] | None:
    """Return the first checkpoint YAML matching a use case and selection."""

    rows = list_checkpoint_configs(
        use_case=use_case,
        framework=framework,
        operation_mode=operation_mode,
        limit=1,
        database_url=database_url,
    )
    if not rows:
        return None

    yaml_content = rows[0].get("yaml_content")
    return yaml_content if isinstance(yaml_content, dict) else None


def _merge_nested(base: Any, override: Any) -> Any:
    """Recursively merge mappings while retaining non-null base values."""

    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            if key in merged:
                merged[key] = _merge_nested(merged[key], value)
            else:
                merged[key] = value
        return merged
    return override if override is not None else base


def get_data_augmentation_catalog(
    use_case: str,
    framework: str | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Merge augmentation techniques found across matching checkpoint YAMLs."""

    def row_matches_framework(row: dict[str, Any]) -> bool:
        if not framework:
            return True

        requested_framework = normalize_framework(framework)
        if not requested_framework:
            return True

        return (
            infer_framework_from_checkpoint_row(row) == requested_framework
        )

    def build_catalog(rows: list[dict[str, Any]]) -> dict[str, Any]:
        catalog: dict[str, Any] = {}

        for row in rows:
            if not row_matches_framework(row):
                continue

            yaml_content = row.get("yaml_content")
            if not isinstance(yaml_content, dict):
                continue

            augmentation_config = yaml_content.get("data_augmentation")
            if not isinstance(augmentation_config, dict):
                continue

            for technique_name, technique_config in (
                augmentation_config.items()
            ):
                technique_key = str(technique_name)
                if technique_key in catalog:
                    catalog[technique_key] = _merge_nested(
                        catalog[technique_key],
                        technique_config,
                    )
                else:
                    catalog[technique_key] = technique_config

        return dict(sorted(catalog.items()))

    rows = list_checkpoint_configs(
        use_case=use_case,
        framework=None,
        limit=1000,
        database_url=database_url,
    )
    return build_catalog(rows)


def get_template_yaml(
    use_case: str,
    framework: str,
    operation_mode: str,
    database_url: str | None = None,
) -> dict[str, Any] | None:
    """Load a template YAML, falling back to the first matching checkpoint."""

    if table_exists("yaml_templates", database_url):
        params: list[Any] = [use_case, operation_mode]
        framework_values = _framework_aliases(framework)
        framework_clause = ""
        if framework_values:
            framework_clause = _framework_filter_clause(
                "t.framework",
                framework_values,
                params,
                database_url,
            )

        row = _fetch_one(
            f"""
            SELECT t.yaml_content
            FROM yaml_templates t
            JOIN use_cases u ON u.id = t.use_case_id
            WHERE u.name = %s
            AND t.operation_mode = %s
            {framework_clause}
            AND t.deleted_at IS NULL
            ORDER BY t.relative_path
            LIMIT 1
            """,
            tuple(params),
            database_url,
        )
        if row:
            yaml_content = _jsonb_to_data(row.get("yaml_content"))
            return yaml_content if isinstance(yaml_content, dict) else None

    return get_first_checkpoint_yaml(
        use_case=use_case,
        framework=framework,
        operation_mode=operation_mode,
        database_url=database_url,
    )


def healthcheck(database_url: str | None = None) -> dict[str, Any]:
    """Report catalog configuration and query availability."""

    row = _fetch_one("SELECT 1 AS ok", database_url=database_url)
    return {
        "configured": is_catalog_db_configured(database_url),
        "ok": bool(row and row.get("ok") == 1),
    }
